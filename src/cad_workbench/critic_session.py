"""Fresh interactive Responses session for independent CAD candidate review."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .context import WorkbenchService
from .contracts import WorkbenchFailure
from .critic import (
    CRITIC_FORMAT,
    CRITIC_PROMPT,
    CRITIC_PROMPT_VERSION,
    _image_part,
    build_critic_input,
    parse_model_critic_decision,
    parse_critic_response,
)
from .critic_decision import normalize_critic_decision
from .critic_tools import OPENAI_CRITIC_TOOLS, CriticToolRouter
from .critic_findings import apply_critic_review, build_inherited_finding_state
from .critic_obligations import prepare_critic_obligations
from .openai_config import OpenAIOrchestratorConfig, UsageTotals
from .run_ledger import RunLedger
from .run_budget import estimate_input_tokens, estimated_next_request_cost


class CriticTransport(Protocol):
    def create_response(self, **kwargs: object) -> object: ...


@dataclass(frozen=True, slots=True)
class CriticSessionResult:
    evidence_id: str
    review: dict[str, object]
    response_ids: tuple[str, ...]
    tool_call_count: int
    usage: UsageTotals
    evidence_manifest: dict[str, object]
    reviewed_ledger_revision_id: str | None
    artifact_path: Path


class CriticSession:
    def __init__(
        self,
        service: WorkbenchService,
        config: OpenAIOrchestratorConfig,
        ledger: RunLedger,
        transport: CriticTransport,
        *,
        initial_usage: UsageTotals,
    ) -> None:
        self.service = service
        self.config = config
        self.ledger = ledger
        self.transport = transport
        self.initial_usage = initial_usage
        self.usage = UsageTotals()
        self.contract_correction_count = 0
        self.contract_correction_signatures: tuple[str, ...] = ()

    def run(self, candidate_snapshot_id: str) -> CriticSessionResult:
        controller = self.service.controller
        guard = self.service.budget_guard
        start = controller.snapshots[0]
        candidate = controller.store.snapshot(candidate_snapshot_id)
        current_revision = controller.intent.current_revision
        reviewed_revision_id = (
            None if current_revision is None else current_revision.revision_id
        )
        linked_revision = (
            None
            if candidate.intent_revision_id is None
            else controller.intent.revision(candidate.intent_revision_id)
        )
        evidence_id = self.service.allocate_critic_evidence_id()
        packet_evidence_id = self.service.allocate_critic_packet_id()
        inherited_finding_state = build_inherited_finding_state(
            self.service.critic_evidence_history()
        )
        question_state = controller.questions.current_state()
        open_material_questions = [
            question
            for question in question_state["questions"]
            if isinstance(question, dict) and question.get("status") == "OPEN"
        ]
        questions_requiring_disposition = list(
            controller.questions.questions_requiring_disposition(
                candidate_snapshot_id
            )
        )
        request_contract_projection = self.service.shadow_contract_projection(
            candidate_snapshot_id
        )
        input_obligation_revision_id = controller.obligations.current_revision_id
        additional = {
            "current_critic_evidence_id": evidence_id,
            "available_start_evidence_ids": {
                "xcaf_metadata": self.service.start_metadata_evidence()[
                    "evidence_id"
                ],
            },
            "interpretation_scout": self.service.latest_scout_evidence(),
            "inherited_finding_state": inherited_finding_state,
            "question_state_revision_id": question_state["revision_id"],
            "open_material_questions": open_material_questions,
            "material_questions_requiring_disposition": (
                questions_requiring_disposition
            ),
            "current_ledger": self._revision_packet(current_revision),
            "candidate_linked_ledger": self._revision_packet(linked_revision),
            "ledger_revision_history": [
                {
                    "revision_id": revision.revision_id,
                    "content_sha256": revision.content_sha256,
                    "source_execution_id": revision.source_execution_id,
                    "working_hypothesis_id": revision.working_hypothesis_id,
                }
                for revision in controller.intent.revisions
            ],
            "candidate_intent_hypothesis_id": candidate.intent_hypothesis_id,
            "cited_execution_summaries": self._execution_summaries(
                current_revision, linked_revision
            ),
            "run_mode": self.config.run_mode,
            "request_contract_shadow": request_contract_projection,
            "input_obligation_revision_id": input_obligation_revision_id,
        }
        critic_root = controller.store.root / "critic" / evidence_id
        critic_root.mkdir(parents=True)
        critic_input, initial_evidence = build_critic_input(
            task=controller.store.task,
            start=start,
            candidate=candidate,
            critic_root=critic_root,
            packet_evidence_id=packet_evidence_id,
            atlas_store=controller.atlases,
            before_render=self.service._reserve_atlas_renders,
            additional_evidence=additional,
        )
        packet_path = critic_root / "packet.json"
        if not packet_path.is_file():
            raise WorkbenchFailure(
                "critic_packet_missing",
                "critic packet must be materialized before the API call",
                details={"path": str(packet_path)},
            )
        try:
            packet_on_disk = json.loads(packet_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise WorkbenchFailure(
                "critic_packet_invalid",
                "critic packet is unreadable or malformed",
                details={"path": str(packet_path)},
            ) from error
        if (
            packet_on_disk != initial_evidence
            or initial_evidence.get("evidence_id") != packet_evidence_id
        ):
            raise WorkbenchFailure(
                "critic_packet_invalid",
                "critic packet does not match the exact API evidence payload",
                details={"evidence_id": packet_evidence_id},
            )
        packet_sha256 = hashlib.sha256(packet_path.read_bytes()).hexdigest()
        self.service.register_critic_packet(
            packet_evidence_id,
            initial_evidence,
            packet_path,
            packet_sha256,
        )
        controller.store.append_event(
            {
                "kind": "critic_packet_registered",
                "evidence_id": packet_evidence_id,
                "critic_evidence_id": evidence_id,
                "candidate_snapshot_id": candidate_snapshot_id,
                "start_atlas_id": initial_evidence.get("start_atlas_id"),
                "candidate_atlas_id": initial_evidence.get("candidate_atlas_id"),
                "content_sha256": packet_sha256,
            }
        )
        router = CriticToolRouter(
            self.service,
            start_snapshot_id=start.snapshot_id,
            candidate_snapshot_id=candidate.snapshot_id,
            max_output_chars=self.config.max_tool_output_chars,
            artifact_root=critic_root,
        )
        pending_input = critic_input
        previous_response_id: str | None = None
        response_ids: list[str] = []
        tool_call_count = 0
        interactive_evidence: list[dict[str, object]] = []
        correction_count = 0
        correction_signatures: dict[str, int] = {}
        rejected_response_ids: list[str] = []

        def contract_correction(
            error: WorkbenchFailure, response_id: str
        ) -> tuple[list[dict[str, object]], str | None]:
            nonlocal correction_count
            signature = json.dumps(
                {"code": error.code, "details": error.details},
                sort_keys=True,
                separators=(",", ":"),
            )
            rejected_response_ids.append(response_id)
            self.ledger.append(
                {
                    "kind": "critic_response_rejected",
                    "response_id": response_id,
                    "candidate_snapshot_id": candidate_snapshot_id,
                    "error": error.to_data(),
                    "signature": signature,
                }
            )
            if correction_count >= self.config.critic_correction_limit:
                raise WorkbenchFailure(
                    "critic_contract_correction_exhausted",
                    "critic could not satisfy the compact decision contract",
                    details={
                        "rejected_response_ids": list(rejected_response_ids),
                        "signatures": list(correction_signatures),
                        "correction_limit": self.config.critic_correction_limit,
                    },
                )
            repeated = signature in correction_signatures
            correction_signatures[signature] = correction_signatures.get(signature, 0) + 1
            correction_count += 1
            self.contract_correction_count = correction_count
            self.contract_correction_signatures = tuple(correction_signatures)
            mode = "fresh" if repeated else "chained"
            self.ledger.append(
                {
                    "kind": "critic_contract_correction",
                    "attempt": correction_count,
                    "signature": signature,
                    "mode": mode,
                    "response_id": response_id,
                    "candidate_snapshot_id": candidate_snapshot_id,
                }
            )
            correction = {
                "observation_type": "critic_contract_correction",
                "error": error.to_data(),
                "open_subject_ids": sorted(
                    {
                        *(
                            str(item.get("finding_id"))
                            for item in inherited_finding_state.get("findings", [])
                            if isinstance(item, dict) and item.get("status") == "OPEN"
                        ),
                        *(
                            str(item.get("question_id"))
                            for item in questions_requiring_disposition
                        ),
                        *(
                            item.obligation_id
                            for item in controller.obligations.current
                            if item.status == "OPEN"
                        ),
                    }
                ),
                "instruction": (
                    "Return only a corrected compact critic decision. Omitted subjects "
                    "remain open; do not author ledger dispositions or evidence grades."
                ),
            }
            return (
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": json.dumps(
                                    correction, sort_keys=True, separators=(",", ":")
                                ),
                            }
                        ],
                    }
                ],
                None if repeated else response_id,
            )

        while True:
            if guard is not None:
                guard.require_time_remaining()
            max_output_tokens = self._max_output_tokens(pending_input)
            if max_output_tokens <= 0:
                raise WorkbenchFailure(
                    "estimated_cost_budget_exhausted",
                    "no cost budget remains for the required critic pass",
                )
            request: dict[str, object] = {
                "model": self.config.model,
                "reasoning": {
                    "effort": self.config.critic_reasoning_effort,
                    "summary": self.config.reasoning_summary,
                },
                "instructions": CRITIC_PROMPT,
                "input": pending_input,
                "tools": [
                    tool
                    for tool in OPENAI_CRITIC_TOOLS
                    if router.analysis_tools_available
                    or tool["name"]
                    not in {"critic_python_exec", "critic_python_eval"}
                ],
                "parallel_tool_calls": False,
                "text": {"format": CRITIC_FORMAT},
                "store": self.config.store,
                "max_output_tokens": max_output_tokens,
                "metadata": {
                    "task_id": controller.store.task.task_id,
                    "critic_prompt_version": CRITIC_PROMPT_VERSION,
                    "candidate_snapshot_id": candidate_snapshot_id,
                },
            }
            if previous_response_id is not None:
                request["previous_response_id"] = previous_response_id
            self.ledger.append(
                {
                    "kind": "critic_api_request",
                    "candidate_snapshot_id": candidate_snapshot_id,
                    "previous_response_id": previous_response_id,
                    "model": self.config.model,
                    "reasoning_effort": self.config.critic_reasoning_effort,
                    "max_output_tokens": max_output_tokens,
                    "input_item_count": len(pending_input),
                }
            )
            self.ledger.record_api_request("candidate_critic", request)
            started = time.monotonic()
            try:
                response = self.transport.create_response(**request)
            except KeyboardInterrupt:
                raise
            except Exception as error:
                raise WorkbenchFailure(
                    "critic_api_error", f"{type(error).__name__}: {error}"
                ) from error
            self.ledger.record_api_response("candidate_critic", response)
            latency = max(0.0, time.monotonic() - started)
            if getattr(response, "status", None) != "completed":
                raise WorkbenchFailure(
                    "critic_api_incomplete",
                    "critic Responses API call did not complete",
                    details={"status": getattr(response, "status", None)},
                )
            if self._has_refusal(response):
                raise WorkbenchFailure("critic_refusal", "critic refused the review")
            increment = self._response_usage(response)
            try:
                self.usage = self.usage.add(**increment)
            except ValueError as error:
                raise WorkbenchFailure("invalid_api_usage", str(error)) from error
            response_id = getattr(response, "id", None)
            if not isinstance(response_id, str) or not response_id:
                raise WorkbenchFailure(
                    "critic_api_incomplete", "critic response has no response ID"
                )
            response_ids.append(response_id)
            output = list(getattr(response, "output", None) or [])
            calls = [
                item for item in output if getattr(item, "type", None) == "function_call"
            ]
            self.ledger.append(
                {
                    "kind": "critic_api_response",
                    "response_id": response_id,
                    "status": getattr(response, "status", None),
                    "latency_seconds": latency,
                    "candidate_snapshot_id": candidate_snapshot_id,
                    "function_call_count": len(calls),
                    "usage_increment": increment,
                    "critic_usage": self.usage.to_data(),
                    "estimated_cost_usd": self._combined_usage().estimated_cost_usd(
                        self.config.prices
                    ),
                }
            )
            if calls:
                next_input: list[dict[str, object]] = []
                image_paths: list[Path] = []
                for call in calls:
                    call_id = getattr(call, "call_id", None)
                    name = getattr(call, "name", None)
                    arguments = getattr(call, "arguments", None)
                    execution = router.execute(call_id, name, arguments)
                    tool_call_count += 1
                    next_input.append(execution.response_item())
                    image_paths.extend(execution.image_paths)
                    record = {
                        "call_id": call_id,
                        "name": name,
                        "output": execution.output,
                        "images": [str(path) for path in execution.image_paths],
                    }
                    interactive_evidence.append(record)
                    self.ledger.append({"kind": "critic_tool_execution", **record})
                    self.ledger.append_transcript(
                        "candidate_critic",
                        {"kind": "tool_execution", **record},
                    )
                if image_paths:
                    content: list[dict[str, object]] = [
                        {
                            "type": "input_text",
                            "text": json.dumps(
                                {
                                    "observation_type": "critic_tool_images",
                                    "paths": [str(path) for path in image_paths],
                                },
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                        }
                    ]
                    content.extend(_image_part(path) for path in image_paths)
                    next_input.append({"role": "user", "content": content})
                pending_input = next_input
                previous_response_id = response_id
                continue

            model_decision: dict[str, object] | None = None
            try:
                model_decision = parse_model_critic_decision(response)
            except WorkbenchFailure as compact_error:
                # Legacy v8 fixtures and persisted response replays remain readable.
                try:
                    review = parse_critic_response(response)
                except WorkbenchFailure:
                    raise compact_error
            else:
                evidence_catalog = self._evidence_catalog(
                    initial_evidence,
                    candidate_snapshot_id=candidate_snapshot_id,
                    critic_evidence_id=evidence_id,
                )
                try:
                    review = normalize_critic_decision(
                        decision=model_decision,
                        candidate_snapshot_id=candidate_snapshot_id,
                        critic_evidence_id=evidence_id,
                        inherited_finding_state=inherited_finding_state,
                        questions=questions_requiring_disposition,
                        obligations=controller.obligations.current,
                        evidence_catalog=evidence_catalog,
                    )
                except WorkbenchFailure as error:
                    pending_input, previous_response_id = contract_correction(
                        error, response_id
                    )
                    continue
            try:
                finding_state = apply_critic_review(
                    evidence_id,
                    inherited_finding_state,
                    review,
                    evidence_exists=self.service.evidence_exists,
                )
                prepared_questions = controller.questions.prepare_critic_dispositions(
                    critic_evidence_id=evidence_id,
                    candidate_snapshot_id=candidate_snapshot_id,
                    dispositions=review["question_dispositions"],
                    evidence_exists=self.service.evidence_exists,
                )
                registered_obligation_evidence: dict[str, dict[str, object]] = {}
                for wrapped in self.service._registered_clause_evidence(
                    controller.obligations.current
                ):
                    payload = wrapped.get("payload")
                    if not isinstance(payload, dict):
                        continue
                    registered_id = payload.get("evidence_id")
                    if isinstance(registered_id, str):
                        registered_obligation_evidence[registered_id] = {
                            "grade": payload.get("grade"),
                            "candidate_snapshot_id": payload.get(
                                "candidate_snapshot_id"
                            ),
                        }
                prepared_obligations = prepare_critic_obligations(
                    controller.obligations,
                    review=review,
                    contract=controller.request_contracts.current,
                    candidate_snapshot_id=candidate_snapshot_id,
                    critic_evidence_id=evidence_id,
                    run_mode=self.config.run_mode,
                    registered_evidence=registered_obligation_evidence,
                )
                prospective_questions = (
                    controller.questions.current_state()
                    if prepared_questions is None
                    else prepared_questions.state
                )
                unresolved_questions = [
                    item.get("question_id")
                    for item in prospective_questions["questions"]
                    if isinstance(item, dict)
                    and item.get("status") == "OPEN"
                    and item.get("blocking") is True
                ]
                if review["recommendation"] in {
                    "finalize",
                    "select_unverified",
                } and unresolved_questions:
                    raise WorkbenchFailure(
                        "critic_unresolved_questions",
                        "critic cannot recommend finalization while material questions remain open",
                        details={"open_question_ids": unresolved_questions},
                    )
            except WorkbenchFailure as error:
                if error.code not in {
                    "critic_invalid_finding",
                    "critic_invalid_disposition",
                    "critic_finding_disposition_required",
                    "critic_unresolved_findings",
                    "missing_question_dispositions",
                    "invalid_question_disposition",
                    "unknown_question_evidence",
                    "invalid_material_question",
                    "critic_unknown_evidence",
                    "critic_unresolved_questions",
                    "critic_invalid_obligation",
                    "critic_obligation_disposition_required",
                    "critic_unresolved_obligations",
                    "critic_unverified_selection_required",
                    "unverified_selection_forbidden",
                    "obligation_evidence_required",
                    "obligation_evidence_authority",
                    "obligation_candidate_mismatch",
                    "obligation_alternatives_incomplete",
                }:
                    raise
                pending_input, previous_response_id = contract_correction(
                    error, response_id
                )
                continue
            evidence_manifest = {
                "initial": initial_evidence,
                "interactive": interactive_evidence,
            }
            artifact_path = critic_root / "review.json"
            artifact = {
                "evidence_id": evidence_id,
                "path": str(artifact_path),
                "critic_prompt_version": CRITIC_PROMPT_VERSION,
                "model": self.config.model,
                "reasoning_effort": self.config.critic_reasoning_effort,
                "candidate_snapshot_id": candidate_snapshot_id,
                "linked_ledger_revision_id": candidate.intent_revision_id,
                "reviewed_ledger_revision_id": reviewed_revision_id,
                "response_ids": response_ids,
                "tool_call_count": tool_call_count,
                "contract_correction_count": correction_count,
                "contract_correction_signatures": list(correction_signatures),
                "evidence_manifest": evidence_manifest,
                "critic_packet_id": packet_evidence_id,
                "model_decision": model_decision,
                "normalized_review": review,
                "review": review,
                "inherited_finding_state": inherited_finding_state,
                "finding_state": finding_state,
                "input_question_revision_id": question_state["revision_id"],
                "output_question_revision_id": (
                    None
                    if prepared_questions is None
                    else prepared_questions.revision_id
                ),
                "semantic_authority": controller.request_contracts.authority,
                "input_obligation_revision_id": input_obligation_revision_id,
                "output_obligation_revision_id": (
                    input_obligation_revision_id
                    if prepared_obligations is None
                    else prepared_obligations.revision_id
                ),
                "usage": self.usage.to_data(),
                "estimated_run_cost_usd": self._combined_usage().estimated_cost_usd(
                    self.config.prices
                ),
            }
            content = (
                json.dumps(artifact, indent=2, sort_keys=True, ensure_ascii=False)
                + "\n"
            )
            _write_new_text(artifact_path, content)
            content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
            legacy_path = controller.store.root / "critic" / "review.json"
            question_committed = False
            obligation_committed = False
            critic_registered = False
            legacy_linked = False
            try:
                if prepared_questions is not None:
                    controller.questions.commit_prepared(prepared_questions)
                    question_committed = True
                if prepared_obligations is not None:
                    controller.obligations.commit_prepared(prepared_obligations)
                    obligation_committed = True
                self.service.register_critic_evidence(
                    evidence_id, artifact, artifact_path, content_sha256
                )
                critic_registered = True
                if not legacy_path.exists():
                    os.link(artifact_path, legacy_path)
                    legacy_linked = True
                controller.store.append_event(
                    {
                        "kind": "critic_review_registered",
                        "evidence_id": evidence_id,
                        "candidate_snapshot_id": candidate_snapshot_id,
                        "linked_ledger_revision_id": candidate.intent_revision_id,
                        "reviewed_ledger_revision_id": reviewed_revision_id,
                        "recommendation": review["recommendation"],
                        "path": str(artifact_path),
                        "content_sha256": content_sha256,
                    }
                )
            except BaseException:
                if legacy_linked:
                    legacy_path.unlink(missing_ok=True)
                if critic_registered:
                    self.service.unregister_critic_evidence(evidence_id)
                if obligation_committed and prepared_obligations is not None:
                    controller.obligations.rollback_committed(prepared_obligations)
                if question_committed and prepared_questions is not None:
                    controller.questions.rollback_committed(prepared_questions)
                artifact_path.unlink(missing_ok=True)
                raise
            return CriticSessionResult(
                evidence_id=evidence_id,
                review=review,
                response_ids=tuple(response_ids),
                tool_call_count=tool_call_count,
                usage=self.usage,
                evidence_manifest=evidence_manifest,
                reviewed_ledger_revision_id=reviewed_revision_id,
                artifact_path=artifact_path,
            )

    def _combined_usage(self) -> UsageTotals:
        return self.initial_usage.add(**self.usage.to_data())

    def _evidence_catalog(
        self,
        packet: dict[str, object],
        *,
        candidate_snapshot_id: str,
        critic_evidence_id: str,
    ) -> dict[str, dict[str, object]]:
        """Catalog registered evidence reachable from the immutable critic packet."""

        references: set[str] = {candidate_snapshot_id}
        _collect_string_values(packet, references)
        catalog: dict[str, dict[str, object]] = {}
        for reference in sorted(references):
            if not self.service.evidence_exists(reference):
                continue
            record = self.service.read_evidence(reference)
            grade = record.get("grade")
            if grade not in {"KERNEL", "ARTIFACT", "MODEL_JUDGMENT"}:
                grade = "ARTIFACT" if reference.startswith(("a-", "cp-")) else "KERNEL"
            linked = record.get("candidate_snapshot_id")
            if reference == candidate_snapshot_id:
                linked = candidate_snapshot_id
            catalog[reference] = {
                "grade": grade,
                "candidate_snapshot_id": linked,
            }
        catalog[critic_evidence_id] = {
            "grade": "MODEL_JUDGMENT",
            "candidate_snapshot_id": candidate_snapshot_id,
        }
        return catalog

    def _max_output_tokens(self, pending_input: list[dict[str, object]]) -> int:
        combined = self._combined_usage()
        remaining = self.config.max_estimated_cost_usd - combined.estimated_cost_usd(
            self.config.prices
        )
        remaining -= estimated_next_request_cost(
            self.config.prices,
            input_tokens=estimate_input_tokens(pending_input),
            cached_input_tokens=0,
            output_tokens=0,
        )
        affordable = math.floor(
            remaining * 1_000_000 / self.config.prices.output_per_million
        )
        return min(self.config.critic_max_output_tokens, max(0, affordable))

    def _execution_summaries(self, *revisions: object) -> list[dict[str, object]]:
        references: set[str] = set()
        for revision in revisions:
            if revision is None:
                continue
            _collect_execution_references(revision.data, references)
        summaries: list[dict[str, object]] = []
        for execution_id in sorted(references):
            record = self.service.controller.executions.record_for_id(execution_id)
            summaries.append(
                {
                    "execution_id": execution_id,
                    "command": record.command,
                    "created_references": list(record.created_references),
                    "exception": record.exception,
                    "intent_revision_id": record.intent_revision_id,
                }
            )
        return summaries

    @staticmethod
    def _revision_packet(revision: object) -> dict[str, object] | None:
        if revision is None:
            return None
        return {
            "revision_id": revision.revision_id,
            "content_sha256": revision.content_sha256,
            "source_execution_id": revision.source_execution_id,
            "working_hypothesis_id": revision.working_hypothesis_id,
            "data": dict(revision.data),
        }

    @staticmethod
    def _response_usage(response: object) -> dict[str, int]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        details = getattr(usage, "input_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        return {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached,
            "output_tokens": output_tokens,
        }

    @staticmethod
    def _has_refusal(response: object) -> bool:
        for item in getattr(response, "output", None) or []:
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    return True
        return False


def _collect_execution_references(value: object, references: set[str]) -> None:
    if isinstance(value, str):
        if value.startswith("x-"):
            references.add(value)
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_execution_references(item, references)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_execution_references(item, references)


def _collect_string_values(value: object, references: set[str]) -> None:
    if isinstance(value, str):
        references.add(value)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_string_values(item, references)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_string_values(item, references)


def _write_new_text(path: Path, content: str) -> None:
    if path.exists():
        raise WorkbenchFailure(
            "artifact_exists",
            "refusing to overwrite an existing critic artifact",
            details={"path": str(path)},
        )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)
