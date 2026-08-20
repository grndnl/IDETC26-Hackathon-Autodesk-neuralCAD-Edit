"""Exact-candidate Critic for the minimal-adaptive authority path."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .context import WorkbenchService
from .contracts import WorkbenchFailure
from .critic_check_policy import required_candidate_checks
from .critic import _image_part, build_critic_input
from .critic_tools import OPENAI_MINIMAL_CRITIC_TOOLS, CriticToolRouter
from .openai_config import OpenAIOrchestratorConfig, UsageTotals
from .operation_receipts import physical_conversion_status
from .run_ledger import RunLedger
from .run_budget import estimate_input_tokens, estimated_next_request_cost

MINIMAL_CANDIDATE_CRITIC_PROMPT_VERSION = "cad-minimal-candidate-critic-v7"

MINIMAL_CANDIDATE_CRITIC_PROMPT = """You are the independent read-only Critic for one exact CAD candidate. Review the immutable request and canonical EditDecision against the starting model and the exact candidate snapshot supplied by the harness. The supplied start_context separates source metadata from the authoritative CadQuery/OCC runtime convention of millimetres. Use the isolated persistent Python analysis kernel as the primary geometry-inspection interface, matched Autodesk views for visual evidence, and registered-evidence retrieval for harness artifacts. When related inspections use the same loaded geometry, combine them in one Python cell and print one compact structured summary; use separate cells only when a later query depends on an earlier result. The Python kernel contains `start` and the exact `candidate` but no Solver mutation workspace.

The packet's required_checks list is harness-owned applicability, not a semantic answer: every listed check must be PASS to FINALIZE. Non-required checks may be NOT_APPLICABLE. UNKNOWN on a required check cannot finalize. The operation_receipt, when present, is a harness-owned binding of the Solver's requested physical typed-action parameters, millimetre kernel parameters, selected handles, and exact candidate. Report its deterministic conversion status separately in operation_receipt_conversion. A consistent receipt proves only that physical inputs were passed to the kernel correctly; it does not prove that the resulting geometry has the requested dimension. Measure or inspect the exact geometry for explicit_dimensions. Return only semantic issue descriptions. Never invent or copy candidate, decision, packet, render, or evidence identifiers; the harness owns every binding. A BLOCKING issue means the candidate should be repaired. Check explicit dimensions and units, explicit feature count, preservation of unrelated geometry, structural validity, target, operation, placement, orientation, and extent. Do not seek human edits, hidden targets, benchmark outputs, or official metrics. Return only the requested JSON object and no hidden chain-of-thought."""

_CATEGORIES = (
    "TARGET",
    "OPERATION",
    "EXPLICIT_DIMENSION",
    "EXPLICIT_COUNT",
    "PLACEMENT",
    "ORIENTATION",
    "EXTENT",
    "PRESERVATION",
    "STRUCTURAL",
    "OTHER",
)
_CHECK_RESULTS = ("PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE")
_STRING = {"type": "string"}

MINIMAL_CANDIDATE_CRITIC_FORMAT = {
    "type": "json_schema",
    "name": "cad_minimal_candidate_critic",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["FINALIZE", "REVISE"]},
            "summary": _STRING,
            "operation_receipt_conversion": {
                "type": "string",
                "enum": ["CONSISTENT", "INCONSISTENT", "NOT_APPLICABLE"],
            },
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "issue_id": _STRING,
                        "category": {"type": "string", "enum": list(_CATEGORIES)},
                        "severity": {
                            "type": "string",
                            "enum": ["BLOCKING", "ADVISORY"],
                        },
                        "message": _STRING,
                        "suggested_change": _STRING,
                    },
                    "required": [
                        "issue_id",
                        "category",
                        "severity",
                        "message",
                        "suggested_change",
                    ],
                    "additionalProperties": False,
                },
            },
            "checks": {
                "type": "object",
                "properties": {
                    name: {"type": "string", "enum": list(_CHECK_RESULTS)}
                    for name in (
                        "explicit_dimensions",
                        "feature_count",
                        "preservation",
                        "structural_validity",
                    )
                },
                "required": [
                    "explicit_dimensions",
                    "feature_count",
                    "preservation",
                    "structural_validity",
                ],
                "additionalProperties": False,
            },
        },
        "required": [
            "verdict",
            "summary",
            "operation_receipt_conversion",
            "issues",
            "checks",
        ],
        "additionalProperties": False,
    },
}


class CandidateCriticTransport(Protocol):
    def create_response(self, **kwargs: object) -> object: ...


@dataclass(frozen=True, slots=True)
class MinimalCandidateCriticResult:
    evidence_id: str
    candidate_snapshot_id: str
    decision_revision_id: str
    status: str
    model_review: dict[str, object] | None
    response_ids: tuple[str, ...]
    tool_call_count: int
    correction_count: int
    usage: UsageTotals
    artifact_path: Path
    content_sha256: str
    limitation: str | None = None


def _response_text(response: object) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text
    pieces: list[str] = []
    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "output_text":
                value = getattr(part, "text", None)
                if isinstance(value, str):
                    pieces.append(value)
    return "".join(pieces)


def _has_refusal(response: object) -> bool:
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) == "refusal":
            return True
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "refusal":
                return True
    return False


def _validate_model_review(
    response: object,
    *,
    expected_receipt_conversion: str,
    required_checks: set[str],
) -> dict[str, object]:
    try:
        value = json.loads(_response_text(response))
    except json.JSONDecodeError as error:
        raise ValueError("candidate review is not valid JSON") from error
    if not isinstance(value, dict) or set(value) != {
        "verdict",
        "summary",
        "operation_receipt_conversion",
        "issues",
        "checks",
    }:
        raise ValueError("candidate review does not match the closed schema")
    if value["verdict"] not in {"FINALIZE", "REVISE"}:
        raise ValueError("candidate verdict is invalid")
    if not isinstance(value["summary"], str) or not value["summary"].strip():
        raise ValueError("candidate summary must be non-empty")
    if value["operation_receipt_conversion"] != expected_receipt_conversion:
        raise ValueError(
            "operation receipt conversion contradicts the harness-verified status "
            f"{expected_receipt_conversion}"
        )
    issues = value["issues"]
    checks = value["checks"]
    if not isinstance(issues, list) or not isinstance(checks, dict):
        raise ValueError("candidate issues and checks have invalid types")
    schema_check_names = {
        "explicit_dimensions",
        "feature_count",
        "preservation",
        "structural_validity",
    }
    if set(checks) != schema_check_names or any(
        result not in _CHECK_RESULTS for result in checks.values()
    ):
        raise ValueError("candidate checks do not match the closed schema")
    normalized: list[dict[str, object]] = []
    ids: set[str] = set()
    for issue in issues:
        if not isinstance(issue, dict) or set(issue) != {
            "issue_id",
            "category",
            "severity",
            "message",
            "suggested_change",
        }:
            raise ValueError("candidate issue does not match the closed schema")
        issue_id = issue["issue_id"]
        if not isinstance(issue_id, str) or not issue_id.strip() or issue_id in ids:
            raise ValueError("candidate issue IDs must be unique non-empty strings")
        ids.add(issue_id)
        if issue["category"] not in _CATEGORIES:
            raise ValueError("candidate issue category is invalid")
        if issue["severity"] not in {"BLOCKING", "ADVISORY"}:
            raise ValueError("candidate issue severity is invalid")
        for key in ("message", "suggested_change"):
            if not isinstance(issue[key], str) or not issue[key].strip():
                raise ValueError(f"candidate issue {key} must be non-empty")
        normalized.append(dict(issue))
    has_blocker = any(item["severity"] == "BLOCKING" for item in normalized)
    check_failed = any(result == "FAIL" for result in checks.values())
    if value["verdict"] == "FINALIZE" and (has_blocker or check_failed):
        raise ValueError("FINALIZE cannot contain blocking issues or failed checks")
    nonpassing_required = sorted(
        name for name in required_checks if checks.get(name) != "PASS"
    )
    if value["verdict"] == "FINALIZE" and nonpassing_required:
        raise ValueError(
            "FINALIZE requires PASS for applicable checks: "
            + ", ".join(nonpassing_required)
        )
    if value["verdict"] == "REVISE" and not (has_blocker or check_failed):
        raise ValueError("REVISE requires a blocking issue or failed check")
    return {
        "verdict": value["verdict"],
        "summary": value["summary"].strip(),
        "operation_receipt_conversion": value["operation_receipt_conversion"],
        "issues": normalized,
        "checks": dict(checks),
    }


def _authoritative_physical_conversion_pass(packet: dict[str, object]) -> bool:
    receipt = packet.get("operation_receipt")
    start_context = packet.get("start_context")
    if not isinstance(receipt, dict) or not isinstance(start_context, dict):
        return False
    runtime = start_context.get("runtime_conventions")
    expected_runtime = {
        "geometry_backend": "CadQuery/OCC",
        "kernel_length_unit": "millimetre",
    }
    if (
        runtime != expected_runtime
        or receipt.get("unit_context") != expected_runtime
        or receipt.get("phase") != "CANDIDATE"
        or receipt.get("candidate_snapshot_id") != packet.get("candidate_snapshot_id")
    ):
        return False
    return physical_conversion_status(receipt, runtime) == "CONSISTENT"


def _expected_receipt_conversion(packet: dict[str, object]) -> str:
    receipt = packet.get("operation_receipt")
    if not isinstance(receipt, dict) or receipt.get("action_name") == "noop_probe":
        return "NOT_APPLICABLE"
    if _authoritative_physical_conversion_pass(packet):
        return "CONSISTENT"
    raise WorkbenchFailure(
        "operation_receipt_integrity_error",
        "physical typed-action receipt does not match the authoritative unit context",
    )


class MinimalCandidateCriticSession:
    def __init__(
        self,
        service: WorkbenchService,
        config: OpenAIOrchestratorConfig,
        ledger: RunLedger,
        transport: CandidateCriticTransport,
        *,
        initial_usage: UsageTotals | None = None,
    ) -> None:
        self.service = service
        self.config = config
        self.ledger = ledger
        self.transport = transport
        self.initial_usage = initial_usage or UsageTotals()
        self.usage = UsageTotals()
        self._router: CriticToolRouter | None = None

    def run(
        self, candidate_snapshot_id: str, decision_revision_id: str
    ) -> MinimalCandidateCriticResult:
        decision = self.service.edit_decisions.read(decision_revision_id)
        if decision.candidate_snapshot_id != candidate_snapshot_id:
            raise WorkbenchFailure(
                "critic_candidate_mismatch",
                "candidate review must use the decision's exact bound snapshot",
            )
        controller = self.service.controller
        required_checks = required_candidate_checks(decision)
        start = controller.snapshots[0]
        candidate = controller.store.snapshot(candidate_snapshot_id)
        if (
            not controller.store.is_structurally_acceptable(candidate.validation)
            or candidate.summary.solid_count < 1
        ):
            raise WorkbenchFailure(
                "candidate_structural_failure",
                "candidate failed the hard structural gate before model review",
            )
        evidence_id = self.service.allocate_critic_evidence_id()
        packet_evidence_id = self.service.allocate_critic_packet_id()
        critic_root = controller.store.root / "critic" / evidence_id
        critic_root.mkdir(parents=True, exist_ok=False)
        critic_input, packet = build_critic_input(
            task=controller.store.task,
            start=start,
            candidate=candidate,
            critic_root=critic_root,
            packet_evidence_id=packet_evidence_id,
            atlas_store=controller.atlases,
            before_render=self.service._reserve_atlas_renders,
            additional_evidence={
                "authority": "EditDecision-v1",
                "decision_revision_id": decision_revision_id,
                "edit_decision": decision.to_data(),
                "required_checks": sorted(required_checks),
                "start_context": (
                    self.service.shared_start_context().to_agent_data()
                ),
                "operation_receipt": (
                    self.service.operation_receipt_for_candidate(
                        candidate_snapshot_id
                    )
                ),
            },
        )
        packet_path = critic_root / "packet.json"
        self.service.register_critic_packet(
            packet_evidence_id,
            packet,
            packet_path,
            hashlib.sha256(packet_path.read_bytes()).hexdigest(),
        )
        expected_receipt_conversion = _expected_receipt_conversion(packet)
        router = CriticToolRouter(
            self.service,
            start_snapshot_id=start.snapshot_id,
            candidate_snapshot_id=candidate_snapshot_id,
            max_output_chars=self.config.max_tool_output_chars,
            artifact_root=critic_root,
            analysis_role="candidate_critic",
            analysis_timeout_seconds=self.config.worker_timeout_seconds,
        )
        self._router = router
        pending_input = critic_input
        previous_response_id: str | None = None
        response_ids: list[str] = []
        tool_call_count = 0
        correction_count = 0
        try:
            while True:
                guard = self.service.budget_guard
                if guard is not None:
                    guard.require_time_remaining()
                max_output_tokens = self._max_output_tokens(pending_input)
                if max_output_tokens <= 0:
                    raise WorkbenchFailure(
                        "estimated_cost_budget_exhausted",
                        "no cost budget remains for the exact-candidate Critic",
                    )
                request: dict[str, object] = {
                    "model": self.config.model,
                    "reasoning": {
                        "effort": self.config.critic_reasoning_effort,
                        "summary": self.config.reasoning_summary,
                    },
                    "instructions": MINIMAL_CANDIDATE_CRITIC_PROMPT,
                    "input": pending_input,
                    "tools": [
                        tool
                        for tool in OPENAI_MINIMAL_CRITIC_TOOLS
                        if router.analysis_tools_available
                        or tool["name"]
                        not in {"critic_python_exec", "critic_python_eval"}
                    ],
                    "parallel_tool_calls": False,
                    "text": {"format": MINIMAL_CANDIDATE_CRITIC_FORMAT},
                    "store": self.config.store,
                    "max_output_tokens": max_output_tokens,
                    "metadata": {
                        "task_id": decision.task_id,
                        "candidate_snapshot_id": candidate_snapshot_id,
                        "decision_revision_id": decision_revision_id,
                        "candidate_critic_prompt_version": (
                            MINIMAL_CANDIDATE_CRITIC_PROMPT_VERSION
                        ),
                    },
                }
                if previous_response_id is not None:
                    request["previous_response_id"] = previous_response_id
                self.ledger.append(
                    {
                        "kind": "minimal_candidate_critic_api_request",
                        "candidate_snapshot_id": candidate_snapshot_id,
                        "decision_revision_id": decision_revision_id,
                        "previous_response_id": previous_response_id,
                    }
                )
                self.ledger.record_api_request("candidate_critic", request)
                started = time.monotonic()
                response = self.transport.create_response(**request)
                self.ledger.record_api_response("candidate_critic", response)
                self._add_usage(response)
                if getattr(response, "status", None) != "completed":
                    raise RuntimeError(
                        f"candidate critic response status: {getattr(response, 'status', None)}"
                    )
                response_id = getattr(response, "id", None)
                if not isinstance(response_id, str) or not response_id:
                    raise RuntimeError("candidate critic response has no ID")
                response_ids.append(response_id)
                if _has_refusal(response):
                    raise RuntimeError("candidate critic refused the review")
                output = list(getattr(response, "output", None) or [])
                calls = [
                    item
                    for item in output
                    if getattr(item, "type", None) == "function_call"
                ]
                self.ledger.append(
                    {
                        "kind": "minimal_candidate_critic_api_response",
                        "candidate_snapshot_id": candidate_snapshot_id,
                        "response_id": response_id,
                        "latency_seconds": max(0.0, time.monotonic() - started),
                        "function_call_count": len(calls),
                        "usage": self.usage.to_data(),
                    }
                )
                if calls:
                    next_input: list[dict[str, object]] = []
                    image_paths: list[Path] = []
                    for call in calls:
                        execution = router.execute(
                            getattr(call, "call_id", None),
                            getattr(call, "name", None),
                            getattr(call, "arguments", None),
                        )
                        tool_call_count += 1
                        next_input.append(execution.response_item())
                        image_paths.extend(execution.image_paths)
                        tool_record = {
                            "kind": "minimal_candidate_critic_tool_execution",
                            "call_id": execution.call_id,
                            "name": execution.name,
                            "arguments": json.loads(execution.canonical_arguments),
                            "output": execution.output,
                            "images": [str(path) for path in execution.image_paths],
                        }
                        self.ledger.append(tool_record)
                        self.ledger.append_transcript(
                            "candidate_critic",
                            {**tool_record, "kind": "tool_execution"},
                        )
                    if image_paths:
                        next_input.append(
                            {
                                "role": "user",
                                "content": [_image_part(path) for path in image_paths],
                            }
                        )
                    pending_input = next_input
                    previous_response_id = response_id
                    continue
                try:
                    review = _validate_model_review(
                        response,
                        expected_receipt_conversion=expected_receipt_conversion,
                        required_checks=required_checks,
                    )
                except ValueError as error:
                    if correction_count >= 1:
                        raise RuntimeError(
                            f"candidate critic contract remained invalid: {error}"
                        ) from error
                    correction_count += 1
                    pending_input = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": json.dumps(
                                        {
                                            "observation_type": "contract_correction",
                                            "error": str(error),
                                            "instruction": (
                                                "Return one corrected closed-schema review "
                                                "without any artifact identifiers."
                                            ),
                                        },
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ),
                                }
                            ],
                        }
                    ]
                    previous_response_id = response_id
                    continue
                status = (
                    "ACCEPTED"
                    if review["verdict"] == "FINALIZE"
                    else "REVISION_REQUIRED"
                )
                return self._write_result(
                    evidence_id,
                    candidate_snapshot_id,
                    decision_revision_id,
                    status,
                    review,
                    packet,
                    response_ids,
                    tool_call_count,
                    correction_count,
                    critic_root / "review.json",
                    limitation=None,
                )
        except KeyboardInterrupt:
            router.close()
            self._router = None
            raise
        except WorkbenchFailure as error:
            if error.code in {
                "estimated_cost_budget_exhausted",
                "wall_time_budget_exhausted",
            }:
                router.close()
                self._router = None
                raise
            return self._write_result(
                evidence_id,
                candidate_snapshot_id,
                decision_revision_id,
                "UNAVAILABLE",
                None,
                packet,
                response_ids,
                tool_call_count,
                correction_count,
                critic_root / "review.json",
                limitation=f"{type(error).__name__}: {error}",
            )
        except Exception as error:
            return self._write_result(
                evidence_id,
                candidate_snapshot_id,
                decision_revision_id,
                "UNAVAILABLE",
                None,
                packet,
                response_ids,
                tool_call_count,
                correction_count,
                critic_root / "review.json",
                limitation=f"{type(error).__name__}: {error}",
            )

    def _write_result(
        self,
        evidence_id: str,
        candidate_snapshot_id: str,
        decision_revision_id: str,
        status: str,
        model_review: dict[str, object] | None,
        packet: dict[str, object],
        response_ids: list[str],
        tool_call_count: int,
        correction_count: int,
        artifact_path: Path,
        *,
        limitation: str | None,
    ) -> MinimalCandidateCriticResult:
        analysis_evidence = (
            [] if self._router is None else list(self._router.analysis_evidence)
        )
        artifact = {
            "evidence_id": evidence_id,
            "authority": "minimal-candidate-critic-v1",
            "candidate_snapshot_id": candidate_snapshot_id,
            "decision_revision_id": decision_revision_id,
            "status": status,
            "model_review": model_review,
            "evidence_binding": {
                "candidate_snapshot_id": candidate_snapshot_id,
                "decision_revision_id": decision_revision_id,
                "packet_evidence_id": packet["evidence_id"],
                "atlas_evidence_ids": [
                    packet["start_atlas_id"],
                    packet["candidate_atlas_id"],
                ],
                "analysis_evidence": analysis_evidence,
                "operation_receipt_id": (
                    packet["operation_receipt"].get("receipt_id")
                    if isinstance(packet.get("operation_receipt"), dict)
                    else None
                ),
            },
            "response_ids": response_ids,
            "tool_call_count": tool_call_count,
            "correction_count": correction_count,
            "usage": self.usage.to_data(),
            "limitation": limitation,
            "prompt_version": MINIMAL_CANDIDATE_CRITIC_PROMPT_VERSION,
        }
        try:
            payload = (
                json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n"
            ).encode("utf-8")
            with artifact_path.open("xb") as stream:
                stream.write(payload)
            digest = hashlib.sha256(payload).hexdigest()
            self.service.register_critic_evidence(
                evidence_id, artifact, artifact_path, digest
            )
            self.ledger.append(
                {
                    "kind": "minimal_candidate_critic_registered",
                    "evidence_id": evidence_id,
                    "candidate_snapshot_id": candidate_snapshot_id,
                    "decision_revision_id": decision_revision_id,
                    "status": status,
                    "content_sha256": digest,
                }
            )
            return MinimalCandidateCriticResult(
                evidence_id=evidence_id,
                candidate_snapshot_id=candidate_snapshot_id,
                decision_revision_id=decision_revision_id,
                status=status,
                model_review=model_review,
                response_ids=tuple(response_ids),
                tool_call_count=tool_call_count,
                correction_count=correction_count,
                usage=self.usage,
                artifact_path=artifact_path,
                content_sha256=digest,
                limitation=limitation,
            )
        finally:
            if self._router is not None:
                self._router.close()
                self._router = None

    def _max_output_tokens(self, pending_input: list[dict[str, object]]) -> int:
        combined = self.initial_usage.add(**self.usage.to_data())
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

    def _add_usage(self, response: object) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        details = getattr(usage, "input_tokens_details", None)
        self.usage = self.usage.add(
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            cached_input_tokens=int(getattr(details, "cached_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        )
