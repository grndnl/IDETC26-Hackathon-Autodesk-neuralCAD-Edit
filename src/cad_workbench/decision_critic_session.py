"""Fresh-context, read-only review of one canonical EditDecision."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .context import WorkbenchService
from .contracts import WorkbenchFailure
from .critic import _image_part
from .critic_tools import OPENAI_MINIMAL_CRITIC_TOOLS, CriticToolRouter
from .edit_decision import DECISION_DIMENSIONS
from .openai_config import OpenAIOrchestratorConfig, UsageTotals
from .run_ledger import RunLedger
from .run_budget import estimate_input_tokens, estimated_next_request_cost

DECISION_CRITIC_PROMPT_VERSION = "cad-decision-critic-v5"

DECISION_CRITIC_PROMPT = """You are an independent interpretation critic for one autonomous CAD edit. You cannot mutate geometry. Review the Solver's canonical EditDecision against the literal request, the starting 3D model, and plausible design intent. Decide whether its selected interpretation is the best supported choice available without user clarification.

The supplied start_context separates source STEP metadata from the runtime convention that CadQuery/OCC geometry is in millimetres. Check for omitted geometry-changing dimensions, incorrect referents or relationships, unsupported editor discretion, and alternatives that change more than their declared dimension. If parent_revision_review is a REVISION_REQUIRED review, explicitly reconsider every blocking concern it raised; ACCEPT only when the revised decision resolves all of them, and reuse an unresolved concern's issue_id. Use the isolated persistent Python analysis kernel as the primary interface when the supplied decision and summary are insufficient; use rendering for visual evidence and registered-evidence retrieval for harness artifacts. When related inspections use the same loaded geometry, combine them in one Python cell and print one compact structured summary; use separate cells only when a later query depends on an earlier result. The Python kernel contains `start` but no candidate and no Solver mutation workspace. Do not seek human edits, hidden targets, benchmark outputs, or official metrics. Return compact actionable feedback to the Solver. Return only the requested JSON object and no hidden chain-of-thought."""

_STRING = {"type": "string"}
DECISION_CRITIC_FORMAT = {
    "type": "json_schema",
    "name": "cad_decision_critic",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["ACCEPT", "REVISE"]},
            "summary": _STRING,
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "issue_id": _STRING,
                        "dimension": {
                            "type": "string",
                            "enum": sorted(DECISION_DIMENSIONS),
                        },
                        "severity": {
                            "type": "string",
                            "enum": ["BLOCKING", "ADVISORY"],
                        },
                        "message": _STRING,
                        "suggested_change": _STRING,
                    },
                    "required": [
                        "issue_id",
                        "dimension",
                        "severity",
                        "message",
                        "suggested_change",
                    ],
                    "additionalProperties": False,
                },
            },
            "omitted_dimensions": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": sorted(DECISION_DIMENSIONS),
                },
            },
        },
        "required": ["verdict", "summary", "issues", "omitted_dimensions"],
        "additionalProperties": False,
    },
}


class DecisionCriticTransport(Protocol):
    def create_response(self, **kwargs: object) -> object: ...


@dataclass(frozen=True, slots=True)
class DecisionCriticResult:
    review_id: str
    decision_revision_id: str
    status: str
    review: dict[str, object] | None
    response_ids: tuple[str, ...]
    tool_call_count: int
    correction_count: int
    usage: UsageTotals
    artifact_path: Path
    content_sha256: str
    limitation: str | None = None

    def feedback(self) -> dict[str, object]:
        return {
            "review_id": self.review_id,
            "decision_revision_id": self.decision_revision_id,
            "status": self.status,
            "review": self.review,
            "limitation": self.limitation,
        }


def _start_only_tools(
    *, include_analysis: bool = True
) -> list[dict[str, object]]:
    tools = copy.deepcopy(
        [
            tool
            for tool in OPENAI_MINIMAL_CRITIC_TOOLS
            if include_analysis
            or tool["name"]
            not in {"critic_python_exec", "critic_python_eval"}
        ]
    )
    for tool in tools:
        properties = tool["parameters"]["properties"]
        role = properties.get("role")
        if isinstance(role, dict):
            role["enum"] = ["START"]
    return tools


def _decision_evidence_ids(decision: object) -> tuple[str, ...]:
    ordered: list[str] = []
    for evidence_id in getattr(decision, "evidence_ids", ()):
        if evidence_id not in ordered:
            ordered.append(evidence_id)
    for choice in getattr(decision, "material_choices", ()):
        for evidence_id in getattr(choice, "evidence_ids", ()):
            if evidence_id not in ordered:
                ordered.append(evidence_id)
        for alternative in getattr(choice, "alternatives", ()):
            for evidence_id in getattr(alternative, "evidence_ids", ()):
                if evidence_id not in ordered:
                    ordered.append(evidence_id)
    return tuple(ordered)


def _bounded_cited_evidence(
    service: WorkbenchService,
    evidence_ids: tuple[str, ...],
    *,
    max_content_chars: int,
) -> list[dict[str, object]]:
    remaining = max(0, int(max_content_chars))
    result: list[dict[str, object]] = []
    for evidence_id in evidence_ids:
        content = service.read_evidence(evidence_id)
        encoded = json.dumps(
            content,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if len(encoded) <= remaining:
            result.append(
                {
                    "evidence_id": evidence_id,
                    "content": content,
                    "truncated": False,
                }
            )
            remaining -= len(encoded)
        else:
            result.append(
                {
                    "evidence_id": evidence_id,
                    "content_excerpt": encoded[:remaining],
                    "truncated": True,
                }
            )
            remaining = 0
    return result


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


def _validate_review(response: object) -> dict[str, object]:
    try:
        value = json.loads(_response_text(response))
    except json.JSONDecodeError as error:
        raise ValueError("review is not valid JSON") from error
    if not isinstance(value, dict) or set(value) != {
        "verdict",
        "summary",
        "issues",
        "omitted_dimensions",
    }:
        raise ValueError("review does not match the closed decision schema")
    verdict = value["verdict"]
    summary = value["summary"]
    issues = value["issues"]
    omitted = value["omitted_dimensions"]
    if verdict not in {"ACCEPT", "REVISE"}:
        raise ValueError("review verdict is invalid")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("review summary must be non-empty")
    if not isinstance(issues, list) or not isinstance(omitted, list):
        raise ValueError("review issues and omitted dimensions must be arrays")
    normalized_issues: list[dict[str, object]] = []
    issue_ids: set[str] = set()
    for issue in issues:
        if not isinstance(issue, dict) or set(issue) != {
            "issue_id",
            "dimension",
            "severity",
            "message",
            "suggested_change",
        }:
            raise ValueError("review issue does not match the closed schema")
        if (
            not isinstance(issue["issue_id"], str)
            or not issue["issue_id"].strip()
            or issue["issue_id"] in issue_ids
        ):
            raise ValueError("review issue IDs must be unique non-empty strings")
        issue_ids.add(issue["issue_id"])
        if issue["dimension"] not in DECISION_DIMENSIONS:
            raise ValueError("review issue dimension is invalid")
        if issue["severity"] not in {"BLOCKING", "ADVISORY"}:
            raise ValueError("review issue severity is invalid")
        for key in ("message", "suggested_change"):
            if not isinstance(issue[key], str) or not issue[key].strip():
                raise ValueError(f"review issue {key} must be non-empty")
        normalized_issues.append(dict(issue))
    if (
        any(item not in DECISION_DIMENSIONS for item in omitted)
        or len(set(omitted)) != len(omitted)
    ):
        raise ValueError("omitted dimensions must be unique known dimensions")
    has_blocker = bool(omitted) or any(
        issue["severity"] == "BLOCKING" for issue in normalized_issues
    )
    if verdict == "ACCEPT" and has_blocker:
        raise ValueError("ACCEPT cannot contain omitted or blocking issues")
    if verdict == "REVISE" and not has_blocker:
        raise ValueError("REVISE requires a blocking issue or omitted dimension")
    return {
        "verdict": verdict,
        "summary": summary.strip(),
        "issues": normalized_issues,
        "omitted_dimensions": list(omitted),
    }


class DecisionCriticSession:
    """Run one bounded fresh-context challenge for one decision revision."""

    def __init__(
        self,
        service: WorkbenchService,
        config: OpenAIOrchestratorConfig,
        ledger: RunLedger,
        transport: DecisionCriticTransport,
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

    def run(self, decision_revision_id: str) -> DecisionCriticResult:
        if not isinstance(decision_revision_id, str) or not re.fullmatch(
            r"d-[0-9]{6}", decision_revision_id
        ):
            raise WorkbenchFailure(
                "edit_decision_missing", "decision revision identity is invalid"
            )
        decision = self.service.edit_decisions.read(decision_revision_id)
        parent_revision_review = None
        if decision.interpretation_review_id is not None:
            parent_revision_review = self.service.read_evidence(
                decision.interpretation_review_id
            )
        start = self.service.controller.snapshots[0]
        start_atlas = self.service.controller.atlases.render_snapshot(
            start.snapshot_id,
            before_render=self.service._reserve_atlas_renders,
        )
        cited_evidence = _bounded_cited_evidence(
            self.service,
            _decision_evidence_ids(decision),
            max_content_chars=self.config.max_tool_output_chars,
        )
        review_id, artifact_path = self._allocate_artifact(decision_revision_id)
        router = CriticToolRouter(
            self.service,
            start_snapshot_id=start.snapshot_id,
            candidate_snapshot_id=start.snapshot_id,
            max_output_chars=self.config.max_tool_output_chars,
            artifact_root=artifact_path.parent,
            analysis_role="decision_critic",
            analysis_timeout_seconds=self.config.worker_timeout_seconds,
        )
        self._router = router
        pending_input: list[dict[str, object]] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": json.dumps(
                            {
                                "observation_type": "edit_decision_challenge",
                                "request_text": self.service.controller.store.task.request_text,
                                "start_context": (
                                    self.service.shared_start_context().to_agent_data()
                                ),
                                "start_snapshot_id": start.snapshot_id,
                                "start_shape_summary": start.summary.to_data(),
                                "start_validation": start.validation.to_data(),
                                "start_atlas": start_atlas.to_data(),
                                "cited_evidence": cited_evidence,
                                "decision_revision_id": decision_revision_id,
                                "edit_decision": decision.to_data(),
                                "parent_revision_review": parent_revision_review,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    },
                    _image_part(start_atlas.atlas_path),
                ],
            }
        ]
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
                        "no cost budget remains for the decision Critic",
                    )
                request: dict[str, object] = {
                    "model": self.config.model,
                    "reasoning": {
                        "effort": self.config.critic_reasoning_effort,
                        "summary": self.config.reasoning_summary,
                    },
                    "instructions": DECISION_CRITIC_PROMPT,
                    "input": pending_input,
                    "tools": _start_only_tools(
                        include_analysis=router.analysis_tools_available
                    ),
                    "parallel_tool_calls": False,
                    "text": {"format": DECISION_CRITIC_FORMAT},
                    "store": self.config.store,
                    "max_output_tokens": max_output_tokens,
                    "metadata": {
                        "task_id": decision.task_id,
                        "decision_critic_prompt_version": DECISION_CRITIC_PROMPT_VERSION,
                        "decision_revision_id": decision_revision_id,
                    },
                }
                if previous_response_id is not None:
                    request["previous_response_id"] = previous_response_id
                self.ledger.append(
                    {
                        "kind": "decision_critic_api_request",
                        "decision_revision_id": decision_revision_id,
                        "previous_response_id": previous_response_id,
                    }
                )
                self.ledger.record_api_request("decision_critic", request)
                started = time.monotonic()
                response = self.transport.create_response(**request)
                self.ledger.record_api_response("decision_critic", response)
                self._add_usage(response)
                if getattr(response, "status", None) != "completed":
                    raise RuntimeError(
                        f"decision critic response status: {getattr(response, 'status', None)}"
                    )
                response_id = getattr(response, "id", None)
                if not isinstance(response_id, str) or not response_id:
                    raise RuntimeError("decision critic response has no ID")
                response_ids.append(response_id)
                if _has_refusal(response):
                    raise RuntimeError("decision critic refused the review")
                output = list(getattr(response, "output", None) or [])
                calls = [
                    item
                    for item in output
                    if getattr(item, "type", None) == "function_call"
                ]
                self.ledger.append(
                    {
                        "kind": "decision_critic_api_response",
                        "decision_revision_id": decision_revision_id,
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
                            "kind": "decision_critic_tool_execution",
                            "call_id": execution.call_id,
                            "name": execution.name,
                            "arguments": json.loads(execution.canonical_arguments),
                            "output": execution.output,
                            "images": [str(path) for path in execution.image_paths],
                        }
                        self.ledger.append(tool_record)
                        self.ledger.append_transcript(
                            "decision_critic",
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
                    review = _validate_review(response)
                except ValueError as error:
                    if correction_count >= 1:
                        raise RuntimeError(
                            f"decision critic contract remained invalid: {error}"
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
                                                "Return one corrected closed-schema review. "
                                                "ACCEPT cannot omit dimensions or retain blockers."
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
                    if review["verdict"] == "ACCEPT"
                    else "REVISION_REQUIRED"
                )
                return self._write_result(
                    review_id,
                    decision_revision_id,
                    status,
                    review,
                    response_ids,
                    tool_call_count,
                    correction_count,
                    artifact_path,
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
                review_id,
                decision_revision_id,
                "UNAVAILABLE",
                None,
                response_ids,
                tool_call_count,
                correction_count,
                artifact_path,
                limitation=f"{type(error).__name__}: {error}",
            )
        except Exception as error:
            return self._write_result(
                review_id,
                decision_revision_id,
                "UNAVAILABLE",
                None,
                response_ids,
                tool_call_count,
                correction_count,
                artifact_path,
                limitation=f"{type(error).__name__}: {error}",
            )

    def _allocate_artifact(self, revision_id: str) -> tuple[str, Path]:
        existing = list(
            self.service.edit_decisions.revisions.glob(
                "d-*/interpretation/dc-[0-9][0-9][0-9][0-9][0-9][0-9]"
            )
        )
        sequences = [int(path.name[3:]) for path in existing if path.is_dir()]
        review_id = f"dc-{(max(sequences) + 1) if sequences else 0:06d}"
        root = (
            self.service.edit_decisions.revisions
            / revision_id
            / "interpretation"
            / review_id
        )
        root.mkdir(parents=True, exist_ok=False)
        return review_id, root / "review.json"

    def _write_result(
        self,
        review_id: str,
        decision_revision_id: str,
        status: str,
        review: dict[str, object] | None,
        response_ids: list[str],
        tool_call_count: int,
        correction_count: int,
        artifact_path: Path,
        *,
        limitation: str | None,
    ) -> DecisionCriticResult:
        analysis_evidence = (
            [] if self._router is None else list(self._router.analysis_evidence)
        )
        artifact = {
            "review_id": review_id,
            "decision_revision_id": decision_revision_id,
            "status": status,
            "review": review,
            "response_ids": response_ids,
            "tool_call_count": tool_call_count,
            "correction_count": correction_count,
            "usage": self.usage.to_data(),
            "limitation": limitation,
            "prompt_version": DECISION_CRITIC_PROMPT_VERSION,
            "analysis_evidence": analysis_evidence,
        }
        try:
            payload = (
                json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n"
            ).encode("utf-8")
            with artifact_path.open("xb") as stream:
                stream.write(payload)
            digest = hashlib.sha256(payload).hexdigest()
            self.service.register_decision_review(
                decision_revision_id,
                review_id,
                status,
                artifact_path,
                digest,
            )
            self.ledger.append(
                {
                    "kind": "decision_critic_registered",
                    "review_id": review_id,
                    "decision_revision_id": decision_revision_id,
                    "status": status,
                    "content_sha256": digest,
                }
            )
            return DecisionCriticResult(
                review_id=review_id,
                decision_revision_id=decision_revision_id,
                status=status,
                review=review,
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
        remaining = (
            self.config.max_estimated_cost_usd
            - combined.estimated_cost_usd(self.config.prices)
            - self.config.final_critic_reserve_usd()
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
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        details = getattr(usage, "input_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0)
        self.usage = self.usage.add(
            input_tokens=input_tokens,
            cached_input_tokens=cached,
            output_tokens=output_tokens,
        )
