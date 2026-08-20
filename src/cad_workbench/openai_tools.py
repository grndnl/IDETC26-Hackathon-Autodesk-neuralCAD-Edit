"""Strict OpenAI function tools for one persistent CAD workbench."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from .client import CellResult
from .contracts import WorkbenchFailure
from .critic_findings import validate_finding_state
from .edit_decision import (
    CONFIDENCE_LEVELS,
    DECISION_DIMENSIONS,
    MAX_ALTERNATIVES_PER_CHOICE,
    MAX_MATERIAL_CHOICES,
)
from .late_commitment_contracts import canonical_digest
from .late_commitment_runtime import LateCommitmentRuntime
from .openai_config import ARCHITECTURE_PROFILES, ArchitectureProfile
from .run_ledger import RunLedger
from .runtime import WorkbenchRuntime


def _function_tool(
    name: str,
    description: str,
    properties: dict[str, object],
    required: list[str],
) -> dict[str, object]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


OPENAI_WORKBENCH_TOOLS = [
    _function_tool(
        "python_exec",
        "Execute one cell in the persistent CAD task Python workspace.",
        {"source": {"type": "string"}},
        ["source"],
    ),
    _function_tool(
        "python_eval",
        "Evaluate one expression in the persistent CAD task Python workspace.",
        {"expression": {"type": "string"}},
        ["expression"],
    ),
    _function_tool(
        "workbench_status",
        "Return current snapshots, trials, and remaining autonomous budgets.",
        {},
        [],
    ),
    _function_tool(
        "finish_snapshot",
        (
            "Request finalization of one accepted snapshot. The first request may "
            "return a fresh independent critic review; after considering it, call "
            "again to materialize the benchmark packet."
        ),
        {"snapshot_id": {"type": "string"}},
        ["snapshot_id"],
    ),
]

_DECISION_FIELDS = (
    "target",
    "operation",
    "parameters",
    "placement",
    "orientation",
    "extent",
    "feature_count",
    "preservation",
    "material_choices",
    "evidence_ids",
    "limitations",
)

_RECORD_EDIT_DECISION_TOOL = _function_tool(
    "record_edit_decision",
    "Register the Solver's canonical edit decision before candidate creation.",
    {
        "target": {"type": "string"},
        "operation": {"type": "string"},
        "parameters": {"type": "array", "items": {"type": "string"}},
        "placement": {"type": ["string", "null"]},
        "orientation": {"type": ["string", "null"]},
        "extent": {"type": ["string", "null"]},
        "feature_count": {"type": ["integer", "null"], "minimum": 1},
        "preservation": {"type": "array", "items": {"type": "string"}},
        "material_choices": {
            "type": "array",
            "maxItems": MAX_MATERIAL_CHOICES,
            "items": {
                "type": "object",
                "properties": {
                    "choice_id": {"type": "string"},
                    "dimension": {
                        "type": "string",
                        "enum": sorted(DECISION_DIMENSIONS),
                    },
                    "materiality": {
                        "type": "string",
                        "enum": ["GEOMETRY_CHANGING"],
                    },
                    "confidence": {
                        "type": "string",
                        "enum": sorted(CONFIDENCE_LEVELS),
                    },
                    "fixed_context": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": {"type": "string"},
                                "value": {"type": "string"},
                            },
                            "required": ["key", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "alternatives": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": MAX_ALTERNATIVES_PER_CHOICE,
                        "items": {
                            "type": "object",
                            "properties": {
                                "alternative_id": {"type": "string"},
                                "dimension_value": {"type": "string"},
                                "evidence_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": [
                                "alternative_id",
                                "dimension_value",
                                "evidence_ids",
                            ],
                            "additionalProperties": False,
                        },
                    },
                    "selected_alternative_id": {"type": "string"},
                    "rationale": {"type": "string"},
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "limitations": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "choice_id",
                    "dimension",
                    "materiality",
                    "confidence",
                    "fixed_context",
                    "alternatives",
                    "selected_alternative_id",
                    "rationale",
                    "evidence_ids",
                    "limitations",
                ],
                "additionalProperties": False,
            },
        },
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
    list(_DECISION_FIELDS),
)

_MINIMAL_FINISH_SNAPSHOT_TOOL = _function_tool(
    "finish_snapshot",
    (
        "Request finalization of one accepted snapshot. The harness runs any "
        "required independent review and immediately materializes an accepted "
        "candidate; an adverse review instead returns bounded repair guidance."
    ),
    {"snapshot_id": {"type": "string"}},
    ["snapshot_id"],
)

_REQUEST_FACT_FIELDS = (
    "literal_clauses",
    "dimensions",
    "feature_counts",
    "preservation_clauses",
    "named_operations",
    "explicit_relationships",
    "unresolved_wording",
)

_STRING_ARRAY = {"type": "array", "items": {"type": "string"}}

_RECORD_REQUEST_FACTS_TOOL = _function_tool(
    "record_request_facts",
    "Record only literal request facts; parent code assigns request identity and digest.",
    {
        "literal_clauses": _STRING_ARRAY,
        "dimensions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "number"},
                    "unit": {"type": "string"},
                    "clause": {"type": "string"},
                },
                "required": ["name", "value", "unit", "clause"],
                "additionalProperties": False,
            },
        },
        "feature_counts": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
        },
        "preservation_clauses": _STRING_ARRAY,
        "named_operations": _STRING_ARRAY,
        "explicit_relationships": _STRING_ARRAY,
        "unresolved_wording": _STRING_ARRAY,
    },
    list(_REQUEST_FACT_FIELDS),
)

_HYPOTHESIS_FIELDS = (
    "request_facts_id",
    "interpretation",
    "semantic_signature",
    "confidence",
    "decision_materiality",
    "evidence_ids",
    "contrasts",
)

_RECORD_HYPOTHESIS_TOOL = _function_tool(
    "record_provisional_hypothesis",
    "Record one facts-bound semantic hypothesis for a retained detached CAD trial.",
    {
        "request_facts_id": {"type": "string"},
        "interpretation": {"type": "string"},
        "semantic_signature": {
            "type": "object",
            "properties": {
                "target": {"type": "string"},
                "operation": {
                    "type": "string",
                    "enum": ["ADD", "REMOVE", "REPLACE", "MODIFY", "TRANSFORM"],
                },
                "placement": {"type": "string"},
                "orientation": {"type": ["string", "null"]},
                "extent": {"type": "string"},
                "count": {"type": ["integer", "null"], "minimum": 1},
            },
            "required": [
                "target",
                "operation",
                "placement",
                "orientation",
                "extent",
                "count",
            ],
            "additionalProperties": False,
        },
        "confidence": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW"]},
        "decision_materiality": {
            "type": "string",
            "enum": ["GEOMETRY_CHANGING", "LOW_IMPACT"],
        },
        "evidence_ids": _STRING_ARRAY,
        "contrasts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "varied_dimension": {"type": "string"},
                    "fixed_context": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": {"type": "string"},
                                "value": {"type": "string"},
                            },
                            "required": ["key", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "alternatives": _STRING_ARRAY,
                    "selected_alternative": {"type": "string"},
                    "constructed_alternatives": _STRING_ARRAY,
                    "coverage_limitation": {"type": ["string", "null"]},
                },
                "required": [
                    "varied_dimension",
                    "fixed_context",
                    "alternatives",
                    "selected_alternative",
                    "constructed_alternatives",
                    "coverage_limitation",
                ],
                "additionalProperties": False,
            },
        },
    },
    list(_HYPOTHESIS_FIELDS),
)

_PORTFOLIO_FIELDS = (
    "request_facts_id",
    "entries",
    "preferred_trial_id",
    "expansion_of",
)

_SUBMIT_PORTFOLIO_TOOL = _function_tool(
    "submit_candidate_portfolio",
    "Submit one or two retained hypothesis/trial bindings for parent-owned review.",
    {
        "request_facts_id": {"type": "string"},
        "entries": {
            "type": "array",
            "minItems": 1,
            "maxItems": 2,
            "items": {
                "type": "object",
                "properties": {
                    "hypothesis_id": {"type": "string"},
                    "trial_id": {"type": "string"},
                    "evidence_ids": _STRING_ARRAY,
                },
                "required": ["hypothesis_id", "trial_id", "evidence_ids"],
                "additionalProperties": False,
            },
        },
        "preferred_trial_id": {"type": "string"},
        "expansion_of": {"type": ["string", "null"]},
    },
    list(_PORTFOLIO_FIELDS),
)

_REPAIR_FIELDS = ("trial_id", "hypothesis_id")

_SUBMIT_REPAIR_TOOL = _function_tool(
    "submit_candidate_repair",
    "Submit a candidate-changing repair requested by verification within the configured repair allowance.",
    {
        "trial_id": {"type": "string"},
        "hypothesis_id": {"type": "string"},
    },
    list(_REPAIR_FIELDS),
)


def openai_workbench_tools(
    architecture_profile: ArchitectureProfile,
) -> list[dict[str, object]]:
    """Return the exact model-facing tools for one architecture profile."""

    if architecture_profile == "legacy":
        return list(OPENAI_WORKBENCH_TOOLS)
    if architecture_profile == "minimal_adaptive":
        return [
            *OPENAI_WORKBENCH_TOOLS[:-1],
            _RECORD_EDIT_DECISION_TOOL,
            _MINIMAL_FINISH_SNAPSHOT_TOOL,
        ]
    if architecture_profile == "late_commitment_portfolio_v2":
        return [
            *OPENAI_WORKBENCH_TOOLS[:-1],
            _RECORD_REQUEST_FACTS_TOOL,
            _RECORD_HYPOTHESIS_TOOL,
            _SUBMIT_PORTFOLIO_TOOL,
            _SUBMIT_REPAIR_TOOL,
        ]
    raise ValueError(f"architecture profile must be one of {ARCHITECTURE_PROFILES}")


@dataclass(frozen=True, slots=True)
class ToolExecution:
    call_id: str
    name: str
    canonical_arguments: str
    output: dict[str, object]
    created_render_ids: tuple[str, ...] = ()
    created_review_ids: tuple[str, ...] = ()
    created_comparison_ids: tuple[str, ...] = ()
    created_atlas_ids: tuple[str, ...] = ()
    created_snapshot_ids: tuple[str, ...] = ()
    finalized_snapshot_id: str | None = None
    final_paths: dict[str, object] | None = None

    def response_item(self) -> dict[str, object]:
        return {
            "type": "function_call_output",
            "call_id": self.call_id,
            "output": json.dumps(
                self.output, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
        }


class OpenAIToolRouter:
    def __init__(
        self,
        runtime: WorkbenchRuntime,
        ledger: RunLedger,
        *,
        max_output_chars: int,
        architecture_profile: ArchitectureProfile = "legacy",
        late_commitment_runtime: LateCommitmentRuntime | None = None,
    ) -> None:
        if type(max_output_chars) is not int or max_output_chars <= 0:
            raise ValueError("max_output_chars must be a positive integer")
        if architecture_profile not in ARCHITECTURE_PROFILES:
            raise ValueError(
                f"architecture profile must be one of {ARCHITECTURE_PROFILES}"
            )
        self.runtime = runtime
        self.ledger = ledger
        self.max_output_chars = max_output_chars
        self.architecture_profile = architecture_profile
        self.late_commitment_runtime = late_commitment_runtime
        if (
            architecture_profile == "late_commitment_portfolio_v2"
            and late_commitment_runtime is None
        ):
            raise ValueError("late-commitment tool routing requires its runtime")
        self._executions: dict[str, ToolExecution] = {}
        self._timed_out_python_signatures: set[tuple[str, str]] = set()

    def is_replay(self, call_id: object) -> bool:
        return isinstance(call_id, str) and call_id in self._executions

    def execute(self, call_id: str, name: str, arguments: str) -> ToolExecution:
        if not isinstance(call_id, str) or not call_id:
            raise self._protocol_failure("tool call ID must be a non-empty string")
        parsed = self._parse_arguments(name, arguments)
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        previous = self._executions.get(call_id)
        if previous is not None:
            if previous.name != name or previous.canonical_arguments != canonical:
                raise self._protocol_failure(
                    "a repeated tool call ID changed its name or arguments",
                    details={"call_id": call_id},
                )
            self.ledger.append(
                {"kind": "tool_replayed", "call_id": call_id, "name": name}
            )
            return previous

        signature = (name, canonical)
        if name in {"python_exec", "python_eval"} and (
            signature in self._timed_out_python_signatures
        ):
            execution = ToolExecution(
                call_id,
                name,
                canonical,
                {
                    "ok": False,
                    "result": {
                        "instruction": (
                            "Use preserved snapshot evidence or submit one materially "
                            "cheaper Python query; this exact query will not run again."
                        )
                    },
                    "error": {
                        "code": "python_query_previously_timed_out",
                        "message": "the identical Solver Python query already timed out",
                        "details": {},
                    },
                },
            )
        elif name == "python_exec":
            cell = self._execute_python_tool(name, canonical, "exec", parsed["source"])
            execution = self._cell_execution(call_id, name, canonical, cell)
        elif name == "python_eval":
            cell = self._execute_python_tool(
                name, canonical, "eval", parsed["expression"]
            )
            execution = self._cell_execution(call_id, name, canonical, cell)
        elif name == "workbench_status":
            execution = ToolExecution(
                call_id,
                name,
                canonical,
                {"ok": True, "result": self._status(), "error": None},
            )
        elif name == "record_edit_decision":
            try:
                result = self.runtime.service.record_edit_decision(parsed)
            except (TypeError, ValueError) as error:
                raise self._protocol_failure(
                    "record_edit_decision arguments are invalid",
                    details={"error": str(error)},
                ) from error
            execution = ToolExecution(
                call_id,
                name,
                canonical,
                {"ok": True, "result": result, "error": None},
            )
        elif name == "record_request_facts":
            assert self.late_commitment_runtime is not None
            task = self.runtime.controller.store.task
            try:
                record = self.late_commitment_runtime.store.create_request_facts(
                    {
                        "request_id": task.task_id,
                        "request_sha256": __import__("hashlib").sha256(
                            task.request_text.encode("utf-8")
                        ).hexdigest(),
                        **parsed,
                    }
                )
            except (TypeError, ValueError) as error:
                raise self._protocol_failure(
                    "request facts are invalid", details={"error": str(error)}
                ) from error
            execution = ToolExecution(
                call_id,
                name,
                canonical,
                {
                    "ok": True,
                    "result": {
                        "facts_id": record.facts_id,
                        "facts_sha256": canonical_digest(record.to_data()),
                    },
                    "error": None,
                },
            )
        elif name == "record_provisional_hypothesis":
            assert self.late_commitment_runtime is not None
            try:
                facts = self.late_commitment_runtime.store.read_request_facts(
                    parsed["request_facts_id"]
                )
                normalized = dict(parsed)
                normalized["request_facts_sha256"] = canonical_digest(
                    facts.to_data()
                )
                normalized["contrasts"] = [
                    {
                        **item,
                        "fixed_context": {
                            pair["key"]: pair["value"]
                            for pair in item["fixed_context"]
                        },
                    }
                    for item in parsed["contrasts"]
                ]
                record = self.late_commitment_runtime.store.create_hypothesis(
                    normalized
                )
            except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
                raise self._protocol_failure(
                    "provisional hypothesis is invalid",
                    details={"error": str(error)},
                ) from error
            execution = ToolExecution(
                call_id,
                name,
                canonical,
                {
                    "ok": True,
                    "result": {
                        "hypothesis_id": record.hypothesis_id,
                        "hypothesis_sha256": canonical_digest(record.to_data()),
                    },
                    "error": None,
                },
            )
        elif name in {"submit_candidate_portfolio", "submit_candidate_repair"}:
            assert self.late_commitment_runtime is not None
            try:
                result = dict(
                    self.late_commitment_runtime.submit_portfolio(parsed)
                    if name == "submit_candidate_portfolio"
                    else self.late_commitment_runtime.submit_repair(parsed)
                )
            except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
                raise self._protocol_failure(
                    f"{name} arguments are invalid", details={"error": str(error)}
                ) from error
            state = str(result.get("status", "SUCCEEDED"))
            finalized = state == "SUCCEEDED"
            snapshot_id = result.get("snapshot_id") if finalized else None
            final_paths = (
                {
                    "step": result["final_step_path"],
                    "stl": result["final_stl_path"],
                    "settings": result["final_settings_path"],
                    "workbench": result["final_workbench_path"],
                    "views": result["final_views"],
                }
                if finalized
                else None
            )
            execution = ToolExecution(
                call_id,
                name,
                canonical,
                {
                    "ok": state != "FAILED",
                    "executed": True,
                    "finalized": finalized,
                    "state": state,
                    "result": result,
                    "error": (
                        None
                        if state != "FAILED"
                        else {
                            "code": "late_commitment_failed",
                            "message": str(result.get("reason", "review failed")),
                            "details": {},
                        }
                    ),
                },
                created_snapshot_ids=(snapshot_id,) if isinstance(snapshot_id, str) else (),
                finalized_snapshot_id=snapshot_id if isinstance(snapshot_id, str) else None,
                final_paths=final_paths,
            )
        elif name == "finish_snapshot":
            guard = self.runtime.service.budget_guard
            if guard is not None:
                guard.require_time_remaining()
            critic_record = self._critic_record(parsed["snapshot_id"])
            resolution = self.runtime.service.require_finalizable(
                parsed["snapshot_id"], critic_review=critic_record
            )
            if self.runtime.service.semantic_gates_enabled and critic_record is None:
                raise WorkbenchFailure(
                    "critic_required",
                    "strict and submission finalization require registered critic evidence",
                )
            intent_decision = None
            if self.runtime.service.legacy_semantic_gates_enabled:
                snapshot = self.runtime.controller.store.snapshot(parsed["snapshot_id"])
                current_revision = self.runtime.controller.intent.require_current()
                assert snapshot.intent_revision_id is not None
                assert snapshot.intent_hypothesis_id is not None
                intent_decision = self.runtime.controller.intent.prepare_final_decision(
                    selected_snapshot_id=snapshot.snapshot_id,
                    candidate_revision_id=snapshot.intent_revision_id,
                    final_revision_id=current_revision.revision_id,
                    working_hypothesis_id=snapshot.intent_hypothesis_id,
                    critic_evidence_id=resolution["critic_evidence_id"],
                    critic_recommendation=resolution["critic_recommendation"],
                    response_kind=resolution["response_kind"],
                    override_id=resolution["override_id"],
                )
            final = self.runtime.controller.finish(
                parsed["snapshot_id"],
                intent_decision=intent_decision,
                semantic_resolution=resolution.get("semantic_finalization"),
            )
            final_paths: dict[str, object] = {
                "step": str(final.step_path),
                "stl": str(final.stl_path),
                "settings": str(final.settings_path),
                "workbench": str(final.workbench_path),
                "views": {key: str(path) for key, path in final.views.items()},
            }
            execution = ToolExecution(
                call_id,
                name,
                canonical,
                {
                    "ok": True,
                    "executed": True,
                    "finalized": True,
                    "state": "FINALIZED",
                    "candidate_snapshot_id": final.snapshot_id,
                    "critic_evidence_id": resolution.get("critic_evidence_id"),
                    "next_action": None,
                    "result": {
                        "snapshot_id": final.snapshot_id,
                        "final_paths": final_paths,
                        "intent_resolution": resolution,
                    },
                    "error": None,
                },
                finalized_snapshot_id=final.snapshot_id,
                final_paths=final_paths,
            )
        else:
            raise self._protocol_failure(
                "tool name is not allowlisted", details={"name": name}
            )

        self._executions[call_id] = execution
        event = {
            "kind": "tool_execution",
            "call_id": call_id,
            "name": name,
            "arguments": parsed,
            "output": execution.output,
            "created_render_ids": list(execution.created_render_ids),
            "created_review_ids": list(execution.created_review_ids),
            "created_comparison_ids": list(execution.created_comparison_ids),
            "created_atlas_ids": list(execution.created_atlas_ids),
            "created_snapshot_ids": list(execution.created_snapshot_ids),
        }
        self.ledger.append(event)
        self.ledger.append_transcript("solver", event)
        return execution

    def _execute_python_tool(
        self,
        name: str,
        canonical: str,
        command: str,
        source: str,
    ) -> CellResult:
        try:
            return self._execute_python_call(command, source)
        except WorkbenchFailure as error:
            if error.code == "worker_timeout_recovered":
                self._timed_out_python_signatures.add((name, canonical))
            raise

    def _execute_python_call(self, command: str, source: str) -> CellResult:
        worker = self.runtime.worker
        old_kernel_id = worker.kernel_id
        old_pid = worker.pid
        try:
            client = worker.client()
            return client.exec(source) if command == "exec" else client.eval(source)
        except WorkbenchFailure as error:
            if error.code != "worker_timeout":
                raise
            try:
                new_kernel_id = self.runtime.restart_worker(reason="worker_timeout")
            except BaseException as restart_error:
                raise WorkbenchFailure(
                    "worker_restart_failed",
                    "timed-out worker could not be terminated and recreated",
                    details={
                        "old_kernel_id": old_kernel_id,
                        "old_pid": old_pid,
                        "restart_error": (
                            f"{type(restart_error).__name__}: {restart_error}"
                        ),
                    },
                ) from restart_error
            details = {
                "old_kernel_id": old_kernel_id,
                "old_pid": old_pid,
                "new_kernel_id": new_kernel_id,
                "new_pid": self.runtime.worker.pid,
                "namespace_lost": True,
                "accepted_snapshots_preserved": True,
            }
            self.ledger.append({"kind": "worker_restarted", **details})
            raise WorkbenchFailure(
                "worker_timeout_recovered",
                "cell timed out; the old worker was terminated and a clean kernel was created",
                details=details,
            ) from error

    def _critic_record(self, snapshot_id: str) -> dict[str, object] | None:
        if self.architecture_profile == "minimal_adaptive":
            revision_id = self.runtime.service.edit_decisions.current_revision_id()
            return self.runtime.service.latest_minimal_candidate_review(
                snapshot_id, revision_id
            )
        snapshot = self.runtime.controller.store.snapshot(snapshot_id)
        return self.runtime.service.latest_critic_evidence(
            snapshot_id, snapshot.intent_revision_id
        )

    def finish_requires_critic(self, arguments: str) -> bool:
        parsed = self._parse_arguments("finish_snapshot", arguments)
        if self.architecture_profile == "minimal_adaptive":
            return self._critic_record(parsed["snapshot_id"]) is None
        self.runtime.service.shadow_contract_projection(parsed["snapshot_id"])
        record = self._critic_record(parsed["snapshot_id"])
        if record is None:
            return True
        obligations = self.runtime.controller.obligations.current
        if any(
            item.status == "OPEN" and item.materiality == "GEOMETRY_CHANGING"
            for item in obligations
        ):
            return True
        review = record.get("review")
        recommendation = review.get("recommendation") if isinstance(review, dict) else None
        has_unverified = any(
            item.status == "UNVERIFIED_SELECTION" for item in obligations
        )
        expected = "select_unverified" if has_unverified else "finalize"
        return recommendation != expected

    def defer_finish(
        self,
        call_id: str,
        arguments: str,
        critic: Callable[[str], dict[str, object]],
    ) -> ToolExecution:
        """Validate a finish call, run one critic, and cache a deferred result."""

        if not isinstance(call_id, str) or not call_id:
            raise self._protocol_failure("tool call ID must be a non-empty string")
        parsed = self._parse_arguments("finish_snapshot", arguments)
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        previous = self._executions.get(call_id)
        if previous is not None:
            if (
                previous.name != "finish_snapshot"
                or previous.canonical_arguments != canonical
            ):
                raise self._protocol_failure(
                    "a repeated tool call ID changed its name or arguments",
                    details={"call_id": call_id},
                )
            self.ledger.append(
                {
                    "kind": "tool_replayed",
                    "call_id": call_id,
                    "name": "finish_snapshot",
                }
            )
            return previous
        if self.architecture_profile == "minimal_adaptive":
            return self._defer_minimal_finish(
                call_id, parsed, canonical, critic
            )
        self.runtime.service.require_finalizable(parsed["snapshot_id"])
        critic_result = critic(parsed["snapshot_id"])
        evidence_id = critic_result.get("evidence_id")
        review = critic_result.get("review")
        if (
            not isinstance(evidence_id, str)
            or not evidence_id.startswith("cr-")
            or not isinstance(review, dict)
        ):
            raise WorkbenchFailure(
                "invalid_critic_record",
                "critic callback did not return registered evidence and review",
            )
        registered = self.runtime.service.read_evidence(evidence_id)
        if (
            registered.get("candidate_snapshot_id") != parsed["snapshot_id"]
            or registered.get("review") != review
        ):
            raise WorkbenchFailure(
                "invalid_critic_record",
                "critic callback result does not match its registered evidence",
            )
        try:
            finding_state = validate_finding_state(registered.get("finding_state"))
        except WorkbenchFailure as error:
            raise WorkbenchFailure(
                "invalid_critic_record",
                "critic callback did not register normalized finding state",
                details={"evidence_id": evidence_id, "cause": error.to_data()},
            ) from error
        open_blocking_findings = finding_state["open_blocking_findings"]
        open_material_questions = list(
            self.runtime.controller.questions.open_blocking_questions()
        )
        open_decision_obligations = [
            item.to_data()
            for item in self.runtime.controller.obligations.current
            if item.status == "OPEN" and item.materiality == "GEOMETRY_CHANGING"
        ]
        recommendation = review.get("recommendation")
        if recommendation == "select_unverified":
            state = "UNVERIFIED_SELECTION_REQUIRED"
            next_action = "confirm_or_revise_unverified_selection"
        elif (
            recommendation == "finalize"
            and not open_blocking_findings
            and not open_material_questions
            and not open_decision_obligations
        ):
            state = "REVIEW_REQUIRED"
            next_action = "call_finish_snapshot_again"
        else:
            state = "REVISION_REQUIRED"
            next_action = "revise_or_compare_then_request_review"
        execution = ToolExecution(
            call_id,
            "finish_snapshot",
            canonical,
            {
                "ok": False,
                "executed": True,
                "finalized": False,
                "state": state,
                "candidate_snapshot_id": parsed["snapshot_id"],
                "critic_evidence_id": evidence_id,
                "next_action": next_action,
                "result": {
                    "snapshot_id": parsed["snapshot_id"],
                    "finalization_deferred": True,
                    "critic_evidence_id": evidence_id,
                    "critic_review": review,
                    "critic_finding_state": finding_state,
                    "open_blocking_findings": open_blocking_findings,
                    "open_material_questions": open_material_questions,
                    "open_decision_obligations": open_decision_obligations,
                    "state": state,
                    "next_step": next_action,
                },
                "error": {
                    "code": "finalization_deferred",
                    "message": "The tool executed, but the task is not finalized.",
                    "details": {"state": state, "next_action": next_action},
                },
            },
        )
        self._executions[call_id] = execution
        event = {
            "kind": "tool_execution",
            "call_id": call_id,
            "name": "finish_snapshot",
            "arguments": parsed,
            "output": execution.output,
            "created_render_ids": [],
            "created_review_ids": [],
            "created_comparison_ids": [],
            "created_atlas_ids": [],
            "created_snapshot_ids": [],
        }
        self.ledger.append(event)
        self.ledger.append_transcript("solver", event)
        return execution

    def _defer_minimal_finish(
        self,
        call_id: str,
        parsed: dict[str, object],
        canonical: str,
        critic: Callable[[str], dict[str, object]],
    ) -> ToolExecution:
        snapshot_id = parsed["snapshot_id"]
        assert isinstance(snapshot_id, str)
        readiness = self.runtime.service.require_finalizable(snapshot_id)
        if readiness.get("response_kind") != "no_critic":
            raise WorkbenchFailure(
                "invalid_critic_state",
                "minimal finish deferral expected an unreviewed candidate",
            )
        critic_result = critic(snapshot_id)
        evidence_id = critic_result.get("evidence_id")
        status = critic_result.get("status")
        if (
            not isinstance(evidence_id, str)
            or not evidence_id.startswith("cr-")
            or status not in {"ACCEPTED", "REVISION_REQUIRED", "UNAVAILABLE"}
        ):
            raise WorkbenchFailure(
                "invalid_critic_record",
                "minimal Critic callback returned an invalid harness record",
            )
        registered = self.runtime.service.read_evidence(evidence_id)
        revision_id = self.runtime.service.edit_decisions.current_revision_id()
        if (
            registered.get("candidate_snapshot_id") != snapshot_id
            or registered.get("decision_revision_id") != revision_id
            or registered.get("status") != status
        ):
            raise WorkbenchFailure(
                "invalid_critic_record",
                "minimal Critic callback is not bound to the current candidate decision",
            )
        repair_remaining = max(0, 2 - (len(self.runtime.controller.snapshots) - 1))
        if status == "ACCEPTED":
            return self.execute(
                call_id,
                "finish_snapshot",
                json.dumps(parsed, sort_keys=True, separators=(",", ":")),
            )
        if status == "UNAVAILABLE" and self.runtime.service.run_mode == "submission":
            state = "REVIEW_REQUIRED"
            next_action = "call_finish_snapshot_again"
        elif status == "REVISION_REQUIRED":
            state = "REVISION_REQUIRED"
            next_action = (
                "repair_candidate_then_request_fresh_review"
                if repair_remaining
                else "stop_confirmed_defect_after_repair"
            )
        else:
            state = "REVIEW_UNAVAILABLE"
            next_action = "strict_mode_cannot_finalize_review_outage"
        execution = ToolExecution(
            call_id,
            "finish_snapshot",
            canonical,
            {
                "ok": False,
                "executed": True,
                "finalized": False,
                "state": state,
                "candidate_snapshot_id": snapshot_id,
                "critic_evidence_id": evidence_id,
                "next_action": next_action,
                "result": {
                    "snapshot_id": snapshot_id,
                    "decision_revision_id": revision_id,
                    "finalization_deferred": True,
                    "critic_evidence_id": evidence_id,
                    "critic_status": status,
                    "critic_review": registered.get("model_review"),
                    "critic_limitation": registered.get("limitation"),
                    "repair_remaining": repair_remaining,
                    "state": state,
                    "next_step": next_action,
                },
                "error": {
                    "code": "finalization_deferred",
                    "message": "The tool executed, but the task is not finalized.",
                    "details": {"state": state, "next_action": next_action},
                },
            },
        )
        self._executions[call_id] = execution
        event = {
            "kind": "tool_execution",
            "call_id": call_id,
            "name": "finish_snapshot",
            "arguments": parsed,
            "output": execution.output,
            "created_render_ids": [],
            "created_review_ids": [],
            "created_comparison_ids": [],
            "created_atlas_ids": [],
            "created_snapshot_ids": [],
        }
        self.ledger.append(event)
        self.ledger.append_transcript("solver", event)
        return execution

    def _parse_arguments(self, name: str, arguments: str) -> dict[str, object]:
        if not isinstance(arguments, str):
            raise self._protocol_failure("tool arguments must be JSON text")
        try:
            value = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise self._protocol_failure("tool arguments are not valid JSON") from error
        if not isinstance(value, dict):
            raise self._protocol_failure("tool arguments must decode to an object")
        contracts = {
            "python_exec": ("source",),
            "python_eval": ("expression",),
            "workbench_status": (),
            "finish_snapshot": ("snapshot_id",),
        }
        if self.architecture_profile == "minimal_adaptive":
            contracts["record_edit_decision"] = _DECISION_FIELDS
        elif self.architecture_profile == "late_commitment_portfolio_v2":
            contracts.update(
                {
                    "record_request_facts": _REQUEST_FACT_FIELDS,
                    "record_provisional_hypothesis": _HYPOTHESIS_FIELDS,
                    "submit_candidate_portfolio": _PORTFOLIO_FIELDS,
                    "submit_candidate_repair": _REPAIR_FIELDS,
                }
            )
        try:
            required = contracts[name]
        except KeyError as error:
            raise self._protocol_failure(
                "tool name is not allowlisted", details={"name": name}
            ) from error
        if set(value) != set(required):
            raise self._protocol_failure(
                "tool arguments do not match the strict schema",
                details={"name": name, "expected": list(required)},
            )
        string_arguments = (
            required
            if name in {"python_exec", "python_eval", "finish_snapshot"}
            else ()
        )
        for key in string_arguments:
            if not isinstance(value[key], str):
                raise self._protocol_failure(
                    f"tool argument {key!r} must be a string",
                    details={"name": name},
                )
        if name == "finish_snapshot" and not value["snapshot_id"]:
            raise self._protocol_failure("snapshot_id must not be empty")
        return value

    def _cell_execution(
        self,
        call_id: str,
        name: str,
        canonical: str,
        cell: CellResult,
    ) -> ToolExecution:
        exception = self._bounded(cell.exception)
        result = {
            "command": cell.command,
            "value": cell.value,
            "stdout": self._bounded(cell.stdout),
            "stderr": self._bounded(cell.stderr),
            "exception": exception,
            "created_references": list(cell.created_references),
            "wall_time_seconds": cell.wall_time_seconds,
        }
        output = {
            "ok": exception is None,
            "result": result,
            "error": (
                None
                if exception is None
                else {"code": "python_cell_exception", "message": exception}
            ),
        }
        render_ids = tuple(
            reference
            for reference in cell.created_references
            if reference.startswith("r-")
        )
        review_ids = tuple(
            reference
            for reference in cell.created_references
            if reference.startswith("rv-")
        )
        comparison_ids = tuple(
            reference
            for reference in cell.created_references
            if reference.startswith("cmp-")
        )
        atlas_ids = tuple(
            reference
            for reference in cell.created_references
            if reference.startswith("a-")
        )
        snapshot_ids = tuple(
            reference
            for reference in cell.created_references
            if reference.startswith("s-")
        )
        return ToolExecution(
            call_id,
            name,
            canonical,
            output,
            created_render_ids=render_ids,
            created_review_ids=review_ids,
            created_comparison_ids=comparison_ids,
            created_atlas_ids=atlas_ids,
            created_snapshot_ids=snapshot_ids,
        )

    def _status(self) -> dict[str, object]:
        controller = self.runtime.controller
        guard = self.runtime.service.budget_guard
        intent_revision = controller.intent.current_revision
        late = self.architecture_profile == "late_commitment_portfolio_v2"
        result = {
            "task_id": controller.store.task.task_id,
            "request_text": controller.store.task.request_text,
            "current_snapshot_id": controller.current.snapshot_id,
            "snapshots": [
                {
                    "snapshot_id": item.snapshot_id,
                    "parent_snapshot_id": item.parent_snapshot_id,
                    "producer_trial_id": item.producer_trial_id,
                    "validation": item.validation.to_data(),
                    **(
                        {}
                        if late
                        else {
                            "intent_revision_id": item.intent_revision_id,
                            "intent_hypothesis_id": item.intent_hypothesis_id,
                            "question_revision_id": item.question_revision_id,
                        }
                    ),
                }
                for item in controller.snapshots
            ],
            "trials": [
                {
                    "trial_id": item.trial_id,
                    "base_snapshot_id": item.base_snapshot_id,
                    "status": item.status,
                    "label": item.label,
                    "failure": (
                        None if item.failure is None else item.failure.to_data()
                    ),
                }
                for item in controller.trials
            ],
            "budget": None if guard is None else guard.status(),
        }
        if not late:
            result["intent_capture_status"] = controller.intent.last_capture_status
            result["intent_revision_id"] = (
                None if intent_revision is None else intent_revision.revision_id
            )
        return result

    def _bounded(self, value: str | None) -> str | None:
        if value is None or len(value) <= self.max_output_chars:
            return value
        marker = "[truncated]"
        if self.max_output_chars <= len(marker):
            return marker[: self.max_output_chars]
        return value[: self.max_output_chars - len(marker)] + marker

    @staticmethod
    def _protocol_failure(
        message: str, *, details: dict[str, object] | None = None
    ) -> WorkbenchFailure:
        return WorkbenchFailure("tool_protocol_error", message, details=details)
