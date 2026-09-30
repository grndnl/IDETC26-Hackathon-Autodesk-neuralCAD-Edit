from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from .semantic_ir import SEMANTIC_EDIT_HYPOTHESES_CONTRACT


CODE_RESPONSE_CONTRACT = "cadquery_code_v1"
TYPED_EDIT_BLUEPRINT_CONTRACT = "typed_edit_blueprint_v1"
TYPED_FEATURE_SELECTION_CONTRACT = "typed_feature_selection_v1"
SUPPORTED_RESPONSE_CONTRACTS = frozenset(
    {
        CODE_RESPONSE_CONTRACT,
        SEMANTIC_EDIT_HYPOTHESES_CONTRACT,
        TYPED_EDIT_BLUEPRINT_CONTRACT,
        TYPED_FEATURE_SELECTION_CONTRACT,
    }
)


class CompletionStatus(StrEnum):
    """Controller-owned terminal states from the proposal."""

    ACCEPTED_COMPLETE = "accepted_complete"
    BEST_EFFORT_FAILED = "best_effort_failed"
    NO_VALID_CANDIDATE = "no_valid_candidate"
    CONTROL_NOT_CANDIDATE = "control_not_candidate"


class EquivalenceStatus(StrEnum):
    EQUIVALENT_NO_OP = "equivalent_no_op"
    CHANGED = "changed"
    UNCLEAR = "unclear"


class CandidateStage(StrEnum):
    PROPOSED = "proposed"
    PROTOCOL_VALID = "protocol_valid"
    EXECUTION_VALID = "execution_valid"
    SHAPE_VALID = "shape_valid"
    REQUEST_ASSERTIONS_SCORED = "request_assertions_scored"
    SEALED = "sealed"


@dataclass(frozen=True)
class TaskRecord:
    """Task data with an explicit evaluator/controller firewall.

    ``request_id``, ``source_design_group`` and ``difficulty`` are evaluator
    bookkeeping.  :meth:`generator_payload` is the only representation that may
    enter a provider prompt.
    """

    request_id: str
    instruction: str
    source_step: Path
    source_sha256: str
    source_design_group: str
    split: str
    difficulty: str | None = None
    no_op_allowed: bool = False

    def generator_payload(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "source_path": "/input/source.step",
            "task_type": "edit",
            "no_op_allowed": self.no_op_allowed,
        }


@dataclass(frozen=True)
class ProviderResult:
    response_json: dict[str, Any]
    response_text: str
    reasoning_summary: str
    token_usage: dict[str, int]
    cost_usd: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ExecutionResult:
    return_code: int
    timed_out: bool
    duration_seconds: float
    stdout: str
    stderr: str
    command_kind: str
    sandbox_report: dict[str, Any]

    @property
    def succeeded(self) -> bool:
        return self.return_code == 0 and not self.timed_out


@dataclass(frozen=True)
class GeometryReport:
    schema_version: str
    source_sha256: str
    units: dict[str, Any]
    valid: bool
    counts: dict[str, int]
    bounding_box: dict[str, Any]
    mass_properties: dict[str, float]
    surface_type_histogram: dict[str, int]
    curve_type_histogram: dict[str, int]
    faces: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    feature_candidates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ValidationReport:
    generic_gates: dict[str, bool]
    equivalence: EquivalenceStatus
    equivalence_evidence: dict[str, Any]
    blocking_assertions: list[dict[str, Any]]
    advisory_assertions: list[dict[str, Any]]
    issues: list[str]
    geometry: dict[str, Any]

    @property
    def generic_valid(self) -> bool:
        return bool(self.generic_gates) and all(self.generic_gates.values())

    @property
    def has_real_change(self) -> bool:
        return self.equivalence == EquivalenceStatus.CHANGED

    @property
    def blocking_passed(self) -> bool:
        return bool(self.blocking_assertions) and all(
            assertion.get("status") == "pass" for assertion in self.blocking_assertions
        )

    @property
    def eligible_for_completion(self) -> bool:
        return self.generic_valid and self.has_real_change and self.blocking_passed


@dataclass
class CandidateSummary:
    candidate_id: str
    parent_candidate_id: str | None
    iteration: int
    stage: CandidateStage
    model_recommends_complete: bool
    provider: dict[str, Any]
    execution: dict[str, Any]
    validation: dict[str, Any]
    files: dict[str, str]
    prompt_sha256: str
    generated_code_sha256: str
    mutation_reason: str


def jsonable(value: Any) -> Any:
    """Convert dataclasses, enums and paths into deterministic JSON values."""

    if hasattr(value, "__dataclass_fields__"):
        return jsonable(asdict(value))
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value
