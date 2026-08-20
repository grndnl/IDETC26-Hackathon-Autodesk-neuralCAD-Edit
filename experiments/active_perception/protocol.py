"""Frozen source-only protocol definitions for Milestone 14.

This module deliberately contains no ground-truth paths.  The runner can create
immutable preparation manifests before an ActivePerception implementation exists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final


EXPERIMENT_ID: Final = "milestone14_active_perception_v1"
ARTIFACT_ROOT: Final = Path("experiments/active_perception/artifacts") / EXPERIMENT_ID


class Round(StrEnum):
    """The three progressive stages; they must never share an artifact root."""

    SCOUT = "round1_scout"
    FOCUS_CONFIRMATION = "round2_focus_confirmation"
    GROUNDED_PLANNING = "round3_grounded_planning"


class GroundTruthEmbargo(StrEnum):
    """What the runner is allowed to know about a reference edit."""

    HISTORICAL_DIAGNOSTIC_ONLY = "historical_reference_already_opened_diagnostic_only"
    POST_DIAGNOSIS_DEVELOPMENT_ONLY = (
        "runner_closed_but_reference_previously_opened_postdiagnosis_development_only"
    )
    POST_DIAGNOSIS_EXECUTION_ONLY = (
        "runner_closed_but_reference_previously_opened_postdiagnosis_execution_only"
    )


class RunStatus(StrEnum):
    """Terminal and non-terminal statuses reported without collapsing causes."""

    PREPARED = "prepared"
    AWAITING_ACTIVE_PERCEPTION = "awaiting_active_perception"
    SCOUT_OBSERVED = "scout_observed"
    FOCUS_CONFIRMED = "focus_confirmed"
    PLAN_READY = "plan_ready"
    EXECUTED = "executed"
    CLARIFICATION_REQUIRED = "clarification_required"
    LOCALIZATION_AMBIGUOUS = "localization_ambiguous"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    EXECUTION_FAILED = "execution_failed"
    REJECTED_BY_GUARD = "rejected_by_guard"
    SCORED_POSTHOC = "scored_posthoc"


@dataclass(frozen=True)
class ImageBudget:
    """Maximum source-image inputs supplied in one model call."""

    global_views: int
    focus_views: int
    total_images: int
    global_image_size_px: tuple[int, int] | None
    focus_image_size_px: tuple[int, int] | None


@dataclass(frozen=True)
class Case:
    """A source-only task record; reference geometry is intentionally absent."""

    label: str
    request_id: str
    instruction: str
    source: str
    role: str
    expected_bottleneck: str
    oracle_group_ids: tuple[str, ...]
    oracle_basis: str


@dataclass(frozen=True)
class RoundSpec:
    """One pre-registered experiment stage and its immutable output contract."""

    round: Round
    goal: str
    embargo: GroundTruthEmbargo
    call_budget: int
    image_budget: ImageBudget
    cases: tuple[Case, ...]
    report_target: str
    paid_calls_allowed: bool = False


FILLET_TO_CHAMFER: Final = Case(
    label="fillet-to-chamfer",
    request_id="SUJ2G2UMJQR7PMBX_1759209917.917027",
    instruction=(
        "Hi , Please remove the fillet at the front center and add a 1 "
        "millimeter chamfer instead"
    ),
    source=("data/edit_192_external/breps/SUJ2G2UMJQR7PMBX_1759209969.3178794.step"),
    role="primary: front-center inverse finish target grounding",
    expected_bottleneck="target_localization_then_nonplanar_finish_reconstruction",
    oracle_group_ids=("TG03",),
    oracle_basis="M13 post-hoc changed-surface mapping: disappearing torus C03/TG03.",
)

COFFEE_OPENING: Final = Case(
    label="coffee-opening",
    request_id="B7A2N74ZJBF9MZHU_1770174519.556716",
    instruction=(
        "Add rectangular openining to the lower back of the coffee machine, "
        "which might serve as draft location for plug and main ON/OFF switch. "
        "Opening should be 20cm x 10cm and 3cm deep rectangle with roundend "
        "corners (radius 1cm). Position should be more or less equally "
        "distanced from bottom and sides of the device."
    ),
    source=("data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174682.209837.step"),
    role="semantic control: distinguish lower rear from underside",
    expected_bottleneck="side_grounding_then_nonplanar_profile_cut_capability",
    oracle_group_ids=("TG09",),
    oracle_basis=(
        "M13 post-hoc changed-region render: lower rear shell is nonplanar C09/TG09."
    ),
)

BRACKET_HOLE_CHAMFER: Final = Case(
    label="bracket-hole-chamfer",
    request_id="ZK22J6VYRKQ2RTFD_1758875163.609787",
    instruction="Add 0.2 mm chamfer to the hole edges to improve fitting.",
    source=("data/edit_192_external/breps/ZK22J6VYRKQ2RTFD_1758875194.249227.step"),
    role="semantic control: distinguish lug-hole from base-hole families",
    expected_bottleneck="mechanical_role_policy_not_kernel_execution",
    oracle_group_ids=("TG02",),
    oracle_basis="M13 post-hoc topology: only the two lug-hole rim pairs changed.",
)

WHEEL_SLOT_FILLET: Final = Case(
    label="wheel-slot-fillet",
    request_id="4S7JQK6ZQMAD25GL_1758863141.735564",
    instruction=(
        "Add a 2 millimetre fillet to the edges of the scrolling wheel slot "
        "to ensure a smooth surface."
    ),
    source=("data/edit_192_external/breps/4S7JQK6ZQMAD25GL_1758863189.5437753.step"),
    role="negative control: correct relation grounding, historical schema stop",
    expected_bottleneck="schema_normalization_not_active_perception",
    oracle_group_ids=("TG01",),
    oracle_basis="Source discovery exposes one exact host-side wheel-slot perimeter.",
)

ALL_EDGE_ROUNDS: Final = Case(
    label="all-edge-rounds",
    request_id="F332D3FXML85WLR2_1769424096.996583",
    instruction="Add rounds to all edges of the part. R=0,2mm",
    source=("data/edit_192_external/breps/F332D3FXML85WLR2_1769424114.3880424.step"),
    role="negative control: complete quantified target selection",
    expected_bottleneck="open_cascade_kernel_feasibility_not_active_perception",
    oracle_group_ids=("TG01",),
    oracle_basis="The explicit all-edge quantifier maps to the sole complete-edge group.",
)


SCOUT_IMAGE_BUDGET: Final = ImageBudget(
    global_views=7,
    focus_views=0,
    total_images=7,
    global_image_size_px=(1200, 1200),
    focus_image_size_px=None,
)

CONFIRMATION_IMAGE_BUDGET: Final = ImageBudget(
    global_views=0,
    focus_views=2,
    total_images=2,
    global_image_size_px=None,
    focus_image_size_px=(768, 768),
)

PLANNING_IMAGE_BUDGET: Final = ImageBudget(
    global_views=7,
    focus_views=2,
    total_images=9,
    global_image_size_px=(1200, 1200),
    focus_image_size_px=(768, 768),
)

ROUND_SPECS: Final = {
    Round.SCOUT: RoundSpec(
        round=Round.SCOUT,
        goal="Historical source-only diagnostic: prove observation provenance and causal separation.",
        embargo=GroundTruthEmbargo.HISTORICAL_DIAGNOSTIC_ONLY,
        call_budget=5,
        image_budget=SCOUT_IMAGE_BUDGET,
        cases=(
            FILLET_TO_CHAMFER,
            COFFEE_OPENING,
            BRACKET_HOLE_CHAMFER,
            WHEEL_SLOT_FILLET,
            ALL_EDGE_ROUNDS,
        ),
        report_target="reports/active-perception-round1-scout-v1",
        paid_calls_allowed=True,
    ),
    Round.FOCUS_CONFIRMATION: RoundSpec(
        round=Round.FOCUS_CONFIRMATION,
        goal="Post-diagnosis development: test focused observations before planning or execution.",
        embargo=GroundTruthEmbargo.POST_DIAGNOSIS_DEVELOPMENT_ONLY,
        call_budget=3,
        image_budget=CONFIRMATION_IMAGE_BUDGET,
        cases=(
            FILLET_TO_CHAMFER,
            COFFEE_OPENING,
            BRACKET_HOLE_CHAMFER,
            WHEEL_SLOT_FILLET,
            ALL_EDGE_ROUNDS,
        ),
        report_target="reports/active-perception-round2-focus-confirmation-v1",
        paid_calls_allowed=True,
    ),
    Round.GROUNDED_PLANNING: RoundSpec(
        round=Round.GROUNDED_PLANNING,
        goal="Post-diagnosis source-only grounded planning and typed execution after the focus policy is fixed.",
        embargo=GroundTruthEmbargo.POST_DIAGNOSIS_EXECUTION_ONLY,
        call_budget=2,
        image_budget=PLANNING_IMAGE_BUDGET,
        cases=(
            FILLET_TO_CHAMFER,
            COFFEE_OPENING,
            BRACKET_HOLE_CHAMFER,
            WHEEL_SLOT_FILLET,
            ALL_EDGE_ROUNDS,
        ),
        report_target="reports/active-perception-round3-grounded-planning-v1",
        paid_calls_allowed=True,
    ),
}


def artifact_dir(repo_root: Path, round_spec: RoundSpec) -> Path:
    """Return the round-exclusive artifact root without creating it."""

    return repo_root / ARTIFACT_ROOT / round_spec.round.value


def round_payload(round_spec: RoundSpec) -> dict[str, object]:
    """Serialize one protocol declaration for an immutable manifest."""

    return asdict(round_spec)
