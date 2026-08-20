"""Generalized semantic predicates and coverage gaps used by the audit."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.harnesses.neuralcad.models import StrictModel

CoverageStatus = Literal["available", "partial", "missing", "design_choice"]
Readiness = Literal[
    "certifiable_path",
    "execute_then_verify_partial",
    "execute_but_uncertifiable",
    "clarification_or_variants",
    "controlled_stop",
]
HistoryStatus = Literal[
    "not_executed",
    "verified_mechanism",
    "request_plausible",
    "diagnostic_candidate",
    "diagnostic_failure",
    "posthoc_mechanism_only",
]


class PredicateSpec(StrictModel):
    """One reusable candidate-side certification predicate."""

    predicate_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    current_status: Literal["available", "partial", "missing"]
    meaning: str = Field(min_length=1)
    implementation: str | None = None


class GapSpec(StrictModel):
    """One generalized missing or partial pipeline mechanism."""

    gap_id: str = Field(min_length=1)
    layer: Literal["grounding", "hand", "predicate", "request"]
    label: str = Field(min_length=1)
    remedy: str = Field(min_length=1)


PREDICATES: dict[str, PredicateSpec] = {
    item.predicate_id: item
    for item in (
        PredicateSpec(
            predicate_id="valid_step_roundtrip",
            label="Valid fresh STEP",
            current_status="available",
            meaning="Freshly re-imported geometry is valid and round-trip drift is bounded.",
            implementation="candidate_review.verify_execution_contract",
        ),
        PredicateSpec(
            predicate_id="target_partition_complete",
            label="All grounded targets resolved",
            current_status="available",
            meaning="Every runtime target is directly or topology-indirectly resolved with no silent exclusion.",
            implementation="candidate_review.verify_execution_contract",
        ),
        PredicateSpec(
            predicate_id="exact_parameter",
            label="Exact parameter preserved",
            current_status="available",
            meaning="Required dimensions and operation parameters survive planning and execution exactly.",
            implementation="candidate_review._catalog_checks",
        ),
        PredicateSpec(
            predicate_id="volume_direction",
            label="Correct material direction",
            current_status="available",
            meaning="Additive edits add material and subtractive edits remove material.",
            implementation="candidate_review operation-specific checks",
        ),
        PredicateSpec(
            predicate_id="owner_scope",
            label="Declared owner scope",
            current_status="available",
            meaning="Only the declared host or assembly owners change and solid-count rules hold.",
            implementation="candidate_review operation-specific checks",
        ),
        PredicateSpec(
            predicate_id="host_intersection",
            label="Tool intersects host",
            current_status="available",
            meaning="A cutter or additive tool intersects the intended host before publication.",
            implementation="candidate_review._extrude_profile_checks",
        ),
        PredicateSpec(
            predicate_id="connected_attachment",
            label="Attachment is connected",
            current_status="available",
            meaning="A constructed feature has positive overlap and becomes one connected host solid.",
            implementation="candidate_review._construct_and_attach_checks",
        ),
        PredicateSpec(
            predicate_id="opening_clear",
            label="Declared opening remains clear",
            current_status="available",
            meaning="A ring or opening retains an unobstructed geometric void.",
            implementation="candidate_review._construct_and_attach_checks",
        ),
        PredicateSpec(
            predicate_id="finish_exact",
            label="Exact edge finish",
            current_status="available",
            meaning="The requested radius or chamfer is exact, complete, and unrepaired.",
            implementation="candidate_review._fillet_checks and _replace_edge_finish_checks",
        ),
        PredicateSpec(
            predicate_id="finish_reconstructed",
            label="Finish removed and supports healed",
            current_status="available",
            meaning="Legacy finish faces disappear while declared support relations survive reconstruction.",
            implementation="candidate_review._remove_edge_finish_checks",
        ),
        PredicateSpec(
            predicate_id="reference_plane_reached",
            label="Reference plane reached",
            current_status="available",
            meaning="A bounded target region reaches its source-grounded reference plane without collateral collision.",
            implementation="candidate_review._level_region_to_reference_checks",
        ),
        PredicateSpec(
            predicate_id="through_extent",
            label="Declared extent reached",
            current_status="available",
            meaning="An opening or feature crosses exactly the declared host scope.",
            implementation="feature_construction semantic postconditions",
        ),
        PredicateSpec(
            predicate_id="created_feature_present",
            label="Semantic feature exists",
            current_status="partial",
            meaning="A feature of the requested kind exists in the intended bounded region.",
            implementation="construct_feature supports a limited feature vocabulary",
        ),
        PredicateSpec(
            predicate_id="repeat_count_and_transform",
            label="Repeat count and transform",
            current_status="partial",
            meaning="The requested number and transforms of copies are present without unintended instances.",
            implementation="pattern and selected copy reviewers; not generalized to every assembly",
        ),
        PredicateSpec(
            predicate_id="reference_correspondence",
            label="Source reference relation preserved",
            current_status="partial",
            meaning="The result matches a declared opposite, adjacent, same-as, tangent, or flush source relation.",
            implementation="level/copy-finish relations cover only bounded relation families",
        ),
        PredicateSpec(
            predicate_id="symmetry",
            label="Requested symmetry",
            current_status="partial",
            meaning="Corresponding source and target regions are symmetric about the declared datum.",
            implementation="copy_edge_finish and explicit transform evidence only",
        ),
        PredicateSpec(
            predicate_id="component_presence",
            label="Component identity and presence",
            current_status="partial",
            meaning="A semantic assembly component was added, copied, retained, or removed as requested.",
            implementation="solid inventory and delete/copy counts; weak semantic identity",
        ),
        PredicateSpec(
            predicate_id="no_collateral_change",
            label="No collateral semantic change",
            current_status="partial",
            meaning="Geometry outside the declared edit region and preservation clauses remains unchanged.",
            implementation="owner scope and local bounds; no general request-level equivalence",
        ),
        PredicateSpec(
            predicate_id="text_content_and_placement",
            label="Text content and bounded placement",
            current_status="partial",
            meaning="Embossed text has the requested content, font proxy, height, and bounded placement.",
            implementation="text prism parameters; no robust font/visual equivalence check",
        ),
        PredicateSpec(
            predicate_id="profile_equivalence",
            label="Profile equivalence",
            current_status="missing",
            meaning="An arbitrary source profile was replaced or preserved with the requested cross-section relation.",
        ),
        PredicateSpec(
            predicate_id="functional_clearance",
            label="Functional clearance",
            current_status="missing",
            meaning="Moving or mating parts have the requested clearance and no interference over their intended motion.",
        ),
        PredicateSpec(
            predicate_id="assembly_mating",
            label="Assembly mating",
            current_status="missing",
            meaning="Inserted or replaced components have compatible axes, interfaces, and retention relations.",
        ),
        PredicateSpec(
            predicate_id="flat_support_contact",
            label="Stable flat support",
            current_status="missing",
            meaning="Every declared stand reaches a common support plane with a stable contact footprint.",
        ),
        PredicateSpec(
            predicate_id="design_function",
            label="Requested function",
            current_status="missing",
            meaning="A generated mechanism or structure satisfies the requested engineering function.",
        ),
        PredicateSpec(
            predicate_id="draft_angle_and_scope",
            label="Draft angle and face scope",
            current_status="missing",
            meaning="Every eligible face and no excluded face receives the requested draft about the declared hinge.",
        ),
        PredicateSpec(
            predicate_id="collision_free",
            label="Collision removed",
            current_status="missing",
            meaning="The named components no longer intersect and the selected repair introduces no new collision.",
        ),
    )
}


GAPS: dict[str, GapSpec] = {
    item.gap_id: item
    for item in (
        GapSpec(
            gap_id="G01",
            layer="grounding",
            label="Visible-region localization",
            remedy="Require focused views, a bounded target lock, and fresh geometry confirmation before planning.",
        ),
        GapSpec(
            gap_id="G02",
            layer="grounding",
            label="Reference correspondence",
            remedy="Represent same-as, opposite, adjacent, tangent, flush, and datum relations as typed selectors.",
        ),
        GapSpec(
            gap_id="G03",
            layer="grounding",
            label="Created-topology rebinding",
            remedy="Resolve downstream selectors only after STEP re-import and carry obligation IDs through checkpoints.",
        ),
        GapSpec(
            gap_id="G04",
            layer="grounding",
            label="Assembly component semantics",
            remedy="Combine component inventory, spatial role, appearance metadata when present, and focused confirmation.",
        ),
        GapSpec(
            gap_id="G05",
            layer="grounding",
            label="Profile/feature semantics",
            remedy="Extract source sketches or infer bounded cross-section roles instead of relying on raw face labels.",
        ),
        GapSpec(
            gap_id="R01",
            layer="request",
            label="Underdetermined design intent",
            remedy="Ask a clarification or route a small assumption-explicit variant set; never silently invent one design.",
        ),
        GapSpec(
            gap_id="H01",
            layer="hand",
            label="History-free profile reconstruction",
            remedy="Add arbitrary contour extraction, fill-and-recut, and cross-section-preserving reconstruction operations.",
        ),
        GapSpec(
            gap_id="H02",
            layer="hand",
            label="Draft operation",
            remedy="Add typed draft-by-hinge execution with eligible-face classification and exact-angle verification.",
        ),
        GapSpec(
            gap_id="H03",
            layer="hand",
            label="Assembly insertion and mating",
            remedy="Add component templates plus axis/interface mating and explicit retain-as-separate semantics.",
        ),
        GapSpec(
            gap_id="H04",
            layer="hand",
            label="Collision-resolution operation",
            remedy="Add bounded move/trim candidates derived from the measured intersection region.",
        ),
        GapSpec(
            gap_id="H05",
            layer="hand",
            label="Multi-feature mechanism construction",
            remedy="Compose attachment, joint, cap, rod, and lock primitives through created-topology relations.",
        ),
        GapSpec(
            gap_id="H06",
            layer="hand",
            label="Local deformation with section preservation",
            remedy="Add region extension that preserves a measured cross-section rather than globally scaling the solid.",
        ),
        GapSpec(
            gap_id="P01",
            layer="predicate",
            label="Semantic feature existence",
            remedy="Re-detect the requested feature kind in the declared region after fresh STEP import.",
        ),
        GapSpec(
            gap_id="P02",
            layer="predicate",
            label="Reference-relation certification",
            remedy="Measure same-as, opposite, tangent, flush, centered, and spacing relations deterministically.",
        ),
        GapSpec(
            gap_id="P03",
            layer="predicate",
            label="Profile equivalence certification",
            remedy="Compare bounded cross-sections and excluded regions rather than only volume or validity.",
        ),
        GapSpec(
            gap_id="P04",
            layer="predicate",
            label="Functional clearance certification",
            remedy="Measure static and swept-volume clearances for named moving or mating parts.",
        ),
        GapSpec(
            gap_id="P05",
            layer="predicate",
            label="Assembly mating certification",
            remedy="Verify axes, interfaces, counts, contact, and retained component separation.",
        ),
        GapSpec(
            gap_id="P06",
            layer="predicate",
            label="Collateral-change certification",
            remedy="Bound symmetric difference to declared edit regions and explicitly recheck preservation clauses.",
        ),
        GapSpec(
            gap_id="P07",
            layer="predicate",
            label="Design-function certification",
            remedy="Use task-specific physics or constraint checks; otherwise require human choice and do not certify.",
        ),
        GapSpec(
            gap_id="P08",
            layer="predicate",
            label="Flat-support certification",
            remedy="Measure common support plane, contact footprints, and center-of-mass support polygon.",
        ),
        GapSpec(
            gap_id="P09",
            layer="predicate",
            label="Component-identity certification",
            remedy="Track semantic component identity across copy/delete/replace operations and STEP re-import.",
        ),
        GapSpec(
            gap_id="P10",
            layer="predicate",
            label="Draft certification",
            remedy="Classify eligible/excluded faces and measure final face angles against the hinge datum.",
        ),
        GapSpec(
            gap_id="P11",
            layer="predicate",
            label="Pattern-distribution certification",
            remedy="Verify count, spacing, coverage region, symmetry, and boundary margins for arbitrary patterns.",
        ),
    )
}


def readiness_for(
    grounding: list[CoverageStatus],
    hand: list[CoverageStatus],
    predicates: list[CoverageStatus],
) -> Readiness:
    """Collapse obligation-layer coverage into a conservative publication policy."""

    if "missing" in grounding or "missing" in hand:
        return "controlled_stop"
    if "design_choice" in grounding or "design_choice" in hand:
        return "clarification_or_variants"
    if "missing" in predicates:
        return "execute_but_uncertifiable"
    if "partial" in grounding or "partial" in hand or "partial" in predicates:
        return "execute_then_verify_partial"
    return "certifiable_path"
