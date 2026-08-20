"""Strict data models at the targeted harness seam."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue, ValidationInfo, field_validator, model_validator

from .plan_normalization import Normalization
from .strict_model import StrictModel


Vector3 = tuple[float, float, float]


class BoundingBox(StrictModel):
    size_xyz_mm: Vector3
    center_xyz_mm: Vector3
    min_xyz_mm: Vector3
    max_xyz_mm: Vector3


class GeometrySummary(StrictModel):
    valid: bool
    solids: int
    faces: int
    edges: int
    vertices: int
    volume_mm3: float
    area_mm2: float
    bbox: BoundingBox
    face_geometry_counts: dict[str, int]
    edge_geometry_counts: dict[str, int]


class GeometricFeature(StrictModel):
    """One input-scoped geometric handle exposed to a planner."""

    kind: Literal["solid", "face", "edge"]
    handle: str
    geometry_type: str
    center_xyz_mm: Vector3
    bbox_size_xyz_mm: Vector3
    volume_mm3: float | None = None
    area_mm2: float | None = None
    length_mm: float | None = None
    radius_mm: float | None = None
    direction_xyz: Vector3 | None = None
    face_count: int | None = None
    owner_solid_handles: tuple[str, ...] = ()


SurfaceRole = Literal["bore", "boss"]


class AxialInterval(StrictModel):
    """One interval measured along a canonical axis direction."""

    start_mm: float
    end_mm: float
    length_mm: float
    start_xyz_mm: Vector3
    end_xyz_mm: Vector3


class CylindricalSurface(StrictModel):
    """One cylindrical face reduced to its axis line, radius, and axial extent.

    ``axis_point_xyz_mm`` is the foot of the perpendicular dropped from the world
    origin onto the axis, so ``(axis_direction_xyz, axis_point_xyz_mm)`` is a
    canonical name for the infinite axis line regardless of where the underlying
    surface stored its own location point.  ``axial_start_mm`` and
    ``axial_end_mm`` are signed coordinates along ``axis_direction_xyz`` measured
    from that same foot point.
    """

    handle: str
    surface_role: SurfaceRole
    radius_mm: float
    axis_direction_xyz: Vector3
    axis_point_xyz_mm: Vector3
    axial_start_mm: float
    axial_end_mm: float
    area_mm2: float


class CoaxialBoreFamily(StrictModel):
    """Cylindrical faces sharing one axis line, one radius, and one role."""

    family_id: str
    surface_role: SurfaceRole
    radius_mm: float
    diameter_mm: float
    axis_direction_xyz: Vector3
    axis_point_xyz_mm: Vector3
    member_handles: tuple[str, ...]
    occupied_segments: tuple[AxialInterval, ...]
    gaps: tuple[AxialInterval, ...]
    total_span_mm: float
    max_gap_mm: float
    total_area_mm2: float


PeriodicKind = Literal["rotational", "linear"]


class CircularEdge(StrictModel):
    """One circular edge reduced to its centre, radius, and plane axis."""

    handle: str
    radius_mm: float
    center_xyz_mm: Vector3
    axis_direction_xyz: Vector3
    sweep_deg: float


class PeriodicFamily(StrictModel):
    """Equal circular edges repeated at a constant rotational or linear step.

    ``order`` is the rotational fold count for a ring - the number of times the
    ring maps onto itself in a full turn - and the instance count for a line.
    ``phase_deg`` is measured from ``reference_direction_xyz`` about
    ``axis_direction_xyz``, so a consumer can reconstruct every instance without
    guessing a basis.
    """

    family_id: str
    kind: PeriodicKind
    order: int
    member_handles: tuple[str, ...]
    member_radius_mm: float
    axis_direction_xyz: Vector3
    axis_point_xyz_mm: Vector3
    reference_direction_xyz: Vector3
    ring_radius_mm: float | None = None
    pitch_deg: float | None = None
    phase_deg: float | None = None
    pitch_mm: float | None = None
    regularity: float


class SolidPlacementOption(StrictModel):
    """Where ``added_count`` further instances belong, and what that leaves."""

    added_count: int
    placed_angles_deg: tuple[float, ...]
    residual_asymmetry_deg: float


class SolidRepetitionFamily(StrictModel):
    """Solids of one source that are instances of a single repeated feature."""

    family_id: str
    match_basis: Literal["congruent_volume_area_moments", "coaxial_radial_extent"]
    member_handles: tuple[str, ...]
    axis_direction_xyz: Vector3
    axis_point_xyz_mm: Vector3
    existing_angles_deg: tuple[float, ...]
    radial_extent_mm: float
    source_asymmetry_deg: float
    placements: tuple[SolidPlacementOption, ...]


class SourceView(StrictModel):
    name: str
    path: str
    sha256: str


class SceneSnapshot(StrictModel):
    """Deterministic observation of one source STEP file."""

    source_path: str
    source_sha256: str
    coordinate_units: Literal["millimeters"] = "millimeters"
    import_container: str
    root_shape: str
    semantic_component_names_available: bool = False
    parametric_feature_history_available: bool = False
    summary: GeometrySummary
    features: tuple[GeometricFeature, ...]
    bore_families: tuple[CoaxialBoreFamily, ...] = ()
    periodic_families: tuple[PeriodicFamily, ...] = ()
    views: tuple[SourceView, ...] = ()


class EditTask(StrictModel):
    request_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    step_path: Path
    source_views: dict[str, Path] = Field(default_factory=dict)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("instruction")
    @classmethod
    def strip_instruction(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("instruction must not be blank")
        return value


class PlannerMetadata(StrictModel):
    """Stable identifiers for attributing a planner-backed experiment run."""

    model: str = Field(min_length=1)
    model_config_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    prompt_sha256: str | None = Field(default=None, min_length=64, max_length=64)


class Operation(StrEnum):
    FILLET_EDGES = "fillet_edges"
    CHAMFER_EDGES = "chamfer_edges"
    REMOVE_EDGE_FINISH = "remove_edge_finish"
    REPLACE_EDGE_FINISH = "replace_edge_finish"
    COPY_EDGE_FINISH = "copy_edge_finish"
    LEVEL_REGION_TO_REFERENCE = "level_region_to_reference"
    ADD_COAXIAL_PIN = "add_coaxial_pin"
    CREATE_PRIMITIVE = "create_primitive"
    CONSTRUCT_AND_ATTACH = "construct_and_attach"
    CONSTRUCT_FEATURE = "construct_feature"
    EXTRUDE_PROFILE = "extrude_profile"
    REPLACE_PROFILE = "replace_profile"
    REPLACE_HOLE_PATTERN = "replace_hole_pattern"
    CONSTRUCT_PERIMETER_FLANGE = "construct_perimeter_flange"
    SWEEP_PROFILE = "sweep_profile"
    BOOLEAN_ADD = "boolean_add"
    BOOLEAN_CUT = "boolean_cut"
    BOOLEAN_INTERSECT = "boolean_intersect"
    OFFSET_FACE = "offset_face"
    TRIM_COMPONENT_END = "trim_component_end"
    TRANSLATE = "translate"
    ROTATE = "rotate"
    SCALE = "scale"
    MIRROR = "mirror"
    COPY = "copy"
    PATTERN = "pattern"
    DELETE = "delete"
    PYTHON_FALLBACK = "python_fallback"


class CandidateTargetGroup(StrictModel):
    """Source-frozen semantic target whose exact members stay hidden from the VLM."""

    group_id: str = Field(pattern=r"^TG\d{2}$")
    source_sha256: str = Field(min_length=64, max_length=64)
    member_kind: Literal["solid", "face", "edge"]
    member_handles: tuple[str, ...] = Field(min_length=1)
    marker_handles: tuple[str, ...] = Field(default=(), max_length=14)
    context_handles: tuple[str, ...] = ()
    context_marker_handles: tuple[str, ...] = Field(default=(), max_length=14)
    reference_handles: tuple[str, ...] = ()
    reference_marker_handles: tuple[str, ...] = Field(default=(), max_length=14)
    compatible_operations: tuple[Operation, ...] = Field(min_length=1)
    semantic_summary: str = Field(min_length=1)
    bound_parameters_by_operation: dict[str, dict[str, JsonValue]] = Field(
        default_factory=dict
    )
    bound_parameter_sources_by_operation: dict[
        str,
        dict[
            str,
            Literal["explicit", "geometry_derived", "design_policy"],
        ],
    ] = Field(default_factory=dict)
    operation_target_handles: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    source_evidence: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_group(self) -> CandidateTargetGroup:
        if len(self.member_handles) != len(set(self.member_handles)):
            raise ValueError("Candidate-group member handles must be unique")
        if any(handle not in self.member_handles for handle in self.marker_handles):
            raise ValueError("Candidate-group markers must be member handles")
        if len(self.context_handles) != len(set(self.context_handles)):
            raise ValueError("Candidate-group context handles must be unique")
        if any(
            handle not in self.context_handles for handle in self.context_marker_handles
        ):
            raise ValueError("Candidate-group context markers must be context handles")
        if len(self.reference_handles) != len(set(self.reference_handles)):
            raise ValueError("Candidate-group reference handles must be unique")
        if any(
            handle not in self.reference_handles
            for handle in self.reference_marker_handles
        ):
            raise ValueError(
                "Candidate-group reference markers must be reference handles"
            )
        if set(self.member_handles).intersection(self.reference_handles):
            raise ValueError("Candidate-group target and reference handles must differ")
        compatible = {operation.value for operation in self.compatible_operations}
        unknown = set(self.bound_parameters_by_operation) - compatible
        unknown.update(set(self.bound_parameter_sources_by_operation) - compatible)
        unknown.update(set(self.operation_target_handles) - compatible)
        if unknown:
            raise ValueError(
                "Operation-specific group data is not declared compatible: "
                + ", ".join(sorted(unknown))
            )
        for operation, handles in self.operation_target_handles.items():
            if not handles:
                raise ValueError(
                    f"Operation target mapping {operation!r} cannot be empty"
                )
            if len(handles) != len(set(handles)):
                raise ValueError(
                    f"Operation target mapping {operation!r} must be unique"
                )
        for operation, sources in self.bound_parameter_sources_by_operation.items():
            parameters = self.bound_parameters_by_operation.get(operation, {})
            missing = set(sources) - set(parameters)
            if missing:
                raise ValueError(
                    "Parameter provenance has no matching bound parameter: "
                    + ", ".join(sorted(missing))
                )
        return self


class GroundingRecord(StrictModel):
    """Source-bound interpretation, candidates, views, and selected target lock."""

    source_sha256: str = Field(min_length=64, max_length=64)
    interpretation: dict[str, JsonValue] | None = None
    candidate_groups: tuple[CandidateTargetGroup, ...]
    planner_markers: tuple[dict[str, JsonValue], ...] = ()
    selected_group_ids: tuple[str, ...] = ()
    perception_outcome: Literal["focused", "ambiguous", "unavailable"] | None = None
    target_contract: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def validate_grounding(self) -> GroundingRecord:
        identifiers = [group.group_id for group in self.candidate_groups]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Grounding candidate-group IDs must be unique")
        if any(
            group.source_sha256 != self.source_sha256 for group in self.candidate_groups
        ):
            raise ValueError("Grounding candidate groups belong to another source")
        unknown = set(self.selected_group_ids) - set(identifiers)
        if unknown:
            raise ValueError("Selected Grounding groups are absent from the record")
        return self


class GroundedEditTask(EditTask):
    """Private planning task carrying typed Grounding evidence without metadata."""

    grounding: GroundingRecord


class SelectorScope(StrEnum):
    """How many features a declarative target selector may return."""

    SINGLE = "single"
    MULTIPLE = "multiple"
    ALL = "all"


class SelectorRank(StrEnum):
    """Deterministic ranking available to model-authored target selectors."""

    LARGEST_VOLUME = "largest_volume"
    SMALLEST_VOLUME = "smallest_volume"
    LARGEST_AREA = "largest_area"
    SMALLEST_AREA = "smallest_area"
    LONGEST = "longest"
    SHORTEST = "shortest"
    MIN_X = "min_x"
    MAX_X = "max_x"
    MIN_Y = "min_y"
    MAX_Y = "max_y"
    MIN_Z = "min_z"
    MAX_Z = "max_z"
    NEAREST_CENTER = "nearest_center"


class TargetSelector(StrictModel):
    """Handle-free geometric query re-resolved against the current B-rep."""

    kind: Literal["solid", "face", "edge"]
    scope: SelectorScope = SelectorScope.SINGLE
    candidate_group_ids: tuple[str, ...] = ()
    view_markers: tuple[str, ...] = ()
    source_refs: tuple[str, ...] = ()
    owner_source_refs: tuple[str, ...] = ()
    exclude_view_markers: tuple[str, ...] = ()
    exclude_source_refs: tuple[str, ...] = ()
    geometry_type: str | None = None
    axis_dimension: Literal["x", "y", "z"] | None = None
    center_near_xyz_mm: Vector3 | None = None
    center_tolerance_mm: float = Field(default=1.0, gt=0.0)
    bbox_size_near_xyz_mm: Vector3 | None = None
    size_tolerance_mm: float = Field(default=1.0, gt=0.0)
    radius_mm: float | None = Field(default=None, gt=0.0)
    radius_tolerance_mm: float = Field(default=0.05, gt=0.0)
    corner_kind: Literal["convex", "concave"] | None = None
    exterior_only: bool = False
    shared_support_rank_by: Literal["largest_area"] | None = None
    defer_to_runtime: bool = False
    rank_by: SelectorRank | None = None
    named_face_term: str | None = Field(default=None, min_length=1)
    count: int | None = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def normalize_exact_group_selector(cls, value: object) -> object:
        """Discard redundant geometry guesses once exact candidate groups are named."""

        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if normalized.get("kind") != "edge":
            for name in (
                "corner_kind",
                "exterior_only",
                "shared_support_rank_by",
            ):
                normalized.pop(name, None)
        if not normalized.get("candidate_group_ids"):
            return normalized
        for name in (
            "source_refs",
            "owner_source_refs",
            "exclude_view_markers",
            "exclude_source_refs",
            "geometry_type",
            "axis_dimension",
            "center_near_xyz_mm",
            "center_tolerance_mm",
            "bbox_size_near_xyz_mm",
            "size_tolerance_mm",
            "radius_mm",
            "radius_tolerance_mm",
            "corner_kind",
            "exterior_only",
            "shared_support_rank_by",
            "defer_to_runtime",
            "rank_by",
            "named_face_term",
        ):
            normalized.pop(name, None)
        return normalized

    @model_validator(mode="after")
    def validate_cardinality(self) -> TargetSelector:
        if len(self.candidate_group_ids) != len(set(self.candidate_group_ids)):
            raise ValueError("candidate_group_ids must be unique")
        if self.candidate_group_ids:
            geometric_fields = (
                self.source_refs,
                self.owner_source_refs,
                self.exclude_view_markers,
                self.exclude_source_refs,
                self.geometry_type,
                self.axis_dimension,
                self.center_near_xyz_mm,
                self.bbox_size_near_xyz_mm,
                self.radius_mm,
                self.corner_kind,
                self.exterior_only,
                self.shared_support_rank_by,
                self.rank_by,
            )
            if any(value not in {None, (), False} for value in geometric_fields):
                raise ValueError(
                    "candidate_group_ids are already exact; do not combine them "
                    "with geometric filters or ranks"
                )
        elif self.scope == SelectorScope.SINGLE and self.count not in {None, 1}:
            raise ValueError("A single selector may request at most one feature")
        elif self.scope == SelectorScope.MULTIPLE and self.count is None:
            raise ValueError("A multiple selector requires an explicit count")
        semantic_edge_query = (
            self.corner_kind is not None
            or self.exterior_only
            or self.shared_support_rank_by is not None
        )
        if semantic_edge_query and self.kind != "edge":
            raise ValueError(
                "corner, exterior, and shared-support filters require an edge selector"
            )
        if self.shared_support_rank_by is not None and self.scope != SelectorScope.ALL:
            raise ValueError(
                "A shared-support group must select all edges in the chosen group"
            )
        if self.named_face_term is not None:
            if self.kind != "face":
                raise ValueError(
                    "named_face_term names an object-relative face word and "
                    "requires a face selector"
                )
            if self.rank_by is not None:
                raise ValueError(
                    "named_face_term and rank_by declare two different orders; "
                    "keep exactly one"
                )
        return self


class ParameterSource(StrEnum):
    """Where a model-authored operation parameter came from."""

    EXPLICIT = "explicit"
    GEOMETRY_DERIVED = "geometry_derived"
    DESIGN_POLICY = "design_policy"
    UNRESOLVED = "unresolved"


class ObligationStatus(StrEnum):
    """Whether one request clause is executable or needs user input."""

    PLANNED = "planned"
    BLOCKED = "blocked"


class SemanticPredicate(StrEnum):
    """Reusable request-level predicates evaluated on a fresh candidate."""

    FEATURE_EXISTS_IN_REGION = "feature_exists_in_region"
    REFERENCE_RELATION = "reference_relation"
    BOUNDED_SEMANTIC_DIFF = "bounded_semantic_diff"
    COMPONENT_IDENTITY = "component_identity"


class PredicateRequirement(StrictModel):
    """One declared proof obligation for a request clause."""

    predicate_id: str = Field(min_length=1)
    predicate: SemanticPredicate
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    hard: bool = True


class EditObligation(StrictModel):
    """One independently auditable clause extracted from the edit request."""

    obligation_id: str = Field(min_length=1)
    requirement: str = Field(min_length=1)
    status: ObligationStatus = ObligationStatus.PLANNED
    blocker: str | None = None
    clarification_question: str | None = None
    required_predicates: tuple[PredicateRequirement, ...] = ()

    @model_validator(mode="after")
    def validate_predicate_identifiers(self) -> EditObligation:
        identifiers = [item.predicate_id for item in self.required_predicates]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Predicate identifiers must be unique per obligation")
        return self


class IntentRoute(StrEnum):
    """How much interpretation is needed before one edit can be selected."""

    DIRECT = "direct"
    GEOMETRY_GROUNDED = "geometry_grounded"
    BOUNDED_VARIANTS = "bounded_variants"
    CONCEPT_BRANCHES = "concept_branches"


class ContractParameter(StrictModel):
    """One edit parameter and the evidence available for grounding it."""

    name: str = Field(min_length=1)
    source: ParameterSource
    value: JsonValue | None = None
    units: str | None = None
    rationale: str = Field(min_length=1)


class EditContract(StrictModel):
    """Intent-completeness record that precedes target and operation planning."""

    objective: str = Field(min_length=1)
    hard_constraints: tuple[str, ...] = Field(min_length=1)
    invariants: tuple[str, ...] = Field(min_length=1)
    parameters: tuple[ContractParameter, ...] = ()
    free_parameters: tuple[str, ...] = ()
    missing_decisions: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    route: IntentRoute

    @model_validator(mode="after")
    def validate_route_evidence(self) -> EditContract:
        names = [parameter.name for parameter in self.parameters]
        if len(names) != len(set(names)):
            raise ValueError("Contract parameter names must be unique")

        unknown_free = set(self.free_parameters) - set(names)
        if unknown_free:
            raise ValueError(
                "Every free parameter must have a parameter record: "
                + ", ".join(sorted(unknown_free))
            )

        by_name = {parameter.name: parameter for parameter in self.parameters}
        invalid_free = [
            name
            for name in self.free_parameters
            if by_name[name].source
            not in {ParameterSource.DESIGN_POLICY, ParameterSource.UNRESOLVED}
        ]
        if invalid_free:
            raise ValueError(
                "Free parameters must use design_policy or unresolved provenance: "
                + ", ".join(invalid_free)
            )

        unresolved = {
            parameter.name
            for parameter in self.parameters
            if parameter.source == ParameterSource.UNRESOLVED
        }
        if self.route == IntentRoute.DIRECT and (
            self.free_parameters or self.missing_decisions or unresolved
        ):
            raise ValueError("A direct contract cannot contain unresolved choices")
        if self.route == IntentRoute.GEOMETRY_GROUNDED and (
            self.free_parameters or self.missing_decisions or unresolved
        ):
            raise ValueError(
                "A geometry-grounded contract cannot contain unresolved choices"
            )
        if self.route == IntentRoute.BOUNDED_VARIANTS and not self.free_parameters:
            raise ValueError("A bounded-variants contract needs a free parameter")
        if self.route == IntentRoute.BOUNDED_VARIANTS and self.missing_decisions:
            raise ValueError(
                "Unresolved design decisions take precedence and require concept_branches"
            )
        if self.route == IntentRoute.CONCEPT_BRANCHES and not self.missing_decisions:
            raise ValueError("A concept-branches contract needs a missing decision")
        return self


class EditStep(StrictModel):
    step_id: str = Field(min_length=1)
    operation: Operation
    target_handles: tuple[str, ...] = ()
    target_selector: TargetSelector | None = None
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    parameter_provenance: dict[str, ParameterSource] = Field(default_factory=dict)
    obligation_ids: tuple[str, ...] = ()
    note: str | None = None


class EditPlan(StrictModel):
    source_sha256: str = Field(min_length=64, max_length=64)
    summary: str = Field(min_length=1)
    obligations: tuple[EditObligation, ...] = ()
    steps: tuple[EditStep, ...] = Field(min_length=1)
    invariants: tuple[str, ...] = ()
    success_criteria: tuple[str, ...] = Field(min_length=1)


class PlanVariant(StrictModel):
    """One assumption-explicit executable interpretation of an edit contract."""

    variant_id: str = Field(min_length=1)
    plan: EditPlan
    assumptions: tuple[str, ...] = ()
    varied_parameters: dict[str, JsonValue] = Field(default_factory=dict)


class IntentProposal(StrictModel):
    """Contract plus the bounded executable choices offered to the harness."""

    contract: EditContract
    variants: tuple[PlanVariant, ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def validate_variant_count(self, info: ValidationInfo) -> IntentProposal:
        identifiers = [variant.variant_id for variant in self.variants]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("variant_id values must be unique")
        branching = self.contract.route in {
            IntentRoute.BOUNDED_VARIANTS,
            IntentRoute.CONCEPT_BRANCHES,
        }
        waive_single_branch = bool(
            info.context and info.context.get("waive_single_branch") is True
        )
        if branching and len(self.variants) < 2 and not waive_single_branch:
            raise ValueError(f"Route {self.contract.route.value} needs 2-3 variants")
        if not branching and len(self.variants) != 1:
            raise ValueError(f"Route {self.contract.route.value} needs one variant")
        if self.contract.route == IntentRoute.CONCEPT_BRANCHES and any(
            not variant.assumptions for variant in self.variants
        ):
            raise ValueError("Every concept branch must declare its assumptions")
        return self


class PlanDraftStep(StrictModel):
    """Handle-free semantic step used by the Milestone 2 plan ablation."""

    step_id: str = Field(min_length=1)
    operation: Operation
    target_description: str = Field(min_length=1)
    target_selector: TargetSelector | None = None
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    obligation_ids: tuple[str, ...] = ()
    rationale: str = Field(min_length=1)


class PlanDraft(StrictModel):
    """Source-only plan that can be reviewed before target-handle resolution."""

    task_summary: str = Field(min_length=1)
    obligations: tuple[EditObligation, ...] = ()
    steps: tuple[PlanDraftStep, ...] = Field(min_length=1)
    constraints: tuple[str, ...] = Field(min_length=1)
    success_criteria: tuple[str, ...] = Field(min_length=1)
    assumptions: tuple[str, ...] = ()
    uncertainties: tuple[str, ...] = ()


class DraftVariant(StrictModel):
    """One assumption-explicit semantic plan before target compilation."""

    variant_id: str = Field(min_length=1)
    plan: PlanDraft
    assumptions: tuple[str, ...] = ()
    varied_parameters: dict[str, JsonValue] = Field(default_factory=dict)


class IntentDraftProposal(StrictModel):
    """Intent contract plus handle-free plan variants authored by a model."""

    contract: EditContract
    variants: tuple[DraftVariant, ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def validate_variant_count(self, info: ValidationInfo) -> IntentDraftProposal:
        identifiers = [variant.variant_id for variant in self.variants]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("variant_id values must be unique")
        branching = self.contract.route in {
            IntentRoute.BOUNDED_VARIANTS,
            IntentRoute.CONCEPT_BRANCHES,
        }
        waive_single_branch = bool(
            info.context and info.context.get("waive_single_branch") is True
        )
        if branching and len(self.variants) < 2 and not waive_single_branch:
            raise ValueError(f"Route {self.contract.route.value} needs 2-3 variants")
        if not branching and len(self.variants) != 1:
            raise ValueError(f"Route {self.contract.route.value} needs one variant")
        if self.contract.route == IntentRoute.CONCEPT_BRANCHES and any(
            not variant.assumptions for variant in self.variants
        ):
            raise ValueError("Every concept branch must declare its assumptions")
        return self


class CheckIssue(StrictModel):
    code: str
    message: str
    step_id: str | None = None
    details: JsonValue | None = None
    source_view_paths: tuple[str, ...] = ()
    candidate_view_paths: tuple[str, ...] = ()


class DeterministicCheck(StrictModel):
    """One machine-checkable claim about an executed candidate."""

    code: str = Field(min_length=1)
    passed: bool
    message: str = Field(min_length=1)
    expected: JsonValue | None = None
    observed: JsonValue | None = None


class ReviewDecision(StrEnum):
    """Source-only disposition for one freshly rendered candidate."""

    ACCEPT = "accept"
    RETRY = "retry"
    REJECT = "reject"


class CandidateReview(StrictModel):
    """Structured visual review returned without ground-truth access."""

    decision: ReviewDecision
    summary: str = Field(min_length=1)
    issues: tuple[CheckIssue, ...] = ()

    @model_validator(mode="after")
    def require_actionable_failure(self) -> CandidateReview:
        if self.decision != ReviewDecision.ACCEPT and not self.issues:
            raise ValueError("Retry and reject reviews require at least one issue")
        return self


class AttemptSummary(StrictModel):
    attempt: int
    terminal_stage: Literal[
        "planner",
        "schema",
        "preflight",
        "obligation",
        "feature_binding",
        "parameter_binding",
        "grounding",
        "success",
    ]
    passed: bool
    issues: tuple[CheckIssue, ...] = ()


class KernelAttempt(StrictModel):
    """One exact parameter set attempted against the CAD kernel."""

    parameters: dict[str, JsonValue]
    passed: bool
    error: str | None = None


class TargetResolution(StrEnum):
    """How a step's applied targets were tied back to the handles it planned."""

    EXACT = "exact"
    LINEAGE = "lineage"
    SELECTOR = "selector"


class CapabilityEvidence(StrictModel):
    """Deterministic targets, parameters, and facts for one Capability attempt."""

    step_id: str
    operation: Operation
    obligation_ids: tuple[str, ...] = ()
    target_resolution: TargetResolution = TargetResolution.EXACT
    target_handles: tuple[str, ...]
    requested_parameters: dict[str, JsonValue]
    applied_parameters: dict[str, JsonValue]
    applied_target_handles: tuple[str, ...] = ()
    induced_resolved_target_handles: tuple[str, ...] = ()
    excluded_target_handles: tuple[str, ...] = ()
    postcondition_observation_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )
    complete: bool = True
    unmet_requirements: tuple[str, ...] = ()
    repair_applied: bool = False
    kernel_attempts: tuple[KernelAttempt, ...] = ()


class ExecutionResult(StrictModel):
    """Freshly re-imported candidate geometry and its execution trace."""

    output_step_path: str
    output_step_sha256: str = Field(min_length=64, max_length=64)
    output_stl_path: str
    output_stl_sha256: str = Field(min_length=64, max_length=64)
    valid: bool
    source_solids: int
    output_solids: int
    source_volume_mm3: float
    pre_export_volume_mm3: float | None = None
    pre_export_volume_delta_mm3: float | None = None
    output_volume_mm3: float
    volume_delta_mm3: float
    roundtrip_volume_drift_mm3: float | None = None
    steps: tuple[CapabilityEvidence, ...] = Field(min_length=1)
    complete: bool = True
    unmet_requirements: tuple[str, ...] = ()


class PredicateOutcome(StrEnum):
    """Whether candidate evidence proves, disproves, or cannot test a predicate."""

    PASS = "pass"
    FAIL = "fail"
    MISSING = "missing"


class PredicateEvidence(StrictModel):
    """Auditable evidence for one declared semantic predicate."""

    predicate_id: str = Field(min_length=1)
    predicate: SemanticPredicate
    outcome: PredicateOutcome
    hard: bool
    message: str = Field(min_length=1)
    expected: JsonValue | None = None
    observed: JsonValue | None = None
    candidate_sha256: str = Field(min_length=64, max_length=64)


class ObligationCertification(StrictModel):
    """Request-clause coverage linked to planned and executed step IDs."""

    obligation_id: str = Field(min_length=1)
    requirement: str = Field(min_length=1)
    mapped_step_ids: tuple[str, ...] = ()
    executed_step_ids: tuple[str, ...] = ()
    predicate_evidence: tuple[PredicateEvidence, ...] = ()
    certified: bool


class CertificationIssue(StrictModel):
    """Reason a geometrically valid candidate is not request-complete."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    obligation_id: str | None = None
    predicate_id: str | None = None


class CertificationStatus(StrEnum):
    CERTIFIED = "certified"
    UNCERTIFIED = "uncertified"


class CertificationResult(StrictModel):
    """Request-level publication decision over a fresh executed candidate."""

    status: CertificationStatus
    request_complete: bool
    candidate_sha256: str = Field(min_length=64, max_length=64)
    candidate_snapshot_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )
    deterministic_checks: tuple[DeterministicCheck, ...] = ()
    obligations: tuple[ObligationCertification, ...] = ()
    issues: tuple[CertificationIssue, ...] = ()


class CertificationRepairAction(StrEnum):
    """Bounded disposition after one request-level certification attempt."""

    RETRY = "retry"
    HOLD = "hold"


class CertificationRepairDecision(StrictModel):
    """Planner-facing repair decision derived from deterministic evidence."""

    action: CertificationRepairAction
    candidate_sha256: str = Field(min_length=64, max_length=64)
    reason: str = Field(min_length=1)
    feedback: tuple[CheckIssue, ...] = ()


class CertificationAttempt(StrictModel):
    """One preserved candidate and its request-level publication evidence."""

    attempt: int = Field(ge=1)
    candidate_step_path: str = Field(min_length=1)
    candidate_sha256: str = Field(min_length=64, max_length=64)
    certification: CertificationResult
    repair_requested: bool = False
    repair_feedback: tuple[CheckIssue, ...] = ()


class VariantAssessment(StrictModel):
    """Source-only preflight and ranking evidence for one plan variant."""

    variant_id: str
    preflight_passed: bool
    selection_score: int
    issues: tuple[CheckIssue, ...] = ()
    reasons: tuple[str, ...] = ()


class VariantTrial(StrictModel):
    """One independently executed ambiguity branch and its ranking evidence."""

    variant_id: str = Field(min_length=1)
    source_preflight_passed: bool
    hard_constraints_passed: bool
    deterministic_geometry_passed: bool = False
    semantic_postconditions_passed: bool = False
    visual_review_passed: bool | None = None
    edit_magnitude_mm3: float | None = Field(default=None, ge=0.0)
    execution: ExecutionResult | None = None
    certification: CertificationResult | None = None
    review: CandidateReview | None = None
    issues: tuple[CheckIssue, ...] = ()
    error: str | None = None
    selected: bool = False


class InteractionReason(StrEnum):
    """Why the harness may need information beyond its bounded analysis."""

    DESIGN_CHOICE = "design_choice"
    TARGET_GROUNDING = "target_grounding"


class InteractionState(StrEnum):
    """Observable disposition of the global interaction policy for one run."""

    NOT_NEEDED = "not_needed"
    AUTONOMOUS = "autonomous"
    AWAITING_RESPONSE = "awaiting_response"
    RESUMED = "resumed"
    FALLBACK = "fallback"


class InteractionPolicy(StrictModel):
    """Global ambiguity policy installed when one harness is constructed."""

    enabled: bool = False
    max_rounds: int = Field(default=3, ge=1, le=3)
    max_questions_per_round: int = Field(default=3, ge=1, le=3)
    max_variants: int = Field(default=3, ge=2, le=3)


class InteractionOption(StrictModel):
    """One handle-free answer option linked to visible markers."""

    option_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    marker_ids: tuple[str, ...] = ()


class InteractionQuestion(StrictModel):
    """One bounded requester question in an interaction round."""

    question_id: str = Field(pattern=r"^Q\d{2}$")
    prompt: str = Field(min_length=1)
    options: tuple[InteractionOption, ...] = Field(default=(), max_length=3)
    image_paths: tuple[str, ...] = Field(default=(), max_length=7)


class ClarificationConstraint(StrictModel):
    question_id: str = Field(pattern=r"^Q\d{2}$")
    answer_text: str = Field(min_length=1)
    selected_option_id: str | None = None
    reason: InteractionReason
    provenance: Literal["requester"] = "requester"


class ClarificationContract(StrictModel):
    ticket_id: str = Field(pattern=r"^IT-[0-9a-f]{16}$")
    response_sha256: str = Field(min_length=64, max_length=64)
    reason: InteractionReason
    round: int = Field(ge=1, le=3)
    constraints: tuple[ClarificationConstraint, ...] = Field(min_length=1, max_length=9)


class InteractionTicket(StrictModel):
    """Serializable pause/resume contract for an external integration."""

    ticket_id: str = Field(pattern=r"^IT-[0-9a-f]{16}$")
    resume_token: str = Field(pattern=r"^IR-[0-9a-f]{32}$")
    request_id: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    instruction_sha256: str = Field(min_length=64, max_length=64)
    reason: InteractionReason
    round: int = Field(ge=1, le=3)
    questions: tuple[InteractionQuestion, ...] = Field(min_length=1, max_length=3)
    upstream_ticket_id: str | None = None
    prior_contract: ClarificationContract | None = None


class InteractionDisposition(StrEnum):
    ANSWERED = "answered"
    DECLINED = "declined"
    NO_RESPONSE = "no_response"


class InteractionAnswer(StrictModel):
    question_id: str = Field(pattern=r"^Q\d{2}$")
    answer_text: str = Field(min_length=1)
    selected_option_id: str | None = None


class InteractionResponse(StrictModel):
    ticket_id: str = Field(pattern=r"^IT-[0-9a-f]{16}$")
    resume_token: str = Field(pattern=r"^IR-[0-9a-f]{32}$")
    disposition: InteractionDisposition
    answers: tuple[InteractionAnswer, ...] = Field(default=(), max_length=3)

    @model_validator(mode="after")
    def validate_disposition(self) -> InteractionResponse:
        if self.disposition == InteractionDisposition.ANSWERED and not self.answers:
            raise ValueError("An answered interaction requires at least one answer")
        if self.disposition != InteractionDisposition.ANSWERED and self.answers:
            raise ValueError(
                "Declined and no-response interactions cannot contain answers"
            )
        question_ids = [answer.question_id for answer in self.answers]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("Interaction answers must name unique questions")
        return self


class InteractionResume(StrictModel):
    ticket: InteractionTicket
    response: InteractionResponse


class HarnessStatus(StrEnum):
    OBSERVED = "observed"
    PLAN_READY = "plan_ready"
    EXECUTED = "executed"
    PARTIAL = "partial"
    CLARIFICATION_REQUIRED = "clarification_required"
    FAILED = "failed"


class CandidateDisposition(StrEnum):
    """How a geometrically valid candidate may be handed to an integrator."""

    NONE = "none"
    CERTIFIED = "certified"
    BEST_EFFORT = "best_effort"
    PARTIAL = "partial"
    SOURCE_FALLBACK = "source_fallback"


class TokenUsage(StrictModel):
    """Aggregate, provider-independent model usage for one harness result."""

    model_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    errors: int = Field(ge=0)
    cost_estimate: float | None = Field(default=None, ge=0.0)


class RouteStatus(StrEnum):
    PRODUCED = "produced"
    EMPTY = "empty"
    ERROR = "error"


class CrossRouteVerdict(StrEnum):
    """Bounded visual judgment of whether one candidate applied the request."""

    APPLIED = "applied"
    PARTIAL = "partial"
    UNKNOWN = "unknown"
    ABSENT = "absent"
    WRONG_FEATURE = "wrong_feature"


class RouteTrial(StrictModel):
    """One independent candidate-production attempt in a route portfolio."""

    route: str = Field(min_length=1)
    status: RouteStatus
    disposition: CandidateDisposition
    candidate_step: str | None = None
    candidate_stl: str | None = None
    candidate_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    harness_status: HarnessStatus | None = None
    failure_stage: str | None = None
    error: str | None = None
    obligation_total: int = Field(default=0, ge=0)
    obligation_executed: int = Field(default=0, ge=0)
    hard_predicates_total: int = Field(default=0, ge=0)
    hard_predicates_passed: int = Field(default=0, ge=0)
    source_similarity: float | None = None
    visual_verdict: CrossRouteVerdict = CrossRouteVerdict.UNKNOWN
    visual_evidence: str | None = None
    model_calls: int = Field(default=0, ge=0)
    attempt_count: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    artifact_dir: str
    result: HarnessResult | None = None


class HarnessResult(StrictModel):
    request_id: str
    status: HarnessStatus
    planner_name: str | None = None
    snapshot: SceneSnapshot | None = None
    edit_contract: EditContract | None = None
    plan_variants: tuple[PlanVariant, ...] = ()
    variant_assessments: tuple[VariantAssessment, ...] = ()
    variant_trials: tuple[VariantTrial, ...] = ()
    selected_variant_id: str | None = None
    plan: EditPlan | None = None
    plan_normalizations: tuple[Normalization, ...] = ()
    execution: ExecutionResult | None = None
    certification: CertificationResult | None = None
    candidate_disposition: CandidateDisposition = CandidateDisposition.NONE
    route_trials: tuple[RouteTrial, ...] = ()
    selected_route: str | None = None
    selection_rule: (
        Literal[
            "visual_verdict",
            "disposition",
            "predicates",
            "magnitude_tiebreak",
            "route_priority",
        ]
        | None
    ) = None
    candidate_step: str | None = None
    candidate_stl: str | None = None
    token_usage: TokenUsage | None = None
    certification_attempts: tuple[CertificationAttempt, ...] = ()
    reviewer_name: str | None = None
    candidate_reviews: tuple[CandidateReview, ...] = ()
    attempts: tuple[AttemptSummary, ...] = ()
    artifact_dir: str
    perception_outcome: Literal["focused", "ambiguous", "unavailable"] | None = None
    perception_artifact: str | None = None
    perception_pruned_group_ids: tuple[str, ...] = ()
    target_contract_status: (
        Literal["locked", "clarification_required", "abstained"] | None
    ) = None
    target_contract_artifact: str | None = None
    target_clarification_ticket_id: str | None = None
    target_clarification_candidate_ids: tuple[str, ...] = ()
    interaction_ticket: InteractionTicket | None = None
    interaction_state: InteractionState = InteractionState.NOT_NEEDED
    interaction_assumptions: tuple[str, ...] = ()
    clarification_contract: ClarificationContract | None = None
    clarification_questions: tuple[str, ...] = ()
    unresolved_parameters: tuple[str, ...] = ()
    failure_stage: (
        Literal[
            "inspect",
            "semantic_discovery",
            "perception",
            "target_contract",
            "interaction",
            "planner",
            "schema",
            "preflight",
            "obligation",
            "feature_binding",
            "parameter_binding",
            "grounding",
            "execution",
            "verification",
            "orchestration",
        ]
        | None
    ) = None
    error: str | None = None
