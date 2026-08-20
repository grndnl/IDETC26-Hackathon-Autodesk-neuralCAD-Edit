"""One source of truth for planner-visible and executable CAD operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from pydantic import Field

from ..models import JsonValue, Operation, StrictModel

CapabilityFamily = Literal[
    "construct",
    "boolean",
    "transform",
    "repeat",
    "edge_finish",
    "direct_model",
    "assembly",
    "fallback",
]
CapabilityMode = Literal[
    "catalog",
    "fillet_recipe",
    "pattern_recipe",
    "copy_recipe",
    "boolean_add_recipe",
    "unsupported_recipe",
    "fillet",
    "coaxial_pin",
    "pattern",
    "boolean_add",
    "copy",
    "pin",
    "construct_and_attach",
    "construct_feature",
    "remove_edge_finish",
    "copy_edge_finish",
    "level_region",
    "replace_edge_finish",
    "sweep_profile",
    "extrude_profile",
    "replace_profile",
    "replace_hole_pattern",
    "construct_perimeter_flange",
]


class CapabilitySpec(StrictModel):
    """Planner contract and preflight facts for one operation."""

    operation: Operation
    family: CapabilityFamily
    summary: str = Field(min_length=1)
    target_kinds: tuple[Literal["solid", "face", "edge"], ...] = ()
    target_required: bool = True
    supports_multiple_targets: bool = False
    required_parameters: tuple[str, ...] = ()
    parameter_contract: str = Field(min_length=1)
    compile_mode: CapabilityMode = "catalog"
    execution_mode: CapabilityMode = "catalog"
    proof_mode: CapabilityMode = "catalog"


_SPECS = (
    CapabilitySpec(
        operation=Operation.FILLET_EDGES,
        family="edge_finish",
        summary="Round selected edges with an exact radius.",
        target_kinds=("edge",),
        supports_multiple_targets=True,
        required_parameters=("radius_mm",),
        parameter_contract=(
            "radius_mm; optional execution_policy=fail|exact|record_partial|"
            "exact_topology_complete; exact forbids radius repair and partial "
            "target omission; exact_topology_complete additionally requires "
            "completion_postcondition=no_exterior_sharp_planar_edges and accepts "
            "non-direct targets only when fresh STEP topology proves them resolved"
        ),
        compile_mode="fillet_recipe",
        execution_mode="fillet",
        proof_mode="fillet",
    ),
    CapabilitySpec(
        operation=Operation.CHAMFER_EDGES,
        family="edge_finish",
        summary="Chamfer selected edges with one or two exact distances.",
        target_kinds=("edge",),
        supports_multiple_targets=True,
        required_parameters=("distance_mm",),
        parameter_contract="distance_mm; optional distance2_mm",
    ),
    CapabilitySpec(
        operation=Operation.REMOVE_EDGE_FINISH,
        family="edge_finish",
        summary=(
            "Remove selected fillet or chamfer face groups and heal their support "
            "faces."
        ),
        target_kinds=("face",),
        supports_multiple_targets=True,
        required_parameters=("finish_kind",),
        parameter_contract=(
            "finish_kind=fillet|chamfer|mixed; "
            "group_policy=exact|same_radius_chain; "
            "same_radius_chain is fillet-only and expands conservative face seeds; "
            "opposite-support transitions require target/support face selectors in "
            "reference_rail_relations, unless explicit legacy chord policy is used"
        ),
        proof_mode="remove_edge_finish",
    ),
    CapabilitySpec(
        operation=Operation.REPLACE_EDGE_FINISH,
        family="edge_finish",
        summary=(
            "Atomically remove one analytic fillet and replace its reconstructed "
            "successor edge with one exact chamfer or fillet."
        ),
        target_kinds=("face",),
        required_parameters=("source_finish_kind", "replacement_kind"),
        parameter_contract=(
            "source_finish_kind=fillet; replacement_kind=chamfer|fillet; "
            "distance_mm for chamfer or radius_mm for fillet; initial support "
            "cases are plane-plane and plane-cone"
        ),
        proof_mode="replace_edge_finish",
    ),
    CapabilitySpec(
        operation=Operation.COPY_EDGE_FINISH,
        family="edge_finish",
        summary=(
            "Copy a subtractive edge-finish family from one side of a symmetric "
            "part into a bounded region on the opposite side."
        ),
        target_kinds=("solid",),
        required_parameters=(
            "plane",
            "base_point_xyz_mm",
            "reference_side",
            "target_region",
        ),
        parameter_contract=(
            "plane=XY|XZ|YZ; base_point_xyz_mm; reference_side=negative|positive; "
            "target_region={min_xyz_mm,max_xyz_mm} entirely on the opposite side"
        ),
        proof_mode="copy_edge_finish",
    ),
    CapabilitySpec(
        operation=Operation.LEVEL_REGION_TO_REFERENCE,
        family="direct_model",
        summary=(
            "Extend or trim one planar side region to a declared parallel "
            "reference plane or reference face, choosing add or cut from source "
            "geometry."
        ),
        target_kinds=("face",),
        parameter_contract=(
            "exactly one of reference_plane={normal_xyz:[x,y,z],offset_mm} or "
            "reference_face_selector; face selectors compile to a normalized immutable "
            "plane, and target/reference must be planar, parallel, and same-owner"
        ),
        proof_mode="level_region",
    ),
    CapabilitySpec(
        operation=Operation.ADD_COAXIAL_PIN,
        family="construct",
        summary="Create a pin through selected coaxial cylindrical bore faces.",
        target_kinds=("face",),
        supports_multiple_targets=True,
        parameter_contract="clearance_mm or pin_radius_mm; optional length_mm",
        compile_mode="unsupported_recipe",
        execution_mode="coaxial_pin",
        proof_mode="pin",
    ),
    CapabilitySpec(
        operation=Operation.CREATE_PRIMITIVE,
        family="construct",
        summary="Create a box, cylinder, tube, slot, polygon, or text prism.",
        target_required=False,
        required_parameters=("primitive",),
        parameter_contract="primitive object with kind, placement, dimensions, and axis/plane",
    ),
    CapabilitySpec(
        operation=Operation.CONSTRUCT_AND_ATTACH,
        family="construct",
        summary=(
            "Construct a new ring in one host-face frame, embed it safely, and fuse "
            "it to the host solid."
        ),
        target_kinds=("face",),
        required_parameters=("feature", "placement"),
        parameter_contract=(
            "feature={kind:ring, outer_diameter_mm, inner_diameter_mm, thickness_mm}; "
            "placement={anchor:face_center, axis:face_u|face_v|global_x|global_y|"
            "global_z, contact:embedded, embed_depth_mm, optional "
            "side=outward|inward and "
            "offset_uv_mm}"
        ),
        proof_mode="construct_and_attach",
    ),
    CapabilitySpec(
        operation=Operation.CONSTRUCT_FEATURE,
        family="construct",
        summary=(
            "Construct a new opening, boss, rib, slot, groove, flange, or attached "
            "ring from a visible host face and a request-relative placement contract."
        ),
        target_kinds=("face",),
        required_parameters=("feature_contract",),
        parameter_contract=(
            "feature_contract={feature_kind, profile, placement={reference_view, "
            "horizontal, vertical, margin_policy, optional frame_policy, "
            "margin_mm/offsets and "
            "ring attachment relation}, extent={policy=blind|through_host|through_all, "
            "affected_owner_scope, optional depth_mm}}; the selected bounded host "
            "surface must face the declared view and contain the resolved profile"
        ),
        proof_mode="construct_feature",
    ),
    CapabilitySpec(
        operation=Operation.EXTRUDE_PROFILE,
        family="construct",
        summary=(
            "Add or cut a standard profile in a local planar or curved host-face frame."
        ),
        target_kinds=("face",),
        required_parameters=("profile_kind", "mode", "depth_mm"),
        parameter_contract=(
            "profile_kind=circle|rectangle|rounded_rectangle|slot|polygon|ring|text; "
            "mode=add|cut|separate; depth_mm and profile dimensions; non-planar "
            "hosts require profile_center_xyz_mm or anchor_uv_fraction=[u,v]"
        ),
        proof_mode="extrude_profile",
    ),
    CapabilitySpec(
        operation=Operation.REPLACE_PROFILE,
        family="direct_model",
        summary=(
            "Replace one exposed closed profile with a source-fitted regular "
            "polygon, or reshape a measured periodic outer band into straight "
            "spur teeth, preserving inner profiles in both cases."
        ),
        target_kinds=("face",),
        required_parameters=(
            "profile_kind",
            "fit_policy",
            "preserve_inner_profiles",
        ),
        parameter_contract=(
            "profile_kind=polygon|periodic_teeth; "
            "polygon inscribes one regular N-gon of at most 12 sides in the "
            "target profile and rebuilds the matching female socket, and needs "
            "sides, orientation=flat_horizontal and "
            "extent_policy=nearest_parallel_interface; "
            "periodic_teeth reshapes the target body's own measured rotational "
            "band into straight-flank teeth and needs flank_form=straight, "
            "count_policy=preserve_source_order, "
            "phase_policy=preserve_source_phase, "
            "crown_policy=truncate_at_profile_departure and "
            "extent_policy=through_source_extent -- its tooth count, phase, tip "
            "radius, root radius and crown truncation are measured from the "
            "source by the executor, so no tooth dimension may be authored; "
            "both kinds require fit_policy=inscribed_source_envelope and "
            "preserve_inner_profiles=true, and periodic_teeth can only remove "
            "material"
        ),
        proof_mode="replace_profile",
    ),
    CapabilitySpec(
        operation=Operation.REPLACE_HOLE_PATTERN,
        family="direct_model",
        summary=(
            "Replace a three-point through-hole pattern with a source-related "
            "two-by-two mounting layout."
        ),
        target_kinds=("face",),
        required_parameters=(
            "reference_face_handle",
            "layout_policy",
            "hole_profile_policy",
        ),
        parameter_contract=(
            "reference_face_handle is candidate-bound source geometry; "
            "layout_policy=rectangular_from_target_pitch; "
            "hole_profile_policy=preserve_target"
        ),
        proof_mode="replace_hole_pattern",
    ),
    CapabilitySpec(
        operation=Operation.CONSTRUCT_PERIMETER_FLANGE,
        family="construct",
        summary=(
            "Offset a complete bounded support footprint into a connected "
            "open-center flange and add four edge-offset mounting holes."
        ),
        target_kinds=("face",),
        required_parameters=(
            "width_mm",
            "thickness_mm",
            "hole_count",
            "hole_diameter_mm",
            "hole_edge_offset_mm",
            "preserve_inner_openings",
        ),
        parameter_contract=(
            "width_mm; thickness_mm; hole_count=4; hole_diameter_mm; "
            "hole_edge_offset_mm; preserve_inner_openings=true"
        ),
        proof_mode="construct_perimeter_flange",
    ),
    CapabilitySpec(
        operation=Operation.SWEEP_PROFILE,
        family="construct",
        summary=(
            "Add or cut a circular or rectangular profile along one connected "
            "source-owned edge path."
        ),
        target_kinds=("edge",),
        supports_multiple_targets=True,
        required_parameters=("profile_kind", "mode", "path_policy"),
        parameter_contract=(
            "profile_kind=circle|rectangle; mode=add|cut; "
            "path_policy=single_edge|tangent_chain; radius_mm or width_mm+height_mm"
        ),
        proof_mode="sweep_profile",
    ),
    CapabilitySpec(
        operation=Operation.BOOLEAN_ADD,
        family="boolean",
        summary="Union target solids with a declared primitive or existing tool solid.",
        target_kinds=("solid", "face"),
        parameter_contract="legacy primitive recipe or tool primitive object",
        compile_mode="boolean_add_recipe",
        execution_mode="boolean_add",
        proof_mode="boolean_add",
    ),
    CapabilitySpec(
        operation=Operation.BOOLEAN_CUT,
        family="boolean",
        summary="Subtract a declared primitive from selected target solids.",
        target_kinds=("solid", "face"),
        supports_multiple_targets=True,
        required_parameters=("tool",),
        parameter_contract="tool primitive object",
    ),
    CapabilitySpec(
        operation=Operation.BOOLEAN_INTERSECT,
        family="boolean",
        summary="Keep the intersection of selected target solids and a declared primitive.",
        target_kinds=("solid",),
        required_parameters=("tool",),
        parameter_contract="tool primitive object",
    ),
    CapabilitySpec(
        operation=Operation.OFFSET_FACE,
        family="direct_model",
        summary="Push or pull selected planar faces by an exact signed distance.",
        target_kinds=("face",),
        supports_multiple_targets=True,
        required_parameters=("distance_mm",),
        parameter_contract="signed distance_mm; positive grows outward, negative cuts inward",
    ),
    CapabilitySpec(
        operation=Operation.TRIM_COMPONENT_END,
        family="direct_model",
        summary=(
            "Trim an entire component end inward from one selected planar terminal."
        ),
        target_kinds=("face",),
        required_parameters=("distance_mm",),
        parameter_contract=(
            "positive distance_mm; target must be an axial planar owner extremum"
        ),
    ),
    CapabilitySpec(
        operation=Operation.TRANSLATE,
        family="transform",
        summary="Translate selected solids by an exact vector.",
        target_kinds=("solid",),
        supports_multiple_targets=True,
        required_parameters=("translation_xyz_mm",),
        parameter_contract="translation_xyz_mm=[x,y,z]",
    ),
    CapabilitySpec(
        operation=Operation.ROTATE,
        family="transform",
        summary="Rotate selected solids around a declared world-space axis.",
        target_kinds=("solid",),
        supports_multiple_targets=True,
        required_parameters=("axis_start_xyz_mm", "axis_direction_xyz", "angle_deg"),
        parameter_contract="axis_start_xyz_mm, unit axis_direction_xyz, angle_deg",
    ),
    CapabilitySpec(
        operation=Operation.SCALE,
        family="transform",
        summary="Uniformly scale selected solids about their center or a declared origin.",
        target_kinds=("solid",),
        supports_multiple_targets=True,
        required_parameters=("factor",),
        parameter_contract="positive factor; optional origin_xyz_mm, default each solid center",
    ),
    CapabilitySpec(
        operation=Operation.MIRROR,
        family="transform",
        summary="Mirror selected solids across a global datum plane.",
        target_kinds=("solid",),
        supports_multiple_targets=True,
        required_parameters=("plane",),
        parameter_contract="plane=XY|XZ|YZ; optional base_point_xyz_mm and keep_original",
    ),
    CapabilitySpec(
        operation=Operation.COPY,
        family="repeat",
        summary="Copy selected solids using explicit translations or rotations.",
        target_kinds=("solid",),
        supports_multiple_targets=True,
        parameter_contract=(
            "translations_xyz_mm=[[x,y,z],...] and/or rotation_copies=[{"
            "axis_start_xyz_mm, axis_direction_xyz, angle_deg}, ...]; every "
            "listed placement creates one copy of every target; legacy button "
            "recipe accepted"
        ),
        compile_mode="copy_recipe",
        execution_mode="copy",
        proof_mode="copy",
    ),
    CapabilitySpec(
        operation=Operation.PATTERN,
        family="repeat",
        summary=(
            "Create linear, circular, or symmetry-solved solid copies, or a "
            "repeated cutting pattern."
        ),
        target_kinds=("solid", "face", "edge"),
        supports_multiple_targets=True,
        required_parameters=("pattern_kind",),
        parameter_contract=(
            "pattern_kind=linear|circular|rotational_symmetry|through_hole_grid "
            "and its exact parameters; rotational_symmetry takes copy_count and "
            "targets naming every existing instance of the repeated feature, "
            "measures where those instances sit about the part's rotation axis, "
            "and places the copies in the widest gap between them, so no angle "
            "is guessed; optional axis_start_xyz_mm and axis_direction_xyz "
            "override the measured axis and axial_offset_mm shifts along it"
        ),
        compile_mode="pattern_recipe",
        execution_mode="pattern",
        proof_mode="pattern",
    ),
    CapabilitySpec(
        operation=Operation.DELETE,
        family="assembly",
        summary="Remove selected solids while preserving at least one output solid.",
        target_kinds=("solid",),
        supports_multiple_targets=True,
        parameter_contract="no parameters",
    ),
    CapabilitySpec(
        operation=Operation.PYTHON_FALLBACK,
        family="fallback",
        summary="Run an explicitly enabled, separately measured CadQuery fallback.",
        target_kinds=("solid", "face", "edge"),
        target_required=False,
        supports_multiple_targets=True,
        required_parameters=("code",),
        parameter_contract="code string; task metadata must set allow_python_fallback=true",
    ),
)

CAPABILITY_REGISTRY: dict[Operation, CapabilitySpec] = {
    spec.operation: spec for spec in _SPECS
}


def capability_for(operation: Operation) -> CapabilitySpec:
    """Return the single planner/executor contract for an operation."""

    return CAPABILITY_REGISTRY[operation]


def required_parameters_for(
    operation: Operation,
    parameters: Mapping[str, JsonValue],
) -> tuple[str, ...]:
    """Return static and discriminator-dependent required parameter names."""

    required = list(capability_for(operation).required_parameters)
    if operation == Operation.REPLACE_EDGE_FINISH:
        if parameters.get("replacement_kind") == "chamfer":
            required.append("distance_mm")
        elif parameters.get("replacement_kind") == "fillet":
            required.append("radius_mm")
    elif operation == Operation.SWEEP_PROFILE:
        if parameters.get("profile_kind") == "circle":
            required.append("radius_mm")
        elif parameters.get("profile_kind") == "rectangle":
            required.extend(("width_mm", "height_mm"))
    elif operation == Operation.EXTRUDE_PROFILE:
        profile_kind = parameters.get("profile_kind")
        conditional = {
            "circle": ("radius_mm",),
            "ring": ("outer_radius_mm", "inner_radius_mm"),
            "rectangle": ("width_mm", "height_mm"),
            "rounded_rectangle": (
                "width_mm",
                "height_mm",
                "corner_radius_mm",
            ),
            "slot": ("length_mm", "width_mm"),
            "polygon": ("sides", "diameter_mm"),
            "text": ("text", "text_height_mm"),
        }.get(profile_kind)
        if conditional is not None:
            required.extend(conditional)
    elif operation == Operation.REPLACE_PROFILE:
        declared = parameters.get("profile_kind")
        conditional = {
            "polygon": ("sides", "orientation", "extent_policy"),
            "periodic_teeth": (
                "flank_form",
                "count_policy",
                "phase_policy",
                "crown_policy",
                "extent_policy",
            ),
        }.get(declared if isinstance(declared, str) else "")
        if conditional is not None:
            required.extend(conditional)
    return tuple(dict.fromkeys(required))


def capability_prompt() -> str:
    """Render the executable catalog into the model system prompt."""

    lines = ["EXECUTABLE OPERATION CATALOG"]
    for spec in _SPECS:
        targets = ",".join(spec.target_kinds) if spec.target_kinds else "none"
        lines.append(
            f"- {spec.operation.value}: {spec.summary} Targets={targets}. "
            f"Parameters: {spec.parameter_contract}."
        )
    return "\n".join(lines)


if set(CAPABILITY_REGISTRY) != set(Operation):
    raise RuntimeError("Capability registry does not cover the Operation catalogue.")
