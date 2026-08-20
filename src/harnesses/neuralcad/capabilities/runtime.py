"""Generic operation implementations behind the typed execution seam."""

from __future__ import annotations

import ast
import hashlib
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cadquery as cq
from pydantic import JsonValue

from .boolean_repair import (
    disconnected_fuse_reason,
    embedded_tangent_box,
    shrunken_tangent_cut_box,
)
from .catalog import required_parameters_for
from .copy_placement import (
    CopyPlacementError,
    read_rotation_copies,
    resolve_copy_interference,
)
from ..edge_finish_replacement import replace_edge_finish
from ..feature_construction import (
    FeatureConstructionError,
    FeatureConstructionRefusal,
    classify_additive_request,
    measure_removed_source_material,
    resolve_feature_construction,
    solve_rotational_symmetry_placement,
)
from ..level_reconstruction import level_region_to_reference
from ..hole_pattern_replacement import (
    HolePatternReplacementError,
    replace_hole_pattern,
)
from ..models import (
    EditStep,
    EditTask,
    CapabilityEvidence,
    KernelAttempt,
    Operation,
    Vector3,
)
from ..observer import _shape_records
from ..profile_sweep import sweep_profile
from ..profile_replacement import ProfileReplacementError, replace_profile
from ..perimeter_flange import PerimeterFlangeError, construct_perimeter_flange
from ..semantic_operations import (
    SemanticOperationError,
    construct_and_attach,
    copy_edge_finish,
    remove_edge_finish,
)
from ..symmetry_relations import (
    UNITY_OVERLAP_FRACTION,
    ResolvedSymmetryPlane,
    resolve_symmetry_plane,
    symmetry_intent_from_request,
)


class CatalogExecutionError(ValueError):
    """A registry operation could not produce valid geometry."""


@dataclass(frozen=True)
class CatalogExecution:
    """One in-memory result returned to the transactional executor."""

    candidate: cq.Shape
    step_result: CapabilityEvidence
    expected_solids: int


@dataclass(frozen=True)
class ExecutionRefusal:
    """A structured hand stop that carries the measurements which produced it.

    A refusal is returned rather than raised so a route can report an empty
    candidate and a competing route can still win.  ``measurements`` must always
    describe the observed quantity beside the threshold it failed; an empty
    mapping is a defect, not a refusal.
    """

    code: str
    message: str
    measurements: dict[str, JsonValue]
    kernel_attempts: tuple[KernelAttempt, ...] = ()

    def describe(self) -> str:
        """Render one auditable line carrying the code and every measurement."""

        pairs = ", ".join(
            f"{name}={value!r}" for name, value in sorted(self.measurements.items())
        )
        return f"{self.message} [{self.code}] measured: {pairs}"

    def as_json(self) -> dict[str, JsonValue]:
        """Serialize the refusal for a failure or partial-candidate artifact."""

        return {
            "code": self.code,
            "message": self.message,
            "measurements": dict(self.measurements),
            "kernel_attempts": [
                attempt.model_dump(mode="json") for attempt in self.kernel_attempts
            ],
        }


_CatalogHandler = Callable[
    [cq.Shape, EditStep, EditTask | None, Path],
    CatalogExecution | ExecutionRefusal,
]


def execute_catalog_operation(
    root: cq.Shape,
    step: EditStep,
    task: EditTask,
    output_dir: Path,
) -> CatalogExecution | ExecutionRefusal:
    """Execute one general registry operation against the current root shape."""

    dispatch: dict[Operation, _CatalogHandler] = {
        Operation.CHAMFER_EDGES: _chamfer,
        Operation.REMOVE_EDGE_FINISH: _semantic_operation,
        Operation.REPLACE_EDGE_FINISH: _semantic_operation,
        Operation.COPY_EDGE_FINISH: _semantic_operation,
        Operation.LEVEL_REGION_TO_REFERENCE: _semantic_operation,
        Operation.CREATE_PRIMITIVE: _create_primitive,
        Operation.CONSTRUCT_AND_ATTACH: _semantic_operation,
        Operation.CONSTRUCT_FEATURE: _construct_feature,
        Operation.EXTRUDE_PROFILE: _extrude_profile,
        Operation.REPLACE_PROFILE: _replace_profile,
        Operation.REPLACE_HOLE_PATTERN: _replace_hole_pattern,
        Operation.CONSTRUCT_PERIMETER_FLANGE: _construct_perimeter_flange,
        Operation.SWEEP_PROFILE: _semantic_operation,
        Operation.BOOLEAN_CUT: _boolean,
        Operation.BOOLEAN_INTERSECT: _boolean,
        Operation.OFFSET_FACE: _offset_face,
        Operation.TRIM_COMPONENT_END: _trim_component_end,
        Operation.TRANSLATE: _transform,
        Operation.ROTATE: _transform,
        Operation.SCALE: _transform,
        Operation.MIRROR: _transform,
        Operation.DELETE: _delete,
        Operation.PYTHON_FALLBACK: _python_fallback,
    }
    handler = dispatch.get(step.operation)
    if handler is None:
        raise CatalogExecutionError(
            f"No catalog executor is registered for {step.operation.value!r}."
        )
    outcome = handler(root, step, task, output_dir)
    if isinstance(outcome, ExecutionRefusal):
        return outcome
    return _additive_invariant_refusal(task, root, step, outcome) or outcome


def _additive_invariant_refusal(
    task: EditTask | None,
    root: cq.Shape,
    step: EditStep,
    execution: CatalogExecution,
) -> ExecutionRefusal | None:
    """Refuse a candidate that took material off a body the request only adds to.

    The constraint is only armed when :func:`classify_additive_request` can read
    the request as purely additive, so an ambiguous instruction leaves execution
    exactly as it was.  A violation is returned rather than raised: the route
    reports an empty candidate and a competing route can still win the request.

    The comparison is per step, against the root the step started from, so a
    later step may not quietly undo an earlier one.  That also means a plan that
    creates a body and then moves it is refused, because a rigid transform of an
    existing solid is indistinguishable here from removing the original.
    """

    if task is None:
        return None
    classification = classify_additive_request(task.instruction)
    if not classification.adds_material:
        return None
    removal = measure_removed_source_material(root, execution.candidate)
    if not removal.violates:
        return None
    return ExecutionRefusal(
        code="additive_request_removed_source_material",
        message=("An additive request must leave the original body's material intact"),
        measurements={
            "step_id": step.step_id,
            "operation": step.operation.value,
            "request_classification": classification.as_json(),
            **removal.as_json(),
        },
    )


def _replace_profile(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    try:
        execution = replace_profile(root, step)
    except ProfileReplacementError as exc:
        raise CatalogExecutionError(str(exc)) from exc
    return _result(
        execution.candidate,
        step,
        execution.applied_parameters,
        expected_solids=execution.expected_solids,
        applied_target_handles=execution.applied_target_handles,
    )


def _replace_hole_pattern(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    try:
        execution = replace_hole_pattern(root, step)
    except HolePatternReplacementError as exc:
        raise CatalogExecutionError(str(exc)) from exc
    return _result(
        execution.candidate,
        step,
        execution.applied_parameters,
        expected_solids=execution.expected_solids,
        applied_target_handles=execution.applied_target_handles,
    )


def _construct_perimeter_flange(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    try:
        execution = construct_perimeter_flange(root, step)
    except PerimeterFlangeError as exc:
        raise CatalogExecutionError(str(exc)) from exc
    return _result(
        execution.candidate,
        step,
        execution.applied_parameters,
        expected_solids=execution.expected_solids,
        applied_target_handles=execution.applied_target_handles,
    )


def _semantic_operation(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    """Adapt deep relation-aware operations to the generic catalog result."""

    try:
        if step.operation == Operation.CONSTRUCT_AND_ATTACH:
            execution = construct_and_attach(root, step)
        elif step.operation == Operation.REPLACE_EDGE_FINISH:
            execution = replace_edge_finish(root, step)
        elif step.operation == Operation.SWEEP_PROFILE:
            execution = sweep_profile(root, step)
        elif step.operation == Operation.COPY_EDGE_FINISH:
            execution = copy_edge_finish(root, step)
        elif step.operation == Operation.LEVEL_REGION_TO_REFERENCE:
            execution = level_region_to_reference(root, step)
        else:
            execution = remove_edge_finish(root, step)
    except SemanticOperationError as exc:
        raise CatalogExecutionError(str(exc)) from exc
    return _result(
        execution.candidate,
        step,
        execution.applied_parameters,
        expected_solids=execution.expected_solids,
        applied_target_handles=execution.applied_target_handles,
    )


def _construct_feature(
    root: cq.Shape,
    step: EditStep,
    task: EditTask | None,
    output_dir: Path,
) -> CatalogExecution | ExecutionRefusal:
    """Resolve one human-relative feature contract and execute its kernel recipe."""

    try:
        grounded = resolve_feature_construction(root, step)
    except FeatureConstructionError as exc:
        raise CatalogExecutionError(str(exc)) from exc
    if isinstance(grounded, FeatureConstructionRefusal):
        return ExecutionRefusal(
            code=grounded.code,
            message=grounded.message,
            measurements={
                **grounded.measurements,
                "step_id": step.step_id,
                "operation": step.operation.value,
            },
        )
    resolved = grounded
    lowered_operation = Operation(resolved.lowered_operation)
    lowered_step = step.model_copy(
        update={
            "operation": lowered_operation,
            "parameters": resolved.lowered_parameters,
        }
    )
    if lowered_operation == Operation.EXTRUDE_PROFILE:
        lowered = _extrude_profile(root, lowered_step, task, output_dir)
    else:
        lowered = _semantic_operation(root, lowered_step, task, output_dir)
    lower_applied = lowered.step_result.applied_parameters
    volume_delta = lower_applied.get("operation_volume_delta_mm3")
    if resolved.contract.feature_kind == "attached_ring":
        postcondition = "external_ring_attached_with_opening_preserved"
        postcondition_passed = (
            lower_applied.get("connected_host_solid") is True
            and lower_applied.get("ring_opening_preserved_geometrically") is True
            and lower_applied.get("ring_opening_obstruction_volume_mm3") == 0.0
            and _signed_number(volume_delta) > 0.0
        )
    elif lower_applied.get("mode") == "cut":
        postcondition = "declared_profile_is_void_in_affected_owners"
        postcondition_passed = (
            lower_applied.get("post_edit_tool_residual_volume_mm3") == 0.0
            and _signed_number(volume_delta) < 0.0
        )
    else:
        postcondition = "declared_profile_is_connected_to_selected_host"
        postcondition_passed = (
            lower_applied.get("connected_host_solid") is True
            and _signed_number(volume_delta) > 0.0
        )
    applied: dict[str, JsonValue] = {
        **lower_applied,
        "feature_contract": step.parameters["feature_contract"],
        "lowered_operation": lowered_operation.value,
        "selected_host_owner_handle": resolved.owner_handle,
        "reference_view": resolved.resolved_reference_view,
        "declared_reference_view": resolved.declared_reference_view,
        "resolved_reference_view": resolved.resolved_reference_view,
        "host_frame_rebound": resolved.host_frame_rebound,
        "request_relative_origin_xyz_mm": list(resolved.origin_xyz_mm),
        "request_horizontal_xyz": list(resolved.x_direction_xyz),
        "request_vertical_xyz": list(resolved.y_direction_xyz),
        "host_outward_normal_xyz": list(resolved.normal_xyz),
        "host_reference_view_alignment_cosine": round(
            resolved.host_alignment_cosine,
            8,
        ),
        "face_bounds_request_frame_mm": list(resolved.face_bounds_uv_mm),
        "resolved_margin_mm": round(resolved.resolved_margin_mm, 6),
        "profile_footprint_inside_host": True,
        "semantic_postcondition": postcondition,
        "semantic_postcondition_passed": postcondition_passed,
    }
    if not postcondition_passed:
        raise CatalogExecutionError(
            f"Constructed feature failed semantic postcondition {postcondition!r}."
        )
    return _result(
        lowered.candidate,
        step,
        applied,
        expected_solids=lowered.expected_solids,
        applied_target_handles=lowered.step_result.applied_target_handles,
    )


def execute_generic_boolean_add(root: cq.Shape, step: EditStep) -> CatalogExecution:
    """Execute the catalog form of boolean_add using a declared tool."""

    return _boolean(root, step, None, Path())


def execute_generic_copy(root: cq.Shape, step: EditStep) -> CatalogExecution:
    """Execute explicit translation and rotation copies outside legacy macros.

    Every declared placement creates one copy of every named target: a
    ``translations_xyz_mm`` vector offsets the donor, and a ``rotation_copies``
    record turns it about a declared world axis through a declared centre.  A
    step may declare either list or both, and the two compose as one placement
    set rather than as a product.
    """

    source_solids, targets = _target_solids(root, step.target_handles)
    raw = step.parameters.get("translations_xyz_mm")
    if raw is not None and (not isinstance(raw, list) or not raw):
        raise CatalogExecutionError(
            "Parameter 'translations_xyz_mm' must be a non-empty list of vectors."
        )
    translations = [
        _vector(item, "translations_xyz_mm") for item in (raw if raw else [])
    ]
    try:
        rotations = read_rotation_copies(step.parameters)
    except CopyPlacementError as exc:
        raise CatalogExecutionError(str(exc)) from exc
    if not translations and not rotations:
        raise CatalogExecutionError(
            "Generic copy requires a non-empty translations_xyz_mm list or a "
            "non-empty rotation_copies list."
        )
    copy_records: list[tuple[cq.Shape, cq.Shape]] = []
    for target in targets:
        copy_records.extend(
            (target, target.translate(vector)) for vector in translations
        )
        copy_records.extend((target, rotation.place(target)) for rotation in rotations)
    copies = [copy for _, copy in copy_records]
    _require_valid_solids(copies, "copy")
    published, interference = _resolve_copy_interference(
        step,
        source_solids,
        copy_records,
    )
    candidate = _pack(published)
    applied: dict[str, JsonValue] = {
        "translations_xyz_mm": [list(item) for item in translations],
        "rotation_copies": [rotation.record() for rotation in rotations],
        "source_target_count": len(targets),
        "created_copy_count": len(copies),
        "attachment_policy": "preserve_source_contact",
        **interference,
    }
    return _result(
        candidate,
        step,
        applied,
        expected_solids=len(published),
    )


def _resolve_copy_interference(
    step: EditStep,
    source_solids: list[cq.Shape],
    copy_records: list[tuple[cq.Shape, cq.Shape]],
) -> tuple[list[cq.Shape], dict[str, JsonValue]]:
    """Publish the copied solids, relieving or refusing interference."""

    if _bool(step.parameters.get("allow_overlap", False), "allow_overlap"):
        return [
            *source_solids,
            *(copy for _, copy in copy_records),
        ], {"interference_policy": "allowed_by_step"}
    try:
        resolution = resolve_copy_interference(source_solids, copy_records)
    except CopyPlacementError as exc:
        raise CatalogExecutionError(str(exc)) from exc
    return resolution.solids, resolution.evidence()


#: The ``pattern_kind`` vocabulary :func:`execute_generic_pattern` implements.
#: The catalog contract for ``pattern`` is checked against this tuple together
#: with the typed grid pattern, so a kind advertised to the planner cannot drift
#: away from the ones an executor can actually run.
GENERIC_PATTERN_KINDS: tuple[str, ...] = (
    "linear",
    "circular",
    "rotational_symmetry",
)


def _with_applied(
    execution: CatalogExecution,
    extra: dict[str, JsonValue],
) -> CatalogExecution:
    """Return ``execution`` with more applied parameters on its evidence.

    A pattern lowered onto the copy executor must still record the pattern
    parameters it was planned with, because certification reads every required
    parameter back out of the applied record.
    """

    step_result = execution.step_result.model_copy(
        update={
            "applied_parameters": {**execution.step_result.applied_parameters, **extra}
        }
    )
    return CatalogExecution(
        execution.candidate,
        step_result,
        execution.expected_solids,
    )


def execute_generic_pattern(root: cq.Shape, step: EditStep) -> CatalogExecution:
    """Execute linear, circular, or symmetry-solved solid patterns as copies."""

    kind = _string(step.parameters.get("pattern_kind"), "pattern_kind")
    if kind not in GENERIC_PATTERN_KINDS:
        raise CatalogExecutionError(
            f"Generic pattern does not support pattern_kind={kind!r}."
        )
    copy_count = _positive_int(step.parameters.get("copy_count"), "copy_count")
    translations: list[Vector3] = []
    if kind == "linear":
        pitch = _vector(step.parameters.get("step_xyz_mm"), "step_xyz_mm")
        translations = [
            (pitch[0] * index, pitch[1] * index, pitch[2] * index)
            for index in range(1, copy_count + 1)
        ]
        parameters = dict(step.parameters)
        parameters["translations_xyz_mm"] = [list(item) for item in translations]
        copied = step.model_copy(update={"parameters": parameters})
        execution = execute_generic_copy(root, copied)
        return _with_applied(
            execution,
            {
                "pattern_kind": "linear",
                "copy_count": copy_count,
                "step_xyz_mm": list(pitch),
            },
        )
    if kind == "rotational_symmetry":
        return _rotational_symmetry_pattern(root, step, copy_count)
    source_solids, targets = _target_solids(root, step.target_handles)
    start = _vector(step.parameters.get("axis_start_xyz_mm"), "axis_start_xyz_mm")
    direction = _unit_vector(
        step.parameters.get("axis_direction_xyz"),
        "axis_direction_xyz",
    )
    total_angle = _number(
        step.parameters.get("total_angle_deg", 360.0),
        "total_angle_deg",
    )
    end: Vector3 = (
        start[0] + direction[0],
        start[1] + direction[1],
        start[2] + direction[2],
    )
    copies = [
        target.rotate(start, end, total_angle * index / (copy_count + 1))
        for target in targets
        for index in range(1, copy_count + 1)
    ]
    _require_valid_solids(copies, "circular pattern")
    if not _bool(step.parameters.get("allow_overlap", False), "allow_overlap"):
        _reject_material_overlap(root, copies)
    candidate = _pack([*source_solids, *copies])
    applied = {
        "pattern_kind": "circular",
        "copy_count": copy_count,
        "axis_start_xyz_mm": list(start),
        "axis_direction_xyz": list(direction),
        "total_angle_deg": total_angle,
        "created_copy_count": len(copies),
    }
    return _result(
        candidate,
        step,
        applied,
        expected_solids=len(source_solids) + len(copies),
    )


def _rotational_symmetry_pattern(
    root: cq.Shape,
    step: EditStep,
    copy_count: int,
) -> CatalogExecution:
    """Add copies of a repeated feature where rotational symmetry wants them.

    The target handles name the instances that already exist; the solver reads
    their angular positions about the part's dominant rotation axis and returns
    the angles that subdivide the widest gap between them.  ``axial_offset_mm``
    is a declared, not solved, shift along that axis for stacked features.
    """

    source_solids, _ = _target_solids(root, step.target_handles)
    placement = solve_rotational_symmetry_placement(
        root,
        step.target_handles,
        additional_count=copy_count,
        axis_direction_xyz=_optional_vector(step.parameters, "axis_direction_xyz"),
        axis_point_xyz_mm=_optional_vector(step.parameters, "axis_start_xyz_mm"),
    )
    if isinstance(placement, FeatureConstructionRefusal):
        raise CatalogExecutionError(placement.describe())
    by_handle = {
        handle: solid for handle, _, solid in _shape_records("solid", source_solids)
    }
    donor = by_handle[placement.donor_handle]
    axis_point = placement.axis.point_xyz_mm
    axis_end = tuple(
        axis_point[index] + placement.axis.direction_xyz[index] for index in range(3)
    )
    offset = _signed_number(step.parameters.get("axial_offset_mm", 0.0))
    shift = tuple(component * offset for component in placement.axis.direction_xyz)
    copies = [
        donor.rotate(axis_point, axis_end, angle).translate(shift)
        for angle in placement.donor_rotation_angles_deg
    ]
    _require_valid_solids(copies, "rotational symmetry pattern")
    published, interference = _resolve_copy_interference(
        step,
        source_solids,
        [(donor, copy) for copy in copies],
    )
    applied: dict[str, JsonValue] = {
        **placement.evidence(),
        "pattern_kind": "rotational_symmetry",
        "copy_count": copy_count,
        "created_copy_count": len(copies),
        "axial_offset_mm": offset,
        **interference,
    }
    return _result(
        _pack(published),
        step,
        applied,
        expected_solids=len(published),
    )


def _optional_vector(
    parameters: Mapping[str, JsonValue],
    name: str,
) -> Vector3 | None:
    """Read an optional declared vector parameter without inventing a default."""

    value = parameters.get(name)
    return None if value is None else _vector(value, name)


def _chamfer(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    distance = _positive(step.parameters.get("distance_mm"), "distance_mm")
    distance2_raw = step.parameters.get("distance2_mm")
    distance2 = (
        _positive(distance2_raw, "distance2_mm") if distance2_raw is not None else None
    )
    edge_records = _shape_records("edge", list(root.Edges()))
    by_handle = {handle: edge for handle, _, edge in edge_records}
    try:
        edges = [by_handle[handle] for handle in step.target_handles]
    except KeyError as exc:
        raise CatalogExecutionError(f"Unknown chamfer edge {exc.args[0]!r}.") from exc
    source_solids = _solids(root)
    owners = [
        index
        for index, solid in enumerate(source_solids)
        if any(_contains(solid.Edges(), edge) for edge in edges)
    ]
    owners = sorted(set(owners))
    if len(owners) != 1:
        raise CatalogExecutionError(
            "Chamfer targets must share exactly one owner solid."
        )
    owner_index = owners[0]
    owner = cast(cq.Solid, source_solids[owner_index])
    try:
        edited = owner.chamfer(distance, distance2, edges)
    except Exception as exc:  # noqa: BLE001 - kernel error becomes trace evidence
        raise CatalogExecutionError(f"Chamfer kernel failure: {exc}") from exc
    _require_single_valid(edited, "chamfer")
    rebuilt = list(source_solids)
    rebuilt[owner_index] = edited
    applied: dict[str, JsonValue] = {
        "distance_mm": distance,
        "edge_count": len(edges),
    }
    if distance2 is not None:
        applied["distance2_mm"] = distance2
    return _result(_pack(rebuilt), step, applied, expected_solids=len(source_solids))


def _create_primitive(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    spec = _object(step.parameters.get("primitive"), "primitive")
    created = _make_primitive(spec)
    solids = _solids(created)
    _require_valid_solids(solids, "primitive")
    if not _bool(step.parameters.get("allow_overlap", False), "allow_overlap"):
        _reject_material_overlap(root, solids)
    source_solids = _solids(root)
    candidate = _pack([*source_solids, *solids])
    applied: dict[str, JsonValue] = {
        "primitive": spec,
        "created_solid_count": len(solids),
        "created_volume_mm3": round(sum(float(item.Volume()) for item in solids), 6),
    }
    return _result(
        candidate,
        step,
        applied,
        expected_solids=len(source_solids) + len(solids),
    )


def _extrude_profile(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    if len(step.target_handles) != 1:
        raise CatalogExecutionError("Profile extrusion requires exactly one host face.")
    face, owner_index = _face_and_owner(root, step.target_handles[0])
    depth = _positive(step.parameters.get("depth_mm"), "depth_mm")
    mode = _string(step.parameters.get("mode"), "mode")
    if mode not in {"add", "cut", "separate"}:
        raise CatalogExecutionError(
            "Profile extrusion mode must be add, cut, or separate."
        )
    extent_policy = _string(
        step.parameters.get("extent_policy", "blind"),
        "extent_policy",
    )
    if extent_policy not in {"blind", "through_host", "through_all"}:
        raise CatalogExecutionError(
            "extent_policy must be blind, through_host, or through_all."
        )
    affected_owner_scope = _string(
        step.parameters.get("affected_owner_scope", "host"),
        "affected_owner_scope",
    )
    if affected_owner_scope not in {"host", "intersecting"}:
        raise CatalogExecutionError(
            "affected_owner_scope must be host or intersecting."
        )
    if extent_policy != "blind" and mode != "cut":
        raise CatalogExecutionError(
            "through_host and through_all extents are only valid for profile cuts."
        )
    if extent_policy == "through_all" and affected_owner_scope != "intersecting":
        raise CatalogExecutionError(
            "through_all profile cuts require affected_owner_scope=intersecting."
        )
    origin, normal, x_dir, y_dir, anchor_kind = _face_frame(face, step.parameters)
    positive = _profile_prism(step.parameters, origin, x_dir, normal, depth)
    negative = _profile_prism(
        step.parameters,
        origin,
        x_dir,
        (-normal[0], -normal[1], -normal[2]),
        depth,
    )
    source_solids = _solids(root)
    owner = source_solids[owner_index]
    solid_records = _shape_records("solid", source_solids)
    overlap_positive = float(owner.intersect(positive).Volume())
    overlap_negative = float(owner.intersect(negative).Volume())
    affected_indices: list[int]
    residual_volume = 0.0
    if mode == "cut":
        tool = positive if overlap_positive >= overlap_negative else negative
        intersections = [
            float(solid.intersect(tool).Volume()) for solid in source_solids
        ]
        affected_indices = (
            [index for index, overlap in enumerate(intersections) if overlap > 1e-8]
            if affected_owner_scope == "intersecting"
            else [owner_index]
        )
        if owner_index not in affected_indices:
            raise CatalogExecutionError(
                "Profile cut does not intersect its selected host solid."
            )
        tool_intersection = sum(intersections[index] for index in affected_indices)
        if tool_intersection <= 1e-8:
            raise CatalogExecutionError(
                "Profile cut has zero intersection with the selected host solid."
            )
        rebuilt = list(source_solids)
        volume_delta = 0.0
        for index in affected_indices:
            edited = source_solids[index].cut(tool)
            _require_single_valid(edited, "profile cut")
            delta = float(edited.Volume()) - float(source_solids[index].Volume())
            if delta >= -1e-8:
                raise CatalogExecutionError("Profile cut removed no material.")
            rebuilt[index] = edited
            volume_delta += delta
            residual_volume += float(edited.intersect(tool).Volume())
        if volume_delta >= -1e-8:
            raise CatalogExecutionError("Profile cut removed no material.")
        candidate = _pack(rebuilt)
        expected = len(source_solids)
    elif mode == "add":
        tool = positive if overlap_positive <= overlap_negative else negative
        tool_intersection = min(overlap_positive, overlap_negative)
        collateral = [
            float(solid.intersect(tool).Volume())
            for index, solid in enumerate(source_solids)
            if index != owner_index
        ]
        if any(overlap > 1e-6 for overlap in collateral):
            raise CatalogExecutionError(
                "Profile addition intersects a non-host source solid."
            )
        edited = owner.fuse(tool)
        volume_delta = float(edited.Volume()) - float(owner.Volume())
        if volume_delta <= 1e-8:
            raise CatalogExecutionError("Profile addition added no material.")
        _require_single_valid(edited, "profile addition")
        rebuilt = list(source_solids)
        rebuilt[owner_index] = edited
        candidate = _pack(rebuilt)
        expected = len(source_solids)
        affected_indices = [owner_index]
    else:
        if affected_owner_scope != "host":
            raise CatalogExecutionError(
                "Separate profile extrusion does not accept intersecting owner scope."
            )
        tool = positive if overlap_positive <= overlap_negative else negative
        tool_intersection = min(overlap_positive, overlap_negative)
        if float(root.intersect(tool).Volume()) > 1e-5:
            raise CatalogExecutionError(
                "Separate profile extrusion overlaps the source."
            )
        candidate = _pack([*source_solids, tool])
        volume_delta = float(tool.Volume())
        expected = len(source_solids) + 1
        affected_indices = []
    applied: dict[str, JsonValue] = {
        "profile_kind": _string(step.parameters.get("profile_kind"), "profile_kind"),
        "mode": mode,
        "depth_mm": depth,
        "extent_policy": extent_policy,
        "affected_owner_scope": affected_owner_scope,
        "affected_owner_handles": [
            solid_records[index][0] for index in affected_indices
        ],
        "affected_owner_count": len(affected_indices),
        "host_surface_type": face.geomType(),
        "anchor_kind": anchor_kind,
        "origin_xyz_mm": list(origin),
        "normal_xyz": list(normal),
        "x_direction_xyz": list(x_dir),
        "y_direction_xyz": list(y_dir),
        "tool_intersection_volume_mm3": round(tool_intersection, 6),
        "operation_volume_delta_mm3": round(volume_delta, 6),
        "post_edit_tool_residual_volume_mm3": round(residual_volume, 9),
        "connected_host_solid": mode != "separate",
    }
    for name in required_parameters_for(step.operation, step.parameters):
        if name not in applied:
            applied[name] = step.parameters[name]
    return _result(candidate, step, applied, expected_solids=expected)


def _boolean(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    source_solids, targets = _target_solids(root, step.target_handles)
    if (
        step.operation in {Operation.BOOLEAN_ADD, Operation.BOOLEAN_INTERSECT}
        and len(targets) != 1
    ):
        raise CatalogExecutionError(
            f"{step.operation.value} requires exactly one target solid."
        )
    raw_tool_handles = step.parameters.get("tool_solid_handles")
    tool_indices: set[int] = set()
    tool_spec: dict[str, JsonValue] | None = None
    if raw_tool_handles is not None:
        if step.operation != Operation.BOOLEAN_ADD:
            raise CatalogExecutionError(
                "Existing step-output tools currently support boolean_add only."
            )
        if not isinstance(raw_tool_handles, list) or not raw_tool_handles:
            raise CatalogExecutionError(
                "tool_solid_handles must be a non-empty handle list."
            )
        records = _shape_records("solid", source_solids)
        by_handle = {handle: solid for handle, _, solid in records}
        try:
            tools = [by_handle[str(handle)] for handle in raw_tool_handles]
        except KeyError as exc:
            raise CatalogExecutionError(
                f"Unknown step-output tool solid {exc.args[0]!r}."
            ) from exc
        tool_indices = {_shape_index(source_solids, tool) for tool in tools}
    else:
        tool_spec = _object(step.parameters.get("tool"), "tool")
        tools = [_make_primitive(tool_spec)]
    target_indices = [_shape_index(source_solids, target) for target in targets]
    if tool_indices.intersection(target_indices):
        raise CatalogExecutionError("A boolean target cannot also be its own tool.")
    replacements: dict[int, cq.Shape] = {}
    removed_indices: set[int] = set()
    deltas: list[float] = []
    tangent_embed_mm = 0.0
    connectivity_lip_mm = 0.0
    for index, target in zip(target_indices, targets, strict=True):
        if step.operation == Operation.BOOLEAN_CUT:
            edited = target.cut(*tools)
            if len(edited.Solids()) != 1 and tool_spec is not None:
                repaired = _tangent_cut_repair(tool_spec)
                if repaired is not None:
                    repaired_tool, lip_mm = repaired
                    repaired_candidate = target.cut(repaired_tool)
                    if (
                        repaired_candidate.isValid()
                        and len(repaired_candidate.Solids()) == 1
                    ):
                        edited = repaired_candidate
                        connectivity_lip_mm = max(connectivity_lip_mm, lip_mm)
        elif step.operation == Operation.BOOLEAN_ADD:
            edited = target.fuse(*tools)
            if len(edited.Solids()) != 1 and tool_spec is not None:
                repaired = _tangent_add_repair(target, tool_spec)
                if repaired is not None:
                    repaired_tool, embed_mm = repaired
                    repaired_candidate = target.fuse(repaired_tool)
                    if (
                        repaired_candidate.isValid()
                        and len(repaired_candidate.Solids()) == 1
                    ):
                        edited = repaired_candidate
                        tangent_embed_mm = max(tangent_embed_mm, embed_mm)
        else:
            edited = target.intersect(*tools)
        if not edited.isValid() or not edited.Solids():
            raise CatalogExecutionError(
                f"{step.operation.value} returned empty or invalid geometry."
            )
        delta = float(edited.Volume()) - float(target.Volume())
        if step.operation == Operation.BOOLEAN_CUT and delta >= -1e-8:
            raise CatalogExecutionError("Boolean cut removed no material.")
        if (
            step.operation == Operation.BOOLEAN_CUT
            and len(edited.Solids()) != 1
            and step.parameters.get("allow_split") is not True
        ):
            raise CatalogExecutionError(
                "Boolean cut disconnected its target; declare allow_split=true "
                "only when separate output solids are intended."
            )
        if step.operation == Operation.BOOLEAN_ADD and delta <= 1e-8:
            raise CatalogExecutionError("Boolean add added no material.")
        if step.operation == Operation.BOOLEAN_ADD and len(edited.Solids()) != 1:
            raise CatalogExecutionError(disconnected_fuse_reason(target, tools, edited))
        replacements[index] = edited
        removed_indices.add(index)
        deltas.append(delta)
    rebuilt: list[cq.Shape] = []
    for index, solid in enumerate(source_solids):
        if index in tool_indices:
            continue
        replacement = replacements.get(index)
        if replacement is None:
            rebuilt.append(solid)
        else:
            rebuilt.extend(replacement.Solids())
    candidate = _pack(rebuilt)
    applied: dict[str, JsonValue] = {
        "target_count": len(targets),
        "operation_volume_delta_mm3": round(sum(deltas), 6),
    }
    if raw_tool_handles is None:
        applied["tool"] = _object(step.parameters.get("tool"), "tool")
    else:
        applied["tool_solid_handles"] = [str(item) for item in raw_tool_handles]
        source_step = step.parameters.get("tool_solids_from_step_id")
        if isinstance(source_step, str):
            applied["tool_source_step_id"] = source_step
    if tangent_embed_mm > 0.0:
        applied["tangent_embed_mm"] = tangent_embed_mm
    if connectivity_lip_mm > 0.0:
        applied["connectivity_lip_mm"] = connectivity_lip_mm
    return _result(
        candidate,
        step,
        applied,
        expected_solids=len(rebuilt),
    )


def _tangent_add_repair(
    target: cq.Shape,
    spec: dict[str, JsonValue],
) -> tuple[cq.Shape, float] | None:
    """Parse a box tool and hand it to the bounded tangent-embed repair."""

    if spec.get("kind") != "box":
        return None
    return embedded_tangent_box(
        target,
        _vector(spec.get("min_xyz_mm"), "primitive.min_xyz_mm"),
        _positive_vector(spec.get("size_xyz_mm"), "primitive.size_xyz_mm"),
    )


def _tangent_cut_repair(
    spec: dict[str, JsonValue],
) -> tuple[cq.Shape, float] | None:
    """Parse a box tool and hand it to the bounded connectivity-lip repair."""

    if spec.get("kind") != "box":
        return None
    return shrunken_tangent_cut_box(
        _vector(spec.get("min_xyz_mm"), "primitive.min_xyz_mm"),
        _positive_vector(spec.get("size_xyz_mm"), "primitive.size_xyz_mm"),
    )


def _offset_face(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    distance = _number(step.parameters.get("distance_mm"), "distance_mm")
    if math.isclose(distance, 0.0, abs_tol=1e-12):
        raise CatalogExecutionError("Face offset distance must be non-zero.")
    source_solids = _solids(root)
    face_records = _shape_records("face", list(root.Faces()))
    face_by_handle = {handle: face for handle, _, face in face_records}
    tools_by_owner: dict[int, list[cq.Shape]] = {}
    for handle in step.target_handles:
        face = face_by_handle.get(handle)
        if face is None:
            raise CatalogExecutionError(f"Unknown offset face {handle!r}.")
        if face.geomType() != "PLANE":
            raise CatalogExecutionError("Face offset currently requires planar faces.")
        owner_index = _owner_index(source_solids, face)
        normal = _unit_tuple(face.normalAt())
        direction = normal if distance > 0.0 else (-normal[0], -normal[1], -normal[2])
        tool = cq.Solid.extrudeLinear(
            face.outerWire(),
            list(face.innerWires()),
            cq.Vector(*(item * abs(distance) for item in direction)),
        )
        tools_by_owner.setdefault(owner_index, []).append(tool)
    rebuilt = list(source_solids)
    deltas: list[float] = []
    for owner_index, tools in tools_by_owner.items():
        owner = rebuilt[owner_index]
        edited = owner.fuse(*tools) if distance > 0.0 else owner.cut(*tools)
        _require_single_valid(edited, "face offset")
        delta = float(edited.Volume()) - float(owner.Volume())
        if distance > 0.0 and delta <= 1e-8:
            raise CatalogExecutionError("Positive face offset added no material.")
        if distance < 0.0 and delta >= -1e-8:
            raise CatalogExecutionError("Negative face offset removed no material.")
        deltas.append(delta)
        rebuilt[owner_index] = edited
    applied: dict[str, JsonValue] = {
        "distance_mm": distance,
        "face_count": len(step.target_handles),
        "operation_volume_delta_mm3": round(sum(deltas), 6),
    }
    return _result(
        _pack(rebuilt),
        step,
        applied,
        expected_solids=len(source_solids),
    )


def _trim_component_end(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    distance = _positive(step.parameters.get("distance_mm"), "distance_mm")
    if len(step.target_handles) != 1:
        raise CatalogExecutionError("Component-end trim requires one terminal face.")
    source_solids = _solids(root)
    face, owner_index = _face_and_owner(root, step.target_handles[0])
    if face.geomType() != "PLANE":
        raise CatalogExecutionError("Component-end trim requires a planar terminal.")
    owner = source_solids[owner_index]
    normal = _unit_tuple(face.normalAt())
    center = _center(face)
    projections = [_dot(_center(vertex), normal) for vertex in owner.Vertices()]
    if not projections:
        raise CatalogExecutionError("Component-end trim owner has no vertices.")
    face_projection = _dot(center, normal)
    lower = min(projections)
    upper = max(projections)
    tolerance = max(1e-5, (upper - lower) * 1e-7)
    if math.isclose(face_projection, upper, abs_tol=tolerance):
        outward = normal
    elif math.isclose(face_projection, lower, abs_tol=tolerance):
        outward = (-normal[0], -normal[1], -normal[2])
    else:
        raise CatalogExecutionError(
            "Selected trim face is not an owner support-plane extremum."
        )
    old_extent = max(_dot(_center(vertex), outward) for vertex in owner.Vertices())
    trim_origin = cast(
        tuple[float, float, float],
        tuple(
            coordinate - distance * direction
            for coordinate, direction in zip(center, outward, strict=True)
        ),
    )
    box = owner.BoundingBox()
    diagonal = math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2)
    span = max(1.0, 2.0 * diagonal + distance)
    plane = cq.Plane(origin=trim_origin, normal=outward)
    tool = cast(
        cq.Shape,
        cq.Workplane(plane)
        .rect(2.0 * span, 2.0 * span)
        .extrude(span, combine=False)
        .val(),
    )
    edited = owner.cut(tool)
    _require_single_valid(edited, "component-end trim")
    new_extent = max(_dot(_center(vertex), outward) for vertex in edited.Vertices())
    observed = old_extent - new_extent
    if not math.isclose(observed, distance, abs_tol=max(1e-5, distance * 1e-6)):
        raise CatalogExecutionError(
            "Component-end trim did not reduce the owner extent by the requested distance."
        )
    rebuilt = list(source_solids)
    rebuilt[owner_index] = edited
    applied: dict[str, JsonValue] = {
        "distance_mm": distance,
        "owner_index": owner_index,
        "outward_normal_xyz": list(outward),
        "source_terminal_projection_mm": round(old_extent, 9),
        "output_terminal_projection_mm": round(new_extent, 9),
        "observed_extent_reduction_mm": round(observed, 9),
        "operation_volume_delta_mm3": round(
            float(edited.Volume()) - float(owner.Volume()),
            6,
        ),
    }
    return _result(
        _pack(rebuilt),
        step,
        applied,
        expected_solids=len(source_solids),
    )


def _transform(
    root: cq.Shape,
    step: EditStep,
    task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    source_solids, targets = _target_solids(root, step.target_handles)
    target_indices = [_shape_index(source_solids, target) for target in targets]
    transformed: list[cq.Shape] = []
    applied: dict[str, JsonValue]
    if step.operation == Operation.TRANSLATE:
        vector = _vector(
            step.parameters.get("translation_xyz_mm"),
            "translation_xyz_mm",
        )
        transformed = [target.translate(vector) for target in targets]
        applied = {"translation_xyz_mm": list(vector)}
    elif step.operation == Operation.ROTATE:
        start = _vector(
            step.parameters.get("axis_start_xyz_mm"),
            "axis_start_xyz_mm",
        )
        direction = _unit_vector(
            step.parameters.get("axis_direction_xyz"),
            "axis_direction_xyz",
        )
        angle = _number(step.parameters.get("angle_deg"), "angle_deg")
        end: Vector3 = (
            start[0] + direction[0],
            start[1] + direction[1],
            start[2] + direction[2],
        )
        transformed = [target.rotate(start, end, angle) for target in targets]
        applied = {
            "axis_start_xyz_mm": list(start),
            "axis_direction_xyz": list(direction),
            "angle_deg": angle,
        }
    elif step.operation == Operation.SCALE:
        factor = _positive(step.parameters.get("factor"), "factor")
        explicit_origin = step.parameters.get("origin_xyz_mm")
        origins = (
            [_vector(explicit_origin, "origin_xyz_mm")] * len(targets)
            if explicit_origin is not None
            else [_center(target) for target in targets]
        )
        for target, origin in zip(targets, origins, strict=True):
            scaled = target.scale(factor)
            correction: Vector3 = (
                (1.0 - factor) * origin[0],
                (1.0 - factor) * origin[1],
                (1.0 - factor) * origin[2],
            )
            transformed.append(scaled.translate(correction))
        applied = {
            "factor": factor,
            "origin_xyz_mm": (
                list(origins[0])
                if explicit_origin is not None
                else "each_target_center"
            ),
        }
    else:
        plane = _string(step.parameters.get("plane"), "plane").upper()
        if plane not in {"XY", "XZ", "YZ"}:
            raise CatalogExecutionError("Mirror plane must be XY, XZ, or YZ.")
        explicit_base = step.parameters.get("base_point_xyz_mm")
        resolution = (
            _resolve_mirror_base_point(targets, plane, task)
            if explicit_base is None
            else None
        )
        resolved_base = _usable_symmetry_base_point(resolution)
        if explicit_base is not None:
            requested_base: JsonValue = explicit_base
        elif resolved_base is not None:
            requested_base = list(resolved_base)
        else:
            requested_base = [0.0, 0.0, 0.0]
        base = _vector(requested_base, "base_point_xyz_mm")
        mirrored = [target.mirror(plane, base) for target in targets]
        keep = _bool(step.parameters.get("keep_original", False), "keep_original")
        fuse = _bool(
            step.parameters.get("fuse_with_original", False),
            "fuse_with_original",
        )
        if fuse and not keep:
            raise CatalogExecutionError(
                "fuse_with_original requires keep_original=true."
            )
        if fuse:
            transformed = [
                target.fuse(mirror)
                for target, mirror in zip(targets, mirrored, strict=True)
            ]
        else:
            transformed = mirrored
        if keep and not fuse:
            _require_valid_solids(mirrored, "mirror")
            candidate = _pack([*source_solids, *mirrored])
            applied = {
                "plane": plane,
                "base_point_xyz_mm": list(base),
                "keep_original": True,
                "fuse_with_original": False,
                "created_copy_count": len(mirrored),
                **_symmetry_plane_evidence(resolution, resolved_base is not None),
            }
            return _result(
                candidate,
                step,
                applied,
                expected_solids=len(source_solids) + len(mirrored),
            )
        applied = {
            "plane": plane,
            "base_point_xyz_mm": list(base),
            "keep_original": keep,
            "fuse_with_original": fuse,
            **_symmetry_plane_evidence(resolution, resolved_base is not None),
        }
    _require_valid_solids(transformed, step.operation.value)
    rebuilt = list(source_solids)
    for index, shape in zip(target_indices, transformed, strict=True):
        rebuilt[index] = shape
    return _result(
        _pack(rebuilt),
        step,
        applied,
        expected_solids=len(source_solids),
    )


def _resolve_mirror_base_point(
    targets: list[cq.Shape],
    plane: str,
    task: EditTask | None,
) -> ResolvedSymmetryPlane | None:
    """Recover the named datum plane's offset when the planner omitted one.

    Fires only when ``base_point_xyz_mm`` is absent from the step parameters.
    An explicit planner or user value always wins, and a ``None`` result leaves
    the historical world-origin default in place, so the resolver can add an
    assumption but never silently replace a declared one.

    The resolver measures the geometry actually being mirrored -- the selected
    targets, not the whole root -- because that is the body the requested
    symmetry applies to.
    """

    try:
        shape = _pack(list(targets))
    except CatalogExecutionError:
        return None
    return resolve_symmetry_plane(
        shape,
        plane,
        intent=symmetry_intent_from_request(task.instruction if task else ""),
    )


def _usable_symmetry_base_point(
    resolution: ResolvedSymmetryPlane | None,
) -> Vector3 | None:
    """Decline a resolved plane that would make the mirror a geometric no-op.

    A plane at unity overlap already reflects the solid onto itself, so
    substituting it would replace a real edit with a coincident duplicate.  That
    is a silent substitution in the harmful direction, so the historical
    world-origin default stands and the declined resolution is still recorded.
    """

    if resolution is None or resolution.overlap_fraction >= UNITY_OVERLAP_FRACTION:
        return None
    return resolution.base_point_xyz_mm


def _symmetry_plane_evidence(
    resolution: ResolvedSymmetryPlane | None,
    applied: bool,
) -> dict[str, JsonValue]:
    """Record the whole resolution so the substituted base point is auditable."""

    if resolution is None:
        return {}
    return {
        "symmetry_plane_resolution": cast(
            JsonValue,
            resolution.model_dump(mode="json"),
        ),
        "symmetry_plane_resolution_applied": applied,
    }


def _delete(
    root: cq.Shape,
    step: EditStep,
    _task: EditTask | None,
    _output_dir: Path,
) -> CatalogExecution:
    source_solids, targets = _target_solids(root, step.target_handles)
    removed = {_shape_index(source_solids, target) for target in targets}
    remaining = [
        solid for index, solid in enumerate(source_solids) if index not in removed
    ]
    if not remaining:
        raise CatalogExecutionError("Delete would remove every source solid.")
    applied: dict[str, JsonValue] = {
        "removed_solid_count": len(removed),
        "remaining_solid_count": len(remaining),
    }
    return _result(
        _pack(remaining),
        step,
        applied,
        expected_solids=len(remaining),
    )


def _python_fallback(
    root: cq.Shape,
    step: EditStep,
    task: EditTask | None,
    output_dir: Path,
) -> CatalogExecution:
    if task is None or task.metadata.get("allow_python_fallback") is not True:
        raise CatalogExecutionError(
            "Python fallback is disabled; set task.metadata.allow_python_fallback=true."
        )
    code = _string(step.parameters.get("code"), "code")
    _validate_fallback_ast(code)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = output_dir / "fallback_input.step"
    candidate_path = output_dir / "fallback_output.step"
    script_path = output_dir / "fallback_generated.py"
    cq.exporters.export(root, str(source_path))
    wrapper = (
        "import cadquery as cq\n"
        f"source_path = {str(source_path)!r}\n"
        f"output_path = {str(candidate_path)!r}\n" + code + "\n"
        "if isinstance(result, cq.Workplane):\n"
        "    result = result.val()\n"
        "if not isinstance(result, cq.Shape):\n"
        "    raise TypeError('fallback must assign result to a CadQuery Shape')\n"
        "cq.exporters.export(result, output_path)\n"
    )
    script_path.write_text(wrapper, encoding="utf-8")
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
    }
    try:
        completed = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=output_dir,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CatalogExecutionError("Python fallback exceeded 60 seconds.") from exc
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout)[-2000:]
        raise CatalogExecutionError(f"Python fallback failed: {message}")
    if not candidate_path.is_file():
        raise CatalogExecutionError("Python fallback produced no STEP output.")
    imported = cq.importers.importStep(str(candidate_path)).val()
    if not isinstance(imported, cq.Shape) or not imported.isValid():
        raise CatalogExecutionError("Python fallback output is not a valid B-rep.")
    output_count = len(imported.Solids())
    applied: dict[str, JsonValue] = {
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "timeout_seconds": 60,
        "output_solid_count": output_count,
    }
    return _result(imported, step, applied, expected_solids=output_count)


def _validate_fallback_ast(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise CatalogExecutionError(f"Python fallback syntax error: {exc}") from exc
    forbidden_names = {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "input",
        "open",
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise CatalogExecutionError(
                f"Python fallback forbids {type(node).__name__}."
            )
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            raise CatalogExecutionError(f"Python fallback forbids name {node.id!r}.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise CatalogExecutionError("Python fallback forbids dunder attributes.")
    assigned_result = any(
        isinstance(node, ast.Name)
        and node.id == "result"
        and isinstance(node.ctx, ast.Store)
        for node in ast.walk(tree)
    )
    if not assigned_result:
        raise CatalogExecutionError(
            "Python fallback must assign a variable named result."
        )


def _make_primitive(spec: dict[str, JsonValue]) -> cq.Shape:
    kind = _string(spec.get("kind"), "primitive.kind")
    if kind == "box":
        minimum = _vector(spec.get("min_xyz_mm"), "primitive.min_xyz_mm")
        size = _positive_vector(spec.get("size_xyz_mm"), "primitive.size_xyz_mm")
        return cq.Solid.makeBox(*size, cq.Vector(*minimum))
    if kind in {"cylinder", "tube"}:
        radius = _positive(spec.get("radius_mm"), "primitive.radius_mm")
        height = _positive(spec.get("height_mm"), "primitive.height_mm")
        start = _vector(
            spec.get("start_xyz_mm", [0.0, 0.0, 0.0]),
            "primitive.start_xyz_mm",
        )
        axis = _unit_vector(
            spec.get("axis_xyz", [0.0, 0.0, 1.0]),
            "primitive.axis_xyz",
        )
        outer = cq.Solid.makeCylinder(
            radius, height, cq.Vector(*start), cq.Vector(*axis)
        )
        if kind == "cylinder":
            return outer
        inner = _positive(spec.get("inner_radius_mm"), "primitive.inner_radius_mm")
        if inner >= radius:
            raise CatalogExecutionError(
                "Tube inner radius must be smaller than radius."
            )
        cutter = cq.Solid.makeCylinder(
            inner, height, cq.Vector(*start), cq.Vector(*axis)
        )
        return outer.cut(cutter)
    if kind == "profile_prism":
        origin = _vector(
            spec.get("origin_xyz_mm", [0.0, 0.0, 0.0]),
            "primitive.origin_xyz_mm",
        )
        normal = _unit_vector(
            spec.get("normal_xyz", [0.0, 0.0, 1.0]),
            "primitive.normal_xyz",
        )
        x_dir = _unit_vector(
            spec.get("x_direction_xyz", _orthogonal(normal)),
            "primitive.x_direction_xyz",
        )
        depth = _positive(spec.get("depth_mm"), "primitive.depth_mm")
        return _profile_prism(spec, origin, x_dir, normal, depth)
    raise CatalogExecutionError(f"Unsupported primitive kind {kind!r}.")


def _profile_prism(
    parameters: dict[str, JsonValue],
    origin: tuple[float, float, float],
    x_dir: tuple[float, float, float],
    normal: tuple[float, float, float],
    depth: float,
) -> cq.Shape:
    kind = _string(
        parameters.get("profile_kind", parameters.get("kind")), "profile_kind"
    )
    plane = cq.Plane(origin=origin, xDir=x_dir, normal=normal)
    workplane = cq.Workplane(plane)
    if kind == "circle":
        radius = _positive(parameters.get("radius_mm"), "radius_mm")
        value = cast(
            cq.Shape,
            workplane.circle(radius).extrude(depth, combine=False).val(),
        )
    elif kind == "ring":
        outer = _positive(parameters.get("outer_radius_mm"), "outer_radius_mm")
        inner = _positive(parameters.get("inner_radius_mm"), "inner_radius_mm")
        if inner >= outer:
            raise CatalogExecutionError(
                "Ring inner radius must be smaller than outer radius."
            )
        value = cast(
            cq.Shape,
            workplane.circle(outer).circle(inner).extrude(depth, combine=False).val(),
        )
    elif kind in {"rectangle", "rounded_rectangle"}:
        width = _positive(parameters.get("width_mm"), "width_mm")
        height = _positive(parameters.get("height_mm"), "height_mm")
        value = cast(
            cq.Shape,
            workplane.rect(width, height).extrude(depth, combine=False).val(),
        )
        if kind == "rounded_rectangle":
            radius = _positive(parameters.get("corner_radius_mm"), "corner_radius_mm")
            vertical = [
                edge
                for edge in value.Edges()
                if edge.geomType() == "LINE"
                and _parallel(_unit_tuple(edge.tangentAt()), normal)
            ]
            if len(vertical) != 4:
                raise CatalogExecutionError(
                    "Rounded rectangle did not expose four extrusion edges."
                )
            value = cast(cq.Solid, value).fillet(radius, vertical)
    elif kind == "slot":
        length = _positive(parameters.get("length_mm"), "length_mm")
        width = _positive(parameters.get("width_mm"), "width_mm")
        if length <= width:
            raise CatalogExecutionError("Slot length must exceed its width.")
        value = cast(
            cq.Shape,
            workplane.slot2D(length, width).extrude(depth, combine=False).val(),
        )
    elif kind == "polygon":
        sides = _positive_int(parameters.get("sides"), "sides")
        if sides < 3:
            raise CatalogExecutionError("Polygon requires at least three sides.")
        diameter = _positive(parameters.get("diameter_mm"), "diameter_mm")
        value = cast(
            cq.Shape,
            workplane.polygon(sides, diameter).extrude(depth, combine=False).val(),
        )
    elif kind == "text":
        text = _string(parameters.get("text"), "text")
        height = _positive(parameters.get("text_height_mm"), "text_height_mm")
        font = _string(parameters.get("font", "Arial"), "font")
        value = cast(
            cq.Shape,
            workplane.text(
                text,
                height,
                depth,
                combine=False,
                font=font,
            ).val(),
        )
    else:
        raise CatalogExecutionError(f"Unsupported profile kind {kind!r}.")
    if not isinstance(value, cq.Shape) or not value.isValid():
        raise CatalogExecutionError(f"Profile {kind!r} produced invalid geometry.")
    return value


def _face_frame(
    face: cq.Shape,
    parameters: dict[str, JsonValue],
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    str,
]:
    center = _center(face)
    center_raw = parameters.get("profile_center_xyz_mm")
    uv_fraction_raw = parameters.get("anchor_uv_fraction")
    if center_raw is not None and uv_fraction_raw is not None:
        raise CatalogExecutionError(
            "profile_center_xyz_mm cannot be combined with anchor_uv_fraction."
        )
    if center_raw is not None:
        if "offset_uv_mm" in parameters:
            raise CatalogExecutionError(
                "profile_center_xyz_mm cannot be combined with offset_uv_mm."
            )
        origin = _vector(center_raw, "profile_center_xyz_mm")
        witness = cq.Vertex.makeVertex(*origin)
        if float(face.distance(witness)) > 1e-4:
            raise CatalogExecutionError(
                "profile_center_xyz_mm must lie inside the bounded target face."
            )
        anchor_kind = "explicit_point"
    elif uv_fraction_raw is not None:
        if not isinstance(uv_fraction_raw, list) or len(uv_fraction_raw) != 2:
            raise CatalogExecutionError(
                "anchor_uv_fraction must contain two normalized values."
            )
        u_fraction = _number(uv_fraction_raw[0], "anchor_uv_fraction[0]")
        v_fraction = _number(uv_fraction_raw[1], "anchor_uv_fraction[1]")
        if not 0.0 <= u_fraction <= 1.0 or not 0.0 <= v_fraction <= 1.0:
            raise CatalogExecutionError(
                "anchor_uv_fraction values must be between zero and one."
            )
        typed_face = cast(cq.Face, face)
        u_min, u_max, v_min, v_max = typed_face.uvBounds()
        point = typed_face.positionAt(
            u_min + (u_max - u_min) * u_fraction,
            v_min + (v_max - v_min) * v_fraction,
        )
        origin = (float(point.x), float(point.y), float(point.z))
        witness = cq.Vertex.makeVertex(*origin)
        if float(face.distance(witness)) > 1e-4:
            raise CatalogExecutionError(
                "anchor_uv_fraction lies outside the bounded target face."
            )
        anchor_kind = "uv_fraction"
    else:
        if face.geomType() != "PLANE":
            raise CatalogExecutionError(
                "A non-planar host requires profile_center_xyz_mm or "
                "anchor_uv_fraction."
            )
        origin = center
        anchor_kind = "face_center"
    try:
        normal = _unit_tuple(cast(cq.Face, face).normalAt(cq.Vector(*origin)))
    except Exception as exc:  # noqa: BLE001 - malformed surface evidence
        raise CatalogExecutionError(
            "Could not derive a stable surface normal at the profile anchor."
        ) from exc
    axes_raw = parameters.get("profile_axes_global")
    if axes_raw is not None:
        if (
            not isinstance(axes_raw, list)
            or len(axes_raw) != 2
            or any(axis not in {"x", "y", "z"} for axis in axes_raw)
            or axes_raw[0] == axes_raw[1]
        ):
            raise CatalogExecutionError(
                "profile_axes_global must contain two distinct x/y/z axis names."
            )
        axes = {
            "x": (1.0, 0.0, 0.0),
            "y": (0.0, 1.0, 0.0),
            "z": (0.0, 0.0, 1.0),
        }
        x_dir = axes[str(axes_raw[0])]
        declared_y = axes[str(axes_raw[1])]
        derived_y = _unit_tuple(_cross(normal, x_dir))
        if abs(_dot(derived_y, declared_y)) < 1.0 - 1e-6:
            raise CatalogExecutionError(
                "profile_axes_global is inconsistent with the target face normal."
            )
    else:
        x_dir = _unit_vector(
            parameters.get("x_direction_xyz", _orthogonal(normal)),
            "x_direction_xyz",
        )
    if abs(_dot(x_dir, normal)) > 1e-6:
        raise CatalogExecutionError("Profile x direction must lie in the target face.")
    y_dir = _unit_tuple(_cross(normal, x_dir))
    offset = parameters.get("offset_uv_mm", [0.0, 0.0])
    if not isinstance(offset, list) or len(offset) != 2:
        raise CatalogExecutionError("offset_uv_mm must contain two numbers.")
    offset_u = _number(offset[0], "offset_uv_mm[0]")
    offset_v = _number(offset[1], "offset_uv_mm[1]")
    if face.geomType() != "PLANE" and (
        not math.isclose(offset_u, 0.0, abs_tol=1e-12)
        or not math.isclose(offset_v, 0.0, abs_tol=1e-12)
    ):
        raise CatalogExecutionError(
            "Non-planar profile placement requires a direct surface anchor; "
            "offset_uv_mm is planar-only."
        )
    origin = (
        origin[0] + offset_u * x_dir[0] + offset_v * y_dir[0],
        origin[1] + offset_u * x_dir[1] + offset_v * y_dir[1],
        origin[2] + offset_u * x_dir[2] + offset_v * y_dir[2],
    )
    if float(face.distance(cq.Vertex.makeVertex(*origin))) > 1e-4:
        raise CatalogExecutionError(
            "The resolved profile anchor lies outside the bounded target face."
        )
    return origin, normal, x_dir, y_dir, anchor_kind


def _target_solids(
    root: cq.Shape,
    handles: tuple[str, ...],
) -> tuple[list[cq.Shape], list[cq.Shape]]:
    source = _solids(root)
    records = _shape_records("solid", source)
    by_handle = {handle: solid for handle, _, solid in records}
    try:
        targets = [by_handle[handle] for handle in handles]
    except KeyError as exc:
        raise CatalogExecutionError(f"Unknown solid target {exc.args[0]!r}.") from exc
    return source, targets


def _face_and_owner(root: cq.Shape, handle: str) -> tuple[cq.Face, int]:
    faces = _shape_records("face", list(root.Faces()))
    by_handle = {item_handle: face for item_handle, _, face in faces}
    face = by_handle.get(handle)
    if face is None:
        raise CatalogExecutionError(f"Unknown face target {handle!r}.")
    typed_face = cast(cq.Face, face)
    return typed_face, _owner_index(_solids(root), typed_face)


def _owner_index(solids: list[cq.Shape], target: cq.Shape) -> int:
    owners = [
        index for index, solid in enumerate(solids) if _contains(solid.Faces(), target)
    ]
    if len(owners) != 1:
        raise CatalogExecutionError(f"Target face has {len(owners)} solid owners.")
    return owners[0]


def _shape_index(shapes: list[cq.Shape], target: cq.Shape) -> int:
    for index, shape in enumerate(shapes):
        if shape.wrapped.IsSame(target.wrapped):
            return index
    raise CatalogExecutionError("Target shape has no current owner index.")


def _contains(items: Any, target: cq.Shape) -> bool:
    return any(item.wrapped.IsSame(target.wrapped) for item in items)


def _pack(solids: list[cq.Shape]) -> cq.Shape:
    if not solids:
        raise CatalogExecutionError("An operation cannot remove every output solid.")
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _solids(shape: cq.Shape) -> list[cq.Shape]:
    """Widen CadQuery's concrete Solid list for compositional replacements."""

    return [cast(cq.Shape, solid) for solid in shape.Solids()]


def _result(
    candidate: cq.Shape,
    step: EditStep,
    applied: dict[str, JsonValue],
    *,
    expected_solids: int,
    applied_target_handles: tuple[str, ...] | None = None,
) -> CatalogExecution:
    if not candidate.isValid():
        raise CatalogExecutionError("Catalog operation produced an invalid candidate.")
    result = CapabilityEvidence(
        step_id=step.step_id,
        operation=step.operation,
        target_handles=step.target_handles,
        requested_parameters=step.parameters,
        applied_parameters=applied,
        applied_target_handles=applied_target_handles or step.target_handles,
        kernel_attempts=(KernelAttempt(parameters=applied, passed=True),),
    )
    return CatalogExecution(candidate, result, expected_solids)


def _reject_material_overlap(root: cq.Shape, additions: list[cq.Shape]) -> None:
    for addition in additions:
        overlap = float(root.intersect(addition).Volume())
        if overlap > 1e-6:
            raise CatalogExecutionError(
                f"New separate solid overlaps source by {overlap:.6f} mm3."
            )


def _reject_copy_overlap(
    source_solids: list[cq.Shape],
    copies: list[tuple[cq.Shape, cq.Shape]],
) -> None:
    """Raise unless every copy's interference is bounded or relievable."""

    try:
        resolve_copy_interference(source_solids, copies)
    except CopyPlacementError as exc:
        raise CatalogExecutionError(str(exc)) from exc


def _require_single_valid(shape: cq.Shape, label: str) -> None:
    if not shape.isValid() or len(shape.Solids()) != 1:
        raise CatalogExecutionError(f"{label} is invalid or disconnected.")


def _require_valid_solids(shapes: list[cq.Shape], label: str) -> None:
    if not shapes or any(not shape.isValid() for shape in shapes):
        raise CatalogExecutionError(f"{label} produced invalid or empty solids.")


def _object(value: JsonValue | None, name: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise CatalogExecutionError(f"Parameter {name!r} must be an object.")
    return value


def _string(value: JsonValue | None, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise CatalogExecutionError(f"Parameter {name!r} must be a non-empty string.")
    return value


def _bool(value: JsonValue | None, name: str) -> bool:
    if not isinstance(value, bool):
        raise CatalogExecutionError(f"Parameter {name!r} must be boolean.")
    return value


def _number(value: JsonValue | None, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CatalogExecutionError(f"Parameter {name!r} must be numeric.")
    number = float(value)
    if not math.isfinite(number):
        raise CatalogExecutionError(f"Parameter {name!r} must be finite.")
    return number


def _signed_number(value: JsonValue | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def _positive(value: JsonValue | None, name: str) -> float:
    number = _number(value, name)
    if number <= 0.0:
        raise CatalogExecutionError(f"Parameter {name!r} must be positive.")
    return number


def _positive_int(value: JsonValue | None, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CatalogExecutionError(f"Parameter {name!r} must be a positive integer.")
    return value


def _vector(value: JsonValue | None, name: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise CatalogExecutionError(f"Parameter {name!r} must contain three numbers.")
    values = tuple(_number(item, name) for item in value)
    return (values[0], values[1], values[2])


def _positive_vector(
    value: JsonValue | None,
    name: str,
) -> tuple[float, float, float]:
    vector = _vector(value, name)
    if any(item <= 0.0 for item in vector):
        raise CatalogExecutionError(f"Parameter {name!r} must contain positive values.")
    return vector


def _unit_vector(value: JsonValue | None, name: str) -> tuple[float, float, float]:
    return _unit_tuple(_vector(value, name))


def _unit_tuple(value: Any) -> tuple[float, float, float]:
    if hasattr(value, "x"):
        vector = (float(value.x), float(value.y), float(value.z))
    else:
        vector = (float(value[0]), float(value[1]), float(value[2]))
    length = math.sqrt(_dot(vector, vector))
    if length <= 1e-12:
        raise CatalogExecutionError("Direction vector must be non-zero.")
    return (vector[0] / length, vector[1] / length, vector[2] / length)


def _center(shape: cq.Shape) -> tuple[float, float, float]:
    center = shape.Center()
    return (float(center.x), float(center.y), float(center.z))


def _orthogonal(normal: tuple[float, float, float]) -> list[float]:
    reference = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
    return list(_unit_tuple(_cross(reference, normal)))


def _parallel(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> bool:
    return abs(abs(_dot(left, right)) - 1.0) <= 1e-6


def _cross(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _dot(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))
