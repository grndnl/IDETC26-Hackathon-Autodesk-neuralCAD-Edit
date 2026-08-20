"""Relation-aware planar leveling contracts and execution."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import cadquery as cq
from OCP.BRepClass import BRepClass_FaceClassifier  # ty: ignore[unresolved-import]
from OCP.TopAbs import TopAbs_IN, TopAbs_ON  # ty: ignore[unresolved-import]
from OCP.gp import gp_Pnt  # ty: ignore[unresolved-import]
from pydantic import Field, JsonValue, ValidationError, model_validator

from .models import EditStep, StrictModel, Vector3

if TYPE_CHECKING:
    from .semantic_operations import SemanticOperationExecution

_NON_HOST_COLLISION_VOLUME_TOLERANCE_MM3 = 1e-6


class ReferencePlane(StrictModel):
    """A source-coordinate plane used to reconstruct a planar side region."""

    normal_xyz: Vector3
    offset_mm: float

    @model_validator(mode="before")
    @classmethod
    def normalize_plane(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normal = value.get("normal_xyz")
        offset = value.get("offset_mm")
        if not isinstance(normal, (list, tuple)) or len(normal) != 3:
            return value
        if (
            any(
                isinstance(component, bool) or not isinstance(component, (int, float))
                for component in normal
            )
            or isinstance(offset, bool)
            or not isinstance(offset, (int, float))
        ):
            return value
        normalized = tuple(float(component) for component in normal)
        normalized_offset = float(offset)
        if not math.isfinite(normalized_offset) or not all(
            math.isfinite(component) for component in normalized
        ):
            raise ValueError("reference_plane values must be finite")
        length = math.sqrt(sum(component * component for component in normalized))
        if length <= 1e-9:
            raise ValueError("reference_plane.normal_xyz must be non-zero")
        normal_unit = tuple(component / length for component in normalized)
        offset_unit = normalized_offset / length
        for component in normal_unit:
            if abs(component) <= 1e-12:
                continue
            if component < 0.0:
                normal_unit = tuple(-item for item in normal_unit)
                offset_unit *= -1.0
            break
        return {
            **value,
            "normal_xyz": normal_unit,
            "offset_mm": offset_unit,
        }


class ReferenceFaceRelation(StrictModel):
    """Immutable source evidence behind a face-derived reference plane."""

    kind: Literal["source_face_plane"]
    source_reference_face_handle: str = Field(min_length=1)
    source_reference_owner_solid_handle: str = Field(min_length=1)
    source_target_owner_solid_handle: str = Field(min_length=1)
    source_reference_selector_rule: str = Field(min_length=1)
    source_reference_center_xyz_mm: Vector3
    source_reference_witnesses_xyz_mm: tuple[Vector3, ...] = Field(min_length=1)
    same_owner_required: Literal[True] = True


class LevelRegionToReferenceSpec(StrictModel):
    """Contract for resolving an asymmetric planar region to a reference plane."""

    reference_plane: ReferencePlane
    reference_relation: ReferenceFaceRelation | None = None
    plane_tolerance_mm: float = Field(default=1e-4, gt=0.0, le=1.0)


def level_region_to_reference(
    root: cq.Shape,
    step: EditStep,
) -> "SemanticOperationExecution":
    """Add or trim a planar face's swept region to a declared parallel plane.

    Sweeping the actual B-rep face, rather than its bounding rectangle, carries
    every inner wire with the edit. Thus holes/openings bounded by the selected
    region remain empty when material is added or removed.
    """

    from . import semantic_operations as ops

    if len(step.target_handles) != 1:
        raise ops.SemanticOperationError(
            "level_region_to_reference requires exactly one planar target face"
        )
    spec = _level_region_spec(step.parameters)
    target, owner_index = ops._face_and_owner(root, step.target_handles[0])
    if target.geomType() != "PLANE":
        raise ops.SemanticOperationError(
            "level_region_to_reference requires a planar target face"
        )

    source_solids = ops._solids(root)
    owner = source_solids[owner_index]
    declared_reference_normal = spec.reference_plane.normal_xyz
    declared_reference_offset = spec.reference_plane.offset_mm
    current_reference_faces = ops._coincident_planar_faces(
        owner,
        declared_reference_normal,
        declared_reference_offset,
    )
    if not current_reference_faces:
        raise ops.SemanticOperationError(
            "No coincident current reference face exists on the target owner solid"
        )
    reference_region_anchored = True
    if spec.reference_relation is not None:
        current_reference_faces = tuple(
            face
            for face in current_reference_faces
            if any(
                float(face.distance(cq.Vertex.makeVertex(*source_witness_coordinates)))
                <= spec.plane_tolerance_mm
                for source_witness_coordinates in (
                    spec.reference_relation.source_reference_witnesses_xyz_mm
                )
            )
        )
        reference_region_anchored = bool(current_reference_faces)
        if not reference_region_anchored:
            raise ops.SemanticOperationError(
                "The current reference plane no longer contains the source "
                "reference-region witness"
            )

    target_normal, target_offset = ops._plane_equation(target)
    reference_normal = declared_reference_normal
    alignment = ops._dot(target_normal, reference_normal)
    if abs(alignment) < 1.0 - 1e-6:
        raise ops.SemanticOperationError(
            "The target face is not parallel to reference_plane"
        )
    reference_offset = declared_reference_offset
    if alignment < 0.0:
        reference_offset *= -1.0
    distance = reference_offset - target_offset
    if abs(distance) <= spec.plane_tolerance_mm:
        raise ops.SemanticOperationError(
            "The target face is already coincident with reference_plane"
        )

    try:
        swept_region = cq.Solid.extrudeLinear(
            target,
            cq.Vector(*ops._scale(target_normal, distance)),
        )
        action: str = "cut" if distance < 0.0 else "fuse"
        edited = (
            owner.cut(swept_region) if action == "cut" else owner.fuse(swept_region)
        )
    except Exception as exc:  # noqa: BLE001
        raise ops.SemanticOperationError(
            f"Planar-region level Boolean construction failed: {exc}"
        ) from exc

    edited_solids = ops._solids(edited)
    if not edited.isValid() or len(edited_solids) != 1:
        raise ops.SemanticOperationError(
            "Levelling did not produce one valid connected host solid"
        )
    edited_host = edited_solids[0]
    output_delta = float(edited_host.Volume()) - float(owner.Volume())
    if action == "cut" and output_delta >= -1e-7:
        raise ops.SemanticOperationError("Levelling cut removed no material")
    if action == "fuse" and output_delta <= 1e-7:
        raise ops.SemanticOperationError("Levelling fuse added no material")

    locality_tolerance = max(1e-5, abs(output_delta) * 1e-6)
    try:
        removed_material = owner.cut(edited_host)
        added_material = edited_host.cut(owner)
        removed_outside = ops._outside_swept_volume(removed_material, swept_region)
        added_outside = ops._outside_swept_volume(added_material, swept_region)
        locality_mismatch = max(0.0, removed_outside) + max(0.0, added_outside)
        material_change = max(0.0, ops._solid_volume(removed_material)) + max(
            0.0,
            ops._solid_volume(added_material),
        )
        volume_consistent = math.isclose(
            material_change,
            abs(output_delta),
            rel_tol=0.0,
            abs_tol=locality_tolerance,
        )
    except Exception as exc:  # noqa: BLE001
        raise ops.SemanticOperationError(
            f"Levelling locality postcondition failed: {exc}"
        ) from exc
    locality_bounded = locality_mismatch <= locality_tolerance and volume_consistent
    if not locality_bounded:
        raise ops.SemanticOperationError(
            "Levelling changed material outside the swept target region"
        )

    non_host_collision_volume = sum(
        ops._solid_volume(added_material.intersect(other))
        for index, other in enumerate(source_solids)
        if index != owner_index
    )
    non_host_collision_tolerance = _NON_HOST_COLLISION_VOLUME_TOLERANCE_MM3
    non_host_collision_free = non_host_collision_volume <= non_host_collision_tolerance
    if not non_host_collision_free:
        raise ops.SemanticOperationError(
            "Levelling added material that intersects another assembly solid"
        )

    output_planes = [
        ops._plane_equation(face)
        for face in edited_host.Faces()
        if face.geomType() == "PLANE"
    ]
    if not any(
        ops._planes_coincident(
            target_normal,
            reference_offset,
            output_normal,
            output_offset,
        )
        for output_normal, output_offset in output_planes
    ):
        raise ops.SemanticOperationError(
            "Levelling did not create the declared reference plane"
        )

    target_witnesses = interior_face_witnesses(target)
    target_footprint_reaches_reference = any(
        float(
            face.distance(
                cq.Vertex.makeVertex(
                    witness[0] + target_normal[0] * distance,
                    witness[1] + target_normal[1] * distance,
                    witness[2] + target_normal[2] * distance,
                )
            )
        )
        <= spec.plane_tolerance_mm
        for face in edited_host.Faces()
        if face.geomType() == "PLANE"
        and ops._planes_coincident(
            target_normal,
            reference_offset,
            *ops._plane_equation(face),
        )
        for witness in target_witnesses
    )
    old_target_region_absent = not any(
        ops._planes_coincident(
            target_normal,
            target_offset,
            output_normal,
            output_offset,
        )
        and any(
            float(face.distance(cq.Vertex.makeVertex(*witness)))
            <= spec.plane_tolerance_mm
            for witness in target_witnesses
        )
        for face, (output_normal, output_offset) in (
            (face, ops._plane_equation(face))
            for face in edited_host.Faces()
            if face.geomType() == "PLANE"
        )
    )
    if not target_footprint_reaches_reference or not old_target_region_absent:
        raise ops.SemanticOperationError(
            "Levelling did not replace the local target plane at its reference level"
        )

    rebuilt = list(source_solids)
    rebuilt[owner_index] = edited_host
    applied: dict[str, JsonValue] = {
        "reference_plane": spec.reference_plane.model_dump(mode="json"),
        "reference_source": (
            "source_face_relation"
            if spec.reference_relation is not None
            else "explicit_plane"
        ),
        "source_relation_verified": spec.reference_relation is not None,
        "current_reference_face_verified": True,
        "current_reference_face_count": len(current_reference_faces),
        "reference_region_anchored": reference_region_anchored,
        "same_owner_reference": True,
        "target_plane_offset_mm": round(target_offset, 6),
        "sweep_distance_mm": round(distance, 6),
        "action": action,
        "opening_wire_count": len(target.innerWires()),
        "openings_preserved_by_face_sweep": True,
        "operation_volume_delta_mm3": round(output_delta, 6),
        "locality_tolerance_mm3": round(locality_tolerance, 9),
        "locality_mismatch_volume_mm3": round(locality_mismatch, 9),
        "locality_bounded": locality_bounded,
        "reference_plane_created": True,
        "target_footprint_reaches_reference": target_footprint_reaches_reference,
        "old_target_region_absent": old_target_region_absent,
        "non_host_collision_volume_mm3": round(non_host_collision_volume, 9),
        "non_host_collision_tolerance_mm3": non_host_collision_tolerance,
        "non_host_collision_free": non_host_collision_free,
        "connected_host_solid": True,
    }
    return ops.SemanticOperationExecution(
        candidate=ops._pack(rebuilt),
        applied_parameters=applied,
        applied_target_handles=step.target_handles,
        expected_solids=len(source_solids),
    )


def interior_face_witnesses(
    face: cq.Face,
) -> tuple[tuple[float, float, float], ...]:
    """Return verified bounded-face samples, preferring points far from trim edges."""

    u_min, u_max, v_min, v_max = face.uvBounds()
    boundary_edges = list(face.Edges())
    candidates: list[tuple[float, tuple[float, float, float]]] = []
    for divisions in (8, 16, 32):
        for u_index in range(1, divisions):
            u = u_min + (u_max - u_min) * u_index / divisions
            for v_index in range(1, divisions):
                v = v_min + (v_max - v_min) * v_index / divisions
                point = face.positionAt(u, v)
                classifier = BRepClass_FaceClassifier(
                    face.wrapped,
                    gp_Pnt(point.x, point.y, point.z),
                    1e-6,
                )
                if classifier.State() not in (TopAbs_IN, TopAbs_ON):
                    continue
                vertex = cq.Vertex.makeVertex(point.x, point.y, point.z)
                clearance = min(
                    (float(edge.distance(vertex)) for edge in boundary_edges),
                    default=0.0,
                )
                candidates.append((clearance, (point.x, point.y, point.z)))
        if candidates:
            break
    if not candidates:
        raise ValueError("No verified bounded-face witness could be sampled")
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return tuple(point for _, point in candidates[:3])


def _level_region_spec(
    parameters: dict[str, JsonValue],
) -> LevelRegionToReferenceSpec:
    from . import semantic_operations as ops

    try:
        return LevelRegionToReferenceSpec.model_validate(parameters)
    except ValidationError as exc:
        raise ops.SemanticOperationError(
            f"Invalid level_region_to_reference parameters: {exc}"
        ) from exc
