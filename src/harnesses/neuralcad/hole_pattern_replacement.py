"""Replace a triangular through-hole layout from an in-scene 2x2 reference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import cadquery as cq
from pydantic import Field, JsonValue, ValidationError

from .models import EditStep, EditTask, Operation, SceneSnapshot, StrictModel, Vector3
from .observer import _shape_records


class HolePatternReplacementError(ValueError):
    """A target/reference mounting-pattern relation cannot execute safely."""


class HolePatternReplacementSpec(StrictModel):
    """Small source-related policy interface for replacing one mounting pattern."""

    reference_face_handle: str = Field(min_length=1)
    layout_policy: Literal["rectangular_from_target_pitch"]
    hole_profile_policy: Literal["preserve_target"]


@dataclass(frozen=True)
class HolePatternReplacementExecution:
    """In-memory result consumed by the catalog runtime adapter."""

    candidate: cq.Shape
    applied_parameters: dict[str, JsonValue]
    applied_target_handles: tuple[str, ...]
    expected_solids: int


@dataclass(frozen=True)
class _Hole:
    center_xyz_mm: Vector3
    radius_mm: float
    u_mm: float
    v_mm: float


def discover_hole_pattern_relations(
    task: EditTask,
    snapshot: SceneSnapshot,
) -> list[dict[str, Any]]:
    """Return bounded 3-point target / 4-point reference relation drafts."""

    root = cq.importers.importStep(str(task.step_path.expanduser().resolve())).val()
    if not isinstance(root, cq.Shape):
        return []
    features = {feature.handle: feature for feature in snapshot.features}
    candidates: list[tuple[float, str, cq.Face, str, tuple[_Hole, ...], Vector3]] = []
    for handle, _, raw_face in _shape_records("face", list(root.Faces())):
        feature = features.get(handle)
        face = cast(cq.Face, raw_face)
        if (
            feature is None
            or face.geomType() != "PLANE"
            or len(feature.owner_solid_handles) != 1
        ):
            continue
        normal = _unit_tuple(face.normalAt())
        x_direction = _planar_horizontal(normal)
        y_direction = _unit_tuple(_cross(normal, x_direction))
        holes = _face_holes(face, _center(face), x_direction, y_direction)
        if len(holes) not in {3, 4}:
            continue
        try:
            if len(holes) == 3:
                _triangular_layout(holes)
            else:
                _require_rectangular_layout(holes)
        except HolePatternReplacementError:
            continue
        candidates.append(
            (
                float(feature.area_mm2 or 0.0),
                handle,
                face,
                feature.owner_solid_handles[0],
                holes,
                normal,
            )
        )
    solids = {
        feature.handle: feature
        for feature in snapshot.features
        if feature.kind == "solid"
    }
    drafts: list[tuple[float, dict[str, Any]]] = []
    targets = [item for item in candidates if len(item[4]) == 3]
    references = [item for item in candidates if len(item[4]) == 4]
    for target in targets:
        target_area, target_handle, target_face, target_owner, target_holes, normal = (
            target
        )
        target_radius = sum(hole.radius_mm for hole in target_holes) / 3.0
        target_box = target_face.BoundingBox()
        for reference in references:
            (
                reference_area,
                reference_handle,
                reference_face,
                reference_owner,
                reference_holes,
                reference_normal,
            ) = reference
            if target_owner == reference_owner:
                continue
            if abs(abs(_dot(normal, reference_normal)) - 1.0) > 1e-5:
                continue
            reference_radius = sum(hole.radius_mm for hole in reference_holes) / 4.0
            if abs(target_radius - reference_radius) > 0.05:
                continue
            reference_box = reference_face.BoundingBox()
            target_spans = sorted(
                value
                for value in (target_box.xlen, target_box.ylen, target_box.zlen)
                if value > 1e-5
            )
            reference_spans = sorted(
                value
                for value in (
                    reference_box.xlen,
                    reference_box.ylen,
                    reference_box.zlen,
                )
                if value > 1e-5
            )
            if len(target_spans) != 2 or len(reference_spans) != 2:
                continue
            if any(
                not 0.65 <= reference_span / target_span <= 1.55
                for target_span, reference_span in zip(
                    target_spans,
                    reference_spans,
                    strict=True,
                )
            ):
                continue
            pair, singleton = _triangular_layout(target_holes)
            target_solid = solids.get(target_owner)
            reference_solid = solids.get(reference_owner)
            score = (
                target_area
                + 0.5 * reference_area
                + 0.1 * float(target_solid.face_count or 0 if target_solid else 0)
            )
            drafts.append(
                (
                    score,
                    {
                        "member_kind": "face",
                        "member_handles": (target_handle,),
                        "marker_handles": (target_handle,),
                        "reference_handles": (reference_handle,),
                        "reference_marker_handles": (reference_handle,),
                        "context_handles": tuple(
                            handle
                            for handle in (target_owner, reference_owner)
                            if handle in solids
                        ),
                        "context_marker_handles": tuple(
                            handle
                            for handle in (target_owner, reference_owner)
                            if handle in solids
                        ),
                        "compatible_operations": (Operation.REPLACE_HOLE_PATTERN,),
                        "semantic_summary": (
                            "Three-hole centered triangular mounting face paired "
                            "with a parallel four-hole rectangular reference; "
                            f"both use R{target_radius:.3f} mm entry circles."
                        ),
                        "bound_parameters_by_operation": {
                            Operation.REPLACE_HOLE_PATTERN.value: {
                                "reference_face_handle": reference_handle,
                                "layout_policy": "rectangular_from_target_pitch",
                                "hole_profile_policy": "preserve_target",
                            }
                        },
                        "bound_parameter_sources_by_operation": {
                            Operation.REPLACE_HOLE_PATTERN.value: {
                                "reference_face_handle": "geometry_derived",
                                "layout_policy": "geometry_derived",
                                "hole_profile_policy": "design_policy",
                            }
                        },
                        "source_evidence": {
                            "query": "reference_hole_pattern",
                            "target_hole_count": 3,
                            "reference_hole_count": 4,
                            "hole_radius_mm": round(target_radius, 6),
                            "target_horizontal_pitch_mm": round(
                                abs(pair[0].u_mm - pair[1].u_mm),
                                6,
                            ),
                            "target_vertical_pitch_mm": round(
                                abs(pair[0].v_mm - singleton.v_mm),
                                6,
                            ),
                            "target_face_size_mm": [
                                round(value, 6) for value in target_spans
                            ],
                            "reference_face_size_mm": [
                                round(value, 6) for value in reference_spans
                            ],
                            "target_owner_face_count": (
                                target_solid.face_count if target_solid else None
                            ),
                            "reference_owner_face_count": (
                                reference_solid.face_count if reference_solid else None
                            ),
                        },
                    },
                )
            )
    return [draft for _, draft in sorted(drafts, key=lambda item: -item[0])[:14]]


def replace_hole_pattern(
    root: cq.Shape,
    step: EditStep,
) -> HolePatternReplacementExecution:
    """Replace one 3-point triangle with a source-confirmed rectangular layout."""

    if len(step.target_handles) != 1:
        raise HolePatternReplacementError(
            "replace_hole_pattern requires exactly one target mounting face"
        )
    try:
        spec = HolePatternReplacementSpec.model_validate(step.parameters)
    except ValidationError as exc:
        raise HolePatternReplacementError(
            f"Invalid replace_hole_pattern parameters: {exc}"
        ) from exc
    source_solids = _solids(root)
    target, target_owner_index = _face_and_owner(root, step.target_handles[0])
    reference, reference_owner_index = _face_and_owner(
        root,
        spec.reference_face_handle,
    )
    if target_owner_index == reference_owner_index:
        raise HolePatternReplacementError(
            "Target and reference mounting faces must belong to different solids"
        )
    if target.geomType() != "PLANE" or reference.geomType() != "PLANE":
        raise HolePatternReplacementError(
            "Target and reference mounting faces must both be planar"
        )
    target_outward = _unit_tuple(target.normalAt())
    reference_outward = _unit_tuple(reference.normalAt())
    if abs(abs(_dot(target_outward, reference_outward)) - 1.0) > 1e-5:
        raise HolePatternReplacementError(
            "Target and reference mounting faces must be parallel"
        )
    x_direction = _planar_horizontal(target_outward)
    y_direction = _unit_tuple(_cross(target_outward, x_direction))
    reference_x = _planar_horizontal(reference_outward)
    reference_y = _unit_tuple(_cross(reference_outward, reference_x))
    target_center = _center(target)
    reference_center = _center(reference)
    target_holes = _face_holes(target, target_center, x_direction, y_direction)
    reference_holes = _face_holes(
        reference,
        reference_center,
        reference_x,
        reference_y,
    )
    if len(target_holes) != 3:
        raise HolePatternReplacementError(
            f"Target mounting face has {len(target_holes)} simple holes, expected 3"
        )
    if len(reference_holes) != 4:
        raise HolePatternReplacementError(
            f"Reference mounting face has {len(reference_holes)} simple holes, expected 4"
        )
    pair, singleton = _triangular_layout(target_holes)
    _require_rectangular_layout(reference_holes)
    target_radius = sum(hole.radius_mm for hole in target_holes) / len(target_holes)
    if any(abs(hole.radius_mm - target_radius) > 1e-4 for hole in target_holes):
        raise HolePatternReplacementError(
            "Target mounting holes do not share one preservable profile radius"
        )
    pair_u = tuple(sorted(hole.u_mm for hole in pair))
    desired_uv = (
        (pair_u[0], pair[0].v_mm),
        (pair_u[1], pair[0].v_mm),
        (pair_u[0], singleton.v_mm),
        (pair_u[1], singleton.v_mm),
    )
    new_centers = (
        _plane_point(
            target_center,
            x_direction,
            y_direction,
            pair_u[0],
            singleton.v_mm,
        ),
        _plane_point(
            target_center,
            x_direction,
            y_direction,
            pair_u[1],
            singleton.v_mm,
        ),
    )

    target_owner = source_solids[target_owner_index]
    inward = (-target_outward[0], -target_outward[1], -target_outward[2])
    depth = _owner_depth(target_owner, target_center, inward)
    tolerance = max(1e-4, _diagonal(target_owner) * 1e-6)
    template_center = pair[0].center_xyz_mm
    template_probe = cq.Solid.makeCylinder(
        target_radius * 2.0,
        depth,
        cq.Vector(*template_center),
        cq.Vector(*inward),
    )
    void_template = template_probe.cut(target_owner)
    if void_template.isNull() or float(void_template.Volume()) <= tolerance**3:
        raise HolePatternReplacementError(
            "Could not extract a bounded source hole-profile template"
        )
    fill_overlap = max(tolerance, target_radius * 1e-5)
    filler = cq.Solid.makeCylinder(
        target_radius + fill_overlap,
        depth,
        cq.Vector(*singleton.center_xyz_mm),
        cq.Vector(*inward),
    )
    edited = target_owner.fuse(filler).clean()
    if not edited.isValid() or len(edited.Solids()) != 1:
        raise HolePatternReplacementError(
            "Filling the obsolete singleton mounting hole failed"
        )
    for center in new_centers:
        cutter = void_template.translate(
            (
                center[0] - template_center[0],
                center[1] - template_center[1],
                center[2] - template_center[2],
            )
        )
        edited = edited.cut(cutter)
    if not edited.isValid() or len(edited.Solids()) != 1:
        raise HolePatternReplacementError(
            "Cutting the replacement mounting holes produced invalid geometry"
        )

    output_face = _matching_output_face(
        edited,
        target,
        target_center,
        target_outward,
        tolerance,
    )
    output_holes = _face_holes(
        output_face,
        target_center,
        x_direction,
        y_direction,
    )
    if len(output_holes) != 4:
        raise HolePatternReplacementError(
            f"Output target face has {len(output_holes)} simple holes, expected 4"
        )
    _require_matching_centers(output_holes, desired_uv)
    if any(
        math.hypot(hole.u_mm - singleton.u_mm, hole.v_mm - singleton.v_mm) <= 1e-4
        for hole in output_holes
    ):
        raise HolePatternReplacementError(
            "The obsolete singleton mounting hole remains in the output"
        )

    rebuilt = list(source_solids)
    rebuilt[target_owner_index] = edited
    candidate = _pack(rebuilt)
    if not candidate.isValid() or len(candidate.Solids()) != len(source_solids):
        raise HolePatternReplacementError(
            "replace_hole_pattern changed source validity or solid count"
        )
    applied: dict[str, JsonValue] = {
        "reference_face_handle": spec.reference_face_handle,
        "layout_policy": spec.layout_policy,
        "hole_profile_policy": spec.hole_profile_policy,
        "source_target_hole_count": len(target_holes),
        "source_reference_hole_count": len(reference_holes),
        "output_target_hole_count": len(output_holes),
        "filled_hole_count": 1,
        "created_hole_count": 2,
        "preserved_hole_count": 2,
        "copied_hole_profile": True,
        "template_void_volume_mm3": round(float(void_template.Volume()), 6),
        "hole_radius_mm": round(target_radius, 6),
        "horizontal_pitch_mm": round(abs(pair_u[1] - pair_u[0]), 6),
        "vertical_pitch_mm": round(abs(pair[0].v_mm - singleton.v_mm), 6),
        "owner_depth_mm": round(depth, 6),
        "fill_radial_overlap_mm": round(fill_overlap, 8),
        "rectangular_reference_verified": True,
        "obsolete_singleton_absent": True,
        "unrelated_solids_preserved": True,
        "operation_volume_delta_mm3": round(
            float(edited.Volume()) - float(target_owner.Volume()),
            6,
        ),
        "output_valid": True,
    }
    return HolePatternReplacementExecution(
        candidate=candidate,
        applied_parameters=applied,
        applied_target_handles=step.target_handles,
        expected_solids=len(source_solids),
    )


def _face_holes(
    face: cq.Face,
    origin: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
) -> tuple[_Hole, ...]:
    outer = face.outerWire()
    holes = []
    for wire in face.Wires():
        if wire.wrapped.IsSame(outer.wrapped):
            continue
        edges = list(wire.Edges())
        if len(edges) != 1 or edges[0].geomType() != "CIRCLE":
            continue
        center = _center(wire)
        relative = _subtract(center, origin)
        holes.append(
            _Hole(
                center_xyz_mm=center,
                radius_mm=float(edges[0].radius()),
                u_mm=_dot(relative, x_direction),
                v_mm=_dot(relative, y_direction),
            )
        )
    return tuple(sorted(holes, key=lambda hole: (hole.v_mm, hole.u_mm)))


def _triangular_layout(holes: tuple[_Hole, ...]) -> tuple[tuple[_Hole, _Hole], _Hole]:
    tolerance = 1e-4
    for singleton in holes:
        pair = tuple(hole for hole in holes if hole is not singleton)
        if len(pair) != 2 or abs(pair[0].v_mm - pair[1].v_mm) > tolerance:
            continue
        midpoint = (pair[0].u_mm + pair[1].u_mm) / 2.0
        if abs(singleton.u_mm - midpoint) <= tolerance:
            return (pair[0], pair[1]), singleton
    raise HolePatternReplacementError(
        "Target holes do not form a two-plus-one centered triangular layout"
    )


def _require_rectangular_layout(holes: tuple[_Hole, ...]) -> None:
    tolerance = 1e-4
    unique_u = _clustered_values([hole.u_mm for hole in holes], tolerance)
    unique_v = _clustered_values([hole.v_mm for hole in holes], tolerance)
    if len(unique_u) != 2 or len(unique_v) != 2:
        raise HolePatternReplacementError(
            "Reference holes do not form a two-by-two rectangular layout"
        )
    expected = {(u, v) for u in unique_u for v in unique_v}
    observed = {
        (
            min(unique_u, key=lambda value: abs(value - hole.u_mm)),
            min(unique_v, key=lambda value: abs(value - hole.v_mm)),
        )
        for hole in holes
    }
    if observed != expected:
        raise HolePatternReplacementError(
            "Reference holes do not occupy all four rectangular corners"
        )


def _require_matching_centers(
    holes: tuple[_Hole, ...],
    desired: tuple[tuple[float, float], ...],
) -> None:
    remaining = list(desired)
    for hole in holes:
        match = next(
            (
                point
                for point in remaining
                if math.hypot(hole.u_mm - point[0], hole.v_mm - point[1]) <= 1e-4
            ),
            None,
        )
        if match is None:
            raise HolePatternReplacementError(
                "Output mounting-hole centers do not match the derived rectangle"
            )
        remaining.remove(match)
    if remaining:
        raise HolePatternReplacementError(
            "Output mounting pattern is missing derived rectangle centers"
        )


def _matching_output_face(
    owner: cq.Shape,
    source_face: cq.Face,
    center: Vector3,
    outward: Vector3,
    tolerance: float,
) -> cq.Face:
    source_box = source_face.BoundingBox()
    candidates = []
    for face in owner.Faces():
        if face.geomType() != "PLANE":
            continue
        normal = _unit_tuple(face.normalAt())
        if abs(_dot(normal, outward)) < 1.0 - 1e-5:
            continue
        if abs(_dot(_subtract(_center(face), center), outward)) > 10.0 * tolerance:
            continue
        box = face.BoundingBox()
        if all(
            abs(left - right) <= 10.0 * tolerance
            for left, right in zip(
                (box.xlen, box.ylen, box.zlen),
                (source_box.xlen, source_box.ylen, source_box.zlen),
                strict=True,
            )
        ):
            candidates.append(face)
    if not candidates:
        raise HolePatternReplacementError(
            "No output face preserves the target mounting-face boundary"
        )
    return max(candidates, key=lambda face: float(face.Area()))


def _face_and_owner(root: cq.Shape, handle: str) -> tuple[cq.Face, int]:
    face = next(
        (
            cast(cq.Face, raw_face)
            for item_handle, _, raw_face in _shape_records("face", list(root.Faces()))
            if item_handle == handle
        ),
        None,
    )
    if face is None:
        raise HolePatternReplacementError(f"Unknown mounting face {handle!r}")
    owners = [
        index
        for index, solid in enumerate(_solids(root))
        if any(candidate.wrapped.IsSame(face.wrapped) for candidate in solid.Faces())
    ]
    if len(owners) != 1:
        raise HolePatternReplacementError(
            f"Mounting face has {len(owners)} source solid owners"
        )
    return face, owners[0]


def _owner_depth(owner: cq.Shape, origin: Vector3, inward: Vector3) -> float:
    box = owner.BoundingBox()
    corners = [
        (x, y, z)
        for x in (box.xmin, box.xmax)
        for y in (box.ymin, box.ymax)
        for z in (box.zmin, box.zmax)
    ]
    depth = max(_dot(_subtract(corner, origin), inward) for corner in corners)
    if depth <= 1e-4:
        raise HolePatternReplacementError("Could not derive target owner depth")
    return depth


def _clustered_values(values: list[float], tolerance: float) -> tuple[float, ...]:
    clusters: list[list[float]] = []
    for value in sorted(values):
        cluster = next(
            (
                item
                for item in clusters
                if abs(value - sum(item) / len(item)) <= tolerance
            ),
            None,
        )
        if cluster is None:
            clusters.append([value])
        else:
            cluster.append(value)
    return tuple(sum(cluster) / len(cluster) for cluster in clusters)


def _planar_horizontal(normal: Vector3) -> Vector3:
    reference = (1.0, 0.0, 0.0)
    if abs(_dot(reference, normal)) > 0.95:
        reference = (0.0, 0.0, 1.0)
    projection = (
        reference[0] - _dot(reference, normal) * normal[0],
        reference[1] - _dot(reference, normal) * normal[1],
        reference[2] - _dot(reference, normal) * normal[2],
    )
    return _unit_tuple(projection)


def _plane_point(
    center: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
    u: float,
    v: float,
) -> Vector3:
    return (
        center[0] + u * x_direction[0] + v * y_direction[0],
        center[1] + u * x_direction[1] + v * y_direction[1],
        center[2] + u * x_direction[2] + v * y_direction[2],
    )


def _translate(point: Vector3, direction: Vector3, distance: float) -> Vector3:
    return (
        point[0] + distance * direction[0],
        point[1] + distance * direction[1],
        point[2] + distance * direction[2],
    )


def _subtract(left: Vector3, right: Vector3) -> Vector3:
    return (left[0] - right[0], left[1] - right[1], left[2] - right[2])


def _cross(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _unit_tuple(value: Any) -> Vector3:
    if hasattr(value, "x"):
        vector = (float(value.x), float(value.y), float(value.z))
    else:
        vector = (float(value[0]), float(value[1]), float(value[2]))
    magnitude = math.sqrt(_dot(vector, vector))
    if magnitude <= 1e-12:
        raise HolePatternReplacementError("Mounting-face direction must be non-zero")
    return (
        vector[0] / magnitude,
        vector[1] / magnitude,
        vector[2] / magnitude,
    )


def _center(shape: cq.Shape) -> Vector3:
    point = shape.Center()
    return (float(point.x), float(point.y), float(point.z))


def _diagonal(shape: cq.Shape) -> float:
    box = shape.BoundingBox()
    return math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2)


def _solids(shape: cq.Shape) -> list[cq.Shape]:
    return [cast(cq.Shape, solid) for solid in shape.Solids()]


def _pack(solids: list[cq.Shape]) -> cq.Shape:
    if not solids:
        raise HolePatternReplacementError("replace_hole_pattern removed every solid")
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
