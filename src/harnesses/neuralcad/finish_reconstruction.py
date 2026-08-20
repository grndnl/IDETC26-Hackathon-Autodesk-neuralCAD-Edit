"""Relation-driven reconstruction for non-corner edge finishes."""

from __future__ import annotations

import math
from dataclasses import dataclass
import cadquery as cq

from .models import Vector3


class FinishReconstructionError(ValueError):
    """A declared finish relation could not produce bounded geometry."""


@dataclass(frozen=True)
class RailPlaneRestoration:
    """Material restoring two offset supports through one selected tangent rail."""

    delta: cq.Shape
    plane_normal: Vector3
    plane_offset: float
    reference_support_handle: str
    other_support_handle: str
    opening_count: int
    overlap_mm: float


def build_reference_rail_restoration(
    target_face: cq.Face,
    supports: tuple[tuple[str, cq.Face], tuple[str, cq.Face]],
    reference_support_handle: str,
    *,
    overlap_mm: float = 0.5,
) -> RailPlaneRestoration:
    """Build a sharp bridge plane through one target/support boundary rail.

    The selected support identifies which of the finish's two rails must remain
    fixed.  Its normal and the rail axis span the new bridge plane.  A bounded
    prism restores the opposite support up to that plane; inner support wires
    are swept through the prism and subtracted so functional openings survive.
    """

    if target_face.geomType() != "CYLINDER":
        raise FinishReconstructionError(
            "reference_rail_plane currently requires a cylindrical finish face"
        )
    if not math.isfinite(overlap_mm) or overlap_mm <= 0.0:
        raise FinishReconstructionError("overlap_mm must be positive and finite")

    rails = tuple(_single_shared_line(target_face, face) for _, face in supports)
    try:
        reference_index = next(
            index
            for index, (handle, _) in enumerate(supports)
            if handle == reference_support_handle
        )
    except StopIteration as exc:
        raise FinishReconstructionError(
            "The declared reference support is not adjacent to the finish face"
        ) from exc
    other_index = 1 - reference_index
    reference_handle, reference_support = supports[reference_index]
    other_handle, other_support = supports[other_index]

    axis = _edge_direction(rails[reference_index])
    if abs(_dot(axis, _edge_direction(rails[other_index]))) < 1.0 - 1e-6:
        raise FinishReconstructionError("Finish boundary rails are not parallel")
    reference_normal, reference_offset = _plane_equation(reference_support)
    other_normal, other_offset = _plane_equation(other_support)
    if abs(_dot(reference_normal, other_normal)) < 1.0 - 1e-6:
        raise FinishReconstructionError("Finish support planes are not parallel")

    reference_point = _tuple(rails[reference_index].Center())
    other_point = _tuple(rails[other_index].Center())
    reference_to_other = _line_plane_intersection_vector(
        reference_point,
        reference_normal,
        other_normal,
        other_offset,
    )
    projected_reference = _add(reference_point, reference_to_other)
    bridge_normal = _unit(_cross(axis, reference_normal))
    bridge_offset = _dot(bridge_normal, reference_point)

    other_interior = _support_interior_direction(
        other_support,
        rails[other_index],
        axis,
        other_normal,
    )
    far_distance = max(
        (
            _dot(
                other_interior,
                _subtract(_tuple(vertex.Center()), other_point),
            )
            for vertex in other_support.Vertices()
        ),
        default=0.0,
    )
    if far_distance <= 1e-5:
        raise FinishReconstructionError(
            "The opposite support has no bounded interior beyond its finish rail"
        )
    far_other = _add(other_point, _scale(other_interior, far_distance))
    other_to_reference = _line_plane_intersection_vector(
        far_other,
        other_normal,
        reference_normal,
        reference_offset,
    )
    far_reference = _add(far_other, other_to_reference)

    toward_reference = _unit(_subtract(reference_point, projected_reference))
    reference_overlap = _add(
        reference_point,
        _scale(toward_reference, overlap_mm),
    )
    far_overlap = _add(
        far_reference,
        _scale(toward_reference, overlap_mm),
    )
    axis_min, axis_max = _axis_extent(
        axis,
        (target_face, reference_support, other_support),
    )
    profile_points = tuple(
        _at_axis_parameter(point, axis, axis_min)
        for point in (
            projected_reference,
            reference_overlap,
            far_overlap,
            far_other,
        )
    )
    try:
        wire = cq.Wire.makePolygon(
            [cq.Vector(*point) for point in profile_points],
            close=True,
        )
        delta = cq.Solid.extrudeLinear(
            wire,
            [],
            cq.Vector(*_scale(axis, axis_max - axis_min)),
        )
    except Exception as exc:  # noqa: BLE001 - kernel evidence belongs in trace
        raise FinishReconstructionError(
            f"Reference-rail restoration construction failed: {exc}"
        ) from exc
    if not delta.isValid() or float(delta.Volume()) <= 1e-6:
        raise FinishReconstructionError(
            "Reference-rail restoration did not produce a valid material prism"
        )

    opening_count = 0
    for support_index, (_, support) in enumerate(supports):
        direction = (
            _add(other_to_reference, _scale(toward_reference, overlap_mm))
            if support_index == other_index
            else _add(
                reference_to_other,
                _scale(_unit(reference_to_other), overlap_mm),
            )
        )
        for inner_wire in support.innerWires():
            opening_count += 1
            try:
                opening_face = cq.Face.makeFromWires(inner_wire)
                opening = cq.Solid.extrudeLinear(
                    opening_face,
                    cq.Vector(*direction),
                )
                delta = delta.cut(opening)
            except Exception as exc:  # noqa: BLE001 - reject unsafe opening loss
                raise FinishReconstructionError(
                    f"Could not preserve a support opening: {exc}"
                ) from exc
    if not delta.isValid() or len(delta.Solids()) != 1:
        raise FinishReconstructionError(
            "Opening-preserving restoration is not one valid solid"
        )
    return RailPlaneRestoration(
        delta=delta,
        plane_normal=bridge_normal,
        plane_offset=bridge_offset,
        reference_support_handle=reference_handle,
        other_support_handle=other_handle,
        opening_count=opening_count,
        overlap_mm=overlap_mm,
    )


def _single_shared_line(target: cq.Face, support: cq.Face) -> cq.Edge:
    rails = [
        target_edge
        for target_edge in target.Edges()
        if target_edge.geomType() == "LINE"
        and any(target_edge.isSame(edge) for edge in support.Edges())
    ]
    if len(rails) != 1:
        raise FinishReconstructionError(
            "Each support must share exactly one linear rail with the finish"
        )
    return rails[0]


def _support_interior_direction(
    support: cq.Face,
    rail: cq.Edge,
    axis: Vector3,
    support_normal: Vector3,
) -> Vector3:
    direction = _unit(_cross(support_normal, axis))
    toward_center = _subtract(_tuple(support.Center()), _tuple(rail.Center()))
    if _dot(direction, toward_center) < 0.0:
        direction = _scale(direction, -1.0)
    return direction


def _line_plane_intersection_vector(
    point: Vector3,
    direction: Vector3,
    plane_normal: Vector3,
    plane_offset: float,
) -> Vector3:
    denominator = _dot(plane_normal, direction)
    if abs(denominator) <= 1e-8:
        raise FinishReconstructionError(
            "The declared rail plane cannot reach the opposite support"
        )
    distance = (plane_offset - _dot(plane_normal, point)) / denominator
    return _scale(direction, distance)


def _axis_extent(
    axis: Vector3,
    faces: tuple[cq.Face, ...],
) -> tuple[float, float]:
    values = [
        _dot(axis, _tuple(vertex.Center()))
        for face in faces
        for vertex in face.Vertices()
    ]
    if not values or max(values) - min(values) <= 1e-6:
        raise FinishReconstructionError("Finish relation has no bounded rail extent")
    return min(values), max(values)


def _at_axis_parameter(
    point: Vector3,
    axis: Vector3,
    parameter: float,
) -> Vector3:
    return _add(point, _scale(axis, parameter - _dot(axis, point)))


def _plane_equation(face: cq.Face) -> tuple[Vector3, float]:
    normal = _unit(_tuple(face.normalAt()))
    return normal, _dot(normal, _tuple(face.Center()))


def _edge_direction(edge: cq.Edge) -> Vector3:
    vertices = edge.Vertices()
    if len(vertices) != 2:
        raise FinishReconstructionError("A finish rail must have two vertices")
    return _unit(
        _subtract(
            _tuple(vertices[1].Center()),
            _tuple(vertices[0].Center()),
        )
    )


def _tuple(vector: cq.Vector) -> Vector3:
    return float(vector.x), float(vector.y), float(vector.z)


def _add(left: Vector3, right: Vector3) -> Vector3:
    return left[0] + right[0], left[1] + right[1], left[2] + right[2]


def _subtract(left: Vector3, right: Vector3) -> Vector3:
    return left[0] - right[0], left[1] - right[1], left[2] - right[2]


def _scale(vector: Vector3, factor: float) -> Vector3:
    return vector[0] * factor, vector[1] * factor, vector[2] * factor


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _unit(vector: Vector3) -> Vector3:
    length = math.sqrt(_dot(vector, vector))
    if length <= 1e-12:
        raise FinishReconstructionError("Expected a non-zero geometric direction")
    return _scale(vector, 1.0 / length)
