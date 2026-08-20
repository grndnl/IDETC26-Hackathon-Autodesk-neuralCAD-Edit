"""Source-only completion for omitted cylindrical finish-face seeds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cylinder  # ty: ignore[unresolved-import]

from .edge_semantics import _support_reaches_exterior
from .observer import _shape_records

TransitionKind = Literal["corner_sharpen", "relation_required"]


@dataclass(frozen=True)
class ExteriorCylindricalFinishAnchor:
    """An auditable exterior cylindrical finish face in the source B-rep."""

    handle: str
    radius_mm: float
    support_face_handles: tuple[str, str]
    transition_kind: TransitionKind


def complete_exterior_cylindrical_finish_seeds(
    shape: cq.Shape,
    seed_handles: tuple[str, ...],
    *,
    relation_target_handles: tuple[str, ...] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``seed_handles`` plus omitted eligible exterior cylindrical anchors."""

    seed_set = set(seed_handles)
    additions = tuple(
        anchor.handle
        for anchor in find_exterior_cylindrical_finish_anchors(
            shape,
            relation_target_handles=relation_target_handles,
        )
        if anchor.handle not in seed_set
    )
    return (*seed_handles, *additions), additions


def find_exterior_cylindrical_finish_anchors(
    shape: cq.Shape,
    *,
    relation_target_handles: tuple[str, ...] = (),
) -> tuple[ExteriorCylindricalFinishAnchor, ...]:
    """Describe source-only exterior cylindrical finish anchors."""

    relation_targets = set(relation_target_handles)
    anchors: list[ExteriorCylindricalFinishAnchor] = []
    for handle, metadata, raw_face in _shape_records("face", list(shape.Faces())):
        if metadata.get("geometry_type") != "CYLINDER":
            continue
        face = cast(cq.Face, raw_face)
        radius = _surface_radius(face)
        if radius is None:
            continue
        supports = _linear_planar_supports(shape, face, handle)
        if supports is None:
            continue
        support_handles, support_faces, rails = supports
        separator = _finish_separator_plane(rails)
        if separator is None:
            continue
        separator_normal, separator_offset = separator
        support_sides = tuple(
            _support_half_space(face, rail, separator_normal, separator_offset)
            for face, rail in zip(support_faces, rails, strict=True)
        )
        if 0 in support_sides:
            continue
        if support_sides[0] == support_sides[1]:
            transition_kind: TransitionKind = "corner_sharpen"
        elif handle in relation_targets:
            transition_kind = "relation_required"
        else:
            continue
        if not all(
            _support_reaches_exterior(shape, rail, support_face)
            for support_face, rail in zip(support_faces, rails, strict=True)
        ):
            continue
        anchors.append(
            ExteriorCylindricalFinishAnchor(
                handle=handle,
                radius_mm=round(radius, 6),
                support_face_handles=support_handles,
                transition_kind=transition_kind,
            )
        )
    return tuple(anchors)


def _linear_planar_supports(
    shape: cq.Shape,
    target_face: cq.Face,
    target_handle: str,
) -> tuple[tuple[str, str], tuple[cq.Face, cq.Face], tuple[cq.Edge, cq.Edge]] | None:
    supports: list[tuple[str, cq.Face, cq.Edge]] = []
    for handle, metadata, raw_face in _shape_records("face", list(shape.Faces())):
        if handle == target_handle or metadata.get("geometry_type") != "PLANE":
            continue
        face = cast(cq.Face, raw_face)
        rails = [
            edge
            for edge in _shared_edges(target_face, face)
            if edge.geomType() == "LINE"
        ]
        if len(rails) != 1:
            continue
        supports.append((handle, face, rails[0]))
    if len(supports) != 2:
        return None
    return (
        (supports[0][0], supports[1][0]),
        (supports[0][1], supports[1][1]),
        (supports[0][2], supports[1][2]),
    )


def _finish_separator_plane(
    rails: tuple[cq.Edge, cq.Edge],
) -> tuple[tuple[float, float, float], float] | None:
    left, right = rails
    left_vertices = left.Vertices()
    right_vertices = right.Vertices()
    if len(left_vertices) != 2 or len(right_vertices) != 2:
        return None
    left_direction = _unit(
        _subtract(
            _tuple(left_vertices[1].Center()),
            _tuple(left_vertices[0].Center()),
        )
    )
    right_direction = _unit(
        _subtract(
            _tuple(right_vertices[1].Center()),
            _tuple(right_vertices[0].Center()),
        )
    )
    if abs(_dot(left_direction, right_direction)) < 1.0 - 1e-6:
        return None
    connector = _subtract(_tuple(right.Center()), _tuple(left.Center()))
    connector = _subtract(
        connector,
        _scale(left_direction, _dot(connector, left_direction)),
    )
    if math.sqrt(_dot(connector, connector)) <= 1e-6:
        return None
    normal = _unit(_cross(left_direction, connector))
    offset = _dot(normal, _tuple(left.Center()))
    rail_points = [
        _tuple(vertex.Center()) for edge in rails for vertex in edge.Vertices()
    ]
    if any(abs(_dot(normal, point) - offset) > 1e-4 for point in rail_points):
        return None
    return normal, offset


def _support_half_space(
    support: cq.Face,
    rail: cq.Edge,
    separator_normal: tuple[float, float, float],
    separator_offset: float,
) -> int:
    vertices = rail.Vertices()
    if len(vertices) != 2:
        return 0
    rail_direction = _unit(
        _subtract(
            _tuple(vertices[1].Center()),
            _tuple(vertices[0].Center()),
        )
    )
    support_normal = _unit(_tuple(support.normalAt(rail.Center())))
    in_plane = _unit(_cross(support_normal, rail_direction))
    rail_center = _tuple(rail.Center())
    toward_center = _subtract(_tuple(support.Center()), rail_center)
    interior_projection = _dot(in_plane, toward_center)
    if abs(interior_projection) <= 1e-6:
        vertex_projections = [
            _dot(in_plane, _subtract(_tuple(vertex.Center()), rail_center))
            for vertex in support.Vertices()
        ]
        interior_projection = max(vertex_projections, key=abs, default=0.0)
    if abs(interior_projection) <= 1e-6:
        return 0
    interior_direction = _scale(in_plane, 1.0 if interior_projection > 0.0 else -1.0)
    sample = _add(rail_center, interior_direction)
    distance = _dot(separator_normal, sample) - separator_offset
    if abs(distance) <= 1e-4:
        return 0
    return 1 if distance > 0.0 else -1


def _surface_radius(face: cq.Face) -> float | None:
    surface = BRepAdaptor_Surface(face.wrapped)
    if surface.GetType() != GeomAbs_Cylinder:
        return None
    return float(surface.Cylinder().Radius())


def _shared_edges(left: cq.Face, right: cq.Face) -> list[cq.Edge]:
    return [
        left_edge
        for left_edge in left.Edges()
        if any(
            left_edge.wrapped.IsSame(right_edge.wrapped) for right_edge in right.Edges()
        )
    ]


def _tuple(vector: cq.Vector) -> tuple[float, float, float]:
    x, y, z = vector.toTuple()
    return float(x), float(y), float(z)


def _add(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        left[0] + right[0],
        left[1] + right[1],
        left[2] + right[2],
    )


def _subtract(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        left[0] - right[0],
        left[1] - right[1],
        left[2] - right[2],
    )


def _scale(
    vector: tuple[float, float, float],
    factor: float,
) -> tuple[float, float, float]:
    return (
        vector[0] * factor,
        vector[1] * factor,
        vector[2] * factor,
    )


def _dot(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(_dot(vector, vector))
    if length <= 1e-12:
        raise ValueError("Expected a non-zero geometric direction")
    return (
        vector[0] / length,
        vector[1] / length,
        vector[2] / length,
    )
