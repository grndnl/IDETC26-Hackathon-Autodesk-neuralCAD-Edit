"""Source-only semantic descriptors for sharp linear CAD edges.

The resolver intentionally describes geometry rather than task-specific edge
numbers.  Callers must re-run it after every topology-changing operation.

Every probe in this module ultimately asks OpenCascade whether a point lies in
the solid.  ``cq.Shape.isInside`` rebuilds a ``BRepClass3d_SolidClassifier``
per call and ``cq.Shape.BoundingBox`` runs the exact (expensive) bound solver
per call, so a naive resolve over an assembly-sized B-rep costs hours.  Both
are invariant for an immutable shape, so :class:`_SolidProbe` builds them once
and replays them, and points that provably fall outside every solid bound skip
the kernel entirely.  The answers are identical to ``cq.Shape.isInside``.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any, Literal, cast

import cadquery as cq
from OCP.BRepClass3d import BRepClass3d_SolidClassifier  # ty: ignore[unresolved-import]
from OCP.gp import gp_Pnt  # ty: ignore[unresolved-import]
from OCP.TopAbs import TopAbs_IN  # ty: ignore[unresolved-import]

from .observer import _shape_records

Axis = Literal["x", "y", "z"]
CornerKind = Literal["convex", "concave", "ambiguous"]

Bounds = tuple[float, float, float, float, float, float]
Point = tuple[float, float, float]

_CLASSIFIER_TOLERANCE_MM = 1.0e-6
"""Containment tolerance ``cq.Shape.isInside`` passes to OpenCascade."""

_BOUNDS_MARGIN_MM = 1.0e-3
"""Slack added to a cached solid bound before a point is rejected as outside.

Only points further outside than this skip the kernel, so the shortcut stays a
conservative superset of everything the classifier could call inside or on a
face.
"""

_PROBE_MEMO_LIMIT = 500_000
"""Cap on remembered point answers so a long-lived probe cannot grow forever."""


@dataclass(frozen=True)
class LineEdgeSemantic:
    """A deterministic, source-scoped description of one sharp line edge."""

    handle: str
    support_face_handles: tuple[str, str]
    length_mm: float
    midpoint_xyz_mm: tuple[float, float, float]
    direction_xyz: tuple[float, float, float]
    dominant_axis: Axis | None
    corner_kind: CornerKind
    exterior: bool


class _SolidProbe:
    """Reusable point-in-solid oracle and bound cache for one shape.

    The probe holds no reference to the ``cq.Shape`` it describes so that
    :data:`_PROBE_BY_SHAPE` can drop it as soon as the shape is collected.
    """

    __slots__ = ("_bounds", "_classifier", "_memo", "diagonal_mm")

    def __init__(self, shape: cq.Shape) -> None:
        box = shape.BoundingBox()
        self.diagonal_mm = math.dist(
            (box.xmin, box.ymin, box.zmin),
            (box.xmax, box.ymax, box.zmax),
        )
        self._bounds = _material_bounds(shape, _padded_bounds(box))
        self._classifier = BRepClass3d_SolidClassifier(shape.wrapped)
        self._memo: dict[Point, bool] = {}

    def is_inside(self, point: cq.Vector) -> bool:
        """Return ``cq.Shape.isInside`` for ``point`` without rebuilding state."""

        key = (point.x, point.y, point.z)
        remembered = self._memo.get(key)
        if remembered is not None:
            return remembered
        answer = self._classify(key)
        if len(self._memo) < _PROBE_MEMO_LIMIT:
            self._memo[key] = answer
        return answer

    def _classify(self, key: Point) -> bool:
        if not any(_within(bound, key) for bound in self._bounds):
            return False
        self._classifier.Perform(gp_Pnt(*key), _CLASSIFIER_TOLERANCE_MM)
        state = self._classifier.State()
        return bool(state == TopAbs_IN or self._classifier.IsOnAFace())


_PROBE_BY_SHAPE: weakref.WeakKeyDictionary[cq.Shape, _SolidProbe] = (
    weakref.WeakKeyDictionary()
)


def _probe_for(shape: cq.Shape) -> _SolidProbe:
    """Return the cached probe for ``shape``, building it on first use."""

    cached = _PROBE_BY_SHAPE.get(shape)
    if cached is not None:
        return cached
    probe = _SolidProbe(shape)
    _PROBE_BY_SHAPE[shape] = probe
    return probe


def _material_bounds(shape: cq.Shape, fallback: Bounds) -> tuple[Bounds, ...]:
    """Return per-solid bounds that jointly cover every face of ``shape``.

    A point outside all of them is outside the shape and off every one of its
    faces, so the classifier cannot call it inside.  A shape whose solids do
    not carry all of its faces (a compound holding loose shells, say) keeps the
    single whole-shape bound instead, because a free face could still answer
    ``IsOnAFace`` outside the solids.
    """

    solids = shape.Solids()
    if not solids:
        return (fallback,)
    solid_faces = {face for solid in solids for face in solid.Faces()}
    if solid_faces != set(shape.Faces()):
        return (fallback,)
    return tuple(_padded_bounds(solid.BoundingBox()) for solid in solids)


def _padded_bounds(box: Any) -> Bounds:
    return (
        box.xmin - _BOUNDS_MARGIN_MM,
        box.ymin - _BOUNDS_MARGIN_MM,
        box.zmin - _BOUNDS_MARGIN_MM,
        box.xmax + _BOUNDS_MARGIN_MM,
        box.ymax + _BOUNDS_MARGIN_MM,
        box.zmax + _BOUNDS_MARGIN_MM,
    )


def _within(bound: Bounds, point: Point) -> bool:
    return (
        bound[0] <= point[0] <= bound[3]
        and bound[1] <= point[1] <= bound[4]
        and bound[2] <= point[2] <= bound[5]
    )


def resolve_line_edge_semantics(
    shape: cq.Shape,
    *,
    dominant_axis: Axis | None = None,
    exterior_only: bool = False,
) -> tuple[LineEdgeSemantic, ...]:
    """Describe line edges bounded by exactly two planar support faces.

    ``corner_kind`` is determined without face orientation assumptions.  Four
    small cross-section probes around the edge distinguish a convex outer
    corner (one material quadrant) from a concave/re-entrant corner (three).
    When ``exterior_only`` is set, both support-face outward normal rays must
    reach the bounding-box exterior without entering material; sealed internal
    airway/cavity edges are consequently excluded.
    """

    face_records = _shape_records("face", list(shape.Faces()))
    edge_records = _shape_records("edge", list(shape.Edges()))
    supports_by_edge = _planar_support_index(face_records)
    descriptor_by_handle: list[LineEdgeSemantic] = []
    for edge_handle, _, raw_edge in edge_records:
        edge = cast(cq.Edge, raw_edge)
        if edge.geomType() != "LINE":
            continue
        supports = _planar_supports(edge, supports_by_edge)
        if supports is None:
            continue
        support_handles, support_faces = supports
        direction = _line_direction(edge)
        edge_axis = _dominant_axis(direction)
        if dominant_axis is not None and edge_axis != dominant_axis:
            continue
        exterior = all(
            _support_reaches_exterior(shape, edge, face) for face in support_faces
        )
        # The exterior test is evaluated before ``corner_kind`` so a filtered
        # edge never pays for the four corner probes.  Both are pure functions
        # of the same shape, so the retained descriptors are unchanged.
        if exterior_only and not exterior:
            continue
        corner_kind = _corner_kind(_probe_for(shape), edge, support_faces)
        descriptor_by_handle.append(
            LineEdgeSemantic(
                handle=edge_handle,
                support_face_handles=support_handles,
                length_mm=round(float(edge.Length()), 6),
                midpoint_xyz_mm=_rounded_vector(edge.Center()),
                direction_xyz=_rounded_vector(direction),
                dominant_axis=edge_axis,
                corner_kind=corner_kind,
                exterior=exterior,
            )
        )
    return tuple(descriptor_by_handle)


def _planar_support_index(
    face_records: list[tuple[str, dict[str, object], object]],
) -> dict[cq.Edge, list[tuple[str, cq.Face]]]:
    """Map every edge to the planar faces it bounds, in ``face_records`` order.

    ``cq.Shape`` hashes on its ``TShape``/``Location`` pair and compares with
    ``isSame``, so this index answers exactly the ``edge.isSame(face_edge)``
    scan it replaces while visiting each planar face once instead of once per
    candidate edge.
    """

    index: dict[cq.Edge, list[tuple[str, cq.Face]]] = {}
    for handle, _, raw_face in face_records:
        face = cast(cq.Face, raw_face)
        if face.geomType() != "PLANE":
            continue
        for face_edge in dict.fromkeys(face.Edges()):
            index.setdefault(face_edge, []).append((handle, face))
    return index


def _planar_supports(
    edge: cq.Edge,
    supports_by_edge: dict[cq.Edge, list[tuple[str, cq.Face]]],
) -> tuple[tuple[str, str], tuple[cq.Face, cq.Face]] | None:
    supports = supports_by_edge.get(edge, [])
    if len(supports) != 2:
        return None
    first_handle, first_face = supports[0]
    second_handle, second_face = supports[1]
    return (first_handle, second_handle), (first_face, second_face)


def _corner_kind(
    probe: _SolidProbe,
    edge: cq.Edge,
    supports: tuple[cq.Face, cq.Face],
) -> CornerKind:
    normals = tuple(_unit(face.normalAt()) for face in supports)
    if abs(_dot(normals[0], normals[1])) > 1e-4:
        return "ambiguous"
    epsilon = _probe_distance(probe, edge)
    midpoint = edge.Center()
    occupied = sum(
        probe.is_inside(
            midpoint + epsilon * (first * normals[0] + second * normals[1]),
        )
        for first, second in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))
    )
    if occupied == 1:
        return "convex"
    if occupied == 3:
        return "concave"
    return "ambiguous"


def _support_reaches_exterior(
    shape: cq.Shape,
    edge: cq.Edge,
    face: cq.Face,
) -> bool:
    """Return whether an outward support normal has free space to the bbox."""

    probe = _probe_for(shape)
    normal = _unit(face.normalAt())
    diagonal = probe.diagonal_mm
    epsilon = _probe_distance(probe, edge)
    surface_point = _support_interior_point(probe, edge, face, normal, epsilon)
    # Starting from a point inside the support face matters at a concave edge:
    # the edge midpoint itself can also lie on material belonging to its other
    # support.  An internal cavity normal then crosses its opposite wall before
    # leaving the enclosing bounding box.
    steps = 96
    for index in range(1, steps + 1):
        distance = epsilon + diagonal * index / steps
        if probe.is_inside(surface_point + distance * normal):
            return False
    return True


def _support_interior_point(
    probe: _SolidProbe,
    edge: cq.Edge,
    face: cq.Face,
    normal: cq.Vector,
    epsilon: float,
) -> cq.Vector:
    """Move off the edge into the part of ``face`` bounding material."""

    midpoint = edge.Center()
    in_plane = _unit(_line_direction(edge).cross(normal))
    for sign in (1.0, -1.0):
        candidate = midpoint + sign * epsilon * in_plane
        candidate_vertex = cq.Vertex.makeVertex(*candidate.toTuple())
        on_support = float(face.distance(candidate_vertex)) <= epsilon * 1e-3
        if on_support and probe.is_inside(candidate - epsilon * normal):
            return candidate
    return midpoint


def _probe_distance(probe: _SolidProbe, edge: cq.Edge) -> float:
    return max(1e-5, min(float(edge.Length()) * 0.02, probe.diagonal_mm * 1e-3))


def _line_direction(edge: cq.Edge) -> cq.Vector:
    start, end = edge.Vertices()
    start_xyz = start.toTuple()
    end_xyz = end.toTuple()
    return _unit(cq.Vector(*(end_xyz[index] - start_xyz[index] for index in range(3))))


def _dominant_axis(vector: cq.Vector) -> Axis | None:
    components = (abs(vector.x), abs(vector.y), abs(vector.z))
    maximum = max(components)
    if maximum < 1.0 - 1e-6:
        return None
    return ("x", "y", "z")[components.index(maximum)]  # type: ignore[return-value]


def _unit(vector: cq.Vector) -> cq.Vector:
    length = vector.Length
    if length <= 1e-12:
        raise ValueError("Expected a non-zero geometric direction")
    return vector / length


def _dot(left: cq.Vector, right: cq.Vector) -> float:
    return left.x * right.x + left.y * right.y + left.z * right.z


def _rounded_vector(vector: cq.Vector) -> tuple[float, float, float]:
    x, y, z = vector.toTuple()
    return round(x, 6), round(y, 6), round(z, 6)
