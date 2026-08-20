"""Coaxial cylindrical-surface families derived from one source B-rep.

A cylindrical face is the only analytic surface whose *axis line* and *radius*
together define a hole or a pin outright, and those two numbers are what a
request such as "connect the two holes", "insert screws in both holes" or "add a
pin into the bearing" has to resolve against.  This module turns the raw
cylindrical faces of a solid into that relation:

1. every cylindrical face is reduced to a canonical axis line, a radius, an
   axial extent, and a role (``bore`` for a concave face with material outside
   it, ``boss`` for a convex face with material inside it);
2. faces are bucketed by (axis line, radius, role);
3. within a bucket the axial extents are merged and the *gaps* between the
   merged extents are reported.

Nothing here reads a request, a request id, or any ground-truth geometry; the
input is one imported solid and the deterministic handles the observer already
assigned to its faces.

Handle stability
----------------
This module never contributes to ``observer._raw_feature``'s payload, which is
both the sort key and the hash preimage of every feature handle in the system.
It consumes handles; it never influences them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cylinder  # ty: ignore[unresolved-import]
from OCP.TopAbs import TopAbs_REVERSED  # ty: ignore[unresolved-import]
from pydantic import JsonValue

from .models import (
    AxialInterval,
    CoaxialBoreFamily,
    CylindricalSurface,
    SurfaceRole,
    Vector3,
)

COORDINATE_DECIMALS = 6
"""Rounding used for every emitted coordinate, matching ``observer._vector``."""

DIRECTION_SIGN_EPSILON = 1.0e-9
"""Below this a rounded direction component is treated as exactly zero.

Identical to the threshold ``observer._canonical_direction`` has always applied
to plane normals, so a cylinder axis and a plane normal are canonicalised by one
rule and an axis agrees with its own negation.
"""

AXIS_ANGULAR_TOLERANCE_RAD = 1.0e-5
"""Two axes count as parallel below this angle (5.7e-4 degrees).

The floor is set by the quantisation this module applies itself: rounding each
direction component to 1e-6 can move two bit-different copies of one axis into
adjacent buckets, which is up to ~1.7e-6 rad apart.  1e-5 rad leaves six times
that margin and is still far below any misalignment a designer could intend -
0.0006 degrees is not a distinction any drawing makes.
"""

AXIS_POSITION_TOLERANCE_MM = 1.0e-2
"""Two parallel axes count as the same line below this perpendicular distance.

The bound follows from ``AXIS_ANGULAR_TOLERANCE_RAD``, not from the distance
measurement: the foot of the perpendicular from the origin moves by roughly
``|location| * angle``, so an axis stored 1000 mm from the origin and parallel to
within 1e-5 rad can place its foot 1e-2 mm away.  Anything tighter would split a
genuine family on a large part.  Ten micrometres remains orders of magnitude
below the smallest separation two distinct CAD features are ever given.
"""

RADIUS_TOLERANCE_MM = 1.0e-4
"""Two cylinders count as the same size below this radius difference.

0.1 um is below every manufacturing tolerance and every dimension a request can
state, and well above the 1e-6 mm rounding the observer already applies.
"""

SEGMENT_MERGE_TOLERANCE_MM = 1.0e-3
"""Axial intervals closer than this are one occupied segment, not two.

A single bore is routinely split into two or more faces at a seam or at a
tangency; the abutting interval ends then differ only by import noise.  1 um
merges those without ever swallowing a real gap, the smallest of which in the
public benchmark parts is 0.08 mm - eighty times larger.
"""

MIN_FAMILY_MEMBERS = 2
"""A family is a relation between faces, so a lone cylinder is not one."""

PLANNER_FAMILY_LIMIT = 6
"""Cap on the families transmitted to a model.

Benchmark parts carry up to 31 families, most of them 0.2 mm edge blends split
across a seam; transmitting all of them would add several times the rest of the
compact inventory in characters.  Six is the smallest cap that still carries
every separated family of the widest diameter on each of the parts examined -
the worst case is a linkage whose five 8.8 mm pin families all rank above its
smaller bores - and it holds the block near two kilobytes.
"""


def canonical_direction(vector: Sequence[float]) -> Vector3:
    """Return a direction in the harness-wide canonical sign convention.

    The first component whose rounded magnitude exceeds
    ``DIRECTION_SIGN_EPSILON`` is forced non-negative, so a direction and its
    negation collapse onto one representative.
    """

    direction = [round(float(item), COORDINATE_DECIMALS) for item in vector]
    for component in direction:
        if abs(component) < DIRECTION_SIGN_EPSILON:
            continue
        if component < 0:
            direction = [-item for item in direction]
        break
    return (direction[0], direction[1], direction[2])


def canonical_sign(vector: Sequence[float]) -> float:
    """Return the flip ``canonical_direction`` would apply to ``vector``."""

    for component in (round(float(item), COORDINATE_DECIMALS) for item in vector):
        if abs(component) < DIRECTION_SIGN_EPSILON:
            continue
        return -1.0 if component < 0 else 1.0
    return 1.0


def cylinder_axis_and_radius(face: Any) -> tuple[Vector3, float] | None:
    """Return the canonical axis direction and radius of a cylindrical face.

    Returns ``None`` for every surface that is not a cylinder.  This is the
    single entry point the observer uses to enrich a face record, so the axis a
    ``GeometricFeature`` reports and the axis a family is bucketed on can never
    drift apart.
    """

    adaptor = _cylinder_adaptor(face)
    if adaptor is None:
        return None
    cylinder = adaptor.Cylinder()
    axis = cylinder.Axis().Direction()
    direction = canonical_direction((axis.X(), axis.Y(), axis.Z()))
    return direction, round(float(cylinder.Radius()), COORDINATE_DECIMALS)


def cylindrical_surface(handle: str, face: Any) -> CylindricalSurface | None:
    """Reduce one cylindrical face to its canonical axis line and extent."""

    adaptor = _cylinder_adaptor(face)
    if adaptor is None:
        return None
    cylinder = adaptor.Cylinder()
    axis = cylinder.Axis()
    raw = (axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z())
    sign = canonical_sign(raw)
    unit = (raw[0] * sign, raw[1] * sign, raw[2] * sign)
    location = (axis.Location().X(), axis.Location().Y(), axis.Location().Z())

    # Foot of the perpendicular from the world origin onto the axis line; this
    # makes (direction, foot) a canonical name for the infinite line.
    offset = _dot(location, unit)
    foot = tuple(location[index] - offset * unit[index] for index in range(3))

    # The v parameter of a cylinder is the signed distance along its own axis
    # from its own location point, so the face's restricted v range gives the
    # exact axial extent - unlike a world bounding box, which inflates the
    # extent by the radius whenever the axis is not world-aligned.
    first = offset + adaptor.FirstVParameter() * sign
    last = offset + adaptor.LastVParameter() * sign
    return CylindricalSurface(
        handle=handle,
        surface_role=_surface_role(cylinder, face),
        radius_mm=round(float(cylinder.Radius()), COORDINATE_DECIMALS),
        axis_direction_xyz=canonical_direction(raw),
        axis_point_xyz_mm=_rounded(foot),
        axial_start_mm=round(min(first, last), COORDINATE_DECIMALS),
        axial_end_mm=round(max(first, last), COORDINATE_DECIMALS),
        area_mm2=round(float(face.Area()), COORDINATE_DECIMALS),
    )


def cylindrical_surfaces(
    records: Sequence[tuple[str, Any]],
) -> tuple[CylindricalSurface, ...]:
    """Reduce every cylindrical face in ``(handle, face)`` records."""

    surfaces = [
        surface
        for handle, face in records
        if (surface := cylindrical_surface(handle, face)) is not None
    ]
    return tuple(sorted(surfaces, key=_surface_order))


def coaxial_bore_families(
    surfaces: Sequence[CylindricalSurface],
    *,
    min_members: int = MIN_FAMILY_MEMBERS,
) -> tuple[CoaxialBoreFamily, ...]:
    """Bucket cylindrical surfaces into coaxial families and measure their gaps.

    Pure: it reads only the reduced surfaces, so it is fully testable without a
    CAD kernel.  Bucketing is by (axis line, radius, role); a bore and a boss on
    one axis are two families because a pin inside a hole is not one feature.
    """

    buckets: list[list[CylindricalSurface]] = []
    for surface in sorted(surfaces, key=_surface_order):
        for bucket in buckets:
            if _same_axis_line(bucket[0], surface):
                bucket.append(surface)
                break
        else:
            buckets.append([surface])

    families: list[CoaxialBoreFamily] = []
    for bucket in buckets:
        if len(bucket) < min_members:
            continue
        leader = bucket[0]
        segments = _merge_intervals(
            [(item.axial_start_mm, item.axial_end_mm) for item in bucket]
        )
        gaps = [
            (segments[index][1], segments[index + 1][0])
            for index in range(len(segments) - 1)
        ]
        families.append(
            CoaxialBoreFamily(
                family_id="",
                surface_role=leader.surface_role,
                radius_mm=leader.radius_mm,
                diameter_mm=round(leader.radius_mm * 2.0, COORDINATE_DECIMALS),
                axis_direction_xyz=leader.axis_direction_xyz,
                axis_point_xyz_mm=leader.axis_point_xyz_mm,
                member_handles=tuple(item.handle for item in bucket),
                occupied_segments=tuple(
                    _interval(leader, start, end) for start, end in segments
                ),
                gaps=tuple(_interval(leader, start, end) for start, end in gaps),
                total_span_mm=round(
                    segments[-1][1] - segments[0][0], COORDINATE_DECIMALS
                ),
                max_gap_mm=round(
                    max((end - start for start, end in gaps), default=0.0),
                    COORDINATE_DECIMALS,
                ),
                total_area_mm2=round(
                    math.fsum(item.area_mm2 for item in bucket), COORDINATE_DECIMALS
                ),
            )
        )
    ranked = sorted(families, key=_family_order)
    return tuple(
        family.model_copy(update={"family_id": f"CB{index:02d}"})
        for index, family in enumerate(ranked, start=1)
    )


def detect_bore_families(
    records: Sequence[tuple[str, Any]],
    *,
    min_members: int = MIN_FAMILY_MEMBERS,
) -> tuple[CoaxialBoreFamily, ...]:
    """Detect coaxial families straight from ``(handle, face)`` records."""

    return coaxial_bore_families(cylindrical_surfaces(records), min_members=min_members)


def bore_family_payload(
    families: Sequence[CoaxialBoreFamily],
    *,
    limit: int = PLANNER_FAMILY_LIMIT,
) -> list[dict[str, JsonValue]]:
    """Return the ranked, capped, handle-free evidence block for a prompt.

    Families are already ranked by :func:`coaxial_bore_families`: separated
    families first, then descending radius and span.  The exact member handles
    are withheld exactly as every other planner-facing payload withholds them.
    """

    payload: list[dict[str, JsonValue]] = []
    for family in list(families)[: max(limit, 0)]:
        payload.append(
            {
                "family_ref": family.family_id,
                "surface_role": family.surface_role,
                "diameter_mm": family.diameter_mm,
                "axis_direction_xyz": list(family.axis_direction_xyz),
                "axis_point_xyz_mm": list(family.axis_point_xyz_mm),
                "member_face_count": len(family.member_handles),
                "occupied_axis_intervals": [
                    [interval.start_mm, interval.end_mm]
                    for interval in family.occupied_segments
                ],
                "gaps": [_interval_payload(interval) for interval in family.gaps],
                "max_gap_mm": family.max_gap_mm,
            }
        )
    return payload


def _interval_payload(interval: AxialInterval) -> dict[str, JsonValue]:
    return {
        "start_xyz_mm": list(interval.start_xyz_mm),
        "end_xyz_mm": list(interval.end_xyz_mm),
        "length_mm": interval.length_mm,
    }


def _cylinder_adaptor(face: Any) -> Any | None:
    wrapped = getattr(face, "wrapped", None)
    if wrapped is None:
        return None
    adaptor = BRepAdaptor_Surface(wrapped)
    if adaptor.GetType() != GeomAbs_Cylinder:
        return None
    return adaptor


def _surface_role(cylinder: Any, face: Any) -> SurfaceRole:
    """Classify a cylindrical face as a bore (concave) or a boss (convex).

    The geometric normal of a ``gp_Cylinder`` points away from its axis when its
    local frame is right-handed and toward the axis when it is not; the face's
    own orientation flips that again.  The product is the outward normal of the
    solid, and a face whose outward normal points at its axis has material
    outside it - a bore.
    """

    frame_sign = 1.0 if cylinder.Position().Direct() else -1.0
    face_sign = -1.0 if face.wrapped.Orientation() == TopAbs_REVERSED else 1.0
    return "boss" if frame_sign * face_sign > 0.0 else "bore"


def _same_axis_line(left: CylindricalSurface, right: CylindricalSurface) -> bool:
    if left.surface_role != right.surface_role:
        return False
    if abs(left.radius_mm - right.radius_mm) > RADIUS_TOLERANCE_MM:
        return False
    alignment = min(1.0, abs(_dot(left.axis_direction_xyz, right.axis_direction_xyz)))
    if math.acos(alignment) > AXIS_ANGULAR_TOLERANCE_RAD:
        return False
    return (
        _perpendicular_distance(
            right.axis_point_xyz_mm,
            left.axis_point_xyz_mm,
            left.axis_direction_xyz,
        )
        <= AXIS_POSITION_TOLERANCE_MM
    )


def _perpendicular_distance(
    point: Vector3,
    origin: Vector3,
    direction: Vector3,
) -> float:
    delta = tuple(point[index] - origin[index] for index in range(3))
    norm = math.sqrt(_dot(direction, direction))
    unit = tuple(item / norm for item in direction) if norm > 0.0 else (0.0, 0.0, 0.0)
    along = _dot(delta, unit)
    radial = tuple(delta[index] - along * unit[index] for index in range(3))
    return math.sqrt(_dot(radial, radial))


def _merge_intervals(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + SEGMENT_MERGE_TOLERANCE_MM:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _interval(
    leader: CylindricalSurface,
    start: float,
    end: float,
) -> AxialInterval:
    return AxialInterval(
        start_mm=round(start, COORDINATE_DECIMALS),
        end_mm=round(end, COORDINATE_DECIMALS),
        length_mm=round(end - start, COORDINATE_DECIMALS),
        start_xyz_mm=_point_at(leader, start),
        end_xyz_mm=_point_at(leader, end),
    )


def _point_at(leader: CylindricalSurface, distance: float) -> Vector3:
    return _rounded(
        tuple(
            leader.axis_point_xyz_mm[index]
            + distance * leader.axis_direction_xyz[index]
            for index in range(3)
        )
    )


def _surface_order(surface: CylindricalSurface) -> tuple[Any, ...]:
    return (
        surface.surface_role,
        -surface.radius_mm,
        surface.axis_direction_xyz,
        surface.axis_point_xyz_mm,
        surface.axial_start_mm,
        surface.handle,
    )


def _family_order(family: CoaxialBoreFamily) -> tuple[Any, ...]:
    """Rank separated families first, then by descending size.

    A family with a gap is the only kind that states something the per-face
    records cannot - that two features sit on one axis with space between them -
    so it always outranks a continuous surface split across a seam.  Within that,
    radius then span order by structural significance, which is what pushes the
    0.2 mm edge blends of a linkage below its 8.8 mm pins.  Role is deliberately
    not a ranking key: "connect the two holes" wants bores and "heads on the long
    pins" wants bosses, and the evidence layer does not read the request.
    """

    return (
        0 if family.gaps else 1,
        -family.radius_mm,
        -family.total_span_mm,
        family.surface_role,
        family.axis_direction_xyz,
        family.axis_point_xyz_mm,
        family.member_handles,
    )


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _rounded(vector: Sequence[float]) -> Vector3:
    values = [round(float(item), COORDINATE_DECIMALS) for item in vector]
    return (values[0], values[1], values[2])
