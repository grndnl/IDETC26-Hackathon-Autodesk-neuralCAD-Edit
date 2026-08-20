"""Repeated-feature periodicity measured from one source B-rep.

The harness forbids a model from reading counts off pixels and points it at the
deterministic inventory instead - which, until now, published no repetition at
all.  A 27-tooth sprocket reaches the planner as a histogram of circular-edge
radii with ``count: 54`` and no statement that 54 is 2x27.

This module measures the repetition directly.  Every circular edge is reduced to
a centre, a radius, and a plane axis; equal edges sharing an axis direction are
bucketed; and each bucket is tested for

* a **rotational** ring - centres equidistant from one axis line at a constant
  angular pitch, reported as a fold order, pitch, and phase; or
* a **linear** run - centres collinear at a constant spacing.

Only exact repetition is published.  The rotational test uses the circular-mean
resultant, which is 1.0 for a perfect ring and degrades smoothly, so the
threshold rejects an approximate pattern instead of rounding it to a count.

Nothing here reads a request, a request id, or ground-truth geometry.

Handle stability
----------------
Like :mod:`.bore_families`, this module consumes the handles the observer has
already assigned and never contributes to the payload they are hashed from.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from typing import Any

from OCP.BRepAdaptor import BRepAdaptor_Curve  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Circle  # ty: ignore[unresolved-import]
from pydantic import JsonValue

from .bore_families import (
    COORDINATE_DECIMALS,
    RADIUS_TOLERANCE_MM,
    canonical_direction,
)
from .models import CircularEdge, PeriodicFamily, Vector3

AXIS_PARALLEL_TOLERANCE = 1.0e-5
"""Two circle axes count as parallel below this deviation of ``|cos|`` from 1.

Set to match the direction rounding this module and the observer share: a
component rounded to 1e-6 can move a bit-different copy of one axis by ~1.7e-6
rad, whose cosine deviates by ~1e-12; 1e-5 leaves an enormous margin while still
excluding any orientation a designer would call different.
"""

MIN_RING_MEMBERS = 3
"""Two circles are a mirror pair, not a pattern."""

MIN_ROTATIONAL_ORDER = 3
"""Order 2 is a mirror; it says nothing a bounding box does not already say."""

RING_RADIAL_SPREAD_FRACTION = 0.02
"""Members must sit on one ring to within 2% of its radius.

The instances of a genuine circular pattern are placed by an exact rotation, so
their radial spread is float noise.  Two percent tolerates a coarse STEP
round-trip without admitting a scatter of unrelated holes that merely happen to
share a diameter.
"""

ROTATIONAL_RESULTANT_THRESHOLD = 0.999
"""Minimum circular-mean resultant for a published rotational order.

``R(n) = |mean(exp(i*n*theta))|`` is exactly 1 for instances at a perfect
``360/n`` pitch.  R = 0.999 corresponds to an RMS angular error of about 2.6
degrees divided by the order, which on a 27-fold ring is 0.1 degrees - tight
enough that only an exact pattern is reported as one.
"""

LINEAR_COLLINEARITY_FRACTION = 0.02
"""Members must sit on one line to within 2% of the run's own length."""

LINEAR_SPACING_SPREAD_FRACTION = 0.02
"""Consecutive spacings must agree to within 2% of their mean."""

LINEAR_STATION_MERGE_FRACTION = 0.01
"""Projected centres closer than this fraction of the run collapse to one station.

The two rims of one through hole project to the same point exactly, so any small
value serves; one percent of the run stays far below the spacing of two adjacent
stations on the parts examined.
"""

MIN_LINEAR_MEMBERS = 3
"""Two instances define a spacing but not a pattern."""

PLANNER_PERIODIC_LIMIT = 4
"""Cap on the families transmitted to a model.

The block exists to state counts the model must not invent, and one part rarely
carries more than a couple of exact patterns worth naming; four bounds the block
below half a kilobyte while covering every part in the public set.
"""

_MIN_LENGTH = 1.0e-12


def circular_edge(handle: str, edge: Any) -> CircularEdge | None:
    """Reduce one circular edge to its centre, radius, and plane axis."""

    wrapped = getattr(edge, "wrapped", None)
    if wrapped is None:
        return None
    adaptor = BRepAdaptor_Curve(wrapped)
    if adaptor.GetType() != GeomAbs_Circle:
        return None
    circle = adaptor.Circle()
    axis = circle.Axis()
    location = circle.Location()
    sweep = abs(adaptor.LastParameter() - adaptor.FirstParameter())
    return CircularEdge(
        handle=handle,
        radius_mm=round(float(circle.Radius()), COORDINATE_DECIMALS),
        center_xyz_mm=_rounded((location.X(), location.Y(), location.Z())),
        axis_direction_xyz=canonical_direction(
            (axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z())
        ),
        sweep_deg=round(math.degrees(sweep), COORDINATE_DECIMALS),
    )


def circular_edges(records: Sequence[tuple[str, Any]]) -> tuple[CircularEdge, ...]:
    """Reduce every circular edge in ``(handle, edge)`` records."""

    edges = [
        found
        for handle, edge in records
        if (found := circular_edge(handle, edge)) is not None
    ]
    return tuple(sorted(edges, key=_edge_order))


def periodic_families(
    edges: Sequence[CircularEdge],
) -> tuple[PeriodicFamily, ...]:
    """Group equal coaxial circles and report exact rotational or linear runs.

    Pure: it reads only the reduced edges, so it is fully testable without a CAD
    kernel.
    """

    buckets: list[list[CircularEdge]] = []
    for edge in sorted(edges, key=_edge_order):
        for bucket in buckets:
            if _same_pattern_bucket(bucket[0], edge):
                bucket.append(edge)
                break
        else:
            buckets.append([edge])

    families: list[PeriodicFamily] = []
    for bucket in buckets:
        if len(bucket) < MIN_RING_MEMBERS:
            continue
        family = _rotational_family(bucket) or _linear_family(bucket)
        if family is not None:
            families.append(family)
    ranked = sorted(families, key=_family_order)
    return tuple(
        family.model_copy(update={"family_id": f"PF{index:02d}"})
        for index, family in enumerate(ranked, start=1)
    )


def detect_periodic_families(
    records: Sequence[tuple[str, Any]],
) -> tuple[PeriodicFamily, ...]:
    """Detect periodic families straight from ``(handle, edge)`` records."""

    return periodic_families(circular_edges(records))


def dominant_rotational_orders(
    families: Sequence[PeriodicFamily],
) -> dict[tuple[Vector3, int], int]:
    """Map each detected rotational axis to its highest published order.

    Keyed by the canonical axis direction and the rounded ring radius so that two
    observations of the same part agree even when the member handles differ.
    """

    orders: dict[tuple[Vector3, int], int] = {}
    for family in families:
        if family.kind != "rotational" or family.ring_radius_mm is None:
            continue
        key = (family.axis_direction_xyz, int(round(family.ring_radius_mm)))
        orders[key] = max(orders.get(key, 0), family.order)
    return orders


def periodic_family_payload(
    families: Sequence[PeriodicFamily],
    *,
    limit: int = PLANNER_PERIODIC_LIMIT,
) -> list[dict[str, JsonValue]]:
    """Return the ranked, capped, handle-free evidence block for a prompt.

    Families that agree on kind, order, axis, and ring are collapsed to one
    entry.  A sprocket tooth carries five distinct blend radii, so its 27-fold
    pattern is detected five times; repeating "27" five times would spend the
    whole cap restating one count instead of naming the part's other patterns.
    """

    grouped: list[tuple[PeriodicFamily, int]] = []
    seen: dict[tuple[Any, ...], int] = {}
    for family in families:
        key = _payload_key(family)
        position = seen.get(key)
        if position is None:
            seen[key] = len(grouped)
            grouped.append((family, 1))
        else:
            leader, count = grouped[position]
            grouped[position] = (leader, count + 1)

    payload: list[dict[str, JsonValue]] = []
    for family, coincident in grouped[: max(limit, 0)]:
        record: dict[str, JsonValue] = {
            "family_ref": family.family_id,
            "kind": family.kind,
            "order": family.order,
            "member_count": len(family.member_handles),
            "member_circle_radius_mm": family.member_radius_mm,
            "axis_direction_xyz": list(family.axis_direction_xyz),
            "axis_point_xyz_mm": list(family.axis_point_xyz_mm),
            "reference_direction_xyz": list(family.reference_direction_xyz),
            "regularity": family.regularity,
        }
        if coincident > 1:
            record["coincident_family_count"] = coincident
        if family.ring_radius_mm is not None:
            record["ring_radius_mm"] = family.ring_radius_mm
        if family.pitch_deg is not None:
            record["pitch_deg"] = family.pitch_deg
        if family.phase_deg is not None:
            record["phase_deg"] = family.phase_deg
        if family.pitch_mm is not None:
            record["pitch_mm"] = family.pitch_mm
        payload.append(record)
    return payload


def _payload_key(family: PeriodicFamily) -> tuple[Any, ...]:
    return (
        family.kind,
        family.order,
        family.axis_direction_xyz,
        None if family.ring_radius_mm is None else round(family.ring_radius_mm, 3),
        None if family.pitch_mm is None else round(family.pitch_mm, 3),
    )


def _rotational_family(bucket: Sequence[CircularEdge]) -> PeriodicFamily | None:
    axis = bucket[0].axis_direction_xyz
    unit = _normalized(axis)
    centre = _mean(tuple(edge.center_xyz_mm for edge in bucket))
    radii = [_radial_distance(edge.center_xyz_mm, centre, unit) for edge in bucket]
    mean_radius = math.fsum(radii) / len(radii)
    if mean_radius < _MIN_LENGTH:
        return None
    if (max(radii) - min(radii)) / mean_radius > RING_RADIAL_SPREAD_FRACTION:
        return None

    reference, cross = _plane_basis(unit)
    angles = [
        _angle(edge.center_xyz_mm, centre, unit, reference, cross) for edge in bucket
    ]
    # The fundamental order is the *smallest* n whose resultant saturates: a
    # 27-fold ring of 54 co-angular arcs also saturates at n = 54, and reporting
    # 54 would claim twice as many teeth as the part has.  The search starts at
    # 1 rather than at ``MIN_ROTATIONAL_ORDER`` so that a mirror pair is found to
    # be 2-fold and discarded, instead of being mistaken for its own multiple.
    best: tuple[int, float, float] | None = None
    for order in range(1, len(bucket) + 1):
        if len(bucket) % order:
            continue
        resultant = _resultant(angles, order)
        if abs(resultant) < ROTATIONAL_RESULTANT_THRESHOLD:
            continue
        pitch = 360.0 / order
        phase = math.degrees(cmath.phase(resultant)) / order
        best = (order, abs(resultant), phase % pitch)
        break
    if best is None or best[0] < MIN_ROTATIONAL_ORDER:
        return None
    order, resultant_value, phase = best
    return PeriodicFamily(
        family_id="",
        kind="rotational",
        order=order,
        member_handles=tuple(edge.handle for edge in bucket),
        member_radius_mm=bucket[0].radius_mm,
        axis_direction_xyz=axis,
        axis_point_xyz_mm=_rounded(centre),
        reference_direction_xyz=_rounded(reference),
        ring_radius_mm=round(mean_radius, COORDINATE_DECIMALS),
        pitch_deg=round(360.0 / order, COORDINATE_DECIMALS),
        phase_deg=round(phase, COORDINATE_DECIMALS),
        regularity=round(resultant_value, COORDINATE_DECIMALS),
    )


def _linear_family(bucket: Sequence[CircularEdge]) -> PeriodicFamily | None:
    """Report an evenly spaced collinear run of equal coaxial circles.

    Centres are first projected onto the plane normal to the members' own circle
    axis, because a through hole contributes one rim at each end of its bore and
    the two rims would otherwise read as two parallel rows rather than one
    pattern.  Projected centres that coincide are one *station*; the reported
    order counts stations, not rims.
    """

    if len(bucket) < MIN_LINEAR_MEMBERS:
        return None
    plane_axis = _normalized(bucket[0].axis_direction_xyz)
    projected = [
        _subtract(
            edge.center_xyz_mm,
            _scaled(plane_axis, _dot(edge.center_xyz_mm, plane_axis)),
        )
        for edge in bucket
    ]
    first, last = _extreme_pair(projected)
    span_vector = _subtract(last, first)
    span = _length(span_vector)
    if span < _MIN_LENGTH:
        return None
    unit = _scaled(span_vector, 1.0 / span)
    if any(
        _radial_distance(point, first, unit) > span * LINEAR_COLLINEARITY_FRACTION
        for point in projected
    ):
        return None

    order = sorted(range(len(bucket)), key=lambda index: _dot(projected[index], unit))
    stations: list[float] = []
    for index in order:
        position = _dot(projected[index], unit)
        if stations and position - stations[-1] <= span * LINEAR_STATION_MERGE_FRACTION:
            continue
        stations.append(position)
    if len(stations) < MIN_LINEAR_MEMBERS:
        return None
    spacings = [
        stations[index + 1] - stations[index] for index in range(len(stations) - 1)
    ]
    mean_spacing = math.fsum(spacings) / len(spacings)
    if mean_spacing < _MIN_LENGTH:
        return None
    spread = (max(spacings) - min(spacings)) / mean_spacing
    if spread > LINEAR_SPACING_SPREAD_FRACTION:
        return None
    origin = _add(first, _scaled(unit, stations[0]))
    return PeriodicFamily(
        family_id="",
        kind="linear",
        order=len(stations),
        member_handles=tuple(bucket[index].handle for index in order),
        member_radius_mm=bucket[0].radius_mm,
        axis_direction_xyz=canonical_direction(unit),
        axis_point_xyz_mm=_rounded(origin),
        reference_direction_xyz=bucket[0].axis_direction_xyz,
        pitch_mm=round(mean_spacing, COORDINATE_DECIMALS),
        regularity=round(1.0 - spread, COORDINATE_DECIMALS),
    )


def _same_pattern_bucket(left: CircularEdge, right: CircularEdge) -> bool:
    if abs(left.radius_mm - right.radius_mm) > RADIUS_TOLERANCE_MM:
        return False
    alignment = abs(_dot(left.axis_direction_xyz, right.axis_direction_xyz))
    return abs(alignment - 1.0) <= AXIS_PARALLEL_TOLERANCE


def _plane_basis(unit: Vector3) -> tuple[Vector3, Vector3]:
    """Return a deterministic orthonormal pair spanning the plane of ``unit``."""

    seed_index = min(range(3), key=lambda index: abs(unit[index]))
    seed: Vector3 = (
        1.0 if seed_index == 0 else 0.0,
        1.0 if seed_index == 1 else 0.0,
        1.0 if seed_index == 2 else 0.0,
    )
    reference = _normalized(_cross(seed, unit))
    return reference, _cross(unit, reference)


def _resultant(angles: Sequence[float], order: int) -> complex:
    total = sum(cmath.exp(1j * order * angle) for angle in angles)
    return total / len(angles)


def _angle(
    point: Vector3,
    origin: Vector3,
    unit: Vector3,
    reference: Vector3,
    cross: Vector3,
) -> float:
    delta = _subtract(point, origin)
    planar = _subtract(delta, _scaled(unit, _dot(delta, unit)))
    return math.atan2(_dot(planar, cross), _dot(planar, reference))


def _extreme_pair(points: Sequence[Vector3]) -> tuple[Vector3, Vector3]:
    best = (points[0], points[0])
    best_distance = -1.0
    for left in points:
        for right in points:
            distance = _length(_subtract(right, left))
            if distance > best_distance + _MIN_LENGTH:
                best_distance = distance
                best = (left, right)
    return best


def _radial_distance(point: Vector3, origin: Vector3, unit: Vector3) -> float:
    delta = _subtract(point, origin)
    return _length(_subtract(delta, _scaled(unit, _dot(delta, unit))))


def _edge_order(edge: CircularEdge) -> tuple[Any, ...]:
    return (
        -edge.radius_mm,
        edge.axis_direction_xyz,
        edge.center_xyz_mm,
        edge.handle,
    )


def _family_order(family: PeriodicFamily) -> tuple[Any, ...]:
    return (
        -family.order,
        -len(family.member_handles),
        -family.member_radius_mm,
        family.kind,
        family.axis_direction_xyz,
        family.axis_point_xyz_mm,
        family.member_handles,
    )


def _mean(points: Sequence[Vector3]) -> Vector3:
    count = float(len(points))
    return (
        math.fsum(point[0] for point in points) / count,
        math.fsum(point[1] for point in points) / count,
        math.fsum(point[2] for point in points) / count,
    )


def _add(left: Vector3, right: Vector3) -> Vector3:
    return (left[0] + right[0], left[1] + right[1], left[2] + right[2])


def _subtract(left: Vector3, right: Vector3) -> Vector3:
    return (left[0] - right[0], left[1] - right[1], left[2] - right[2])


def _scaled(vector: Vector3, factor: float) -> Vector3:
    return (vector[0] * factor, vector[1] * factor, vector[2] * factor)


def _cross(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _length(vector: Vector3) -> float:
    return math.sqrt(_dot(vector, vector))


def _normalized(vector: Vector3) -> Vector3:
    norm = _length(vector)
    if norm < _MIN_LENGTH:
        return (0.0, 0.0, 0.0)
    return _scaled(vector, 1.0 / norm)


def _rounded(vector: Sequence[float]) -> Vector3:
    values = [round(float(item), COORDINATE_DECIMALS) for item in vector]
    return (values[0], values[1], values[2])
