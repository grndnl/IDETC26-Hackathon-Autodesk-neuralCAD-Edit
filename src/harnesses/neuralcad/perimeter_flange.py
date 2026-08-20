"""Construct an open-center perimeter flange from a complete bounded face."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import cadquery as cq
from pydantic import Field, JsonValue, ValidationError

from .models import EditStep, StrictModel, Vector3
from .observer import _shape_records


class PerimeterFlangeError(ValueError):
    """A perimeter flange cannot be derived or verified safely."""


class PerimeterFlangeSpec(StrictModel):
    """Explicit request values; source geometry supplies every profile relation."""

    width_mm: float = Field(gt=0.0)
    thickness_mm: float = Field(gt=0.0)
    hole_count: Literal[4]
    hole_diameter_mm: float = Field(gt=0.0)
    hole_edge_offset_mm: float = Field(gt=0.0)
    preserve_inner_openings: Literal[True] = True


@dataclass(frozen=True)
class PerimeterFlangeExecution:
    """In-memory result consumed by the catalog runtime adapter."""

    candidate: cq.Shape
    applied_parameters: dict[str, JsonValue]
    applied_target_handles: tuple[str, ...]
    expected_solids: int


def construct_perimeter_flange(
    root: cq.Shape,
    step: EditStep,
) -> PerimeterFlangeExecution:
    """Offset the source footprint, preserve its openings, and cut four holes."""

    if len(step.target_handles) != 1:
        raise PerimeterFlangeError(
            "construct_perimeter_flange requires exactly one planar host face"
        )
    try:
        spec = PerimeterFlangeSpec.model_validate(step.parameters)
    except ValidationError as exc:
        raise PerimeterFlangeError(
            f"Invalid construct_perimeter_flange parameters: {exc}"
        ) from exc
    target, owner_index = _face_and_owner(root, step.target_handles[0])
    if target.geomType() != "PLANE":
        raise PerimeterFlangeError(
            "construct_perimeter_flange requires a planar host face"
        )
    wires = list(target.Wires())
    outer = target.outerWire()
    inner_wires = [wire for wire in wires if not wire.wrapped.IsSame(outer.wrapped)]
    if not inner_wires:
        raise PerimeterFlangeError(
            "Open-center perimeter flange requires a source inner opening"
        )
    source_solids = _solids(root)
    owner = source_solids[owner_index]
    outward = _unit_tuple(target.normalAt())
    inward = (-outward[0], -outward[1], -outward[2])
    x_direction = _planar_horizontal(outward)
    y_direction = _unit_tuple(_cross(outward, x_direction))
    center = _wire_center(outer)
    source_u, source_v = _wire_bounds(outer, center, x_direction, y_direction)
    offset_outer = _outward_offset_wire(
        outer,
        center,
        x_direction,
        y_direction,
        source_u,
        source_v,
        spec.width_mm,
    )
    outer_u, outer_v = _wire_bounds(
        offset_outer,
        center,
        x_direction,
        y_direction,
    )
    expected_u = source_u[1] - source_u[0] + 2.0 * spec.width_mm
    expected_v = source_v[1] - source_v[0] + 2.0 * spec.width_mm
    actual_u = outer_u[1] - outer_u[0]
    actual_v = outer_v[1] - outer_v[0]
    if not math.isclose(actual_u, expected_u, abs_tol=1e-4) or not math.isclose(
        actual_v,
        expected_v,
        abs_tol=1e-4,
    ):
        raise PerimeterFlangeError(
            "Offset flange footprint does not match the requested width"
        )

    flange = cq.Solid.extrudeLinear(
        offset_outer,
        inner_wires,
        cq.Vector(
            inward[0] * spec.thickness_mm,
            inward[1] * spec.thickness_mm,
            inward[2] * spec.thickness_mm,
        ),
    )
    if not flange.isValid():
        raise PerimeterFlangeError("Perimeter flange extrusion is invalid")
    edited = owner.fuse(flange).clean()
    if not edited.isValid() or len(edited.Solids()) != 1:
        raise PerimeterFlangeError(
            "Perimeter flange did not connect to exactly one host solid"
        )

    radius = spec.hole_diameter_mm / 2.0
    if spec.hole_edge_offset_mm <= radius:
        raise PerimeterFlangeError(
            "Mounting-hole center offset must exceed the hole radius"
        )
    hole_uv = (
        (outer_u[0] + spec.hole_edge_offset_mm, outer_v[0] + spec.hole_edge_offset_mm),
        (outer_u[1] - spec.hole_edge_offset_mm, outer_v[0] + spec.hole_edge_offset_mm),
        (outer_u[0] + spec.hole_edge_offset_mm, outer_v[1] - spec.hole_edge_offset_mm),
        (outer_u[1] - spec.hole_edge_offset_mm, outer_v[1] - spec.hole_edge_offset_mm),
    )
    tolerance = max(1e-4, _diagonal(owner) * 1e-6)
    for u, v in hole_uv:
        point = _plane_point(center, x_direction, y_direction, u, v)
        cutter = cq.Solid.makeCylinder(
            radius,
            spec.thickness_mm + 2.0 * tolerance,
            cq.Vector(*_translate(point, outward, tolerance)),
            cq.Vector(*inward),
        )
        edited = edited.cut(cutter)
    if not edited.isValid() or len(edited.Solids()) != 1:
        raise PerimeterFlangeError(
            "Mounting-hole cuts invalidated or disconnected the flange"
        )

    cap = _flange_cap_face(
        edited,
        center,
        outward,
        actual_u,
        actual_v,
        tolerance,
    )
    mounting_holes = _matching_circle_count(cap, radius)
    if mounting_holes != spec.hole_count:
        raise PerimeterFlangeError(
            f"Flange cap exposes {mounting_holes} mounting holes, expected 4"
        )
    output_inner_count = max(0, len(cap.Wires()) - 1 - mounting_holes)
    if output_inner_count != len(inner_wires):
        raise PerimeterFlangeError(
            "Perimeter flange did not preserve every source inner opening"
        )

    rebuilt = list(source_solids)
    rebuilt[owner_index] = edited
    candidate = _pack(rebuilt)
    if not candidate.isValid() or len(candidate.Solids()) != len(source_solids):
        raise PerimeterFlangeError(
            "Perimeter flange changed source validity or solid count"
        )
    volume_delta = float(edited.Volume()) - float(owner.Volume())
    if volume_delta <= 0.0:
        raise PerimeterFlangeError("Perimeter flange did not add net material")
    support_bbox_preserved = _normal_bounds(owner, outward) == _normal_bounds(
        edited,
        outward,
    )
    if not support_bbox_preserved:
        raise PerimeterFlangeError(
            "Perimeter flange changed the source support-depth bounds"
        )
    applied: dict[str, JsonValue] = {
        "width_mm": spec.width_mm,
        "thickness_mm": spec.thickness_mm,
        "hole_count": spec.hole_count,
        "hole_diameter_mm": spec.hole_diameter_mm,
        "hole_edge_offset_mm": spec.hole_edge_offset_mm,
        "preserve_inner_openings": spec.preserve_inner_openings,
        "thickness_direction": "into_host_support_depth",
        "support_bbox_preserved": support_bbox_preserved,
        "source_inner_opening_count": len(inner_wires),
        "preserved_inner_opening_count": output_inner_count,
        "output_mounting_hole_count": mounting_holes,
        "outer_size_uv_mm": [round(actual_u, 6), round(actual_v, 6)],
        "source_size_uv_mm": [
            round(source_u[1] - source_u[0], 6),
            round(source_v[1] - source_v[0], 6),
        ],
        "hole_centers_uv_mm": [[round(u, 6), round(v, 6)] for u, v in hole_uv],
        "connected_host_solid": True,
        "operation_volume_delta_mm3": round(volume_delta, 6),
        "source_solid_count": len(source_solids),
        "output_solid_count": len(candidate.Solids()),
        "output_valid": True,
    }
    return PerimeterFlangeExecution(
        candidate=candidate,
        applied_parameters=applied,
        applied_target_handles=step.target_handles,
        expected_solids=len(source_solids),
    )


def _outward_offset_wire(
    outer: cq.Wire,
    center: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
    source_u: tuple[float, float],
    source_v: tuple[float, float],
    width: float,
) -> cq.Wire:
    expected_u = source_u[1] - source_u[0] + 2.0 * width
    expected_v = source_v[1] - source_v[0] + 2.0 * width
    candidates = [
        wire
        for distance in (width, -width)
        for wire in outer.offset2D(distance, kind="intersection")
    ]
    if not candidates:
        raise PerimeterFlangeError("Could not offset the source outer footprint")
    return min(
        candidates,
        key=lambda wire: (
            abs(
                (
                    _wire_bounds(wire, center, x_direction, y_direction)[0][1]
                    - _wire_bounds(wire, center, x_direction, y_direction)[0][0]
                )
                - expected_u
            )
            + abs(
                (
                    _wire_bounds(wire, center, x_direction, y_direction)[1][1]
                    - _wire_bounds(wire, center, x_direction, y_direction)[1][0]
                )
                - expected_v
            )
        ),
    )


def _flange_cap_face(
    owner: cq.Shape,
    center: Vector3,
    outward: Vector3,
    width: float,
    height: float,
    tolerance: float,
) -> cq.Face:
    expected_offset = _dot(center, outward)
    candidates = []
    for face in owner.Faces():
        if face.geomType() != "PLANE":
            continue
        normal = _unit_tuple(face.normalAt())
        if abs(_dot(normal, outward)) < 1.0 - 1e-5:
            continue
        if abs(_dot(_center(face), outward) - expected_offset) > 10.0 * tolerance:
            continue
        box = face.BoundingBox()
        spans = sorted(
            value for value in (box.xlen, box.ylen, box.zlen) if value > 1e-5
        )
        if len(spans) == 2 and math.isclose(spans[0], min(width, height), abs_tol=1e-4):
            candidates.append(face)
    if not candidates:
        raise PerimeterFlangeError("No planar output cap proves the flange extent")
    return max(candidates, key=lambda face: float(face.Area()))


def _normal_bounds(shape: cq.Shape, normal: Vector3) -> tuple[float, float]:
    box = shape.BoundingBox()
    values = [
        _dot((x, y, z), normal)
        for x in (box.xmin, box.xmax)
        for y in (box.ymin, box.ymax)
        for z in (box.zmin, box.zmax)
    ]
    return round(min(values), 6), round(max(values), 6)


def _matching_circle_count(face: cq.Face, radius: float) -> int:
    outer = face.outerWire()
    count = 0
    for wire in face.Wires():
        if wire.wrapped.IsSame(outer.wrapped):
            continue
        edges = list(wire.Edges())
        if (
            len(edges) == 1
            and edges[0].geomType() == "CIRCLE"
            and math.isclose(float(edges[0].radius()), radius, abs_tol=1e-4)
        ):
            count += 1
    return count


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
        raise PerimeterFlangeError(f"Unknown flange host face {handle!r}")
    owners = [
        index
        for index, solid in enumerate(_solids(root))
        if any(candidate.wrapped.IsSame(face.wrapped) for candidate in solid.Faces())
    ]
    if len(owners) != 1:
        raise PerimeterFlangeError(f"Flange host has {len(owners)} solid owners")
    return face, owners[0]


def _wire_bounds(
    wire: cq.Wire,
    center: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
) -> tuple[tuple[float, float], tuple[float, float]]:
    points = [
        edge.positionAt(index / 16.0) for edge in wire.Edges() for index in range(17)
    ]
    u = [_dot(_subtract(_vector(point), center), x_direction) for point in points]
    v = [_dot(_subtract(_vector(point), center), y_direction) for point in points]
    return (min(u), max(u)), (min(v), max(v))


def _wire_center(wire: cq.Wire) -> Vector3:
    box = wire.BoundingBox()
    return (
        (box.xmin + box.xmax) / 2.0,
        (box.ymin + box.ymax) / 2.0,
        (box.zmin + box.zmax) / 2.0,
    )


def _planar_horizontal(normal: Vector3) -> Vector3:
    reference = (1.0, 0.0, 0.0)
    if abs(_dot(reference, normal)) > 0.95:
        reference = (0.0, 1.0, 0.0)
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
        raise PerimeterFlangeError("Flange direction must be non-zero")
    return (
        vector[0] / magnitude,
        vector[1] / magnitude,
        vector[2] / magnitude,
    )


def _vector(value: Any) -> Vector3:
    return (float(value.x), float(value.y), float(value.z))


def _center(shape: cq.Shape) -> Vector3:
    return _vector(shape.Center())


def _diagonal(shape: cq.Shape) -> float:
    box = shape.BoundingBox()
    return math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2)


def _solids(shape: cq.Shape) -> list[cq.Shape]:
    return [cast(cq.Shape, solid) for solid in shape.Solids()]


def _pack(solids: list[cq.Shape]) -> cq.Shape:
    if not solids:
        raise PerimeterFlangeError("construct_perimeter_flange removed every solid")
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
