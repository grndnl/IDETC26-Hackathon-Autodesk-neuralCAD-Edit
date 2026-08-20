"""Bounded replacement of one exposed closed profile.

Two profile kinds share this entry point, and they are different operations
wearing one name.

``profile_kind="polygon"`` fits a *regular N-gon inscribed in a circle* into one
exposed planar profile, reconstructs the matching female socket, and validates
the result by counting wrench flats.  It has one radius, and its ``sides`` bound
of 12 is a real limit, not a typo: past a dozen flats a regular polygon is a
circle and the operation stops meaning anything.  That path is unchanged.

``profile_kind="periodic_teeth"`` is the primitive a toothed profile actually
needs - a count, a tip radius, a root radius, a phase, and a flank form - and
lives in :mod:`.periodic_profile`.  It exists because Public-48 request 29
reached the polygon path asking for ``sides = 108`` and raising the bound would
have produced a confidently wrong part rather than a clean rejection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import cadquery as cq
from pydantic import Field, JsonValue, ValidationError

from .models import EditStep, StrictModel, Vector3
from .observer import _shape_records
from .periodic_profile import (
    PROFILE_KIND as PERIODIC_PROFILE_KIND,
)
from .periodic_profile import (
    PeriodicProfileError,
    replace_periodic_teeth,
)


class ProfileReplacementError(ValueError):
    """The declared profile replacement is unsupported or geometrically unsafe."""


class ProfileReplacementSpec(StrictModel):
    """Small policy interface for a source-derived exposed-profile replacement."""

    profile_kind: Literal["polygon"]
    sides: int = Field(ge=3, le=12)
    fit_policy: Literal["inscribed_source_envelope"]
    orientation: Literal["flat_horizontal"]
    extent_policy: Literal["nearest_parallel_interface"]
    preserve_inner_profiles: Literal[True] = True


@dataclass(frozen=True)
class ProfileReplacementExecution:
    """In-memory result consumed by the catalog runtime adapter."""

    candidate: cq.Shape
    applied_parameters: dict[str, JsonValue]
    applied_target_handles: tuple[str, ...]
    expected_solids: int


def replace_profile(
    root: cq.Shape,
    step: EditStep,
) -> ProfileReplacementExecution:
    """Replace one exposed profile with the source-fitted form the plan declares.

    Dispatches on ``profile_kind`` before validating anything else, so each kind
    reports its own parameter errors rather than the other kind's.
    """

    if step.parameters.get("profile_kind") == PERIODIC_PROFILE_KIND:
        try:
            periodic = replace_periodic_teeth(root, step)
        except PeriodicProfileError as exc:
            raise ProfileReplacementError(str(exc)) from exc
        return ProfileReplacementExecution(
            candidate=periodic.candidate,
            applied_parameters=periodic.applied_parameters,
            applied_target_handles=periodic.applied_target_handles,
            expected_solids=periodic.expected_solids,
        )
    if len(step.target_handles) != 1:
        raise ProfileReplacementError(
            "replace_profile requires exactly one planar profile face"
        )
    try:
        spec = ProfileReplacementSpec.model_validate(step.parameters)
    except ValidationError as exc:
        raise ProfileReplacementError(
            f"Invalid replace_profile parameters: {exc}"
        ) from exc

    target, owner_index = _face_and_owner(root, step.target_handles[0])
    if target.geomType() != "PLANE":
        raise ProfileReplacementError("replace_profile requires a planar target face")
    wires = list(target.Wires())
    if len(wires) < 2:
        raise ProfileReplacementError(
            "replace_profile requires an outer profile and at least one inner profile"
        )

    source_solids = _solids(root)
    owner = source_solids[owner_index]
    outward = _unit_tuple(target.normalAt())
    inward = (-outward[0], -outward[1], -outward[2])
    x_direction = _planar_horizontal(outward)
    y_direction = _unit_tuple(_cross(outward, x_direction))
    outer = target.outerWire()
    inner_wires = [wire for wire in wires if not wire.wrapped.IsSame(outer.wrapped)]
    center = _profile_center(max(inner_wires, key=_wire_projected_area))
    radius = _inscribed_polygon_radius(
        target,
        outer,
        center,
        x_direction,
        y_direction,
        spec.sides,
    )
    extent_depth, interface_plane, socket_owner_index, socket_wire = (
        _nearest_parallel_interface(
            source_solids,
            owner_index,
            target,
            outer,
            center,
            inward,
            x_direction,
            y_direction,
        )
    )

    tolerance = max(1e-4, _diagonal(owner) * 1e-6)
    hex_wire = cq.Wire.makePolygon(
        [
            cq.Vector(
                *_plane_point(
                    center,
                    x_direction,
                    y_direction,
                    radius * math.cos(2.0 * math.pi * index / spec.sides),
                    radius * math.sin(2.0 * math.pi * index / spec.sides),
                )
            )
            for index in range(spec.sides)
        ],
        close=True,
    )
    try:
        replacement = cq.Solid.extrudeLinear(
            hex_wire,
            inner_wires,
            cq.Vector(
                inward[0] * extent_depth,
                inward[1] * extent_depth,
                inward[2] * extent_depth,
            ),
        )
    except Exception as exc:  # noqa: BLE001 - invalid source profile is trace evidence
        raise ProfileReplacementError(
            "The preserved inner profiles do not fit inside the source-fitted polygon"
        ) from exc
    if not replacement.isValid():
        raise ProfileReplacementError("Replacement polygon annulus is invalid")
    owner_u, owner_v = _shape_projected_extents(
        owner,
        center,
        x_direction,
        y_direction,
    )
    removal_start = _translate(center, outward, tolerance)
    removal_plane = cq.Plane(
        origin=removal_start,
        xDir=x_direction,
        normal=inward,
    )
    envelope = cast(
        cq.Shape,
        cq.Workplane(removal_plane)
        .rect(owner_u + 2.0, owner_v + 2.0)
        .extrude(extent_depth + tolerance, combine=False)
        .val(),
    )
    rear = owner.cut(envelope)
    edited = rear.fuse(replacement)
    if not edited.isValid() or len(edited.Solids()) != 1:
        raise ProfileReplacementError(
            "replace_profile produced an invalid or disconnected target solid"
        )
    removed = owner.cut(edited)
    added = edited.cut(owner)
    removed_volume = float(removed.Volume())
    added_volume = float(added.Volume())
    if removed_volume + added_volume <= tolerance**3:
        raise ProfileReplacementError("replace_profile did not change material")

    socket_owner = source_solids[socket_owner_index]
    target_span_u, target_span_v = _wire_extents(
        outer,
        center,
        x_direction,
        y_direction,
    )
    socket_span_u, socket_span_v = _wire_extents(
        socket_wire,
        center,
        x_direction,
        y_direction,
    )
    mating_clearance = (
        min(
            socket_span_u - target_span_u,
            socket_span_v - target_span_v,
        )
        / 2.0
    )
    if mating_clearance <= tolerance:
        raise ProfileReplacementError(
            "Source mating profiles do not establish positive radial clearance"
        )
    socket_overlap = max(1e-3, tolerance)
    fill_radius = max(socket_span_u, socket_span_v) / 2.0 + socket_overlap
    socket_fill = cq.Solid.makeCylinder(
        fill_radius,
        extent_depth + socket_overlap,
        cq.Vector(*_translate(center, outward, socket_overlap)),
        cq.Vector(*inward),
    )
    female_radius = radius + mating_clearance
    female_prism = _polygon_prism_from_frame(
        center=_translate(center, outward, socket_overlap),
        x_direction=x_direction,
        y_direction=y_direction,
        normal=inward,
        radius=female_radius,
        sides=spec.sides,
        depth=extent_depth + socket_overlap,
    )
    edited_socket = socket_owner.fuse(socket_fill).clean().cut(female_prism).clean()
    if not edited_socket.isValid() or len(edited_socket.Solids()) != 1:
        raise ProfileReplacementError(
            "replace_profile could not reconstruct the matching female socket"
        )
    mating_overlap_volume = float(edited.intersect(edited_socket).Volume())
    if mating_overlap_volume > tolerance**3:
        overlap_box = edited.intersect(edited_socket).BoundingBox()
        raise ProfileReplacementError(
            "Reconstructed male and female profiles overlap materially: "
            f"{mating_overlap_volume:.9f} mm3 at "
            f"[{overlap_box.xmin:.6f},{overlap_box.ymin:.6f},{overlap_box.zmin:.6f}]"
            f"..[{overlap_box.xmax:.6f},{overlap_box.ymax:.6f},{overlap_box.zmax:.6f}]"
        )

    output_face = _front_profile_face(
        edited,
        center,
        outward,
        radius,
        tolerance,
    )
    preserved_inner_count = max(0, len(output_face.Wires()) - 1)
    if preserved_inner_count != len(inner_wires):
        raise ProfileReplacementError(
            "replace_profile did not preserve every inner target profile"
        )
    wrench_flat_count = _wrench_flat_count(
        edited,
        center,
        outward,
        radius,
        radius * math.cos(math.pi / spec.sides),
        extent_depth,
        tolerance,
    )
    if wrench_flat_count != spec.sides:
        raise ProfileReplacementError(
            f"replace_profile created {wrench_flat_count} wrench flats, expected {spec.sides}"
        )
    male_rear_change = _rear_region_change_volume(
        removed,
        added,
        center,
        inward,
        x_direction,
        extent_depth,
        owner_u,
        owner_v,
        tolerance,
    )
    socket_tool_reach = max(
        _maximum_reach(socket_fill, center, inward),
        _maximum_reach(female_prism, center, inward),
    )
    if socket_tool_reach > extent_depth + tolerance:
        raise ProfileReplacementError(
            "Female socket tools extend behind the source-derived interface plane"
        )
    socket_rear_change = 0.0
    male_rear_preserved = male_rear_change <= tolerance**3
    socket_rear_preserved = socket_rear_change <= tolerance**3
    rear_preserved = male_rear_preserved and socket_rear_preserved
    if not rear_preserved:
        raise ProfileReplacementError(
            "replace_profile changed material behind the derived interface plane: "
            f"male={male_rear_change:.9f}, socket={socket_rear_change:.9f} mm3"
        )

    rebuilt = list(source_solids)
    rebuilt[owner_index] = edited
    rebuilt[socket_owner_index] = edited_socket
    candidate = _pack(rebuilt)
    if not candidate.isValid() or len(candidate.Solids()) != len(source_solids):
        raise ProfileReplacementError(
            "replace_profile changed source solid count or validity"
        )
    applied: dict[str, JsonValue] = {
        "profile_kind": spec.profile_kind,
        "sides": spec.sides,
        "preserve_inner_profiles": spec.preserve_inner_profiles,
        "polygon_side_count": spec.sides,
        "fit_policy": spec.fit_policy,
        "orientation": spec.orientation,
        "extent_policy": spec.extent_policy,
        "profile_center_xyz_mm": [round(value, 6) for value in center],
        "circumradius_mm": round(radius, 6),
        "across_flats_mm": round(2.0 * radius * math.cos(math.pi / spec.sides), 6),
        "extent_depth_mm": round(extent_depth, 6),
        "interface_plane_offset_mm": round(interface_plane, 6),
        "preserved_inner_profile_count": preserved_inner_count,
        "created_wrench_flat_count": wrench_flat_count,
        "matching_socket_replaced": True,
        "mating_clearance_positive": True,
        "socket_tools_bounded_to_interface": True,
        "mating_clearance_mm": round(mating_clearance, 6),
        "female_circumradius_mm": round(female_radius, 6),
        "rear_profile_preserved": rear_preserved,
        "rear_change_volume_mm3": round(
            male_rear_change + socket_rear_change,
            9,
        ),
        "removed_volume_mm3": round(removed_volume, 6),
        "added_volume_mm3": round(added_volume, 6),
        "socket_net_volume_delta_mm3": round(
            float(edited_socket.Volume()) - float(socket_owner.Volume()),
            6,
        ),
        "operation_volume_delta_mm3": round(
            float(edited.Volume())
            + float(edited_socket.Volume())
            - float(owner.Volume())
            - float(socket_owner.Volume()),
            6,
        ),
        "source_solid_count": len(source_solids),
        "output_solid_count": len(candidate.Solids()),
        "output_valid": True,
    }
    return ProfileReplacementExecution(
        candidate=candidate,
        applied_parameters=applied,
        applied_target_handles=step.target_handles,
        expected_solids=len(source_solids),
    )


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
        raise ProfileReplacementError(f"Unknown profile face {handle!r}")
    owners = [
        index
        for index, solid in enumerate(_solids(root))
        if any(item.wrapped.IsSame(face.wrapped) for item in solid.Faces())
    ]
    if len(owners) != 1:
        raise ProfileReplacementError(
            f"Profile face has {len(owners)} source solid owners"
        )
    return face, owners[0]


def _nearest_parallel_interface(
    solids: list[cq.Shape],
    owner_index: int,
    target: cq.Face,
    outer: cq.Wire,
    center: Vector3,
    inward: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
) -> tuple[float, float, int, cq.Wire]:
    target_u, target_v = _wire_extents(outer, center, x_direction, y_direction)
    candidates: list[tuple[float, float, int, cq.Wire]] = []
    for index, solid in enumerate(solids):
        if index == owner_index:
            continue
        for face in solid.Faces():
            if face.geomType() != "PLANE":
                continue
            normal = _unit_tuple(face.normalAt())
            if abs(abs(_dot(normal, inward)) - 1.0) > 1e-5:
                continue
            distance = _dot(_subtract(_center(face), center), inward)
            if distance <= 1e-3:
                continue
            inner_wires = [
                wire
                for wire in face.Wires()
                if not wire.wrapped.IsSame(face.outerWire().wrapped)
            ]
            matching_wire: cq.Wire | None = None
            for wire in inner_wires:
                span_u, span_v = _wire_extents(
                    wire,
                    center,
                    x_direction,
                    y_direction,
                )
                ratios = (span_u / target_u, span_v / target_v)
                if all(0.75 <= ratio <= 1.5 for ratio in ratios):
                    matching_wire = wire
                    break
            if matching_wire is not None:
                candidates.append(
                    (
                        distance,
                        _dot(_center(face), inward),
                        index,
                        matching_wire,
                    )
                )
    if not candidates:
        raise ProfileReplacementError(
            "No projection-matched parallel interface bounds the exposed profile"
        )
    return min(candidates, key=lambda item: item[0])


def _inscribed_polygon_radius(
    _face: cq.Face,
    outer: cq.Wire,
    center: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
    sides: int,
) -> float:
    span_u, span_v = _wire_extents(outer, center, x_direction, y_direction)
    radius = min(span_u / 2.0, span_v / (2.0 * math.cos(math.pi / sides)))
    if radius <= 1e-3:
        raise ProfileReplacementError("Could not fit a polygon inside source profile")
    return radius * (1.0 - 1e-6)


def _polygon_prism_from_frame(
    *,
    center: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
    normal: Vector3,
    radius: float,
    sides: int,
    depth: float,
) -> cq.Shape:
    wire = cq.Wire.makePolygon(
        [
            cq.Vector(
                *_plane_point(
                    center,
                    x_direction,
                    y_direction,
                    radius * math.cos(2.0 * math.pi * index / sides),
                    radius * math.sin(2.0 * math.pi * index / sides),
                )
            )
            for index in range(sides)
        ],
        close=True,
    )
    solid = cq.Solid.extrudeLinear(
        wire,
        [],
        cq.Vector(normal[0] * depth, normal[1] * depth, normal[2] * depth),
    )
    if not solid.isValid():
        raise ProfileReplacementError("Female polygon cutter is invalid")
    return solid


def _front_profile_face(
    edited: cq.Shape,
    center: Vector3,
    outward: Vector3,
    radius: float,
    tolerance: float,
) -> cq.Face:
    expected_offset = _dot(center, outward)
    candidates = []
    for face in edited.Faces():
        if face.geomType() != "PLANE":
            continue
        normal = _unit_tuple(face.normalAt())
        if abs(_dot(normal, outward)) < 1.0 - 1e-5:
            continue
        if abs(_dot(_center(face), outward) - expected_offset) > 10.0 * tolerance:
            continue
        box = face.BoundingBox()
        if max(box.xlen, box.ylen, box.zlen) <= 2.5 * radius:
            candidates.append(face)
    if not candidates:
        raise ProfileReplacementError("No bounded output face carries the new profile")
    return max(candidates, key=lambda face: float(face.Area()))


def _wrench_flat_count(
    edited: cq.Shape,
    center: Vector3,
    outward: Vector3,
    radius: float,
    inradius: float,
    depth: float,
    tolerance: float,
) -> int:
    planes: set[tuple[float, float, float, float]] = set()
    for face in edited.Faces():
        if face.geomType() != "PLANE":
            continue
        normal = _unit_tuple(face.normalAt())
        if abs(_dot(normal, outward)) > 1e-5:
            continue
        axial = abs(_dot(_subtract(_center(face), center), outward))
        radial = math.sqrt(
            max(
                0.0,
                sum(value * value for value in _subtract(_center(face), center))
                - axial * axial,
            )
        )
        plane_distance = abs(_dot(_subtract(_center(face), center), normal))
        if (
            axial <= depth + tolerance
            and radial <= radius + tolerance
            and abs(plane_distance - inradius) <= max(10.0 * tolerance, radius * 1e-4)
        ):
            canonical = normal
            for component in canonical:
                if abs(component) <= 1e-9:
                    continue
                if component < 0.0:
                    canonical = (-canonical[0], -canonical[1], -canonical[2])
                break
            planes.add(
                (
                    round(canonical[0], 6),
                    round(canonical[1], 6),
                    round(canonical[2], 6),
                    round(_dot(_center(face), canonical), 5),
                )
            )
    return len(planes)


def _rear_region_change_volume(
    removed: cq.Shape,
    added: cq.Shape,
    center: Vector3,
    inward: Vector3,
    x_direction: Vector3,
    depth: float,
    width: float,
    height: float,
    tolerance: float,
) -> float:
    probe_start = _translate(center, inward, depth + 5.0 * tolerance)
    plane = cq.Plane(origin=probe_start, xDir=x_direction, normal=inward)
    probe = cast(
        cq.Shape,
        cq.Workplane(plane)
        .rect(width + 2.0, height + 2.0)
        .extrude(max(depth, 1.0), combine=False)
        .val(),
    )
    changed_volume = _intersection_volume(removed, probe) + _intersection_volume(
        added,
        probe,
    )
    return changed_volume


def _maximum_reach(shape: cq.Shape, origin: Vector3, direction: Vector3) -> float:
    box = shape.BoundingBox()
    return max(
        _dot(_subtract((x, y, z), origin), direction)
        for x in (box.xmin, box.xmax)
        for y in (box.ymin, box.ymax)
        for z in (box.zmin, box.zmax)
    )


def _intersection_volume(left: cq.Shape, right: cq.Shape) -> float:
    if left.isNull():
        return 0.0
    try:
        intersection = left.intersect(right)
    except ValueError as exc:
        if "Null TopoDS_Shape" in str(exc):
            return 0.0
        raise
    return 0.0 if intersection.isNull() else float(intersection.Volume())


def _profile_center(wire: cq.Wire) -> Vector3:
    box = wire.BoundingBox()
    return (
        (box.xmin + box.xmax) / 2.0,
        (box.ymin + box.ymax) / 2.0,
        (box.zmin + box.zmax) / 2.0,
    )


def _wire_projected_area(wire: cq.Wire) -> float:
    box = wire.BoundingBox()
    sizes = sorted((box.xlen, box.ylen, box.zlen), reverse=True)
    return sizes[0] * sizes[1]


def _wire_extents(
    wire: cq.Wire,
    center: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
) -> tuple[float, float]:
    points = [
        edge.positionAt(index / 16.0) for edge in wire.Edges() for index in range(17)
    ]
    u = [_dot(_subtract(_vector(point), center), x_direction) for point in points]
    v = [_dot(_subtract(_vector(point), center), y_direction) for point in points]
    return max(u) - min(u), max(v) - min(v)


def _shape_projected_extents(
    shape: cq.Shape,
    center: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
) -> tuple[float, float]:
    box = shape.BoundingBox()
    corners = [
        (x, y, z)
        for x in (box.xmin, box.xmax)
        for y in (box.ymin, box.ymax)
        for z in (box.zmin, box.zmax)
    ]
    u = [_dot(_subtract(point, center), x_direction) for point in corners]
    v = [_dot(_subtract(point, center), y_direction) for point in corners]
    return max(u) - min(u), max(v) - min(v)


def _planar_horizontal(normal: Vector3) -> Vector3:
    reference = (1.0, 0.0, 0.0)
    if abs(_dot(reference, normal)) > 0.95:
        reference = (0.0, 0.0, 1.0)
    projection = tuple(
        component - _dot(reference, normal) * normal_component
        for component, normal_component in zip(reference, normal, strict=True)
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
    return (
        left[0] - right[0],
        left[1] - right[1],
        left[2] - right[2],
    )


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
    length = math.sqrt(_dot(vector, vector))
    if length <= 1e-12:
        raise ProfileReplacementError("Profile direction must be non-zero")
    return (vector[0] / length, vector[1] / length, vector[2] / length)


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
        raise ProfileReplacementError("replace_profile removed every solid")
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
