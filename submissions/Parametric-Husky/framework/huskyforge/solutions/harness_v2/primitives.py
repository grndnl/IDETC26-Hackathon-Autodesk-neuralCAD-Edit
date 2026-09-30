"""Controller-owned typed CAD primitives.

The VLM selects a stable source feature and an operation.  This module validates
that small blueprint and compiles the executable CadQuery implementation.  The
provider therefore cannot invent coordinates or arbitrary Python in the typed
E16 path.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any

import cadquery as cq


_AXIS_VECTORS = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}
_BLUEPRINT_KEYS = frozenset({"operation", "feature_id", "through_axis"})


@dataclass(frozen=True)
class CompiledPrimitive:
    blueprint: dict[str, Any]
    code: str
    request_assertions: dict[str, Any]


def _as_tuple(value: Any) -> tuple[float, float, float]:
    if hasattr(value, "toTuple"):
        value = value.toTuple()
    elif all(hasattr(value, component) for component in ("X", "Y", "Z")):
        value = (value.X(), value.Y(), value.Z())
    return tuple(float(component) for component in value)


def _normal(face: cq.Face) -> tuple[float, float, float]:
    return _as_tuple(face.normalAt())


def locate_floor_face(shape: cq.Shape, descriptor: dict[str, Any]) -> cq.Face:
    """Locate one source face from exact geometric descriptors, never list order."""

    try:
        expected_area = float(descriptor["area_mm2"])
        expected_center = tuple(float(value) for value in descriptor["center_mm"])
        expected_normal = tuple(float(value) for value in descriptor["normal"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Floor-face descriptor is malformed") from error
    if len(expected_center) != 3 or len(expected_normal) != 3:
        raise ValueError("Floor-face center and normal must be 3-vectors")

    area_tolerance = max(1e-5, abs(expected_area) * 1e-8)
    linear_tolerance = 1e-5
    normal_tolerance = 1e-6
    matches: list[cq.Face] = []
    for face in shape.Faces():
        if str(face.geomType()) != "PLANE":
            continue
        center = _as_tuple(face.Center())
        try:
            normal = _normal(face)
        except Exception:
            continue
        if abs(float(face.Area()) - expected_area) > area_tolerance:
            continue
        if max(abs(left - right) for left, right in zip(center, expected_center, strict=True)) > linear_tolerance:
            continue
        if max(abs(left - right) for left, right in zip(normal, expected_normal, strict=True)) > normal_tolerance:
            continue
        matches.append(face)
    if len(matches) != 1:
        raise ValueError(
            f"Floor-face descriptor resolved to {len(matches)} faces; exactly one is required"
        )
    return matches[0]


def locate_cylindrical_face(shape: cq.Shape, descriptor: dict[str, Any]) -> cq.Face:
    """Resolve a localized complete cylinder using geometric descriptors."""

    try:
        expected_area = float(descriptor["face_area_mm2"])
        expected_center = tuple(float(value) for value in descriptor["face_center_mm"])
        expected_radius = float(descriptor["radius_mm"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Cylindrical feature descriptor is malformed") from error
    if len(expected_center) != 3 or expected_radius <= 0:
        raise ValueError("Cylindrical feature descriptor has invalid geometry")
    matches: list[cq.Face] = []
    for face in shape.Faces():
        if str(face.geomType()) != "CYLINDER":
            continue
        center = _as_tuple(face.Center())
        if abs(float(face.Area()) - expected_area) > max(1e-5, expected_area * 1e-8):
            continue
        if max(abs(left - right) for left, right in zip(center, expected_center, strict=True)) > 1e-5:
            continue
        try:
            from OCP.BRepAdaptor import BRepAdaptor_Surface

            observed_radius = float(
                BRepAdaptor_Surface(face.wrapped).Cylinder().Radius()
            )
        except Exception:
            continue
        if abs(observed_radius - expected_radius) > 1e-5:
            continue
        matches.append(face)
    if len(matches) != 1:
        raise ValueError(
            f"Cylindrical descriptor resolved to {len(matches)} faces; exactly one is required"
        )
    return matches[0]


def cylindrical_rim_edges(shape: cq.Shape, feature: dict[str, Any]) -> list[cq.Edge]:
    face = locate_cylindrical_face(shape, feature)
    radius = float(feature["radius_mm"])
    circumference = 2.0 * math.pi * radius
    rims: list[cq.Edge] = []
    for edge in face.Edges():
        if str(edge.geomType()) != "CIRCLE":
            continue
        try:
            observed_radius = float(edge.radius())
        except Exception:
            continue
        if abs(observed_radius - radius) > 1e-5:
            continue
        if float(edge.Length()) < circumference * 0.98:
            continue
        rims.append(edge)
    if len(rims) != 2:
        raise ValueError("Cylindrical feature did not resolve to two closed rim edges")
    return rims


def apply_hole_edge_chamfer(
    shape: cq.Shape,
    features: list[dict[str, Any]],
    distance_mm: float,
) -> cq.Shape:
    if distance_mm <= 0:
        raise ValueError("Chamfer distance must be positive")
    edges = [edge for feature in features for edge in cylindrical_rim_edges(shape, feature)]
    if not edges:
        raise ValueError("Chamfer operation resolved no hole rim edges")
    return cq.Workplane(obj=shape).newObject(edges).chamfer(distance_mm).val()


def _finite_vector(value: Any, label: str) -> tuple[float, float, float]:
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite 3-vector") from error
    if len(result) != 3 or not all(math.isfinite(component) for component in result):
        raise ValueError(f"{label} must be a finite 3-vector")
    return result


def _unit_vector(value: Any, label: str) -> tuple[float, float, float]:
    result = _finite_vector(value, label)
    magnitude = math.sqrt(sum(component * component for component in result))
    if abs(magnitude - 1.0) > 1e-6:
        raise ValueError(f"{label} must be a unit vector")
    return result


def locate_circular_rim_edge(shape: cq.Shape, feature: dict[str, Any]) -> cq.Edge:
    """Resolve exactly one circular source edge from a geometry-only descriptor."""

    if (
        feature.get("kind") != "analytic_rim_datum"
        or feature.get("rim_curve") != "circle"
        or feature.get("curve_type") != "CIRCLE"
    ):
        raise ValueError("Single-rim transition requires an analytic circle-rim datum")
    center = _finite_vector(feature.get("center_mm"), "Circle-rim center")
    try:
        radius = float(feature["radius_mm"])
        angular_span = float(feature["angular_span_degrees"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Analytic circle-rim descriptor is malformed") from error
    length = radius * math.radians(angular_span)
    if (
        not math.isfinite(radius)
        or not math.isfinite(length)
        or radius <= 0
        or length <= 0
        or angular_span > 360.0 + 1e-5
    ):
        raise ValueError("Analytic circle-rim descriptor has invalid geometry")
    matches: list[cq.Edge] = []
    for edge in shape.Edges():
        if str(edge.geomType()) != "CIRCLE":
            continue
        observed_center = _as_tuple(edge.Center())
        if max(
            abs(left - right)
            for left, right in zip(observed_center, center, strict=True)
        ) > 1e-5:
            continue
        try:
            observed_radius = float(edge.radius())
        except Exception:
            continue
        if abs(observed_radius - radius) > 1e-5:
            continue
        if abs(float(edge.Length()) - length) > max(1e-5, length * 1e-8):
            continue
        matches.append(edge)
    if len(matches) != 1:
        raise ValueError(
            f"Analytic circle-rim descriptor resolved to {len(matches)} edges; exactly one is required"
        )
    return matches[0]


def locate_single_linear_edge(shape: cq.Shape, feature: dict[str, Any]) -> cq.Edge:
    """Resolve a one-edge analytic chain without relying on entity order."""

    if (
        feature.get("kind") != "edge_chain_datum"
        or feature.get("chain_type") != "single_edge"
        or feature.get("edge_count") != 1
        or feature.get("curve_types") != ["LINE"]
        or feature.get("closed") is not False
    ):
        raise ValueError("Linear edge transition requires a one-LINE edge-chain datum")
    center = _finite_vector(feature.get("center_mm"), "Linear-edge center")
    endpoints = feature.get("endpoint_pair_mm")
    try:
        expected_endpoints = tuple(
            _finite_vector(item, "Linear-edge endpoint") for item in endpoints
        )
        expected_length = float(feature["length_mm"])
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("Linear edge-chain descriptor is malformed") from error
    if len(expected_endpoints) != 2 or expected_length <= 0:
        raise ValueError("Linear edge-chain descriptor has invalid geometry")
    expected_endpoint_set = {
        tuple(round(value, 6) for value in point) for point in expected_endpoints
    }
    matches: list[cq.Edge] = []
    for edge in shape.Edges():
        if str(edge.geomType()) != "LINE":
            continue
        if max(
            abs(left - right)
            for left, right in zip(_as_tuple(edge.Center()), center, strict=True)
        ) > 1e-5:
            continue
        if abs(float(edge.Length()) - expected_length) > max(
            1e-5, expected_length * 1e-8
        ):
            continue
        observed_endpoint_set = {
            tuple(round(value, 6) for value in _as_tuple(vertex.Center()))
            for vertex in edge.Vertices()
        }
        if observed_endpoint_set != expected_endpoint_set:
            continue
        matches.append(edge)
    if len(matches) != 1:
        raise ValueError(
            f"Linear edge-chain descriptor resolved to {len(matches)} edges; exactly one is required"
        )
    return matches[0]


def apply_single_edge_transition(
    shape: cq.Shape,
    feature: dict[str, Any],
    amount_mm: float,
    transition: str,
) -> cq.Shape:
    """Apply one explicit chamfer/fillet to a circle rim or linear edge atom."""

    if not math.isfinite(amount_mm) or amount_mm <= 0:
        raise ValueError("Edge-transition amount must be positive and finite")
    if feature.get("kind") == "analytic_rim_datum":
        edge = locate_circular_rim_edge(shape, feature)
        limit = float(feature["radius_mm"])
    elif feature.get("kind") == "edge_chain_datum":
        edge = locate_single_linear_edge(shape, feature)
        limit = float(feature["length_mm"]) / 2.0
    else:
        raise ValueError("Edge transition requires a supported analytic edge datum")
    if amount_mm >= limit:
        raise ValueError("Edge-transition amount exceeds the source-derived limit")
    selected = cq.Workplane(obj=shape).newObject([edge])
    if transition == "chamfer":
        result = selected.chamfer(amount_mm).val()
    elif transition == "fillet":
        result = selected.fillet(amount_mm).val()
    else:
        raise ValueError("Edge transition must be chamfer or fillet")
    if not result.isValid():
        raise ValueError("Edge transition produced an invalid shape")
    return result


def apply_single_rim_edge_transition(
    shape: cq.Shape,
    feature: dict[str, Any],
    amount_mm: float,
    transition: str,
) -> cq.Shape:
    """Chamfer or fillet one explicitly selected circular rim, never its mate."""

    if feature.get("kind") != "analytic_rim_datum":
        raise ValueError("Single-rim transition requires an analytic rim datum")
    return apply_single_edge_transition(shape, feature, amount_mm, transition)


def _outside_direction_at_interface(
    shape: cq.Shape,
    origin: tuple[float, float, float],
    candidate: tuple[float, float, float],
    *,
    probe_mm: float,
) -> tuple[float, float, float] | None:
    """Orient an otherwise neutral axis using source material on one side only."""

    positive = tuple(
        origin[index] + candidate[index] * probe_mm for index in range(3)
    )
    negative = tuple(
        origin[index] - candidate[index] * probe_mm for index in range(3)
    )
    positive_inside = bool(shape.isInside(cq.Vector(*positive), probe_mm / 10.0))
    negative_inside = bool(shape.isInside(cq.Vector(*negative), probe_mm / 10.0))
    if not positive_inside and negative_inside:
        return candidate
    if positive_inside and not negative_inside:
        return tuple(-value for value in candidate)
    return None


def _locate_analytic_axis_face(shape: cq.Shape, feature: dict[str, Any]) -> cq.Face:
    if (
        feature.get("kind") != "analytic_axis_datum"
        or feature.get("axis_source") != "cylinder"
        or feature.get("source_surface_type") != "CYLINDER"
    ):
        raise ValueError("Analytic axis datum is not cylinder-derived")
    axis_origin = _finite_vector(feature.get("axis_origin_mm"), "Axis origin")
    direction = _unit_vector(feature.get("axis_direction"), "Axis direction")
    try:
        radius = float(feature["radius_mm"])
        interval = tuple(float(value) for value in feature["extent_interval_mm"])
        bounds = feature["bounding_box_mm"]
        expected_bounds = tuple(
            float(value)
            for value in (*bounds["min_mm"], *bounds["max_mm"])
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Analytic axis descriptor is malformed") from error
    if len(interval) != 2 or interval[1] <= interval[0] or radius <= 0:
        raise ValueError("Analytic axis extent is invalid")
    expected_length = interval[1] - interval[0]
    matches: list[cq.Face] = []
    for face in shape.Faces():
        if str(face.geomType()) != "CYLINDER":
            continue
        try:
            from OCP.BRepAdaptor import BRepAdaptor_Surface

            cylinder = BRepAdaptor_Surface(face.wrapped).Cylinder()
            observed_radius = float(cylinder.Radius())
            observed_axis = cylinder.Axis()
            observed_direction = _unit_vector(
                _as_tuple(observed_axis.Direction()), "Observed cylinder axis"
            )
            observed_origin = _as_tuple(observed_axis.Location())
        except Exception:
            continue
        if abs(observed_radius - radius) > 1e-5:
            continue
        if 1.0 - abs(
            sum(
                left * right
                for left, right in zip(direction, observed_direction, strict=True)
            )
        ) > 1e-6:
            continue
        line_offset = tuple(
            observed_origin[index] - axis_origin[index] for index in range(3)
        )
        projection = sum(
            line_offset[index] * direction[index] for index in range(3)
        )
        radial = tuple(
            line_offset[index] - projection * direction[index] for index in range(3)
        )
        if math.sqrt(sum(value * value for value in radial)) > 1e-5:
            continue
        # A complete cylinder has exact 2*pi*r*length area.  For partial
        # cylinders the optional angular span closes the same descriptor.
        span = float(feature.get("angular_span_degrees", 360.0))
        expected_area = radius * expected_length * math.radians(span)
        if abs(float(face.Area()) - expected_area) > max(1e-5, expected_area * 1e-7):
            continue
        box = face.BoundingBox()
        observed_bounds = (
            box.xmin,
            box.ymin,
            box.zmin,
            box.xmax,
            box.ymax,
            box.zmax,
        )
        if max(
            abs(left - right)
            for left, right in zip(observed_bounds, expected_bounds, strict=True)
        ) > 1e-5:
            continue
        matches.append(face)
    if len(matches) != 1:
        raise ValueError(
            f"Analytic axis descriptor resolved to {len(matches)} faces; exactly one is required"
        )
    return matches[0]


def _axis_datum(
    shape: cq.Shape, feature: dict[str, Any]
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]:
    box = shape.BoundingBox()
    diagonal = max(math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2), 1.0)
    probe = max(1e-4, diagonal * 1e-5)
    overlap = max(1e-3, diagonal * 1e-5)
    kind = feature.get("kind")

    if kind == "planar_face_datum":
        if feature.get("inner_edge_ids") != []:
            raise ValueError(
                "Axisymmetric cylinders fail closed on perforated planar datums"
            )
        face = locate_planar_datum_face(shape, feature)
        if len(face.Wires()) != 1:
            raise ValueError(
                "Axisymmetric cylinder support face has interior boundary wires"
            )
        frame = feature.get("local_frame")
        if not isinstance(frame, dict):
            frame = {}
        origin = _finite_vector(
            frame.get("origin_mm", feature.get("center_mm")), "Planar axis origin"
        )
        direction = _unit_vector(feature.get("normal"), "Planar axis normal")
        outward = _outside_direction_at_interface(
            shape, origin, direction, probe_mm=probe
        )
        if outward is None:
            raise ValueError("Planar axis orientation is not source-material unambiguous")
        # The actual requested circular profile is checked against the face in
        # axisymmetric_cylinder_tool.  This upper bound is intentionally broad.
        maximum_diameter = 2.0 * math.sqrt(max(float(face.Area()), 0.0) / math.pi)
        return origin, outward, overlap, maximum_diameter, diagonal * 2.0

    if kind == "analytic_rim_datum":
        locate_circular_rim_edge(shape, feature)
        origin = _finite_vector(feature.get("center_mm"), "Rim axis origin")
        direction = _unit_vector(
            feature.get("normal", feature.get("axis")), "Rim axis direction"
        )
        outward = _outside_direction_at_interface(
            shape, origin, direction, probe_mm=probe
        )
        if outward is None:
            raise ValueError("Rim axis orientation is not source-material unambiguous")
        return origin, outward, overlap, float(feature["diameter_mm"]), diagonal * 2.0

    if kind == "analytic_axis_datum":
        _locate_analytic_axis_face(shape, feature)
        origin = _finite_vector(feature.get("axis_origin_mm"), "Analytic axis origin")
        direction = _unit_vector(feature.get("axis_direction"), "Analytic axis direction")
        interval = tuple(float(value) for value in feature.get("extent_interval_mm", ()))
        if len(interval) != 2 or interval[1] <= interval[0]:
            raise ValueError("Analytic axis interval is invalid")
        candidates: list[
            tuple[tuple[float, float, float], tuple[float, float, float]]
        ] = []
        for interface in feature.get("endpoint_interfaces", ()):
            if not isinstance(interface, dict) or "outward_normal" not in interface:
                continue
            coordinate = float(interface.get("axial_coordinate_mm", 0.0))
            expected = tuple(
                -value
                if abs(coordinate - interval[0]) <= abs(coordinate - interval[1])
                else value
                for value in direction
            )
            outward = _unit_vector(
                interface["outward_normal"], "Axis-interface outward normal"
            )
            if sum(
                left * right
                for left, right in zip(expected, outward, strict=True)
            ) < 1.0 - 1e-6:
                continue
            candidates.append(
                (
                    _finite_vector(interface["center_mm"], "Axis-interface center"),
                    outward,
                )
            )
        oriented = []
        for endpoint, outward in candidates:
            observed = _outside_direction_at_interface(
                shape, endpoint, outward, probe_mm=probe
            )
            if observed is not None and sum(
                left * right
                for left, right in zip(observed, outward, strict=True)
            ) >= 1.0 - 1e-6:
                oriented.append((endpoint, outward))
        if len(oriented) != 1:
            raise ValueError(
                "Analytic axis must resolve to exactly one exposed source-material interface"
            )
        interface, outward = oriented[0]
        return (
            interface,
            outward,
            overlap,
            2.0 * float(feature["radius_mm"]),
            diagonal * 2.0,
        )

    raise ValueError("Axisymmetric cylinder requires a closed analytic or planar datum")


def axisymmetric_cylinder_tool(
    shape: cq.Shape,
    feature: dict[str, Any],
    diameter_mm: float,
    depth_mm: float | None,
    material_mode: str,
    *,
    through_all: bool = False,
) -> cq.Solid:
    """Construct one bounded cylinder from a verified source-cylinder axis."""

    if through_all and feature.get("kind") == "analytic_axis_datum":
        _locate_analytic_axis_face(shape, feature)
        box = shape.BoundingBox()
        diagonal = max(
            math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2), 1.0
        )
        center = _finite_vector(
            feature.get("center_mm", feature.get("axis_origin_mm")),
            "Through-all axis center",
        )
        direction = _unit_vector(
            feature.get("axis_direction"), "Through-all axis direction"
        )
        maximum_diameter = 2.0 * float(feature["radius_mm"])
        if (
            not math.isfinite(diameter_mm)
            or diameter_mm <= 0
            or diameter_mm > maximum_diameter + 1e-9
            or material_mode != "cut"
        ):
            raise ValueError("Through-all axisymmetric cylinder dimensions are invalid")
        start = tuple(
            center[index] - direction[index] * diagonal for index in range(3)
        )
        return cq.Solid.makeCylinder(
            diameter_mm / 2.0,
            2.0 * diagonal,
            cq.Vector(*start),
            cq.Vector(*direction),
        )

    origin, outward, overlap, maximum_diameter, maximum_depth = _axis_datum(
        shape, feature
    )
    effective_depth = maximum_depth if through_all else depth_mm
    if (
        not math.isfinite(diameter_mm)
        or diameter_mm <= 0
        or effective_depth is None
        or not math.isfinite(effective_depth)
        or effective_depth <= 0
        or diameter_mm > maximum_diameter + 1e-9
        or effective_depth > maximum_depth + 1e-9
        or (through_all and material_mode != "cut")
    ):
        raise ValueError("Axisymmetric cylinder dimensions exceed the datum limits")
    if feature.get("kind") == "planar_face_datum":
        face = locate_planar_datum_face(shape, feature)
        if feature.get("inner_edge_ids") != [] or len(face.Wires()) != 1:
            raise ValueError(
                "Axisymmetric cylinders fail closed on perforated planar datums"
            )
        frame = feature.get("local_frame")
        if isinstance(frame, dict) and frame.get("status") == "resolved":
            x_direction = _unit_vector(
                frame.get("x_direction"), "Planar datum x direction"
            )
            y_direction = _unit_vector(
                frame.get("y_direction"), "Planar datum y direction"
            )
        else:
            seed = (1.0, 0.0, 0.0) if abs(outward[0]) < 0.9 else (0.0, 1.0, 0.0)
            raw_x = (
                outward[1] * seed[2] - outward[2] * seed[1],
                outward[2] * seed[0] - outward[0] * seed[2],
                outward[0] * seed[1] - outward[1] * seed[0],
            )
            magnitude = math.sqrt(sum(value * value for value in raw_x))
            x_direction = tuple(value / magnitude for value in raw_x)
            y_direction = (
                outward[1] * x_direction[2] - outward[2] * x_direction[1],
                outward[2] * x_direction[0] - outward[0] * x_direction[2],
                outward[0] * x_direction[1] - outward[1] * x_direction[0],
            )
        origin_vertex = cq.Vertex.makeVertex(*origin)
        if float(face.distance(origin_vertex)) > 1e-5:
            raise ValueError("Requested circle center is outside the selected planar face")
        boundary_distances = [
            float(edge.distance(origin_vertex)) for edge in face.Edges()
        ]
        if (
            not boundary_distances
            or diameter_mm / 2.0 > min(boundary_distances) + 1e-5
        ):
            raise ValueError(
                "Requested circular disk is not contained by the selected planar face"
            )
        for radial_ordinal in range(9):
            radius = diameter_mm / 2.0 * radial_ordinal / 8.0
            sample_count = 1 if radial_ordinal == 0 else 32
            for angular_ordinal in range(sample_count):
                angle = 2.0 * math.pi * angular_ordinal / sample_count
                point = tuple(
                    origin[index]
                    + radius
                    * (
                        math.cos(angle) * x_direction[index]
                        + math.sin(angle) * y_direction[index]
                    )
                    for index in range(3)
                )
                if float(face.distance(cq.Vertex.makeVertex(*point))) > 1e-5:
                    raise ValueError(
                        "Requested circular disk is not contained by the selected planar face"
                    )
    if material_mode == "add":
        direction = outward
        start = tuple(
            origin[index] - outward[index] * overlap for index in range(3)
        )
    elif material_mode == "cut":
        direction = tuple(-value for value in outward)
        start = tuple(
            origin[index] + outward[index] * overlap for index in range(3)
        )
    else:
        raise ValueError("Axisymmetric cylinder material mode must be add or cut")
    return cq.Solid.makeCylinder(
        diameter_mm / 2.0,
        effective_depth + overlap,
        cq.Vector(*start),
        cq.Vector(*direction),
    )


def apply_axisymmetric_cylinder(
    shape: cq.Shape,
    feature: dict[str, Any],
    diameter_mm: float,
    depth_mm: float | None,
    material_mode: str,
    *,
    through_all: bool = False,
) -> cq.Shape:
    tool = axisymmetric_cylinder_tool(
        shape,
        feature,
        diameter_mm,
        depth_mm,
        material_mode,
        through_all=through_all,
    )
    result = shape.fuse(tool) if material_mode == "add" else shape.cut(tool)
    if not result.isValid():
        raise ValueError("Axisymmetric cylinder operation produced an invalid shape")
    return result


def locate_planar_datum_face(shape: cq.Shape, feature: dict[str, Any]) -> cq.Face:
    """Resolve a bounded profile datum to exactly one source planar face."""

    if feature.get("kind") != "planar_face_datum":
        raise ValueError("Bounded profile sweep requires a planar-face datum")
    descriptor = {
        "area_mm2": feature.get("area_mm2"),
        "center_mm": feature.get("center_mm", feature.get("origin_mm")),
        "normal": feature.get("normal"),
    }
    return locate_floor_face(shape, descriptor)


def bounded_profile_sweep_tool(
    shape: cq.Shape,
    feature: dict[str, Any],
    width_mm: float,
    height_mm: float,
    depth_mm: float | None,
    corner_radius_mm: float | None,
    material_mode: str,
    *,
    through_all: bool = False,
) -> cq.Shape:
    """Build a source-face-grounded rectangular or rounded-rectangle sweep."""

    face = locate_planar_datum_face(shape, feature)
    frame = feature.get("local_frame")
    if not isinstance(frame, dict) or frame.get("status") != "resolved":
        raise ValueError("Planar-face datum has no resolved local frame")
    if feature.get("inner_edge_ids") not in (None, []):
        raise ValueError("Bounded profile sweeps fail closed on perforated support faces")
    origin = _finite_vector(
        frame.get("origin_mm", feature.get("center_mm")), "Profile origin"
    )
    x_direction = _unit_vector(frame.get("x_direction"), "Profile x direction")
    y_direction = _unit_vector(frame.get("y_direction"), "Profile y direction")
    normal = _unit_vector(feature.get("normal"), "Profile normal")
    if (
        abs(sum(left * right for left, right in zip(x_direction, normal, strict=True)))
        > 1e-6
        or abs(
            sum(left * right for left, right in zip(y_direction, normal, strict=True))
        )
        > 1e-6
        or abs(
            sum(left * right for left, right in zip(x_direction, y_direction, strict=True))
        )
        > 1e-6
    ):
        raise ValueError("Profile local frame must be orthonormal")
    face_center = _as_tuple(face.Center())
    face_normal = _unit_vector(_normal(face), "Support-face normal")
    if max(
        abs(left - right) for left, right in zip(origin, face_center, strict=True)
    ) > 1e-5:
        raise ValueError("Profile origin must match the localized support-face center")
    if 1.0 - abs(
        sum(left * right for left, right in zip(normal, face_normal, strict=True))
    ) > 1e-6:
        raise ValueError("Profile normal is not parallel to its support face")
    source_box = shape.BoundingBox()
    diagonal = max(
        math.sqrt(source_box.xlen**2 + source_box.ylen**2 + source_box.zlen**2),
        1.0,
    )
    overlap = max(1e-3, diagonal * 1e-5)
    oriented = _outside_direction_at_interface(
        shape, origin, normal, probe_mm=max(1e-4, diagonal * 1e-5)
    )
    if oriented is None:
        raise ValueError("Profile normal is not source-material unambiguous")
    normal = oriented
    effective_depth = diagonal * 2.0 if through_all else depth_mm
    dimensions = (width_mm, height_mm, effective_depth)
    if not all(math.isfinite(value) and value > 0 for value in dimensions):
        raise ValueError("Bounded profile dimensions must be positive and finite")
    if effective_depth is None or effective_depth > diagonal * 2.0 + 1e-9:
        raise ValueError("Bounded profile depth exceeds the source-derived limit")
    if through_all and material_mode != "cut":
        raise ValueError("Through-all bounded profiles are cut-only")
    if corner_radius_mm is not None:
        if (
            not math.isfinite(corner_radius_mm)
            or corner_radius_mm <= 0
            or corner_radius_mm >= min(width_mm, height_mm) / 2.0
        ):
            raise ValueError("Rounded-rectangle corner radius is invalid")
    # A dense, deterministic source-face check keeps the whole axis-aligned
    # local rectangle inside the selected face and excludes unobserved offsets.
    for u_step in range(-2, 3):
        for v_step in range(-2, 3):
            u = width_mm * u_step / 4.0
            v = height_mm * v_step / 4.0
            point = tuple(
                origin[index]
                + u * x_direction[index]
                + v * y_direction[index]
                for index in range(3)
            )
            if float(face.distance(cq.Vertex.makeVertex(*point))) > 1e-5:
                raise ValueError(
                    "Requested profile is not contained by the selected planar face"
                )

    plane_origin: tuple[float, float, float]
    extrusion: float
    if material_mode == "add":
        plane_origin = tuple(
            origin[index] - normal[index] * overlap for index in range(3)
        )
        extrusion = effective_depth + overlap
    elif material_mode == "cut":
        plane_origin = tuple(
            origin[index] + normal[index] * overlap for index in range(3)
        )
        extrusion = -(effective_depth + overlap)
    else:
        raise ValueError("Bounded profile material mode must be add or cut")
    plane = cq.Plane(
        origin=cq.Vector(*plane_origin),
        xDir=cq.Vector(*x_direction),
        normal=cq.Vector(*normal),
    )
    workplane = cq.Workplane(plane)
    if corner_radius_mm is None:
        profile = workplane.rect(width_mm, height_mm)
    else:
        sketch = (
            cq.Sketch()
            .rect(width_mm, height_mm)
            .vertices()
            .fillet(corner_radius_mm)
        )
        profile = workplane.placeSketch(sketch)
    tool = profile.extrude(extrusion, combine=False).val()
    if not tool.isValid() or _shape_volume_for_primitive(tool) <= 0:
        raise ValueError("Bounded profile tool is invalid or empty")
    return tool


def _shape_volume_for_primitive(shape: cq.Shape) -> float:
    return float(sum(max(0.0, float(solid.Volume())) for solid in shape.Solids()))


def apply_bounded_profile_sweep(
    shape: cq.Shape,
    feature: dict[str, Any],
    width_mm: float,
    height_mm: float,
    depth_mm: float | None,
    corner_radius_mm: float | None,
    material_mode: str,
    *,
    through_all: bool = False,
) -> cq.Shape:
    tool = bounded_profile_sweep_tool(
        shape,
        feature,
        width_mm,
        height_mm,
        depth_mm,
        corner_radius_mm,
        material_mode,
        through_all=through_all,
    )
    result = shape.fuse(tool) if material_mode == "add" else shape.cut(tool)
    if not result.isValid():
        raise ValueError("Bounded profile sweep produced an invalid shape")
    return result


def support_rib_tool(feature: dict[str, Any], thickness_mm: float) -> cq.Shape:
    if feature.get("kind") != "clevis_gap" or feature.get("support_axis") != "X":
        raise ValueError("Typed support rib requires an X-axis clevis-gap feature")
    try:
        station = float(feature["center_plane_mm"])
        gap_width = float(feature["gap_width_mm"])
        hull = [
            tuple(float(component) for component in point)
            for point in feature["section_profile_hull_mm"]
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Clevis-gap rib descriptor is malformed") from error
    if thickness_mm <= 0 or thickness_mm > gap_width:
        raise ValueError("Support-rib thickness must fit inside the localized gap")
    if len(hull) < 3 or any(len(point) != 2 for point in hull):
        raise ValueError("Support-rib section hull must contain at least three 2-D points")
    return (
        cq.Workplane("YZ", origin=(station - thickness_mm / 2.0, 0.0, 0.0))
        .polyline(hull)
        .close()
        .extrude(thickness_mm)
        .val()
    )


def apply_support_rib(
    shape: cq.Shape,
    feature: dict[str, Any],
    thickness_mm: float,
) -> cq.Shape:
    return shape.fuse(support_rib_tool(feature, thickness_mm))


def locate_component_solid(shape: cq.Shape, feature: dict[str, Any]) -> cq.Solid:
    try:
        expected_minimum = [
            float(value) for value in feature["solid_bounding_box_mm"]["min_mm"]
        ]
        expected_maximum = [
            float(value) for value in feature["solid_bounding_box_mm"]["max_mm"]
        ]
        expected_volume = float(feature["solid_volume_mm3"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Component-solid descriptor is malformed") from error
    if len(expected_minimum) != 3 or len(expected_maximum) != 3:
        raise ValueError("Component-solid bounds must be 3-D")
    matches: list[cq.Solid] = []
    for solid in shape.Solids():
        box = solid.BoundingBox()
        observed = [box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax]
        expected = [*expected_minimum, *expected_maximum]
        if max(
            abs(float(left) - float(right))
            for left, right in zip(observed, expected, strict=True)
        ) > 1e-5:
            continue
        if abs(float(solid.Volume()) - expected_volume) > max(
            1e-5, expected_volume * 1e-7
        ):
            continue
        matches.append(solid)
    if len(matches) != 1:
        raise ValueError(
            f"Component-solid descriptor resolved to {len(matches)} solids; exactly one is required"
        )
    return matches[0]


def pin_head_tools(feature: dict[str, Any]) -> list[cq.Solid]:
    if feature.get("kind") != "long_pin":
        raise ValueError("Pin-head primitive requires a long-pin feature")
    try:
        axis = tuple(float(value) for value in feature["axis"])
        endpoints = [
            tuple(float(value) for value in endpoint)
            for endpoint in feature["axis_endpoints_mm"]
        ]
        policy = feature["derived_head_policy"]
        diameter = float(policy["diameter_mm"])
        thickness = float(policy["thickness_mm"])
        overlap = float(policy["attachment_overlap_mm"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Long-pin head descriptor is malformed") from error
    if (
        len(axis) != 3
        or len(endpoints) != 2
        or any(len(endpoint) != 3 for endpoint in endpoints)
        or diameter <= 0
        or thickness <= 0
        or overlap <= 0
        or overlap >= thickness
    ):
        raise ValueError("Long-pin head descriptor has invalid geometry")
    magnitude = math.sqrt(sum(value * value for value in axis))
    if abs(magnitude - 1.0) > 1e-6:
        raise ValueError("Long-pin axis must be a unit vector")
    lower, upper = endpoints
    lower_start = cq.Vector(
        *(lower[index] - axis[index] * thickness for index in range(3))
    )
    upper_start = cq.Vector(
        *(upper[index] - axis[index] * overlap for index in range(3))
    )
    direction = cq.Vector(*axis)
    return [
        cq.Solid.makeCylinder(
            diameter / 2.0,
            thickness + overlap,
            lower_start,
            direction,
        ),
        cq.Solid.makeCylinder(
            diameter / 2.0,
            thickness + overlap,
            upper_start,
            direction,
        ),
    ]


def apply_pin_heads(
    shape: cq.Shape,
    features: list[dict[str, Any]],
) -> cq.Shape:
    selected = [
        (locate_component_solid(shape, feature), feature) for feature in features
    ]
    output: list[cq.Shape] = []
    matched: set[str] = set()
    for solid in shape.Solids():
        candidates = [
            feature
            for selected_solid, feature in selected
            if selected_solid.wrapped.IsSame(solid.wrapped)
        ]
        feature = candidates[0] if len(candidates) == 1 else None
        if feature is None:
            output.append(solid)
            continue
        edited: cq.Shape = solid
        for head in pin_head_tools(feature):
            edited = edited.fuse(head)
        output.append(edited)
        matched.add(str(feature["feature_id"]))
    if matched != {str(feature["feature_id"]) for feature in features}:
        raise ValueError("Not every selected long pin resolved during reconstruction")
    return cq.Compound.makeCompound(output)


def connecting_hole_and_groove_tools(
    feature: dict[str, Any],
    hole_diameter_mm: float,
    groove_depth_mm: float,
) -> list[cq.Solid]:
    if feature.get("kind") != "clevis_gap" or feature.get("support_axis") != "X":
        raise ValueError("Connecting-hole primitive requires an X-axis clevis gap")
    try:
        span = [float(value) for value in feature["connecting_span_mm"]]
        intervals = [
            [float(value) for value in interval]
            for interval in feature["paired_hole_axis_intervals_mm"]
        ]
        center = [float(value) for value in feature["center_mm"]]
        source_hole_diameter = float(feature["hole_diameter_mm"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Connecting-hole feature descriptor is malformed") from error
    if (
        len(span) != 2
        or len(intervals) != 2
        or any(len(interval) != 2 for interval in intervals)
        or len(center) != 3
        or span[1] <= span[0]
    ):
        raise ValueError("Connecting-hole feature descriptor has invalid bounds")
    if hole_diameter_mm <= source_hole_diameter:
        raise ValueError("Connecting-hole diameter must enlarge the localized holes")
    if groove_depth_mm <= 0 or groove_depth_mm >= hole_diameter_mm / 2.0:
        raise ValueError("Grip-groove depth is invalid")
    margin = max(1e-3, groove_depth_mm * 0.01)
    axis = cq.Vector(1.0, 0.0, 0.0)
    main = cq.Solid.makeCylinder(
        hole_diameter_mm / 2.0,
        span[1] - span[0] + 2.0 * margin,
        cq.Vector(span[0] - margin, center[1], center[2]),
        axis,
    )
    groove_radius = hole_diameter_mm / 2.0 + groove_depth_mm
    groove_width = groove_depth_mm
    grooves = [
        cq.Solid.makeCylinder(
            groove_radius,
            groove_width,
            cq.Vector(intervals[0][0], center[1], center[2]),
            axis,
        ),
        cq.Solid.makeCylinder(
            groove_radius,
            groove_width,
            cq.Vector(intervals[1][1] - groove_width, center[1], center[2]),
            axis,
        ),
    ]
    return [main, *grooves]


def apply_connecting_hole_and_grip_grooves(
    shape: cq.Shape,
    feature: dict[str, Any],
    hole_diameter_mm: float,
    groove_depth_mm: float,
) -> cq.Shape:
    edited = shape
    for tool in connecting_hole_and_groove_tools(
        feature, hole_diameter_mm, groove_depth_mm
    ):
        edited = edited.cut(tool)
    return edited


def embossed_text_tool(
    feature: dict[str, Any],
    text_value: str,
    font_name: str,
    font_height_mm: float,
    raised_height_mm: float,
) -> cq.Shape:
    if feature.get("kind") != "lowered_plateau":
        raise ValueError("Embossed-text primitive requires a lowered plateau")
    try:
        center = tuple(float(value) for value in feature["center_mm"])
        x_direction = tuple(
            float(value) for value in feature["text_workplane"]["x_direction"]
        )
        normal = tuple(
            float(value) for value in feature["text_workplane"]["normal"]
        )
        bounds = feature["plateau_bounds_mm"]
        x_bounds = [float(value) for value in bounds["X"]]
        z_bounds = [float(value) for value in bounds["Z"]]
        relief_height = float(feature["relief_height_mm"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Lowered-plateau text descriptor is malformed") from error
    if (
        not text_value
        or not font_name
        or font_height_mm <= 0
        or raised_height_mm <= 0
        or raised_height_mm > relief_height + 1e-6
    ):
        raise ValueError("Embossed-text parameters are invalid")
    plane = cq.Plane(
        origin=cq.Vector(*center),
        xDir=cq.Vector(*x_direction),
        normal=cq.Vector(*normal),
    )
    tool = (
        cq.Workplane(plane)
        .text(
            text_value,
            font_height_mm,
            raised_height_mm,
            combine=False,
            font=font_name,
            kind="regular",
            halign="center",
            valign="center",
        )
        .val()
    )
    box = tool.BoundingBox()
    tolerance = 1e-5
    if (
        box.xmin < x_bounds[0] - tolerance
        or box.xmax > x_bounds[1] + tolerance
        or box.zmin < z_bounds[0] - tolerance
        or box.zmax > z_bounds[1] + tolerance
    ):
        raise ValueError("Embossed text would extend beyond the lowered plateau")
    return tool


def apply_mirror_plateau_and_emboss_text(
    shape: cq.Shape,
    feature: dict[str, Any],
    text_value: str,
    font_name: str,
    font_height_mm: float,
    raised_height_mm: float,
) -> cq.Shape:
    symmetry = feature.get("symmetry_plane")
    if not isinstance(symmetry, dict) or symmetry.get("name") != "ZX":
        raise ValueError("Typed symmetry primitive supports only the ZX plane")
    if abs(float(symmetry.get("coordinate_mm", math.inf))) > 1e-8:
        raise ValueError("Typed symmetry plane must pass through the source origin")
    symmetric_base = shape.fuse(shape.mirror("XZ"))
    text_tool = embossed_text_tool(
        feature, text_value, font_name, font_height_mm, raised_height_mm
    )
    return symmetric_base.fuse(text_tool)


def through_all_tool(shape: cq.Shape, feature: dict[str, Any]) -> cq.Shape:
    """Extrude the localized floor profile beyond both sides of the source."""

    axis = feature.get("through_axis")
    if axis not in _AXIS_VECTORS:
        raise ValueError("Typed feature has an unsupported through axis")
    floors = feature.get("floor_faces")
    if not isinstance(floors, list) or len(floors) != 2:
        raise ValueError("Typed through-all feature must contain exactly two floor faces")
    floor = locate_floor_face(shape, floors[0])
    bbox = shape.BoundingBox()
    diagonal = math.sqrt(bbox.xlen**2 + bbox.ylen**2 + bbox.zlen**2)
    span = max(2.0 * diagonal, 1.0)
    direction = _AXIS_VECTORS[axis]
    positive = cq.Vector(*(component * span for component in direction))
    negative = cq.Vector(*(-component * span for component in direction))
    positive_tool = cq.Solid.extrudeLinear(
        floor.outerWire(), floor.innerWires(), positive
    )
    negative_tool = cq.Solid.extrudeLinear(
        floor.outerWire(), floor.innerWires(), negative
    )
    return positive_tool.fuse(negative_tool)


def apply_through_all(shape: cq.Shape, feature: dict[str, Any]) -> cq.Shape:
    return shape.cut(through_all_tool(shape, feature))


def allowed_change_envelope(feature: dict[str, Any]) -> cq.Solid:
    try:
        minimum = [float(value) for value in feature["allowed_change_envelope_mm"]["min_mm"]]
        maximum = [float(value) for value in feature["allowed_change_envelope_mm"]["max_mm"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Typed feature change envelope is malformed") from error
    if len(minimum) != 3 or len(maximum) != 3:
        raise ValueError("Typed feature change envelope must contain 3-D bounds")
    lengths = [upper - lower for lower, upper in zip(minimum, maximum, strict=True)]
    if any(length <= 0 for length in lengths):
        raise ValueError("Typed feature change envelope has a non-positive extent")
    return cq.Solid.makeBox(*lengths, cq.Vector(*minimum))


def _standalone_code(feature: dict[str, Any]) -> str:
    """Generate auditable code using the same descriptor-based selection logic."""

    descriptor = feature["floor_faces"][0]
    axis = str(feature["through_axis"])
    direction = _AXIS_VECTORS[axis]
    return f'''def my_cad_function(args):
    import cadquery as cq

    imported = cq.importers.importStep(args["input_file"])
    values = imported.vals()
    if not values:
        raise RuntimeError("STEP import produced no shapes")
    source = values[0] if len(values) == 1 else cq.Compound.makeCompound(values)

    expected_area = {float(descriptor["area_mm2"])!r}
    expected_center = {tuple(float(value) for value in descriptor["center_mm"])!r}
    expected_normal = {tuple(float(value) for value in descriptor["normal"])!r}
    matches = []
    for face in source.Faces():
        if str(face.geomType()) != "PLANE":
            continue
        center = tuple(float(value) for value in face.Center().toTuple())
        try:
            normal = tuple(float(value) for value in face.normalAt().toTuple())
        except Exception:
            continue
        if abs(float(face.Area()) - expected_area) > max(1e-5, abs(expected_area) * 1e-8):
            continue
        if max(abs(left - right) for left, right in zip(center, expected_center)) > 1e-5:
            continue
        if max(abs(left - right) for left, right in zip(normal, expected_normal)) > 1e-6:
            continue
        matches.append(face)
    if len(matches) != 1:
        raise RuntimeError("Typed floor descriptor did not resolve uniquely")

    floor = matches[0]
    bbox = source.BoundingBox()
    diagonal = (bbox.xlen ** 2 + bbox.ylen ** 2 + bbox.zlen ** 2) ** 0.5
    span = max(2.0 * diagonal, 1.0)
    direction = {direction!r}
    positive = cq.Vector(*(component * span for component in direction))
    negative = cq.Vector(*(-component * span for component in direction))
    positive_tool = cq.Solid.extrudeLinear(floor.outerWire(), floor.innerWires(), positive)
    negative_tool = cq.Solid.extrudeLinear(floor.outerWire(), floor.innerWires(), negative)
    tool = positive_tool.fuse(negative_tool)
    return source.cut(tool)
'''


def _standalone_chamfer_code(
    features: list[dict[str, Any]], distance_mm: float
) -> str:
    descriptors = [
        {
            "feature_id": feature["feature_id"],
            "face_area_mm2": float(feature["face_area_mm2"]),
            "face_center_mm": tuple(float(value) for value in feature["face_center_mm"]),
            "radius_mm": float(feature["radius_mm"]),
        }
        for feature in features
    ]
    return f'''def my_cad_function(args):
    import cadquery as cq
    import math
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    imported = cq.importers.importStep(args["input_file"])
    values = imported.vals()
    if not values:
        raise RuntimeError("STEP import produced no shapes")
    source = values[0] if len(values) == 1 else cq.Compound.makeCompound(values)
    descriptors = {descriptors!r}
    selected_edges = []
    for descriptor in descriptors:
        matches = []
        for face in source.Faces():
            if str(face.geomType()) != "CYLINDER":
                continue
            center = tuple(float(value) for value in face.Center().toTuple())
            if abs(float(face.Area()) - descriptor["face_area_mm2"]) > max(1e-5, descriptor["face_area_mm2"] * 1e-8):
                continue
            if max(abs(left - right) for left, right in zip(center, descriptor["face_center_mm"])) > 1e-5:
                continue
            radius = float(BRepAdaptor_Surface(face.wrapped).Cylinder().Radius())
            if abs(radius - descriptor["radius_mm"]) > 1e-5:
                continue
            matches.append(face)
        if len(matches) != 1:
            raise RuntimeError("Typed cylindrical descriptor did not resolve uniquely")
        radius = descriptor["radius_mm"]
        circumference = 2.0 * math.pi * radius
        rims = []
        for edge in matches[0].Edges():
            if str(edge.geomType()) != "CIRCLE":
                continue
            if abs(float(edge.radius()) - radius) > 1e-5:
                continue
            if float(edge.Length()) < circumference * 0.98:
                continue
            rims.append(edge)
        if len(rims) != 2:
            raise RuntimeError("Typed hole did not resolve to two closed rims")
        selected_edges.extend(rims)
    return cq.Workplane(obj=source).newObject(selected_edges).chamfer({float(distance_mm)!r}).val()
'''


def _standalone_support_rib_code(
    feature: dict[str, Any], thickness_mm: float
) -> str:
    station = float(feature["center_plane_mm"])
    hull = [
        tuple(float(component) for component in point)
        for point in feature["section_profile_hull_mm"]
    ]
    return f'''def my_cad_function(args):
    import cadquery as cq

    imported = cq.importers.importStep(args["input_file"])
    values = imported.vals()
    if not values:
        raise RuntimeError("STEP import produced no shapes")
    source = values[0] if len(values) == 1 else cq.Compound.makeCompound(values)
    station = {station!r}
    thickness_mm = {float(thickness_mm)!r}
    profile_hull = {hull!r}
    rib = (
        cq.Workplane("YZ", origin=(station - thickness_mm / 2.0, 0.0, 0.0))
        .polyline(profile_hull)
        .close()
        .extrude(thickness_mm)
        .val()
    )
    return source.fuse(rib)
'''


def _standalone_pin_heads_code(features: list[dict[str, Any]]) -> str:
    descriptors = [
        {
            "feature_id": str(feature["feature_id"]),
            "minimum": tuple(
                float(value)
                for value in feature["solid_bounding_box_mm"]["min_mm"]
            ),
            "maximum": tuple(
                float(value)
                for value in feature["solid_bounding_box_mm"]["max_mm"]
            ),
            "volume": float(feature["solid_volume_mm3"]),
            "axis": tuple(float(value) for value in feature["axis"]),
            "endpoints": [
                tuple(float(value) for value in endpoint)
                for endpoint in feature["axis_endpoints_mm"]
            ],
            "head_diameter": float(feature["derived_head_policy"]["diameter_mm"]),
            "head_thickness": float(feature["derived_head_policy"]["thickness_mm"]),
            "overlap": float(
                feature["derived_head_policy"]["attachment_overlap_mm"]
            ),
        }
        for feature in features
    ]
    return f'''def my_cad_function(args):
    import cadquery as cq

    imported = cq.importers.importStep(args["input_file"])
    values = imported.vals()
    if not values:
        raise RuntimeError("STEP import produced no shapes")
    source = values[0] if len(values) == 1 else cq.Compound.makeCompound(values)
    descriptors = {descriptors!r}
    output = []
    matched = set()
    for solid in source.Solids():
        box = solid.BoundingBox()
        observed = (box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax)
        matches = []
        for descriptor in descriptors:
            expected = descriptor["minimum"] + descriptor["maximum"]
            if max(abs(left - right) for left, right in zip(observed, expected)) > 1e-5:
                continue
            if abs(float(solid.Volume()) - descriptor["volume"]) > max(1e-5, descriptor["volume"] * 1e-7):
                continue
            matches.append(descriptor)
        if len(matches) > 1:
            raise RuntimeError("Long-pin descriptor did not resolve uniquely")
        if not matches:
            output.append(solid)
            continue
        descriptor = matches[0]
        axis = descriptor["axis"]
        lower, upper = descriptor["endpoints"]
        thickness = descriptor["head_thickness"]
        overlap = descriptor["overlap"]
        radius = descriptor["head_diameter"] / 2.0
        lower_start = cq.Vector(*(lower[index] - axis[index] * thickness for index in range(3)))
        upper_start = cq.Vector(*(upper[index] - axis[index] * overlap for index in range(3)))
        direction = cq.Vector(*axis)
        heads = (
            cq.Solid.makeCylinder(radius, thickness + overlap, lower_start, direction),
            cq.Solid.makeCylinder(radius, thickness + overlap, upper_start, direction),
        )
        edited = solid
        for head in heads:
            edited = edited.fuse(head)
        output.append(edited)
        matched.add(descriptor["feature_id"])
    if matched != {{descriptor["feature_id"] for descriptor in descriptors}}:
        raise RuntimeError("Not every selected long pin resolved")
    return cq.Compound.makeCompound(output)
'''


def _standalone_connecting_hole_code(
    feature: dict[str, Any],
    hole_diameter_mm: float,
    groove_depth_mm: float,
) -> str:
    span = tuple(float(value) for value in feature["connecting_span_mm"])
    intervals = [
        tuple(float(value) for value in interval)
        for interval in feature["paired_hole_axis_intervals_mm"]
    ]
    center = tuple(float(value) for value in feature["center_mm"])
    return f'''def my_cad_function(args):
    import cadquery as cq

    imported = cq.importers.importStep(args["input_file"])
    values = imported.vals()
    if not values:
        raise RuntimeError("STEP import produced no shapes")
    source = values[0] if len(values) == 1 else cq.Compound.makeCompound(values)
    span = {span!r}
    intervals = {intervals!r}
    center = {center!r}
    hole_diameter_mm = {float(hole_diameter_mm)!r}
    groove_depth_mm = {float(groove_depth_mm)!r}
    margin = max(1e-3, groove_depth_mm * 0.01)
    axis = cq.Vector(1.0, 0.0, 0.0)
    tools = [
        cq.Solid.makeCylinder(
            hole_diameter_mm / 2.0,
            span[1] - span[0] + 2.0 * margin,
            cq.Vector(span[0] - margin, center[1], center[2]),
            axis,
        )
    ]
    groove_radius = hole_diameter_mm / 2.0 + groove_depth_mm
    groove_width = groove_depth_mm
    tools.extend(
        [
            cq.Solid.makeCylinder(
                groove_radius,
                groove_width,
                cq.Vector(intervals[0][0], center[1], center[2]),
                axis,
            ),
            cq.Solid.makeCylinder(
                groove_radius,
                groove_width,
                cq.Vector(intervals[1][1] - groove_width, center[1], center[2]),
                axis,
            ),
        ]
    )
    edited = source
    for tool in tools:
        edited = edited.cut(tool)
    return edited
'''


def _standalone_symmetry_text_code(
    feature: dict[str, Any],
    text_value: str,
    font_name: str,
    font_height_mm: float,
    raised_height_mm: float,
) -> str:
    center = tuple(float(value) for value in feature["center_mm"])
    x_direction = tuple(
        float(value) for value in feature["text_workplane"]["x_direction"]
    )
    normal = tuple(
        float(value) for value in feature["text_workplane"]["normal"]
    )
    return f'''def my_cad_function(args):
    import cadquery as cq

    imported = cq.importers.importStep(args["input_file"])
    values = imported.vals()
    if not values:
        raise RuntimeError("STEP import produced no shapes")
    source = values[0] if len(values) == 1 else cq.Compound.makeCompound(values)
    symmetric_base = source.fuse(source.mirror("XZ"))
    plane = cq.Plane(
        origin=cq.Vector(*{center!r}),
        xDir=cq.Vector(*{x_direction!r}),
        normal=cq.Vector(*{normal!r}),
    )
    text_tool = (
        cq.Workplane(plane)
        .text(
            {text_value!r},
            {float(font_height_mm)!r},
            {float(raised_height_mm)!r},
            combine=False,
            font={font_name!r},
            kind="regular",
            halign="center",
            valign="center",
        )
        .val()
    )
    return symmetric_base.fuse(text_tool)
'''


def _explicit_mm_values(instruction: str) -> list[float]:
    pattern = re.compile(
        r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:mm|millimet(?:er|re)s?)\b",
        re.IGNORECASE,
    )
    return [float(match.group(1)) for match in pattern.finditer(instruction)]


def compile_feature_selection_blueprint(
    blueprint: dict[str, Any],
    feature_candidates: list[dict[str, Any]],
    *,
    expected_operation: str,
    instruction: str,
    source_solid_count: int,
) -> CompiledPrimitive:
    """Compile the multi-feature typed selection contract used after E16."""

    if not isinstance(blueprint, dict) or frozenset(blueprint) != {
        "operation",
        "feature_ids",
    }:
        raise ValueError("edit_blueprint must contain exactly operation and feature_ids")
    if blueprint.get("operation") != expected_operation:
        raise ValueError("Typed edit operation disagrees with the frozen experiment")
    feature_ids = blueprint.get("feature_ids")
    if (
        not isinstance(feature_ids, list)
        or not feature_ids
        or any(not isinstance(value, str) or not value for value in feature_ids)
        or len(set(feature_ids)) != len(feature_ids)
    ):
        raise ValueError("feature_ids must be a non-empty unique string list")
    by_id = {str(feature["feature_id"]): feature for feature in feature_candidates}
    if len(by_id) != len(feature_candidates):
        raise ValueError("Feature candidate IDs are not unique")
    try:
        features = [copy.deepcopy(by_id[feature_id]) for feature_id in feature_ids]
    except KeyError as error:
        raise ValueError("Typed feature_id is not present in the source observation") from error
    if isinstance(source_solid_count, bool) or source_solid_count <= 0:
        raise ValueError("source_solid_count must be positive")

    if expected_operation == "chamfer_hole_edges":
        if any(feature.get("kind") != "through_hole" for feature in features):
            raise ValueError("Chamfer operation accepts only through-hole features")
        available_holes = {
            str(feature["feature_id"])
            for feature in feature_candidates
            if feature.get("kind") == "through_hole"
        }
        if set(feature_ids) != available_holes:
            raise ValueError(
                "Plural hole-edge chamfer must select every localized through hole"
            )
        values = _explicit_mm_values(instruction)
        if len(values) != 1 or values[0] <= 0:
            raise ValueError("Chamfer request must contain one positive millimetre value")
        distance_mm = values[0]
        if any(distance_mm >= float(feature["radius_mm"]) for feature in features):
            raise ValueError("Chamfer distance must be smaller than every selected hole radius")
        code = _standalone_chamfer_code(features, distance_mm)
        parameters: dict[str, Any] = {"distance_mm": distance_mm}
    elif expected_operation == "add_support_rib":
        if len(features) != 1 or features[0].get("kind") != "clevis_gap":
            raise ValueError("Support-rib operation requires exactly one clevis-gap feature")
        values = _explicit_mm_values(instruction)
        if len(values) != 1 or values[0] <= 0:
            raise ValueError("Support-rib request must contain one positive millimetre value")
        thickness_mm = values[0]
        feature = features[0]
        if thickness_mm > float(feature["gap_width_mm"]):
            raise ValueError("Requested support rib does not fit inside the clevis gap")
        code = _standalone_support_rib_code(feature, thickness_mm)
        parameters = {"thickness_mm": thickness_mm}
    elif expected_operation == "add_pin_heads":
        if any(feature.get("kind") != "long_pin" for feature in features):
            raise ValueError("Pin-head operation accepts only long-pin features")
        available_pins = {
            str(feature["feature_id"])
            for feature in feature_candidates
            if feature.get("kind") == "long_pin"
        }
        if set(feature_ids) != available_pins:
            raise ValueError(
                "Plural pin-head request must select every localized long pin"
            )
        if _explicit_mm_values(instruction):
            raise ValueError(
                "Pin-head request has no explicit dimensions; geometry must remain source-derived"
            )
        code = _standalone_pin_heads_code(features)
        parameters = {
            "head_count": 2 * len(features),
            "dimension_policy": "source_derived_per_pin",
        }
    elif expected_operation == "add_connecting_hole_and_grip_grooves":
        if len(features) != 1 or features[0].get("kind") != "clevis_gap":
            raise ValueError(
                "Connecting-hole operation requires exactly one clevis-gap feature"
            )
        values = _explicit_mm_values(instruction)
        if len(values) != 2 or any(value <= 0 for value in values):
            raise ValueError(
                "Connecting-hole request must contain diameter and groove depth"
            )
        hole_diameter_mm, groove_depth_mm = values
        feature = features[0]
        if hole_diameter_mm <= float(feature["hole_diameter_mm"]):
            raise ValueError("Requested connecting hole must enlarge the paired holes")
        if groove_depth_mm >= hole_diameter_mm / 2.0:
            raise ValueError("Requested grip-groove depth is invalid")
        code = _standalone_connecting_hole_code(
            feature, hole_diameter_mm, groove_depth_mm
        )
        parameters = {
            "hole_diameter_mm": hole_diameter_mm,
            "groove_depth_mm": groove_depth_mm,
            "groove_width_mm": groove_depth_mm,
            "groove_count": 2,
        }
    elif expected_operation == "mirror_plateau_and_emboss_text":
        if len(features) != 1 or features[0].get("kind") != "lowered_plateau":
            raise ValueError(
                "Symmetry/text operation requires exactly one lowered plateau"
            )
        text_match = re.search(
            r'text\s+should\s+be\s+["\u201c]([^"\u201d]+)["\u201d]',
            instruction,
            re.IGNORECASE,
        )
        if text_match is None or not text_match.group(1).strip():
            raise ValueError("Embossed-text request must declare the quoted text")
        text_value = text_match.group(1).strip()
        if re.search(r"\bArial\b", instruction, re.IGNORECASE) is None:
            raise ValueError("Embossed-text request must declare the Arial font")
        font_name = "Arial"
        values = _explicit_mm_values(instruction)
        if len(values) != 2 or any(value <= 0 for value in values):
            raise ValueError(
                "Embossed-text request must contain font and raised heights"
            )
        font_height_mm, raised_height_mm = values
        feature = features[0]
        # Constructing the tool before freezing code proves font availability
        # and enforces the plateau containment policy.
        embossed_text_tool(
            feature,
            text_value,
            font_name,
            font_height_mm,
            raised_height_mm,
        )
        code = _standalone_symmetry_text_code(
            feature,
            text_value,
            font_name,
            font_height_mm,
            raised_height_mm,
        )
        parameters = {
            "symmetry_plane": "ZX",
            "text": text_value,
            "font": font_name,
            "font_height_mm": font_height_mm,
            "raised_height_mm": raised_height_mm,
            "horizontal_alignment": "center",
            "vertical_alignment": "center",
        }
    else:
        raise ValueError(f"Typed operation {expected_operation!r} is not implemented")

    normalized = {
        "operation": expected_operation,
        "feature_ids": list(feature_ids),
    }
    request_assertions = {
        "schema_version": "typed-request-assertions-0.2",
        "operation": expected_operation,
        "features": features,
        "parameters": parameters,
        "source_solid_count": int(source_solid_count),
    }
    return CompiledPrimitive(
        blueprint=normalized,
        code=code,
        request_assertions=request_assertions,
    )


def compile_edit_blueprint(
    blueprint: dict[str, Any],
    feature_candidates: list[dict[str, Any]],
    *,
    source_solid_count: int,
) -> CompiledPrimitive:
    """Validate and compile the E16 typed provider response fail-closed."""

    if not isinstance(blueprint, dict) or frozenset(blueprint) != _BLUEPRINT_KEYS:
        raise ValueError(
            "edit_blueprint must contain exactly operation, feature_id, and through_axis"
        )
    if blueprint.get("operation") != "make_through_all":
        raise ValueError("Unsupported typed edit operation")
    feature_id = blueprint.get("feature_id")
    axis = blueprint.get("through_axis")
    if not isinstance(feature_id, str) or not feature_id:
        raise ValueError("Typed edit feature_id must be a non-empty string")
    if axis not in _AXIS_VECTORS:
        raise ValueError("Typed edit through_axis must be X, Y, or Z")
    matches = [
        feature for feature in feature_candidates if feature.get("feature_id") == feature_id
    ]
    if len(matches) != 1:
        raise ValueError("Typed edit feature_id did not resolve uniquely")
    feature = copy.deepcopy(matches[0])
    if feature.get("through_axis") != axis:
        raise ValueError("Typed edit axis disagrees with the localized B-rep feature")
    if feature.get("kind") not in {"capsule_slot", "paired_floor_pocket"}:
        raise ValueError("Typed edit feature kind is not supported by make_through_all")
    if isinstance(source_solid_count, bool) or int(source_solid_count) <= 0:
        raise ValueError("source_solid_count must be a positive integer")

    normalized = {
        "operation": "make_through_all",
        "feature_id": feature_id,
        "through_axis": axis,
    }
    request_assertions = {
        "schema_version": "typed-request-assertions-0.1",
        "operation": "make_through_all",
        "feature": feature,
        "source_solid_count": int(source_solid_count),
    }
    return CompiledPrimitive(
        blueprint=normalized,
        code=_standalone_code(feature),
        request_assertions=request_assertions,
    )
