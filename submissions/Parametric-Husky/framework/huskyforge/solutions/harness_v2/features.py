"""Deterministic source-only localization for paired blind CAD features.

The detector deliberately uses exact B-rep entities rather than rendered pixels.
It finds congruent planar pocket floors whose normals point away from the material
web between them.  Such a pair is sufficient to describe a safe ``through all``
operation without consulting evaluator-only target geometry.
"""

from __future__ import annotations

import math
import statistics
import hashlib
import json
from collections import Counter
from typing import Any, Iterable

import cadquery as cq


_AXES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("X", (1.0, 0.0, 0.0)),
    ("Y", (0.0, 1.0, 0.0)),
    ("Z", (0.0, 0.0, 1.0)),
)
_AXIS_INDEX = {name: index for index, (name, _) in enumerate(_AXES)}

CANONICAL_GEOMETRY_DATUM_KINDS: tuple[str, ...] = (
    "planar_face_datum",
    "analytic_axis_datum",
    "analytic_rim_datum",
    "edge_chain_datum",
    "closed_outer_profile_datum",
    "repeated_feature_group_datum",
    "repeated_component_group_datum",
    "spatial_center_datum",
    "intrinsic_extremum_datum",
)


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _safe_float(callable_value, default: float = 0.0) -> float:
    try:
        value = float(callable_value())
        return value if math.isfinite(value) else default
    except Exception:
        return default


def _tuple(value: Any) -> tuple[float, float, float]:
    if hasattr(value, "toTuple"):
        value = value.toTuple()
    return tuple(float(component) for component in value)


def _cardinal_normal(face: cq.Face, tolerance: float = 1e-5) -> tuple[str, int] | None:
    try:
        normal = _tuple(face.normalAt())
    except Exception:
        return None
    magnitude = math.sqrt(sum(component * component for component in normal))
    if magnitude <= 0:
        return None
    normalized = tuple(component / magnitude for component in normal)
    axis_index = max(range(3), key=lambda index: abs(normalized[index]))
    if abs(abs(normalized[axis_index]) - 1.0) > tolerance:
        return None
    if any(
        abs(normalized[index]) > tolerance
        for index in range(3)
        if index != axis_index
    ):
        return None
    return _AXES[axis_index][0], 1 if normalized[axis_index] > 0 else -1


def _edge_signature(face: cq.Face) -> tuple[tuple[Any, ...], ...]:
    signature: list[tuple[Any, ...]] = []
    for edge in face.Edges():
        geom_type = str(edge.geomType())
        record: list[Any] = [geom_type, _round(_safe_float(edge.Length), 5)]
        if geom_type in {"CIRCLE", "ELLIPSE"}:
            try:
                record.append(_round(float(edge.radius()), 5))
            except Exception:
                record.append(None)
        signature.append(tuple(record))
    return tuple(sorted(signature, key=repr))


def _profile_kind(signature: tuple[tuple[Any, ...], ...]) -> str:
    types = Counter(str(item[0]) for item in signature)
    if len(signature) == 4 and types == Counter({"LINE": 2, "CIRCLE": 2}):
        radii = [item[2] for item in signature if item[0] == "CIRCLE"]
        if len(radii) == 2 and radii[0] is not None and radii[0] == radii[1]:
            return "capsule_slot"
    return "paired_floor_pocket"


def _bbox_values(shape: cq.Shape) -> tuple[list[float], list[float]]:
    box = shape.BoundingBox()
    return [float(box.xmin), float(box.ymin), float(box.zmin)], [
        float(box.xmax),
        float(box.ymax),
        float(box.zmax),
    ]


def _same_edge(left: cq.Edge, right: cq.Edge) -> bool:
    try:
        return bool(left.wrapped.IsSame(right.wrapped))
    except Exception:
        return False


def _edge_id(edge: cq.Edge, all_edges: list[cq.Edge], edge_ids: list[str]) -> str | None:
    for ordinal, candidate in enumerate(all_edges):
        if _same_edge(edge, candidate):
            return edge_ids[ordinal]
    return None


def _edge_lookup(
    edges: list[cq.Edge], edge_ids: list[str]
) -> dict[int, list[tuple[cq.Edge, str]]]:
    lookup: dict[int, list[tuple[cq.Edge, str]]] = {}
    for edge, edge_id in zip(edges, edge_ids, strict=True):
        lookup.setdefault(hash(edge.wrapped), []).append((edge, edge_id))
    return lookup


def _edge_id_from_lookup(
    edge: cq.Edge,
    lookup: dict[int, list[tuple[cq.Edge, str]]],
) -> str | None:
    for candidate, edge_id in lookup.get(hash(edge.wrapped), ()):
        if _same_edge(edge, candidate):
            return edge_id
    return None


def _edge_face_lookup(
    faces: list[cq.Face], face_records: list[dict[str, Any]]
) -> dict[int, list[tuple[cq.Edge, cq.Face, dict[str, Any]]]]:
    lookup: dict[int, list[tuple[cq.Edge, cq.Face, dict[str, Any]]]] = {}
    for face, record in zip(faces, face_records, strict=True):
        for edge in face.Edges():
            lookup.setdefault(hash(edge.wrapped), []).append((edge, face, record))
    return lookup


def _adjacent_face_ids(
    floor_faces: Iterable[cq.Face],
    all_faces: list[cq.Face],
    face_ids: list[str],
) -> list[str]:
    floor_list = list(floor_faces)
    result: set[str] = set()
    for ordinal, candidate in enumerate(all_faces):
        if any(candidate.wrapped.IsSame(floor.wrapped) for floor in floor_list):
            continue
        candidate_edges = candidate.Edges()
        if any(
            _same_edge(floor_edge, candidate_edge)
            for floor in floor_list
            for floor_edge in floor.Edges()
            for candidate_edge in candidate_edges
        ):
            result.add(face_ids[ordinal])
    return sorted(result)


def _transverse_bounds(face: cq.Face, axis_index: int) -> tuple[tuple[float, float], ...]:
    minimum, maximum = _bbox_values(face)
    return tuple(
        (_round(minimum[index]), _round(maximum[index]))
        for index in range(3)
        if index != axis_index
    )


def _near(left: float, right: float, *, absolute: float = 1e-4, relative: float = 1e-7) -> bool:
    return abs(left - right) <= max(absolute, relative * max(abs(left), abs(right), 1.0))


def _unit_vector(value: Iterable[float]) -> tuple[float, float, float] | None:
    vector = tuple(float(component) for component in value)
    if len(vector) != 3:
        return None
    magnitude = math.sqrt(sum(component * component for component in vector))
    if magnitude <= 1e-12 or not math.isfinite(magnitude):
        return None
    return tuple(component / magnitude for component in vector)


def _unoriented_vector(value: Iterable[float]) -> tuple[float, float, float] | None:
    """Canonicalize a line direction without claiming a physical orientation."""

    vector = _unit_vector(value)
    if vector is None:
        return None
    for component in vector:
        if abs(component) <= 1e-10:
            continue
        if component < 0:
            vector = tuple(-item for item in vector)
        break
    return vector


def _cross(
    left: Iterable[float], right: Iterable[float]
) -> tuple[float, float, float]:
    a = tuple(float(value) for value in left)
    b = tuple(float(value) for value in right)
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _stable_descriptor_id(prefix: str, signature: Any, occurrence: int) -> str:
    """Return a deterministic ID whose base is invariant to entity ordering."""

    encoded = json.dumps(
        signature,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:10]
    return f"{prefix}_{digest}_{occurrence:03d}"


def detect_paired_floor_features(
    shape: cq.Shape,
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    *,
    max_candidates: int = 12,
) -> list[dict[str, Any]]:
    """Return a bounded, deterministic list of source-only feature candidates.

    ``faces`` and ``face_records`` must share the observer's stable sort order.
    Only interior, congruent, cardinal-axis planar pairs are returned.  This
    excludes exterior plate faces and avoids inventing geometry from images.
    """

    if len(faces) != len(face_records):
        raise ValueError("faces and face_records must have the same stable ordering")
    if max_candidates <= 0:
        return []

    shape_minimum, shape_maximum = _bbox_values(shape)
    face_ids = [str(record["id"]) for record in face_records]
    planar: list[dict[str, Any]] = []
    for ordinal, (face, record) in enumerate(zip(faces, face_records, strict=True)):
        if str(face.geomType()) != "PLANE":
            continue
        cardinal = _cardinal_normal(face)
        if cardinal is None:
            continue
        axis, sign = cardinal
        axis_index = _AXIS_INDEX[axis]
        center = _tuple(face.Center())
        coordinate = center[axis_index]
        # A paired pocket floor must be strictly inside the body's global span
        # on its normal axis.  Exterior skin pairs are not editable features.
        interior_margin = max(
            1e-5,
            (shape_maximum[axis_index] - shape_minimum[axis_index]) * 1e-8,
        )
        if not (
            coordinate > shape_minimum[axis_index] + interior_margin
            and coordinate < shape_maximum[axis_index] - interior_margin
        ):
            continue
        planar.append(
            {
                "ordinal": ordinal,
                "face": face,
                "record": record,
                "axis": axis,
                "axis_index": axis_index,
                "sign": sign,
                "coordinate": coordinate,
                "area": _safe_float(face.Area),
                "signature": _edge_signature(face),
                "bounds": _transverse_bounds(face, axis_index),
            }
        )

    raw_candidates: list[dict[str, Any]] = []
    for left_index, left in enumerate(planar):
        for right in planar[left_index + 1 :]:
            if left["axis"] != right["axis"] or left["sign"] == right["sign"]:
                continue
            lower, upper = sorted((left, right), key=lambda item: item["coordinate"])
            # Normals must point away from the residual material web.
            if lower["sign"] != -1 or upper["sign"] != 1:
                continue
            separation = upper["coordinate"] - lower["coordinate"]
            if separation <= 1e-5:
                continue
            if not _near(lower["area"], upper["area"]):
                continue
            if lower["signature"] != upper["signature"]:
                continue
            if any(
                not (_near(a_min, b_min) and _near(a_max, b_max))
                for (a_min, a_max), (b_min, b_max) in zip(
                    lower["bounds"], upper["bounds"], strict=True
                )
            ):
                continue

            axis = str(lower["axis"])
            axis_index = int(lower["axis_index"])
            transverse_indices = [index for index in range(3) if index != axis_index]
            profile_bounds = {
                _AXES[index][0]: [
                    _round(lower["bounds"][position][0]),
                    _round(lower["bounds"][position][1]),
                ]
                for position, index in enumerate(transverse_indices)
            }
            profile_center = {
                name: _round((limits[0] + limits[1]) / 2.0)
                for name, limits in profile_bounds.items()
            }
            envelope_min = list(shape_minimum)
            envelope_max = list(shape_maximum)
            for position, index in enumerate(transverse_indices):
                envelope_min[index] = lower["bounds"][position][0]
                envelope_max[index] = lower["bounds"][position][1]

            floor_entries = []
            for item in (lower, upper):
                record = item["record"]
                floor_entries.append(
                    {
                        "face_id": record["id"],
                        "area_mm2": record["area_mm2"],
                        "center_mm": record["center_mm"],
                        "normal": record.get("normal"),
                        "axis_coordinate_mm": _round(item["coordinate"]),
                    }
                )
            kind = _profile_kind(lower["signature"])
            raw_candidates.append(
                {
                    "kind": kind,
                    "localization_basis": "congruent_opposed_interior_planar_floors",
                    "through_axis": axis,
                    "floor_faces": floor_entries,
                    "profile_bounds_mm": profile_bounds,
                    "profile_center_mm": profile_center,
                    "profile_edge_signature": [list(item) for item in lower["signature"]],
                    "residual_web_interval_mm": [
                        _round(lower["coordinate"]),
                        _round(upper["coordinate"]),
                    ],
                    "through_span_mm": [
                        _round(shape_minimum[axis_index]),
                        _round(shape_maximum[axis_index]),
                    ],
                    "adjacent_face_ids": _adjacent_face_ids(
                        (lower["face"], upper["face"]), faces, face_ids
                    ),
                    "allowed_change_envelope_mm": {
                        "min_mm": [_round(value) for value in envelope_min],
                        "max_mm": [_round(value) for value in envelope_max],
                    },
                }
            )

    kind_priority = {"capsule_slot": 0, "paired_floor_pocket": 1}
    raw_candidates.sort(
        key=lambda item: (
            kind_priority.get(str(item["kind"]), 99),
            str(item["through_axis"]),
            tuple(float(value) for value in item["residual_web_interval_mm"]),
            tuple(
                float(value)
                for name in sorted(item["profile_center_mm"])
                for value in (item["profile_center_mm"][name],)
            ),
            tuple(entry["face_id"] for entry in item["floor_faces"]),
        )
    )
    counters: Counter[str] = Counter()
    results: list[dict[str, Any]] = []
    for candidate in raw_candidates[:max_candidates]:
        counters[str(candidate["kind"])] += 1
        prefix = "slot" if candidate["kind"] == "capsule_slot" else "pocket"
        results.append(
            {
                "feature_id": f"{prefix}_{counters[str(candidate['kind'])]:03d}",
                **candidate,
            }
        )
    return results


def detect_cylindrical_features(
    shape: cq.Shape,
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    edges: list[cq.Edge],
    edge_records: list[dict[str, Any]],
    *,
    max_candidates: int = 32,
) -> list[dict[str, Any]]:
    """Localize complete analytic cylindrical holes and exterior pins/bosses.

    Partial cylindrical fillets are excluded by requiring two closed circular
    boundary edges.  Concavity is derived from the oriented surface normal,
    making the hole-versus-exterior classification independent of face order.
    """

    if len(faces) != len(face_records) or len(edges) != len(edge_records):
        raise ValueError("Entity records must share the observer's stable ordering")
    if max_candidates <= 0:
        return []
    face_ids = [str(record["id"]) for record in face_records]
    edge_ids = [str(record["id"]) for record in edge_records]
    raw: list[dict[str, Any]] = []
    for face, record in zip(faces, face_records, strict=True):
        if str(face.geomType()) != "CYLINDER":
            continue
        try:
            from OCP.BRepAdaptor import BRepAdaptor_Surface

            cylinder = BRepAdaptor_Surface(face.wrapped).Cylinder()
            radius = float(cylinder.Radius())
            direction = (
                float(cylinder.Axis().Direction().X()),
                float(cylinder.Axis().Direction().Y()),
                float(cylinder.Axis().Direction().Z()),
            )
            origin = (
                float(cylinder.Location().X()),
                float(cylinder.Location().Y()),
                float(cylinder.Location().Z()),
            )
            u0, u1, v0, v1 = face._uvBounds()
            surface_point = _tuple(face.positionAt((u0 + u1) / 2.0, (v0 + v1) / 2.0))
            surface_normal = _tuple(face.normalAt(surface_point))
        except Exception:
            continue
        if radius <= 1e-6:
            continue
        circle_edges: list[cq.Edge] = []
        circumference = 2.0 * math.pi * radius
        for boundary in face.Edges():
            if str(boundary.geomType()) != "CIRCLE":
                continue
            try:
                boundary_radius = float(boundary.radius())
            except Exception:
                continue
            if not _near(boundary_radius, radius, absolute=1e-4, relative=1e-6):
                continue
            if float(boundary.Length()) < circumference * 0.98:
                continue
            circle_edges.append(boundary)
        # A complete finite cylinder has one circular rim at each axial end.
        if len(circle_edges) != 2:
            continue

        axial_offset = sum(
            (surface_point[index] - origin[index]) * direction[index]
            for index in range(3)
        )
        axis_point = tuple(
            origin[index] + direction[index] * axial_offset for index in range(3)
        )
        radial = tuple(
            surface_point[index] - axis_point[index] for index in range(3)
        )
        radial_length = math.sqrt(sum(value * value for value in radial))
        if radial_length <= 1e-8:
            continue
        radial_unit = tuple(value / radial_length for value in radial)
        radial_dot = sum(
            surface_normal[index] * radial_unit[index] for index in range(3)
        )
        if abs(radial_dot) < 0.8:
            continue
        role = "through_hole" if radial_dot < 0 else "exterior_cylinder"

        sample_points = [
            _tuple(edge.Center()) for edge in circle_edges
        ] + [_tuple(vertex.Center()) for vertex in face.Vertices()]
        try:
            sample_points.extend(
                _tuple(face.positionAt(u, v))
                for u in (u0, (u0 + u1) / 2.0, u1)
                for v in (v0, v1)
            )
        except Exception:
            pass
        projections = [
            sum(
                (point[index] - origin[index]) * direction[index]
                for index in range(3)
            )
            for point in sample_points
        ]
        if not projections:
            continue
        lower_projection = min(projections)
        upper_projection = max(projections)
        length = upper_projection - lower_projection
        if length <= 1e-6:
            continue
        endpoints = [
            [
                _round(origin[index] + direction[index] * projection)
                for index in range(3)
            ]
            for projection in (lower_projection, upper_projection)
        ]
        rim_ids = [
            edge_id
            for boundary in circle_edges
            if (edge_id := _edge_id(boundary, edges, edge_ids)) is not None
        ]
        if len(rim_ids) != 2:
            continue
        edge_record_by_id = {
            str(item["id"]): item for item in edge_records
        }
        rim_descriptors = [
            edge_record_by_id[edge_id] for edge_id in sorted(rim_ids)
        ]
        box = face.BoundingBox()
        raw.append(
            {
                "kind": role,
                "localization_basis": "complete_analytic_cylinder_with_two_closed_rims",
                "face_id": record["id"],
                "face_area_mm2": record["area_mm2"],
                "face_center_mm": record["center_mm"],
                "rim_edge_ids": sorted(rim_ids),
                "rim_edges": rim_descriptors,
                "radius_mm": _round(radius),
                "diameter_mm": _round(2.0 * radius),
                "axis": [_round(value) for value in direction],
                "axis_origin_mm": [_round(value) for value in origin],
                "axis_endpoints_mm": endpoints,
                "axial_length_mm": _round(length),
                "slenderness": _round(length / (2.0 * radius)),
                "center_mm": [
                    _round((endpoints[0][index] + endpoints[1][index]) / 2.0)
                    for index in range(3)
                ],
                "surface_normal_radial_dot": _round(radial_dot),
                "bounding_box_mm": {
                    "min_mm": [_round(box.xmin), _round(box.ymin), _round(box.zmin)],
                    "max_mm": [_round(box.xmax), _round(box.ymax), _round(box.zmax)],
                },
                "adjacent_face_ids": _adjacent_face_ids((face,), faces, face_ids),
            }
        )

    role_priority = {"through_hole": 0, "exterior_cylinder": 1}
    raw.sort(
        key=lambda item: (
            role_priority.get(str(item["kind"]), 99),
            -float(item["slenderness"]),
            -float(item["diameter_mm"]),
            tuple(float(value) for value in item["center_mm"]),
            str(item["face_id"]),
        )
    )
    counters: Counter[str] = Counter()
    result: list[dict[str, Any]] = []
    for candidate in raw[:max_candidates]:
        kind = str(candidate["kind"])
        counters[kind] += 1
        prefix = "hole" if kind == "through_hole" else "cylinder"
        result.append(
            {
                "feature_id": f"{prefix}_{counters[kind]:03d}",
                **candidate,
            }
        )
    return result


def _convex_hull_2d(points: Iterable[tuple[float, float]]) -> list[list[float]]:
    unique = sorted(set((float(left), float(right)) for left, right in points))
    if len(unique) < 3:
        return []

    def cross(
        origin: tuple[float, float],
        left: tuple[float, float],
        right: tuple[float, float],
    ) -> float:
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return [
        [_round(component) for component in point]
        for point in lower[:-1] + upper[:-1]
    ]


def detect_clevis_gap_features(
    shape: cq.Shape,
    cylindrical_features: list[dict[str, Any]],
    *,
    max_candidates: int = 8,
) -> list[dict[str, Any]]:
    """Find coaxial hole pairs whose interior gap can anchor a support rib.

    The first typed rib implementation intentionally supports the X-axis case
    present in the development smoke task.  Its rib profile is the convex hull
    of the exact source section at the midpoint between the two hole-bearing
    ears, so all non-request dimensions remain source-derived.
    """

    if max_candidates <= 0:
        return []
    holes = [
        feature
        for feature in cylindrical_features
        if feature.get("kind") == "through_hole"
    ]
    raw: list[dict[str, Any]] = []
    for left_index, left in enumerate(holes):
        for right in holes[left_index + 1 :]:
            if not _near(
                float(left["radius_mm"]),
                float(right["radius_mm"]),
                absolute=1e-5,
                relative=1e-7,
            ):
                continue
            left_axis = tuple(float(value) for value in left["axis"])
            right_axis = tuple(float(value) for value in right["axis"])
            dot = sum(a * b for a, b in zip(left_axis, right_axis, strict=True))
            if abs(abs(dot) - 1.0) > 1e-5:
                continue
            axis_index = max(range(3), key=lambda index: abs(left_axis[index]))
            if axis_index != 0 or abs(abs(left_axis[axis_index]) - 1.0) > 1e-5:
                continue
            if any(
                abs(left_axis[index]) > 1e-5
                for index in range(3)
                if index != axis_index
            ):
                continue
            left_center = [float(value) for value in left["center_mm"]]
            right_center = [float(value) for value in right["center_mm"]]
            if any(
                not _near(left_center[index], right_center[index], absolute=1e-4)
                for index in range(3)
                if index != axis_index
            ):
                continue
            ordered = sorted((left, right), key=lambda item: item["center_mm"][0])
            axial_intervals = []
            for feature in ordered:
                coordinates = [
                    float(endpoint[axis_index])
                    for endpoint in feature["axis_endpoints_mm"]
                ]
                axial_intervals.append([min(coordinates), max(coordinates)])
            gap_min = axial_intervals[0][1]
            gap_max = axial_intervals[1][0]
            gap = gap_max - gap_min
            if gap <= 1e-4:
                continue
            station = (gap_min + gap_max) / 2.0
            try:
                section = (
                    cq.Workplane("YZ", origin=(station, 0.0, 0.0))
                    .newObject([shape])
                    .section()
                )
                points = [
                    (float(vertex.Center().y), float(vertex.Center().z))
                    for vertex in section.vertices().vals()
                ]
            except Exception:
                continue
            hull = _convex_hull_2d(points)
            if len(hull) < 3:
                continue
            profile_area = abs(
                sum(
                    hull[index][0] * hull[(index + 1) % len(hull)][1]
                    - hull[(index + 1) % len(hull)][0] * hull[index][1]
                    for index in range(len(hull))
                )
                / 2.0
            )
            if profile_area <= 1e-6:
                continue
            y_values = [point[0] for point in hull]
            z_values = [point[1] for point in hull]
            raw.append(
                {
                    "kind": "clevis_gap",
                    "localization_basis": "coaxial_equal_hole_pair_with_source_section_hull",
                    "support_axis": "X",
                    "paired_hole_feature_ids": [
                        str(feature["feature_id"]) for feature in ordered
                    ],
                    "paired_hole_face_ids": [
                        str(feature["face_id"]) for feature in ordered
                    ],
                    "hole_diameter_mm": _round(float(left["diameter_mm"])),
                    "inner_gap_interval_mm": [_round(gap_min), _round(gap_max)],
                    "paired_hole_axis_intervals_mm": [
                        [_round(value) for value in interval]
                        for interval in axial_intervals
                    ],
                    "connecting_span_mm": [
                        _round(axial_intervals[0][0]),
                        _round(axial_intervals[1][1]),
                    ],
                    "gap_width_mm": _round(gap),
                    "center_plane_mm": _round(station),
                    "center_mm": [
                        _round(station),
                        _round(left_center[1]),
                        _round(left_center[2]),
                    ],
                    "section_profile_axes": ["Y", "Z"],
                    "section_profile_hull_mm": hull,
                    "section_profile_area_mm2": _round(profile_area),
                    "allowed_change_envelope_mm": {
                        "min_mm": [_round(gap_min), min(y_values), min(z_values)],
                        "max_mm": [_round(gap_max), max(y_values), max(z_values)],
                    },
                }
            )
    raw.sort(
        key=lambda item: (
            -float(item["hole_diameter_mm"]),
            -float(item["gap_width_mm"]),
            float(item["center_plane_mm"]),
            tuple(item["paired_hole_feature_ids"]),
        )
    )
    return [
        {"feature_id": f"clevis_{index:03d}", **candidate}
        for index, candidate in enumerate(raw[:max_candidates], start=1)
    ]


def detect_long_pin_features(
    shape: cq.Shape,
    cylindrical_features: list[dict[str, Any]],
    *,
    max_candidates: int = 16,
) -> list[dict[str, Any]]:
    """Identify slender cylindrical component solids that need retaining heads."""

    if max_candidates <= 0:
        return []
    raw: list[dict[str, Any]] = []
    for solid in shape.Solids():
        box = solid.BoundingBox()
        minimum = [float(box.xmin), float(box.ymin), float(box.zmin)]
        maximum = [float(box.xmax), float(box.ymax), float(box.zmax)]
        sizes = [upper - lower for lower, upper in zip(minimum, maximum, strict=True)]
        axis_index = max(range(3), key=lambda index: sizes[index])
        transverse = [sizes[index] for index in range(3) if index != axis_index]
        if min(transverse) <= 1e-6:
            continue
        if abs(transverse[0] - transverse[1]) > max(1e-4, max(transverse) * 1e-5):
            continue
        diameter = sum(transverse) / 2.0
        if sizes[axis_index] / diameter < 5.0 or len(solid.Faces()) > 8:
            continue
        cylinder_radii: list[float] = []
        for face in solid.Faces():
            if str(face.geomType()) != "CYLINDER":
                continue
            try:
                from OCP.BRepAdaptor import BRepAdaptor_Surface

                radius = float(BRepAdaptor_Surface(face.wrapped).Cylinder().Radius())
            except Exception:
                continue
            if radius > 0:
                cylinder_radii.append(radius)
        if not cylinder_radii:
            continue
        shaft_radius = max(cylinder_radii)
        if abs(2.0 * shaft_radius - diameter) > max(1e-3, diameter * 0.02):
            continue
        center = [(minimum[index] + maximum[index]) / 2.0 for index in range(3)]
        axis = [0.0, 0.0, 0.0]
        axis[axis_index] = 1.0
        adjacent_holes = []
        for feature in cylindrical_features:
            if feature.get("kind") != "through_hole":
                continue
            hole_axis = [float(value) for value in feature["axis"]]
            if abs(abs(hole_axis[axis_index]) - 1.0) > 1e-5:
                continue
            if any(
                abs(hole_axis[index]) > 1e-5
                for index in range(3)
                if index != axis_index
            ):
                continue
            hole_center = [float(value) for value in feature["center_mm"]]
            if any(
                not _near(center[index], hole_center[index], absolute=1e-4)
                for index in range(3)
                if index != axis_index
            ):
                continue
            if float(feature["axial_length_mm"]) >= sizes[axis_index] * 0.25:
                continue
            adjacent_holes.append(feature)
        plate_thicknesses = [
            float(feature["axial_length_mm"]) for feature in adjacent_holes
        ]
        head_thickness = (
            statistics.median(plate_thicknesses)
            if plate_thicknesses
            else shaft_radius * 0.8
        )
        head_diameter = diameter * 1.5
        overlap = min(head_thickness * 0.1, diameter * 0.05)
        raw.append(
            {
                "kind": "long_pin",
                "localization_basis": "slender_axisymmetric_component_solid_with_adjacent_link_holes",
                "axis": [_round(value) for value in axis],
                "axis_name": _AXES[axis_index][0],
                "center_mm": [_round(value) for value in center],
                "axis_endpoints_mm": [
                    [
                        _round(
                            minimum[index]
                            if index == axis_index
                            else center[index]
                        )
                        for index in range(3)
                    ],
                    [
                        _round(
                            maximum[index]
                            if index == axis_index
                            else center[index]
                        )
                        for index in range(3)
                    ],
                ],
                "axial_length_mm": _round(sizes[axis_index]),
                "shaft_radius_mm": _round(shaft_radius),
                "shaft_diameter_mm": _round(diameter),
                "slenderness": _round(sizes[axis_index] / diameter),
                "solid_volume_mm3": _round(_safe_float(solid.Volume)),
                "solid_bounding_box_mm": {
                    "min_mm": [_round(value) for value in minimum],
                    "max_mm": [_round(value) for value in maximum],
                },
                "adjacent_hole_feature_ids": sorted(
                    str(feature["feature_id"]) for feature in adjacent_holes
                ),
                "derived_head_policy": {
                    "diameter_mm": _round(head_diameter),
                    "thickness_mm": _round(head_thickness),
                    "attachment_overlap_mm": _round(overlap),
                    "ends": "both",
                    "basis": "1.5x_shaft_diameter_and_median_adjacent_link_thickness",
                },
            }
        )
    raw.sort(
        key=lambda item: (
            -float(item["slenderness"]),
            tuple(float(value) for value in item["center_mm"]),
        )
    )
    return [
        {"feature_id": f"pin_{index:03d}", **candidate}
        for index, candidate in enumerate(raw[:max_candidates], start=1)
    ]


def detect_lowered_plateau_features(
    shape: cq.Shape,
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    *,
    max_candidates: int = 4,
) -> list[dict[str, Any]]:
    """Find broad +Y planar plateaus recessed below a surrounding top plane."""

    if len(faces) != len(face_records):
        raise ValueError("Faces and records must share the observer ordering")
    if max_candidates <= 0:
        return []
    minimum, maximum = _bbox_values(shape)
    y_span = maximum[1] - minimum[1]
    tolerance = max(1e-5, y_span * 1e-8)
    if minimum[1] < -tolerance or maximum[1] <= tolerance:
        return []
    raw: list[dict[str, Any]] = []
    for face, record in zip(faces, face_records, strict=True):
        if str(face.geomType()) != "PLANE":
            continue
        cardinal = _cardinal_normal(face)
        if cardinal != ("Y", 1):
            continue
        center = _tuple(face.Center())
        depth = maximum[1] - center[1]
        if depth <= tolerance or depth >= y_span * 0.5:
            continue
        box = face.BoundingBox()
        if box.xlen <= tolerance or box.zlen <= tolerance:
            continue
        area = _safe_float(face.Area)
        if area <= tolerance:
            continue
        raw.append(
            {
                "kind": "lowered_plateau",
                "localization_basis": "broad_positive_Y_planar_face_recessed_below_surrounding_top",
                "face_id": str(record["id"]),
                "face_area_mm2": record["area_mm2"],
                "face_center_mm": record["center_mm"],
                "face_normal": record.get("normal"),
                "center_mm": [_round(value) for value in center],
                "plateau_plane_mm": _round(center[1]),
                "surrounding_top_plane_mm": _round(maximum[1]),
                "relief_height_mm": _round(depth),
                "plateau_bounds_mm": {
                    "X": [_round(box.xmin), _round(box.xmax)],
                    "Z": [_round(box.zmin), _round(box.zmax)],
                },
                "text_workplane": {
                    "x_direction": [0.0, 0.0, 1.0],
                    "normal": [0.0, 1.0, 0.0],
                },
                "symmetry_plane": {
                    "name": "ZX",
                    "normal_axis": "Y",
                    "coordinate_mm": 0.0,
                },
                "source_side_interval_mm": [
                    _round(minimum[1]),
                    _round(maximum[1]),
                ],
            }
        )
    raw.sort(
        key=lambda item: (
            -float(item["face_area_mm2"]),
            float(item["relief_height_mm"]),
            tuple(float(value) for value in item["center_mm"]),
        )
    )
    return [
        {"feature_id": f"plateau_{index:03d}", **candidate}
        for index, candidate in enumerate(raw[:max_candidates], start=1)
    ]


def _adjacent_planar_face_records(
    edge: cq.Edge,
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    face_lookup: dict[int, list[tuple[cq.Edge, cq.Face, dict[str, Any]]]] | None = None,
) -> list[dict[str, Any]]:
    adjacent: list[dict[str, Any]] = []
    entries = (
        [
            (face, record)
            for boundary, face, record in face_lookup.get(hash(edge.wrapped), ())
            if _same_edge(edge, boundary)
        ]
        if face_lookup is not None
        else list(zip(faces, face_records, strict=True))
    )
    for face, record in entries:
        if str(face.geomType()) != "PLANE":
            continue
        if face_lookup is None and not any(
            _same_edge(edge, boundary) for boundary in face.Edges()
        ):
            continue
        normal = record.get("normal")
        if not isinstance(normal, list) or len(normal) != 3:
            continue
        adjacent.append(
            {
                "face_id": str(record["id"]),
                "center_mm": list(record["center_mm"]),
                "normal": list(normal),
            }
        )
    return sorted(adjacent, key=lambda item: item["face_id"])


def _edge_ids_for_wire(
    wire: cq.Wire,
    edges: list[cq.Edge],
    edge_ids: list[str],
    lookup: dict[int, list[tuple[cq.Edge, str]]] | None = None,
) -> list[str]:
    identifiers = [
        edge_id
        for boundary in wire.Edges()
        if (
            edge_id := (
                _edge_id_from_lookup(boundary, lookup)
                if lookup is not None
                else _edge_id(boundary, edges, edge_ids)
            )
        )
        is not None
    ]
    return sorted(set(identifiers))


def _plane_local_frame(face: cq.Face) -> dict[str, Any]:
    center = _tuple(face.Center())
    try:
        normal = _unit_vector(_tuple(face.normalAt()))
    except Exception:
        normal = None
    if normal is None:
        return {
            "status": "ambiguous",
            "reason": "plane_normal_unavailable",
            "origin_mm": [_round(value) for value in center],
        }

    directions: list[tuple[float, tuple[float, float, float]]] = []
    for edge in face.outerWire().Edges():
        vertices = edge.Vertices()
        if len(vertices) < 2:
            continue
        start = _tuple(vertices[0].Center())
        end = _tuple(vertices[-1].Center())
        raw = tuple(end[index] - start[index] for index in range(3))
        projected = tuple(
            raw[index]
            - normal[index]
            * sum(raw[axis] * normal[axis] for axis in range(3))
            for index in range(3)
        )
        direction = _unoriented_vector(projected)
        if direction is not None:
            directions.append((_safe_float(edge.Length), direction))
    if not directions:
        return {
            "status": "ambiguous",
            "reason": "no_unique_linear_boundary_direction",
            "origin_mm": [_round(value) for value in center],
            "normal": [_round(value) for value in normal],
        }
    directions.sort(
        key=lambda item: (
            -item[0],
            tuple(_round(value, 10) for value in item[1]),
        )
    )
    x_direction = directions[0][1]
    y_direction = _unit_vector(_cross(normal, x_direction))
    if y_direction is None:
        return {
            "status": "ambiguous",
            "reason": "degenerate_boundary_direction",
            "origin_mm": [_round(value) for value in center],
            "normal": [_round(value) for value in normal],
        }
    return {
        "status": "resolved",
        "basis": "longest_outer_boundary_chord",
        "origin_mm": [_round(value) for value in center],
        "normal": [_round(value) for value in normal],
        "x_direction": [_round(value) for value in x_direction],
        "y_direction": [_round(value) for value in y_direction],
    }


def detect_planar_face_datums(
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    edges: list[cq.Edge],
    edge_records: list[dict[str, Any]],
    *,
    max_candidates: int = 32,
) -> list[dict[str, Any]]:
    """Expose orientation-neutral host planes and their exact boundaries."""

    if len(faces) != len(face_records) or len(edges) != len(edge_records):
        raise ValueError("Entity records must share the observer's stable ordering")
    if max_candidates <= 0:
        return []
    edge_ids = [str(record["id"]) for record in edge_records]
    edge_lookup = _edge_lookup(edges, edge_ids)
    raw: list[dict[str, Any]] = []
    for face, record in zip(faces, face_records, strict=True):
        if str(face.geomType()) != "PLANE":
            continue
        try:
            normal = _unit_vector(_tuple(face.normalAt()))
            center = _tuple(face.Center())
            outer = face.outerWire()
        except Exception:
            continue
        if normal is None:
            continue
        outer_ids = _edge_ids_for_wire(outer, edges, edge_ids, edge_lookup)
        inner_ids = sorted(
            {
                edge_id
                for wire in face.innerWires()
                for edge_id in _edge_ids_for_wire(
                    wire, edges, edge_ids, edge_lookup
                )
            }
        )
        box = face.BoundingBox()
        boundary_types = sorted(str(edge.geomType()) for edge in outer.Edges())
        boundary_lengths = sorted(
            _round(_safe_float(edge.Length), 5) for edge in outer.Edges()
        )
        signature = {
            "area_mm2": _round(_safe_float(face.Area), 5),
            "outer_boundary_types": boundary_types,
            "outer_boundary_lengths_mm": boundary_lengths,
            "inner_wire_count": len(face.innerWires()),
        }
        local_frame = _plane_local_frame(face)
        u_direction = local_frame.get("x_direction")
        v_direction = local_frame.get("y_direction")
        u_extent: list[float] | None = None
        v_extent: list[float] | None = None
        if isinstance(u_direction, list) and isinstance(v_direction, list):
            points = [_tuple(vertex.Center()) for vertex in outer.Vertices()]
            if points:
                u_values = [
                    sum(
                        (point[index] - center[index]) * float(u_direction[index])
                        for index in range(3)
                    )
                    for point in points
                ]
                v_values = [
                    sum(
                        (point[index] - center[index]) * float(v_direction[index])
                        for index in range(3)
                    )
                    for point in points
                ]
                u_extent = [_round(min(u_values)), _round(max(u_values))]
                v_extent = [_round(min(v_values)), _round(max(v_values))]
        raw.append(
            {
                "kind": "planar_face_datum",
                "datum_family": "surface",
                "localization_basis": "exact_planar_brep_face_and_outer_boundary",
                "source_face_id": str(record["id"]),
                "face_id": str(record["id"]),
                "origin_mm": [_round(value) for value in center],
                "center_mm": [_round(value) for value in center],
                "normal": [_round(value) for value in normal],
                "plane_offset_mm": _round(
                    sum(normal[index] * center[index] for index in range(3))
                ),
                "area_mm2": record["area_mm2"],
                "bounding_box_mm": {
                    "min_mm": [_round(box.xmin), _round(box.ymin), _round(box.zmin)],
                    "max_mm": [_round(box.xmax), _round(box.ymax), _round(box.zmax)],
                },
                "source_edge_ids": sorted({*outer_ids, *inner_ids}),
                "outer_edge_ids": outer_ids,
                "inner_edge_ids": inner_ids,
                "u_direction": u_direction,
                "v_direction": v_direction,
                "u_extent_mm": u_extent,
                "v_extent_mm": v_extent,
                "local_frame": local_frame,
                "equivalence_signature": signature,
                "capabilities": [
                    "containment_boundary",
                    "host_plane",
                    "oriented_surface_normal",
                    "profile_reference",
                ],
            }
        )
    raw.sort(
        key=lambda item: (
            json.dumps(item["equivalence_signature"], sort_keys=True),
            tuple(float(value) for value in item["center_mm"]),
            str(item["face_id"]),
        )
    )
    counters: Counter[str] = Counter()
    results: list[dict[str, Any]] = []
    for candidate in raw[:max_candidates]:
        signature_key = json.dumps(candidate["equivalence_signature"], sort_keys=True)
        counters[signature_key] += 1
        results.append(
            {
                "feature_id": _stable_descriptor_id(
                    "plane", candidate["equivalence_signature"], counters[signature_key]
                ),
                **candidate,
            }
        )
    return results


def detect_analytic_rim_datums(
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    edges: list[cq.Edge],
    edge_records: list[dict[str, Any]],
    *,
    max_candidates: int = 48,
) -> list[dict[str, Any]]:
    """Expose complete and partial circular/elliptic analytic edge datums."""

    if len(faces) != len(face_records) or len(edges) != len(edge_records):
        raise ValueError("Entity records must share the observer's stable ordering")
    if max_candidates <= 0:
        return []
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Curve
    except Exception:
        return []

    face_lookup = _edge_face_lookup(faces, face_records)
    raw: list[dict[str, Any]] = []
    for edge, record in zip(edges, edge_records, strict=True):
        curve_type = str(edge.geomType())
        if curve_type not in {"CIRCLE", "ELLIPSE"}:
            continue
        try:
            adaptor = BRepAdaptor_Curve(edge.wrapped)
            first = float(adaptor.FirstParameter())
            last = float(adaptor.LastParameter())
            angular_span = min(2.0 * math.pi, abs(last - first))
            if curve_type == "CIRCLE":
                curve = adaptor.Circle()
                major_radius = float(curve.Radius())
                minor_radius = major_radius
            else:
                curve = adaptor.Ellipse()
                major_radius = float(curve.MajorRadius())
                minor_radius = float(curve.MinorRadius())
            location = curve.Location()
            direction = _unoriented_vector(
                (
                    curve.Axis().Direction().X(),
                    curve.Axis().Direction().Y(),
                    curve.Axis().Direction().Z(),
                )
            )
            if direction is None or major_radius <= 1e-8 or minor_radius <= 1e-8:
                continue
            endpoints = []
            for parameter in (first, last):
                point = adaptor.Value(parameter)
                endpoints.append(
                    [_round(point.X()), _round(point.Y()), _round(point.Z())]
                )
        except Exception:
            continue
        center = [_round(location.X()), _round(location.Y()), _round(location.Z())]
        planar = _adjacent_planar_face_records(
            edge, faces, face_records, face_lookup
        )
        adjacent_ids = sorted(
            {
                str(adjacent_record["id"])
                for boundary, _face, adjacent_record in face_lookup.get(
                    hash(edge.wrapped), ()
                )
                if _same_edge(edge, boundary)
            }
        )
        curve_subtype = "circle" if curve_type == "CIRCLE" else "ellipse"
        signature: dict[str, Any] = {
            "curve_type": curve_type,
            "major_radius_mm": _round(major_radius, 5),
            "minor_radius_mm": _round(minor_radius, 5),
            "angular_span_degrees": _round(math.degrees(angular_span), 4),
        }
        candidate: dict[str, Any] = {
            "kind": "analytic_rim_datum",
            "datum_family": "rim",
            "localization_basis": "exact_analytic_brep_edge",
            "rim_curve": curve_subtype,
            "curve_subtype": curve_subtype,
            "source_edge_ids": [str(record["id"])],
            "edge_id": str(record["id"]),
            "curve_type": curve_type,
            "center_mm": center,
            "normal": [_round(value) for value in direction],
            "normal_orientation": "unoriented",
            "axis": [_round(value) for value in direction],
            "axis_orientation": "unoriented",
            "angular_span_degrees": _round(math.degrees(angular_span)),
            "closed": bool(abs(angular_span - 2.0 * math.pi) <= 1e-5),
            "endpoint_pair_mm": endpoints,
            "adjacent_face_ids": adjacent_ids,
            "adjacent_planar_faces": planar,
            "equivalence_signature": signature,
            "capabilities": [
                "axis_line",
                "edge_boundary",
                "radial_profile",
                "rim_reference",
            ],
        }
        if curve_type == "CIRCLE":
            candidate.update(
                {
                    "radius_mm": _round(major_radius),
                    "diameter_mm": _round(2.0 * major_radius),
                }
            )
        else:
            candidate.update(
                {
                    "major_radius_mm": _round(major_radius),
                    "minor_radius_mm": _round(minor_radius),
                    "major_diameter_mm": _round(2.0 * major_radius),
                    "minor_diameter_mm": _round(2.0 * minor_radius),
                }
            )
        if len(planar) == 1:
            candidate["host_face_id"] = planar[0]["face_id"]
            candidate["outward_normal"] = list(planar[0]["normal"])
        raw.append(candidate)

    raw.sort(
        key=lambda item: (
            str(item["curve_subtype"]),
            json.dumps(item["equivalence_signature"], sort_keys=True),
            tuple(float(value) for value in item["center_mm"]),
            str(item["edge_id"]),
        )
    )
    counters: Counter[tuple[str, str]] = Counter()
    results: list[dict[str, Any]] = []
    for candidate in raw[:max_candidates]:
        key = (
            str(candidate["curve_subtype"]),
            json.dumps(candidate["equivalence_signature"], sort_keys=True),
        )
        counters[key] += 1
        prefix = "circle_rim" if candidate["curve_subtype"] == "circle" else "ellipse_rim"
        results.append(
            {
                "feature_id": _stable_descriptor_id(
                    prefix, candidate["equivalence_signature"], counters[key]
                ),
                **candidate,
            }
        )
    return results


def detect_cylinder_axis_datums(
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    edges: list[cq.Edge],
    edge_records: list[dict[str, Any]],
    rim_datums: Iterable[dict[str, Any]],
    *,
    max_candidates: int = 32,
) -> list[dict[str, Any]]:
    """Expose full and partial analytic cylinders without assuming a world axis."""

    if len(faces) != len(face_records) or len(edges) != len(edge_records):
        raise ValueError("Entity records must share the observer's stable ordering")
    if max_candidates <= 0:
        return []
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Surface
    except Exception:
        return []

    edge_ids = [str(record["id"]) for record in edge_records]
    edge_lookup = _edge_lookup(edges, edge_ids)
    rims_by_edge = {
        str(candidate["edge_id"]): candidate
        for candidate in rim_datums
        if candidate.get("kind") == "analytic_rim_datum"
        and isinstance(candidate.get("edge_id"), str)
    }
    face_ids = [str(record["id"]) for record in face_records]
    raw: list[dict[str, Any]] = []
    for face, record in zip(faces, face_records, strict=True):
        if str(face.geomType()) != "CYLINDER":
            continue
        try:
            adaptor = BRepAdaptor_Surface(face.wrapped)
            cylinder = adaptor.Cylinder()
            radius = float(cylinder.Radius())
            origin = (
                float(cylinder.Location().X()),
                float(cylinder.Location().Y()),
                float(cylinder.Location().Z()),
            )
            direction = _unoriented_vector(
                (
                    cylinder.Axis().Direction().X(),
                    cylinder.Axis().Direction().Y(),
                    cylinder.Axis().Direction().Z(),
                )
            )
            u0, u1, v0, v1 = (float(value) for value in face._uvBounds())
        except Exception:
            continue
        if radius <= 1e-8 or direction is None:
            continue

        angular_span = min(2.0 * math.pi, abs(u1 - u0))
        sample_points = [_tuple(vertex.Center()) for vertex in face.Vertices()]
        try:
            sample_points.extend(
                _tuple(face.positionAt(u, v))
                for u in (u0, (u0 + u1) / 2.0, u1)
                for v in (v0, v1)
            )
        except Exception:
            pass
        projections = [
            sum(
                (point[index] - origin[index]) * direction[index]
                for index in range(3)
            )
            for point in sample_points
        ]
        if not projections:
            continue
        low, high = min(projections), max(projections)
        axial_length = high - low
        if axial_length <= 1e-8:
            continue
        endpoints = [
            [
                _round(origin[index] + direction[index] * projection)
                for index in range(3)
            ]
            for projection in (low, high)
        ]
        boundary_ids = sorted(
            {
                edge_id
                for boundary in face.Edges()
                if (
                    edge_id := _edge_id_from_lookup(boundary, edge_lookup)
                )
                is not None
            }
        )
        rim_ids = sorted(edge_id for edge_id in boundary_ids if edge_id in rims_by_edge)
        interfaces: list[dict[str, Any]] = []
        for edge_id in rim_ids:
            rim = rims_by_edge[edge_id]
            center = [float(value) for value in rim["center_mm"]]
            projection = sum(
                (center[index] - origin[index]) * direction[index]
                for index in range(3)
            )
            interface: dict[str, Any] = {
                "rim_feature_id": str(rim["feature_id"]),
                "rim_edge_id": edge_id,
                "center_mm": list(rim["center_mm"]),
                "axial_coordinate_mm": _round(projection),
                "adjacent_planar_faces": list(rim["adjacent_planar_faces"]),
            }
            if "host_face_id" in rim and "outward_normal" in rim:
                interface["host_face_id"] = rim["host_face_id"]
                interface["outward_normal"] = list(rim["outward_normal"])
            interfaces.append(interface)
        interfaces.sort(
            key=lambda item: (
                float(item["axial_coordinate_mm"]),
                str(item["rim_edge_id"]),
            )
        )
        box = face.BoundingBox()
        center = [
            _round((endpoints[0][index] + endpoints[1][index]) / 2.0)
            for index in range(3)
        ]
        signature = {
            "radius_mm": _round(radius, 5),
            "axial_length_mm": _round(axial_length, 5),
            "angular_span_degrees": _round(math.degrees(angular_span), 4),
            "boundary_curve_types": sorted(
                str(boundary.geomType()) for boundary in face.Edges()
            ),
        }
        raw.append(
            {
                "kind": "analytic_axis_datum",
                "datum_family": "axis",
                "localization_basis": "exact_analytic_cylindrical_brep_surface",
                "axis_source": "cylinder",
                "source_surface_type": "CYLINDER",
                "source_face_ids": [str(record["id"])],
                "face_id": str(record["id"]),
                "center_mm": center,
                "radius_mm": _round(radius),
                "diameter_mm": _round(2.0 * radius),
                "axis_direction": [_round(value) for value in direction],
                "axis": [_round(value) for value in direction],
                "axis_orientation": "unoriented",
                "axis_origin_mm": [_round(value) for value in origin],
                "extent_interval_mm": [_round(low), _round(high)],
                "axis_endpoints_mm": endpoints,
                "axial_length_mm": _round(axial_length),
                "angular_span_degrees": _round(math.degrees(angular_span)),
                "complete": bool(abs(angular_span - 2.0 * math.pi) <= 1e-5),
                "boundary_edge_ids": boundary_ids,
                "rim_edge_ids": rim_ids,
                "endpoint_interfaces": interfaces,
                "adjacent_face_ids": _adjacent_face_ids((face,), faces, face_ids),
                "bounding_box_mm": {
                    "min_mm": [_round(box.xmin), _round(box.ymin), _round(box.zmin)],
                    "max_mm": [_round(box.xmax), _round(box.ymax), _round(box.zmax)],
                },
                "equivalence_signature": signature,
                "capabilities": [
                    "axial_span",
                    "axis_line",
                    "cylindrical_profile",
                    "partial_surface" if angular_span < 2.0 * math.pi - 1e-5 else "closed_surface",
                ],
            }
        )
    raw.sort(
        key=lambda item: (
            json.dumps(item["equivalence_signature"], sort_keys=True),
            tuple(float(value) for value in item["center_mm"]),
            str(item["face_id"]),
        )
    )
    counters: Counter[str] = Counter()
    results: list[dict[str, Any]] = []
    for candidate in raw[:max_candidates]:
        signature_key = json.dumps(candidate["equivalence_signature"], sort_keys=True)
        counters[signature_key] += 1
        results.append(
            {
                "feature_id": _stable_descriptor_id(
                    "cylinder_axis",
                    candidate["equivalence_signature"],
                    counters[signature_key],
                ),
                **candidate,
            }
        )
    return results


def detect_boundary_datums(
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    edges: list[cq.Edge],
    edge_records: list[dict[str, Any]],
    plane_datums: Iterable[dict[str, Any]],
    *,
    max_chains: int = 48,
    max_profiles: int = 32,
) -> list[dict[str, Any]]:
    """Describe B-rep wire chains and planar closed outer profiles."""

    if len(faces) != len(face_records) or len(edges) != len(edge_records):
        raise ValueError("Entity records must share the observer's stable ordering")
    edge_ids = [str(record["id"]) for record in edge_records]
    edge_lookup = _edge_lookup(edges, edge_ids)
    face_lookup = _edge_face_lookup(faces, face_records)
    edge_type_by_id = {
        str(record["id"]): str(record["type"]) for record in edge_records
    }
    edge_length_by_id = {
        str(record["id"]): float(record["length_mm"]) for record in edge_records
    }
    plane_by_face = {
        str(candidate["face_id"]): candidate
        for candidate in plane_datums
        if candidate.get("kind") == "planar_face_datum"
    }
    chain_raw: list[dict[str, Any]] = []
    profile_raw: list[dict[str, Any]] = []
    # Every exact B-rep edge is also a one-edge chain.  This deliberately
    # exposes a long linear edge without assuming that it lies on X/Y/Z or
    # forcing a fillet selector to guess inside a multi-edge face wire.
    for edge, record in zip(edges, edge_records, strict=True):
        edge_id = str(record["id"])
        curve_type = str(record["type"])
        vertices = edge.Vertices()
        endpoint_pair = [
            [_round(value) for value in _tuple(vertex.Center())]
            for vertex in vertices[:2]
        ]
        box = edge.BoundingBox()
        adjacent_ids = sorted(
            {
                str(adjacent_record["id"])
                for boundary, _face, adjacent_record in face_lookup.get(
                    hash(edge.wrapped), ()
                )
                if _same_edge(edge, boundary)
            }
        )
        signature = {
            "chain_type": "single_edge",
            "curve_types": [curve_type],
            "length_mm": _round(float(record["length_mm"]), 5),
            "closed": len(vertices) <= 1,
        }
        candidate: dict[str, Any] = {
            "kind": "edge_chain_datum",
            "datum_family": "boundary",
            "chain_type": "single_edge",
            "localization_basis": "single_exact_brep_edge",
            "source_edge_ids": [edge_id],
            "source_face_ids": adjacent_ids,
            "edge_ids": [edge_id],
            "host_face_ids": adjacent_ids,
            "edge_count": 1,
            "curve_type": curve_type,
            "curve_types": [curve_type],
            "closed": len(vertices) <= 1,
            "length_mm": record["length_mm"],
            "perimeter_mm": record["length_mm"],
            "center_mm": list(record["center_mm"]),
            "endpoint_pair_mm": endpoint_pair,
            "adjacent_face_ids": adjacent_ids,
            "bounding_box_mm": {
                "min_mm": [_round(box.xmin), _round(box.ymin), _round(box.zmin)],
                "max_mm": [_round(box.xmax), _round(box.ymax), _round(box.zmax)],
            },
            "equivalence_signature": signature,
            "capabilities": ["edge_boundary", "single_edge_selection"],
        }
        if curve_type == "LINE" and len(endpoint_pair) == 2:
            raw_direction = tuple(
                endpoint_pair[1][index] - endpoint_pair[0][index]
                for index in range(3)
            )
            direction = _unoriented_vector(raw_direction)
            if direction is not None:
                candidate["direction"] = [_round(value) for value in direction]
                candidate["direction_orientation"] = "unoriented"
                candidate["capabilities"].append("linear_edge_axis")
        chain_raw.append(candidate)

    for face, record in zip(faces, face_records, strict=True):
        face_id = str(record["id"])
        try:
            outer = face.outerWire()
            wires = [outer, *face.innerWires()]
        except Exception:
            continue
        for wire_index, wire in enumerate(wires):
            identifiers = _edge_ids_for_wire(wire, edges, edge_ids, edge_lookup)
            if not identifiers:
                continue
            try:
                is_closed = bool(wire.IsClosed())
            except Exception:
                is_closed = False
            box = wire.BoundingBox()
            center = _tuple(wire.Center())
            boundary_role = "outer" if wire_index == 0 else "inner"
            curve_types = [edge_type_by_id[identifier] for identifier in identifiers]
            signature = {
                "closed": is_closed,
                "boundary_role": boundary_role,
                "curve_types": sorted(curve_types),
                "edge_lengths_mm": sorted(
                    _round(edge_length_by_id[identifier], 5)
                    for identifier in identifiers
                ),
            }
            chain_raw.append(
                {
                    "kind": "edge_chain_datum",
                    "datum_family": "boundary",
                    "chain_type": "face_wire",
                    "localization_basis": "exact_connected_brep_wire",
                    "source_edge_ids": identifiers,
                    "source_face_ids": [face_id],
                    "host_face_ids": [face_id],
                    "boundary_role": boundary_role,
                    "edge_ids": identifiers,
                    "edge_count": len(identifiers),
                    "curve_types": curve_types,
                    "closed": is_closed,
                    "length_mm": _round(_safe_float(wire.Length)),
                    "perimeter_mm": _round(_safe_float(wire.Length)),
                    "center_mm": [_round(value) for value in center],
                    "endpoint_pair_mm": [],
                    "bounding_box_mm": {
                        "min_mm": [_round(box.xmin), _round(box.ymin), _round(box.zmin)],
                        "max_mm": [_round(box.xmax), _round(box.ymax), _round(box.zmax)],
                    },
                    "equivalence_signature": signature,
                    "capabilities": [
                        "connected_edge_selection",
                        "edge_boundary",
                    ],
                }
            )
            if (
                wire_index != 0
                or not is_closed
                or face_id not in plane_by_face
            ):
                continue
            plane = plane_by_face[face_id]
            try:
                profile_area = _safe_float(cq.Face.makeFromWires(wire).Area)
            except Exception:
                profile_area = 0.0
            profile_signature = {
                "area_mm2": _round(profile_area, 5),
                "perimeter_mm": _round(_safe_float(wire.Length), 5),
                "curve_types": sorted(curve_types),
                "edge_lengths_mm": signature["edge_lengths_mm"],
            }
            profile_raw.append(
                {
                    "kind": "closed_outer_profile_datum",
                    "datum_family": "profile",
                    "localization_basis": "closed_outer_wire_of_exact_planar_face",
                    "source_face_id": face_id,
                    "source_edge_ids": identifiers,
                    "host_face_id": face_id,
                    "edge_ids": identifiers,
                    "edge_count": len(identifiers),
                    "curve_types": curve_types,
                    "closed": True,
                    "area_mm2": _round(profile_area),
                    "perimeter_mm": _round(_safe_float(wire.Length)),
                    "center_mm": [_round(value) for value in center],
                    "normal": list(plane["normal"]),
                    "local_frame": dict(plane["local_frame"]),
                    "bounding_box_mm": {
                        "min_mm": [_round(box.xmin), _round(box.ymin), _round(box.zmin)],
                        "max_mm": [_round(box.xmax), _round(box.ymax), _round(box.zmax)],
                    },
                    "equivalence_signature": profile_signature,
                    "capabilities": [
                        "containment_boundary",
                        "profile_reference",
                        "sweep_profile",
                    ],
                }
            )

    def finalize(
        candidates: list[dict[str, Any]], prefix: str, maximum: int
    ) -> list[dict[str, Any]]:
        candidates.sort(
            key=lambda item: (
                0
                if item.get("chain_type") == "single_edge"
                and item.get("curve_types") == ["LINE"]
                else 1
                if item.get("chain_type") == "single_edge"
                else 2,
                -float(item.get("length_mm", item.get("perimeter_mm", 0.0))),
                json.dumps(item["equivalence_signature"], sort_keys=True),
                tuple(float(value) for value in item["center_mm"]),
                tuple(item.get("host_face_ids", [item.get("host_face_id", "")])),
            )
        )
        counters: Counter[str] = Counter()
        result: list[dict[str, Any]] = []
        for candidate in candidates[: max(0, maximum)]:
            signature_key = json.dumps(candidate["equivalence_signature"], sort_keys=True)
            counters[signature_key] += 1
            result.append(
                {
                    "feature_id": _stable_descriptor_id(
                        prefix, candidate["equivalence_signature"], counters[signature_key]
                    ),
                    **candidate,
                }
            )
        return result

    return [
        *finalize(chain_raw, "edge_chain", max_chains),
        *finalize(profile_raw, "outer_profile", max_profiles),
    ]


def detect_repeated_feature_group_datums(
    candidates: Iterable[dict[str, Any]],
    *,
    max_candidates: int = 24,
) -> list[dict[str, Any]]:
    """Group source descriptors with identical rigid-transform invariants."""

    if max_candidates <= 0:
        return []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for candidate in candidates:
        feature_id = candidate.get("feature_id")
        signature = candidate.get("equivalence_signature")
        kind = candidate.get("kind")
        if not isinstance(feature_id, str) or not isinstance(kind, str):
            continue
        if not isinstance(signature, dict):
            # Legacy typed features retain their exact records, so derive a
            # separate source-only invariant rather than adding fields to them.
            keys = (
                "diameter_mm",
                "radius_mm",
                "axial_length_mm",
                "shaft_diameter_mm",
                "shaft_radius_mm",
                "gap_width_mm",
                "hole_diameter_mm",
                "profile_edge_signature",
            )
            signature = {
                "kind": kind,
                "dimensions": {
                    key: candidate[key] for key in keys if key in candidate
                },
            }
            if not signature["dimensions"]:
                continue
        encoded = json.dumps(signature, sort_keys=True, separators=(",", ":"))
        grouped.setdefault((kind, encoded), []).append(candidate)

    raw: list[dict[str, Any]] = []
    for (member_kind, encoded), members in grouped.items():
        if len(members) < 2:
            continue
        members.sort(key=lambda item: str(item["feature_id"]))
        member_centers = [
            list(member["center_mm"])
            for member in members
            if isinstance(member.get("center_mm"), list)
            and len(member["center_mm"]) == 3
        ]
        signature = json.loads(encoded)
        raw.append(
            {
                "kind": "repeated_feature_group_datum",
                "datum_family": "repetition",
                "localization_basis": "identical_rigid_transform_invariant_feature_descriptors",
                "member_kind": member_kind,
                "member_feature_ids": [str(member["feature_id"]) for member in members],
                "member_count": len(members),
                "member_centers_mm": member_centers,
                "center_mm": [
                    _round(
                        sum(center[index] for center in member_centers)
                        / len(member_centers)
                    )
                    for index in range(3)
                ]
                if member_centers
                else [],
                "equivalence_signature": signature,
                "capabilities": [
                    "all_equivalent_selection",
                    "copy_source_group",
                    "repeated_feature_scope",
                ],
            }
        )
    raw.sort(
        key=lambda item: (
            str(item["member_kind"]),
            json.dumps(item["equivalence_signature"], sort_keys=True),
            tuple(item["member_feature_ids"]),
        )
    )
    return [
        {
            "feature_id": _stable_descriptor_id(
                "feature_group",
                {
                    "member_kind": candidate["member_kind"],
                    "signature": candidate["equivalence_signature"],
                    "count": candidate["member_count"],
                },
                1,
            ),
            **candidate,
        }
        for candidate in raw[:max_candidates]
    ]


def _component_signature(solid: cq.Solid) -> dict[str, Any]:
    faces = solid.Faces()
    edges = solid.Edges()
    return {
        "volume_mm3": _round(_safe_float(solid.Volume), 5),
        "area_mm2": _round(sum(_safe_float(face.Area) for face in faces), 5),
        "surface_types": dict(
            sorted(Counter(str(face.geomType()) for face in faces).items())
        ),
        "curve_types": dict(
            sorted(Counter(str(edge.geomType()) for edge in edges).items())
        ),
        "face_areas_mm2": sorted(_round(_safe_float(face.Area), 5) for face in faces),
        "edge_lengths_mm": sorted(_round(_safe_float(edge.Length), 5) for edge in edges),
    }


def detect_repeated_component_group_datums(
    shape: cq.Shape,
    *,
    max_candidates: int = 12,
) -> list[dict[str, Any]]:
    """Group congruent disconnected solids using rotation-neutral fingerprints."""

    if max_candidates <= 0:
        return []
    component_raw: list[dict[str, Any]] = []
    for solid in shape.Solids():
        signature = _component_signature(solid)
        box = solid.BoundingBox()
        component_raw.append(
            {
                "signature": signature,
                "center_mm": [_round(value) for value in _tuple(solid.Center())],
                "bounding_box_mm": {
                    "min_mm": [_round(box.xmin), _round(box.ymin), _round(box.zmin)],
                    "max_mm": [_round(box.xmax), _round(box.ymax), _round(box.zmax)],
                },
            }
        )
    component_raw.sort(
        key=lambda item: (
            json.dumps(item["signature"], sort_keys=True),
            tuple(float(value) for value in item["center_mm"]),
        )
    )
    signature_counts: Counter[str] = Counter()
    components: list[dict[str, Any]] = []
    for component in component_raw:
        encoded = json.dumps(component["signature"], sort_keys=True)
        signature_counts[encoded] += 1
        components.append(
            {
                "component_id": _stable_descriptor_id(
                    "component", component["signature"], signature_counts[encoded]
                ),
                **component,
            }
        )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for component in components:
        encoded = json.dumps(component["signature"], sort_keys=True)
        grouped.setdefault(encoded, []).append(component)
    raw: list[dict[str, Any]] = []
    for encoded, members in grouped.items():
        if len(members) < 2:
            continue
        signature = json.loads(encoded)
        raw.append(
            {
                "kind": "repeated_component_group_datum",
                "datum_family": "repetition",
                "localization_basis": "identical_rotation_neutral_component_fingerprints",
                "member_component_ids": [member["component_id"] for member in members],
                "member_count": len(members),
                "member_centers_mm": [member["center_mm"] for member in members],
                "member_bounding_boxes_mm": [
                    member["bounding_box_mm"] for member in members
                ],
                "center_mm": [
                    _round(
                        sum(member["center_mm"][index] for member in members)
                        / len(members)
                    )
                    for index in range(3)
                ],
                "equivalence_signature": signature,
                "capabilities": [
                    "all_equivalent_selection",
                    "component_envelope",
                    "repeated_component_scope",
                ],
            }
        )
    raw.sort(
        key=lambda item: (
            json.dumps(item["equivalence_signature"], sort_keys=True),
            tuple(item["member_component_ids"]),
        )
    )
    return [
        {
            "feature_id": _stable_descriptor_id(
                "component_group",
                {
                    "signature": candidate["equivalence_signature"],
                    "count": candidate["member_count"],
                },
                1,
            ),
            **candidate,
        }
        for candidate in raw[:max_candidates]
    ]


def _shape_support_samples(shape: cq.Shape) -> list[tuple[float, float, float]]:
    samples = [_tuple(vertex.Center()) for vertex in shape.Vertices()]
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Curve

        for edge in shape.Edges():
            adaptor = BRepAdaptor_Curve(edge.wrapped)
            first = float(adaptor.FirstParameter())
            last = float(adaptor.LastParameter())
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                point = adaptor.Value(first + (last - first) * fraction)
                samples.append((float(point.X()), float(point.Y()), float(point.Z())))
    except Exception:
        pass
    return samples


def detect_spatial_datums(
    shape: cq.Shape,
    *,
    max_extrema: int = 3,
) -> list[dict[str, Any]]:
    """Expose center and unoriented principal-extremum references."""

    box = shape.BoundingBox()
    bbox_center = _tuple(box.center)
    volume = sum(_safe_float(solid.Volume) for solid in shape.Solids())
    if volume > 1e-12:
        center_of_mass = tuple(
            sum(
                _tuple(solid.Center())[axis] * _safe_float(solid.Volume)
                for solid in shape.Solids()
            )
            / volume
            for axis in range(3)
        )
    else:
        center_of_mass = bbox_center
    center_candidate = {
        "feature_id": _stable_descriptor_id(
            "spatial_center", {"roles": ["center_of_mass", "bounding_box_center"]}, 1
        ),
        "kind": "spatial_center_datum",
        "datum_family": "spatial",
        "localization_basis": "exact_mass_properties_and_source_bounding_box",
        "center_mm": [_round(value) for value in center_of_mass],
        "center_of_mass_mm": [_round(value) for value in center_of_mass],
        "bounding_box_center_mm": [_round(value) for value in bbox_center],
        "bounding_box_mm": {
            "min_mm": [_round(box.xmin), _round(box.ymin), _round(box.zmin)],
            "max_mm": [_round(box.xmax), _round(box.ymax), _round(box.zmax)],
        },
        "capabilities": ["center_reference", "host_bounding_box"],
    }
    if max_extrema <= 0 or volume <= 1e-12:
        return [center_candidate]
    try:
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape.wrapped, properties)
        principal = properties.PrincipalProperties()
        moments = tuple(float(value) for value in principal.Moments())
        axis_values = (
            principal.FirstAxisOfInertia(),
            principal.SecondAxisOfInertia(),
            principal.ThirdAxisOfInertia(),
        )
        axes = [
            _unoriented_vector((axis.X(), axis.Y(), axis.Z()))
            for axis in axis_values
        ]
    except Exception:
        return [center_candidate]
    samples = _shape_support_samples(shape)
    if not samples:
        return [center_candidate]
    principal_data = [
        (moments[index], axes[index])
        for index in range(3)
        if axes[index] is not None and math.isfinite(moments[index])
    ]
    principal_data.sort(
        key=lambda item: (
            _round(item[0], 8),
            tuple(_round(value, 10) for value in item[1] or ()),
        )
    )
    extrema: list[dict[str, Any]] = []
    signature_counts: Counter[str] = Counter()
    for moment, direction_optional in principal_data[:max_extrema]:
        if direction_optional is None:
            continue
        direction = direction_optional
        projections = [
            sum(
                (point[index] - center_of_mass[index]) * direction[index]
                for index in range(3)
            )
            for point in samples
        ]
        low, high = min(projections), max(projections)
        endpoints = [
            [
                _round(center_of_mass[index] + direction[index] * projection)
                for index in range(3)
            ]
            for projection in (low, high)
        ]
        scale = max(abs(moment), 1.0)
        degenerate = sum(
            abs(other - moment) <= scale * 1e-7 for other in moments
        ) > 1
        signature = {
            "principal_moment": _round(moment, 5),
            "extent_mm": _round(high - low, 5),
            "moment_degenerate": degenerate,
        }
        encoded = json.dumps(signature, sort_keys=True)
        signature_counts[encoded] += 1
        extrema.append(
            {
                "feature_id": _stable_descriptor_id(
                    "intrinsic_extremum", signature, signature_counts[encoded]
                ),
                "kind": "intrinsic_extremum_datum",
                "datum_family": "spatial",
                "localization_basis": "volume_principal_axis_with_brep_support_samples",
                "origin_mm": [_round(value) for value in center_of_mass],
                "center_mm": [_round(value) for value in center_of_mass],
                "axis_direction": [_round(value) for value in direction],
                "axis_orientation": "unoriented",
                "extent_interval_mm": [_round(low), _round(high)],
                "support_endpoint_pair_mm": endpoints,
                "extent_mm": _round(high - low),
                "principal_moment_mm5": _round(moment),
                "moment_degenerate": degenerate,
                "support_basis": "brep_vertices_and_analytic_curve_quarter_samples",
                "capabilities": [
                    "intrinsic_axis",
                    "spatial_extrema_pair",
                ],
            }
        )
    return [center_candidate, *extrema]


def detect_generic_geometry_datums(
    shape: cq.Shape,
    faces: list[cq.Face],
    face_records: list[dict[str, Any]],
    edges: list[cq.Edge],
    edge_records: list[dict[str, Any]],
    legacy_features: Iterable[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Build the bounded E28 source-only datum catalog.

    The nine canonical kinds deliberately describe geometry, not edit intent.
    Legacy detector records are accepted only to form equality groups and are
    never modified, keeping prior typed-operation IDs and record hashes stable.
    """

    planes = detect_planar_face_datums(faces, face_records, edges, edge_records)
    rims = detect_analytic_rim_datums(faces, face_records, edges, edge_records)
    axes = detect_cylinder_axis_datums(
        faces, face_records, edges, edge_records, rims
    )
    boundaries = detect_boundary_datums(
        faces, face_records, edges, edge_records, planes
    )
    chains = [item for item in boundaries if item["kind"] == "edge_chain_datum"]
    profiles = [
        item for item in boundaries if item["kind"] == "closed_outer_profile_datum"
    ]
    atomic = [*planes, *axes, *rims, *chains, *profiles]
    feature_groups = detect_repeated_feature_group_datums(
        [*legacy_features, *atomic]
    )
    component_groups = detect_repeated_component_group_datums(shape)
    spatial = detect_spatial_datums(shape)
    centers = [item for item in spatial if item["kind"] == "spatial_center_datum"]
    extrema = [
        item for item in spatial if item["kind"] == "intrinsic_extremum_datum"
    ]
    return [
        *planes,
        *axes,
        *rims,
        *chains,
        *profiles,
        *feature_groups,
        *component_groups,
        *centers,
        *extrema,
    ]


def geometry_datum_summary(
    candidates: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Return deterministic gate evidence for the canonical datum catalog."""

    by_kind: dict[str, list[str]] = {
        kind: [] for kind in CANONICAL_GEOMETRY_DATUM_KINDS
    }
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        kind = candidate.get("kind")
        feature_id = candidate.get("feature_id")
        if kind not in by_kind or not isinstance(feature_id, str):
            continue
        by_kind[str(kind)].append(feature_id)
        selected.append(candidate)
    by_kind = {
        kind: sorted(identifiers) for kind, identifiers in by_kind.items()
    }
    encoded = json.dumps(
        sorted(
            selected,
            key=lambda candidate: (
                str(candidate.get("kind", "")),
                str(candidate.get("feature_id", "")),
            ),
        ),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    missing = [kind for kind, identifiers in by_kind.items() if not identifiers]
    return {
        "contract": "source_geometry_datums_v1",
        "canonical_kinds": list(CANONICAL_GEOMETRY_DATUM_KINDS),
        "counts_by_kind": {
            kind: len(identifiers) for kind, identifiers in by_kind.items()
        },
        "feature_ids_by_kind": by_kind,
        "missing_kinds": missing,
        "all_canonical_kinds_present": not missing,
        "datum_count": len(selected),
        "content_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def feature_annotations(features: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build a small set of 3-D labels for the provider-facing source views."""

    annotations: list[dict[str, Any]] = []
    for feature in features:
        feature_id = str(feature["feature_id"])
        floors = feature.get("floor_faces", ())
        if floors:
            for ordinal, floor in enumerate(floors, start=1):
                annotations.append(
                    {
                        "label": f"{feature_id}:F{ordinal}",
                        "position_mm": list(floor["center_mm"]),
                    }
                )
        elif feature.get("kind") == "long_pin":
            for ordinal, endpoint in enumerate(
                feature.get("axis_endpoints_mm", ()), start=1
            ):
                annotations.append(
                    {
                        "label": f"{feature_id}:E{ordinal}",
                        "position_mm": list(endpoint),
                    }
                )
        elif isinstance(feature.get("center_mm"), list):
            annotations.append(
                {
                    "label": feature_id,
                    "position_mm": list(feature["center_mm"]),
                }
            )
    return annotations
