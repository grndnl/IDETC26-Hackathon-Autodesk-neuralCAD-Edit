"""Source-only candidate-group discovery for edge-finish generalization probes."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]

from .models import (
    CandidateTargetGroup,
    EditTask,
    JsonValue,
    Operation,
    SceneSnapshot,
    Vector3,
)
from .observer import _shape_records


class TargetGroupDiscoveryError(ValueError):
    """The source does not expose a bounded candidate family for the request."""


def discover_target_groups(
    task: EditTask,
    snapshot: SceneSnapshot,
) -> tuple[CandidateTargetGroup, ...]:
    """Discover bounded semantic candidates without reading any edited reference."""

    if snapshot.source_sha256 != _source_sha(task.step_path):
        raise TargetGroupDiscoveryError("Snapshot and task source hashes disagree")
    imported = cq.importers.importStep(str(task.step_path.expanduser().resolve())).val()
    if not isinstance(imported, cq.Shape):
        raise TargetGroupDiscoveryError("Could not import source STEP geometry")
    text = task.instruction.casefold()
    drafts: list[dict[str, Any]] = []
    if "sweep" in text and "edge" in text:
        drafts.extend(_sweep_path_groups(snapshot, text))
    elif _all_edge_request(text):
        drafts.extend(_all_edge_group(imported, snapshot, text))
    elif "slot" in text and "fillet" in text and "wheel" in text:
        drafts.extend(_wheel_slot_group(imported, snapshot, text))
    elif "remove" in text and "fillet" in text and "chamfer" in text:
        drafts.extend(_finish_replacement_groups(imported, snapshot, text))
    elif "chamfer" in text and "hole" in text:
        drafts.extend(_through_hole_groups(imported, snapshot, text))
    elif "chamfer" in text and "same size" in text and "cylind" in text:
        drafts.extend(_matching_axial_chamfer_groups(imported, snapshot))
    elif "open" in text and "rect" in text:
        drafts.extend(_profile_face_groups(imported, snapshot, text))
    if not drafts:
        raise TargetGroupDiscoveryError(
            "No bounded target-group generator matches this instruction"
        )
    groups = []
    for index, draft in enumerate(drafts[:14], start=1):
        groups.append(
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=snapshot.source_sha256,
                **draft,
            )
        )
    return tuple(groups)


def candidate_marker_handles(
    groups: tuple[CandidateTargetGroup, ...],
    *,
    limit: int = 14,
) -> tuple[str, ...]:
    """Give every group a target marker before adding relation/context evidence."""

    if limit < 1 or limit > 14:
        raise ValueError("Candidate marker limit must be between 1 and 14")
    handles: list[str] = []

    def add(handle: str) -> bool:
        if handle not in handles:
            handles.append(handle)
        return len(handles) == limit

    targets = tuple(group.marker_handles or group.member_handles for group in groups)
    references = tuple(group.reference_marker_handles for group in groups)
    contexts = tuple(group.context_marker_handles for group in groups)
    for candidates in targets:
        if candidates and add(candidates[0]):
            return tuple(handles)
    for candidates_by_group in (references, contexts):
        for candidates in candidates_by_group:
            if candidates and add(candidates[0]):
                return tuple(handles)
    depth = 1
    while len(handles) < limit:
        progressed = False
        for candidates_by_group in (targets, references, contexts):
            for candidates in candidates_by_group:
                if depth >= len(candidates):
                    continue
                progressed = True
                if add(candidates[depth]):
                    return tuple(handles)
        if not progressed:
            break
        depth += 1
    return tuple(handles)


def _all_edge_group(
    root: cq.Shape,
    snapshot: SceneSnapshot,
    text: str,
) -> list[dict[str, Any]]:
    edges = [feature for feature in snapshot.features if feature.kind == "edge"]
    if not edges:
        return []
    radius = _length_near(text, ("radius", "round", "fillet"))
    if radius is None:
        raise TargetGroupDiscoveryError("All-edge request has no explicit radius")
    markers = tuple(
        feature.handle
        for feature in sorted(
            edges,
            key=lambda item: (-(item.length_mm or 0.0), item.handle),
        )[:14]
    )
    return [
        _draft(
            member_kind="edge",
            member_handles=tuple(feature.handle for feature in edges),
            marker_handles=markers,
            operations=(Operation.FILLET_EDGES,),
            summary=(
                f"Every source edge on the single target part ({len(edges)} exact "
                f"topology members); markers show 14 representative long edges."
            ),
            bound={
                Operation.FILLET_EDGES: {
                    "radius_mm": radius,
                    "execution_policy": "exact_topology_complete",
                    "completion_postcondition": "no_exterior_sharp_planar_edges",
                    "allow_tolerance_repair": True,
                }
            },
            sources={
                Operation.FILLET_EDGES: {
                    "radius_mm": "explicit",
                    "execution_policy": "design_policy",
                    "completion_postcondition": "design_policy",
                    "allow_tolerance_repair": "design_policy",
                }
            },
            evidence={
                "selection_rule": "all source edges",
                "source_edge_count": len(edges),
            },
        )
    ]


def _wheel_slot_group(
    root: cq.Shape,
    snapshot: SceneSnapshot,
    text: str,
) -> list[dict[str, Any]]:
    solids = list(root.Solids())
    if len(solids) != 2:
        return []
    host = max(solids, key=lambda solid: float(solid.Volume()))
    wheel = min(solids, key=lambda solid: float(solid.Volume()))
    if float(wheel.Volume()) >= 0.25 * float(host.Volume()):
        return []
    wheel_box = wheel.BoundingBox()
    threshold = 1.1 * min(wheel_box.xlen, wheel_box.ylen, wheel_box.zlen)
    handles = tuple(
        handle
        for handle, _, edge in _shape_records("edge", list(root.Edges()))
        if _contains(host.Edges(), edge)
        and _bbox_distance(edge.BoundingBox(), wheel_box) <= threshold
    )
    if not 4 <= len(handles) <= 14:
        return []
    radius = _length_near(text, ("fillet", "radius"))
    if radius is None:
        raise TargetGroupDiscoveryError("Wheel-slot request has no explicit radius")
    return [
        _draft(
            member_kind="edge",
            member_handles=handles,
            marker_handles=handles,
            operations=(Operation.FILLET_EDGES,),
            summary=(
                f"Complete {len(handles)}-edge host-side opening surrounding the "
                "smaller scrolling-wheel solid; wheel edges are excluded."
            ),
            bound={
                Operation.FILLET_EDGES: {
                    "radius_mm": radius,
                    "execution_policy": "exact",
                }
            },
            sources={
                Operation.FILLET_EDGES: {
                    "radius_mm": "explicit",
                    "execution_policy": "design_policy",
                }
            },
            evidence={
                "selection_rule": "dominant host edges in wheel-bbox neighborhood",
                "host_to_wheel_volume_ratio": round(
                    float(host.Volume()) / float(wheel.Volume()), 6
                ),
                "edge_count": len(handles),
            },
        )
    ]


def _through_hole_groups(
    root: cq.Shape,
    snapshot: SceneSnapshot,
    text: str,
) -> list[dict[str, Any]]:
    distance = _length_near(text, ("chamfer",))
    if distance is None:
        raise TargetGroupDiscoveryError("Hole-chamfer request has no explicit size")
    face_records = _shape_records("face", list(root.Faces()))
    edge_records = _shape_records("edge", list(root.Edges()))
    edge_lookup = _shape_handle_lookup(edge_records)
    diagonal = math.sqrt(
        sum(value * value for value in snapshot.summary.bbox.size_xyz_mm)
    )
    clusters: dict[tuple[float, Vector3], list[tuple[str, tuple[str, str]]]] = (
        defaultdict(list)
    )
    for face_handle, _, raw_face in face_records:
        face = cast(cq.Face, raw_face)
        if face.geomType() != "CYLINDER":
            continue
        surface = BRepAdaptor_Surface(face.wrapped)
        cylinder = surface.Cylinder()
        radius = float(cylinder.Radius())
        if not 0.01 * diagonal <= radius <= 0.15 * diagonal:
            continue
        circles = [
            edge
            for edge in face.Edges()
            if edge.geomType() == "CIRCLE"
            and math.isclose(float(edge.radius()), radius, rel_tol=0.0, abs_tol=1e-4)
        ]
        if len(circles) != 2 or not _cylinder_is_inward(face, surface):
            continue
        rim_span = math.sqrt(
            sum(
                (left - right) ** 2
                for left, right in zip(
                    _center_tuple(circles[0]),
                    _center_tuple(circles[1]),
                    strict=True,
                )
            )
        )
        if rim_span < 0.7 * radius:
            continue
        handles = tuple(_lookup_shape_handle(edge_lookup, edge) for edge in circles)
        axis = _canonical_axis(
            (
                float(cylinder.Axis().Direction().X()),
                float(cylinder.Axis().Direction().Y()),
                float(cylinder.Axis().Direction().Z()),
            )
        )
        clusters[(round(radius, 4), axis)].append(
            (face_handle, cast(tuple[str, str], handles))
        )
    drafts: list[dict[str, Any]] = []
    for (radius, axis), members in sorted(clusters.items()):
        edge_handles = tuple(handle for _, pair in members for handle in pair)
        drafts.append(
            _draft(
                member_kind="edge",
                member_handles=edge_handles,
                marker_handles=edge_handles[:14],
                operations=(Operation.CHAMFER_EDGES,),
                summary=(
                    f"Both entry rims of {len(members)} complete through-holes "
                    f"(hole radius {radius:g} mm, common axis {list(axis)})."
                ),
                bound={Operation.CHAMFER_EDGES: {"distance_mm": distance}},
                sources={Operation.CHAMFER_EDGES: {"distance_mm": "explicit"}},
                evidence={
                    "selection_rule": (
                        "inward complete cylindrical walls with two equal circular rims"
                    ),
                    "hole_count": len(members),
                    "rim_edge_count": len(edge_handles),
                    "hole_radius_mm": radius,
                    "axis_xyz": list(axis),
                },
            )
        )
    return drafts


def _matching_axial_chamfer_groups(
    root: cq.Shape,
    snapshot: SceneSnapshot,
) -> list[dict[str, Any]]:
    face_records = _shape_records("face", list(root.Faces()))
    edge_records = _shape_records("edge", list(root.Edges()))
    edge_lookup = _shape_handle_lookup(edge_records)
    adjacency = _edge_face_adjacency(face_records, edge_lookup)
    solid_refs = _solid_refs(snapshot)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for _, (_, _, raw_face) in enumerate(face_records):
        face = cast(cq.Face, raw_face)
        if face.geomType() != "CYLINDER":
            continue
        surface = BRepAdaptor_Surface(face.wrapped)
        cylinder = surface.Cylinder()
        radius = float(cylinder.Radius())
        circles = [edge for edge in face.Edges() if edge.geomType() == "CIRCLE"]
        shared_with_cone: list[cq.Edge] = []
        target_edges: list[cq.Edge] = []
        cone_handles: set[str] = set()
        for edge in circles:
            edge_handle = _lookup_shape_handle(edge_lookup, edge)
            adjacent = adjacency.get(edge_handle, ())
            cones = [
                handle for handle, geometry_type in adjacent if geometry_type == "CONE"
            ]
            if cones:
                shared_with_cone.append(edge)
                cone_handles.update(cones)
            elif math.isclose(float(edge.radius()), radius, rel_tol=0.0, abs_tol=1e-4):
                target_edges.append(edge)
        if not shared_with_cone or not target_edges or len(cone_handles) != 1:
            continue
        cone_handle = next(iter(cone_handles))
        cone = cast(
            cq.Face,
            next(raw for handle, _, raw in face_records if handle == cone_handle),
        )
        reference_radii = [
            float(edge.radius())
            for edge in cone.Edges()
            if edge.geomType() == "CIRCLE"
            and not any(
                edge.wrapped.IsSame(shared.wrapped) for shared in shared_with_cone
            )
        ]
        deltas = [
            abs(radius - other)
            for other in reference_radii
            if 1e-4 < abs(radius - other) <= min(2.0, radius * 0.25)
        ]
        if not deltas:
            continue
        distance = round(min(deltas), 6)
        target_handles = tuple(
            _lookup_shape_handle(edge_lookup, edge) for edge in target_edges
        )
        face_feature = next(
            feature
            for feature in snapshot.features
            if feature.kind == "face"
            and _contains_handle_shape(face_records, feature.handle, face)
        )
        owner_refs = [
            solid_refs[owner]
            for owner in face_feature.owner_solid_handles
            if owner in solid_refs
        ]
        axial_length = max(face_feature.bbox_size_xyz_mm)
        candidates.append(
            (
                float(face.Area()),
                _draft(
                    member_kind="edge",
                    member_handles=target_handles,
                    marker_handles=target_handles[:2],
                    operations=(Operation.CHAMFER_EDGES,),
                    summary=(
                        "Sharp opposite boundary of an axial cylindrical section "
                        f"(R{radius:.3f} mm, span about {axial_length:.3f} mm) whose "
                        f"other end already has a {distance:.3f} mm chamfer; copy "
                        "that exact finish size."
                    ),
                    bound={Operation.CHAMFER_EDGES: {"distance_mm": distance}},
                    sources={
                        Operation.CHAMFER_EDGES: {"distance_mm": "geometry_derived"}
                    },
                    evidence={
                        "selection_rule": (
                            "cylinder opposite boundary paired to adjacent conical finish"
                        ),
                        "owner_source_refs": owner_refs,
                        "cylinder_radius_mm": round(radius, 6),
                        "reference_chamfer_distance_mm": round(distance, 6),
                    },
                ),
            )
        )
    return [draft for _, draft in sorted(candidates, key=lambda item: -item[0])[:12]]


def _profile_face_groups(
    root: cq.Shape,
    snapshot: SceneSnapshot,
    text: str,
) -> list[dict[str, Any]]:
    dimensions = _rounded_rectangle_parameters(text)
    feature_contract = _rounded_rectangle_feature_contract(text, dimensions)
    solids = sorted(
        (feature for feature in snapshot.features if feature.kind == "solid"),
        key=lambda item: (-(item.volume_mm3 or 0.0), item.handle),
    )[:4]
    owner_handles = {solid.handle for solid in solids}
    faces = sorted(
        (
            feature
            for feature in snapshot.features
            if feature.kind == "face"
            and owner_handles.intersection(feature.owner_solid_handles)
        ),
        key=lambda item: (-(item.area_mm2 or 0.0), item.handle),
    )[:12]
    solid_refs = _solid_refs(snapshot)
    drafts: list[dict[str, Any]] = []
    for face in faces:
        owner_refs = [
            solid_refs[owner]
            for owner in face.owner_solid_handles
            if owner in solid_refs
        ]
        drafts.append(
            _draft(
                member_kind="face",
                member_handles=(face.handle,),
                marker_handles=(face.handle,),
                operations=(
                    Operation.CONSTRUCT_FEATURE,
                    Operation.EXTRUDE_PROFILE,
                ),
                summary=(
                    f"Large candidate casing face on {owner_refs or ['unknown owner']} "
                    f"with surface {face.geometry_type}, center "
                    f"{list(face.center_xyz_mm)}, and bounding size "
                    f"{list(face.bbox_size_xyz_mm)} mm. Choose only if the views "
                    "show this as the requested lower-back location."
                ),
                bound={
                    Operation.CONSTRUCT_FEATURE: {"feature_contract": feature_contract},
                    Operation.EXTRUDE_PROFILE: dimensions,
                },
                sources={
                    Operation.CONSTRUCT_FEATURE: {
                        "feature_contract": "design_policy",
                    },
                    Operation.EXTRUDE_PROFILE: {
                        name: (
                            "design_policy"
                            if name in {"mode", "anchor_uv_fraction"}
                            else "explicit"
                        )
                        for name in dimensions
                    },
                },
                evidence={
                    "selection_rule": "largest faces on four largest-volume solids",
                    "owner_source_refs": owner_refs,
                    "surface_type": face.geometry_type,
                    "face_area_mm2": face.area_mm2,
                },
            )
        )
    return drafts


def _finish_replacement_groups(
    root: cq.Shape,
    snapshot: SceneSnapshot,
    text: str,
) -> list[dict[str, Any]]:
    distance = _length_near(text, ("chamfer",))
    if distance is None:
        raise TargetGroupDiscoveryError(
            "Fillet-replacement request has no explicit chamfer size"
        )
    center = snapshot.summary.bbox.center_xyz_mm
    diagonal = math.sqrt(
        sum(value * value for value in snapshot.summary.bbox.size_xyz_mm)
    )
    candidates = []
    for feature in snapshot.features:
        if feature.kind != "face" or feature.geometry_type not in {
            "CYLINDER",
            "TORUS",
        }:
            continue
        distance_to_center = math.sqrt(
            sum(
                (left - right) ** 2
                for left, right in zip(
                    feature.center_xyz_mm,
                    center,
                    strict=True,
                )
            )
        )
        if distance_to_center > 0.4 * diagonal:
            continue
        score = (
            distance_to_center / max(diagonal, 1e-6)
            - math.log1p(feature.area_mm2 or 0.0) * 0.01
        )
        candidates.append((score, feature))
    drafts: list[dict[str, Any]] = []
    for _, face in sorted(candidates, key=lambda item: (item[0], item[1].handle))[:12]:
        drafts.append(
            _draft(
                member_kind="face",
                member_handles=(face.handle,),
                marker_handles=(face.handle,),
                operations=(
                    Operation.REPLACE_EDGE_FINISH,
                    Operation.REMOVE_EDGE_FINISH,
                ),
                summary=(
                    f"Central constant-radius {face.geometry_type.lower()} finish "
                    f"candidate at {list(face.center_xyz_mm)}, area "
                    f"{face.area_mm2} mm2. Select only if its marker is the front-"
                    "center fillet requested for replacement. The atomic typed hand "
                    "must reconstruct its analytic supports and apply the "
                    f"explicit {distance:g} mm chamfer."
                ),
                bound={
                    Operation.REPLACE_EDGE_FINISH: {
                        "source_finish_kind": "fillet",
                        "replacement_kind": "chamfer",
                        "distance_mm": distance,
                    },
                    Operation.REMOVE_EDGE_FINISH: {
                        "finish_kind": "fillet",
                        "group_policy": "exact",
                    },
                },
                sources={
                    Operation.REPLACE_EDGE_FINISH: {
                        "source_finish_kind": "explicit",
                        "replacement_kind": "explicit",
                        "distance_mm": "explicit",
                    },
                    Operation.REMOVE_EDGE_FINISH: {
                        "finish_kind": "explicit",
                        "group_policy": "design_policy",
                    },
                },
                evidence={
                    "selection_rule": (
                        "central constant-radius surface candidates; VLM selects one"
                    ),
                    "surface_type": face.geometry_type,
                    "center_xyz_mm": list(face.center_xyz_mm),
                    "area_mm2": face.area_mm2,
                    "replacement_chamfer_distance_mm": distance,
                },
            )
        )
    return drafts


def _sweep_path_groups(
    snapshot: SceneSnapshot,
    text: str,
) -> list[dict[str, Any]]:
    """Offer finite curved-edge paths for an explicit circular sweep request."""

    if "circle" not in text and "circular" not in text and "round" not in text:
        raise TargetGroupDiscoveryError(
            "Initial sweep discovery supports explicit circular profiles only"
        )
    radius = _length_near(text, ("radius", "circular", "circle", "round"))
    if radius is None:
        raise TargetGroupDiscoveryError("Circular sweep request has no explicit radius")
    mode = (
        "cut" if any(word in text for word in ("cut", "groove", "channel")) else "add"
    )
    candidates = [
        feature
        for feature in snapshot.features
        if feature.kind == "edge"
        and feature.geometry_type in {"CIRCLE", "ELLIPSE", "BSPLINE"}
    ]
    drafts: list[dict[str, Any]] = []
    for edge in sorted(
        candidates,
        key=lambda feature: (
            -(feature.length_mm or 0.0),
            feature.handle,
        ),
    )[:12]:
        drafts.append(
            _draft(
                member_kind="edge",
                member_handles=(edge.handle,),
                marker_handles=(edge.handle,),
                operations=(Operation.SWEEP_PROFILE,),
                summary=(
                    f"Curved {edge.geometry_type.lower()} path candidate at "
                    f"{list(edge.center_xyz_mm)}, length {edge.length_mm} mm."
                ),
                bound={
                    Operation.SWEEP_PROFILE: {
                        "profile_kind": "circle",
                        "mode": mode,
                        "path_policy": "single_edge",
                        "radius_mm": radius,
                    }
                },
                sources={
                    Operation.SWEEP_PROFILE: {
                        "profile_kind": "explicit",
                        "mode": "explicit",
                        "path_policy": "design_policy",
                        "radius_mm": "explicit",
                    }
                },
                evidence={
                    "selection_rule": "curved source edges ranked by path length",
                    "geometry_type": edge.geometry_type,
                    "length_mm": edge.length_mm,
                },
            )
        )
    return drafts


def _draft(
    *,
    member_kind: str,
    member_handles: tuple[str, ...],
    marker_handles: tuple[str, ...],
    operations: tuple[Operation, ...],
    summary: str,
    bound: dict[Operation, dict[str, JsonValue]],
    sources: dict[Operation, dict[str, str]],
    evidence: dict[str, JsonValue],
) -> dict[str, Any]:
    return {
        "member_kind": member_kind,
        "member_handles": member_handles,
        "marker_handles": marker_handles,
        "compatible_operations": operations,
        "semantic_summary": summary,
        "bound_parameters_by_operation": {
            operation.value: parameters for operation, parameters in bound.items()
        },
        "bound_parameter_sources_by_operation": {
            operation.value: provenance for operation, provenance in sources.items()
        },
        "source_evidence": evidence,
    }


def _rounded_rectangle_parameters(text: str) -> dict[str, JsonValue]:
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(mm|cm)\s*[x×]\s*"
        r"(\d+(?:\.\d+)?)\s*(mm|cm)",
        text,
    )
    if match is None:
        raise TargetGroupDiscoveryError("Rounded rectangle has no width x height")
    width = _to_mm(float(match.group(1)), match.group(2))
    height = _to_mm(float(match.group(3)), match.group(4))
    depth = _length_near(text, ("deep", "depth"))
    radius = _length_near(text, ("radius", "corner"))
    if depth is None or radius is None:
        raise TargetGroupDiscoveryError(
            "Rounded rectangle requires explicit depth and corner radius"
        )
    return {
        "profile_kind": "rounded_rectangle",
        "mode": "cut",
        "anchor_uv_fraction": [0.5, 0.5],
        "width_mm": width,
        "height_mm": height,
        "depth_mm": depth,
        "corner_radius_mm": radius,
    }


def _rounded_rectangle_feature_contract(
    text: str,
    dimensions: dict[str, JsonValue],
) -> dict[str, JsonValue]:
    """Translate explicit profile dimensions plus human-relative location terms."""

    reference_view = "back"
    for token, value in (
        ("front", "front"),
        ("rear", "back"),
        ("back", "back"),
        ("top", "top"),
        ("bottom", "bottom"),
        ("left", "left"),
        ("right", "right"),
    ):
        if token in text:
            reference_view = value
            break
    horizontal = "left" if "left" in text else "right" if "right" in text else "center"
    vertical = (
        "lower"
        if "lower" in text or "bottom" in text
        else "upper"
        if "upper" in text or "top" in text
        else "center"
    )
    equal_margin = "equal" in text and horizontal == "center" and vertical != "center"
    return {
        "feature_kind": "opening",
        "profile": {
            "kind": "rounded_rectangle",
            "width_mm": dimensions["width_mm"],
            "height_mm": dimensions["height_mm"],
            "corner_radius_mm": dimensions["corner_radius_mm"],
        },
        "placement": {
            "reference_view": reference_view,
            "horizontal": horizontal,
            "vertical": vertical,
            "margin_policy": ("equal_side_and_vertical" if equal_margin else "none"),
        },
        "extent": {
            "policy": "blind",
            "affected_owner_scope": "host",
            "depth_mm": dimensions["depth_mm"],
        },
    }


def _length_near(text: str, keywords: tuple[str, ...]) -> float | None:
    values = []
    pattern = (
        r"(\d+(?:[.,]\d+)?)\s*"
        r"(mm|cm|millimetres?|millimeters?|centimetres?|centimeters?)\b"
    )
    for match in re.finditer(pattern, text):
        midpoint = (match.start() + match.end()) / 2.0
        distances = [
            abs(midpoint - keyword_match.start())
            for keyword in keywords
            for keyword_match in re.finditer(re.escape(keyword), text)
        ]
        if distances:
            values.append(
                (
                    min(distances),
                    _to_mm(float(match.group(1).replace(",", ".")), match.group(2)),
                )
            )
    return min(values)[1] if values else None


def _to_mm(value: float, unit: str) -> float:
    return value * (10.0 if unit.startswith("c") else 1.0)


def _all_edge_request(text: str) -> bool:
    return any(phrase in text for phrase in ("all edges", "every edge"))


def _source_sha(path: Path) -> str:
    from .trace import file_sha256

    return file_sha256(path.expanduser().resolve())


def _solid_refs(snapshot: SceneSnapshot) -> dict[str, str]:
    solids = [feature for feature in snapshot.features if feature.kind == "solid"]
    return {
        feature.handle: f"S{index:03d}" for index, feature in enumerate(solids, start=1)
    }


def _shape_handle_lookup(
    records: list[tuple[str, dict[str, object], object]],
) -> dict[int, list[tuple[str, cq.Shape]]]:
    output: dict[int, list[tuple[str, cq.Shape]]] = defaultdict(list)
    for handle, _, raw_shape in records:
        shape = cast(cq.Shape, raw_shape)
        output[hash(shape.wrapped)].append((handle, shape))
    return output


def _lookup_shape_handle(
    lookup: dict[int, list[tuple[str, cq.Shape]]],
    shape: cq.Shape,
) -> str:
    for handle, candidate in lookup.get(hash(shape.wrapped), ()):
        if candidate.wrapped.IsSame(shape.wrapped):
            return handle
    raise TargetGroupDiscoveryError("Could not bind a source topology member")


def _edge_face_adjacency(
    face_records: list[tuple[str, dict[str, object], object]],
    edge_lookup: dict[int, list[tuple[str, cq.Shape]]],
) -> dict[str, tuple[tuple[str, str], ...]]:
    adjacency: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for face_handle, metadata, raw_face in face_records:
        face = cast(cq.Face, raw_face)
        geometry_type = str(metadata["geometry_type"])
        for edge in face.Edges():
            edge_handle = _lookup_shape_handle(edge_lookup, edge)
            adjacency[edge_handle].append((face_handle, geometry_type))
    return {handle: tuple(items) for handle, items in adjacency.items()}


def _contains_handle_shape(
    records: list[tuple[str, dict[str, object], object]],
    handle: str,
    shape: cq.Shape,
) -> bool:
    return any(
        record_handle == handle and cast(cq.Shape, raw).wrapped.IsSame(shape.wrapped)
        for record_handle, _, raw in records
    )


def _cylinder_is_inward(face: cq.Face, surface: BRepAdaptor_Surface) -> bool:
    cylinder = surface.Cylinder()
    u = (float(surface.FirstUParameter()) + float(surface.LastUParameter())) / 2.0
    v = (float(surface.FirstVParameter()) + float(surface.LastVParameter())) / 2.0
    point = surface.Value(u, v)
    location = cylinder.Location()
    axis = cylinder.Axis().Direction()
    vector = (
        float(point.X() - location.X()),
        float(point.Y() - location.Y()),
        float(point.Z() - location.Z()),
    )
    axis_tuple = (float(axis.X()), float(axis.Y()), float(axis.Z()))
    projection = sum(
        component * direction
        for component, direction in zip(vector, axis_tuple, strict=True)
    )
    radial = tuple(vector[index] - projection * axis_tuple[index] for index in range(3))
    radial_length = math.sqrt(sum(component * component for component in radial))
    if radial_length <= 1e-9:
        return False
    normal = face.normalAt(cq.Vector(point.X(), point.Y(), point.Z()))
    dot = sum(
        component * normal_component / radial_length
        for component, normal_component in zip(
            radial,
            (normal.x, normal.y, normal.z),
            strict=True,
        )
    )
    return dot < -0.8


def _canonical_axis(vector: Vector3) -> Vector3:
    length = math.sqrt(sum(value * value for value in vector))
    unit = [value / length for value in vector]
    first = next((value for value in unit if abs(value) > 1e-8), 1.0)
    if first < 0.0:
        unit = [-value for value in unit]
    return cast(Vector3, tuple(round(value, 4) for value in unit))


def _center_tuple(shape: cq.Shape) -> Vector3:
    center = shape.Center()
    return (float(center.x), float(center.y), float(center.z))


def _contains(items: Sequence[cq.Shape], target: cq.Shape) -> bool:
    return any(item.wrapped.IsSame(target.wrapped) for item in items)


def _bbox_distance(left: cq.BoundBox, right: cq.BoundBox) -> float:
    squared = 0.0
    for left_min, left_max, right_min, right_max in zip(
        (left.xmin, left.ymin, left.zmin),
        (left.xmax, left.ymax, left.zmax),
        (right.xmin, right.ymin, right.zmin),
        (right.xmax, right.ymax, right.zmax),
        strict=True,
    ):
        gap = max(right_min - left_max, left_min - right_max, 0.0)
        squared += gap * gap
    return math.sqrt(squared)
