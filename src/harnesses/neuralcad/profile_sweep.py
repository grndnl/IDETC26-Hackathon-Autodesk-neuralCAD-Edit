"""Sweep a bounded profile along one source-owned edge path.

This module is intentionally a semantic-operation implementation, not a
generic CAD backend.  It resolves current source handles, validates that they
form one unbranched path, constructs the profile in the path-start normal
plane, and replaces only the path owner's solid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import cadquery as cq
from pydantic import JsonValue

from .models import EditStep, Vector3
from .observer import _shape_records
from .semantic_operations import SemanticOperationError, SemanticOperationExecution

_TOLERANCE_MM = 1e-6
_VOLUME_TOLERANCE_MM3 = 1e-8

ProfileKind = Literal["circle", "rectangle"]
SweepMode = Literal["add", "cut"]
PathPolicy = Literal["single_edge", "tangent_chain"]


@dataclass(frozen=True)
class _PathResolution:
    """Private current-BRep binding and deterministic traversal evidence."""

    edges: tuple[cq.Edge, ...]
    handles: tuple[str, ...]
    owner_index: int
    closed: bool


def sweep_profile(
    root: cq.Shape,
    step: EditStep,
) -> SemanticOperationExecution:
    """Add or cut a circle/rectangle swept normal to a selected edge path.

    Required parameters are ``profile_kind``, ``mode``, and ``path_policy``.
    Circular profiles require ``radius_mm``; rectangular profiles require
    ``width_mm`` and ``height_mm``.  The swept tool must overlap the selected
    owner's source material, so an add becomes one connected solid and a cut
    removes material rather than publishing a no-op.
    """

    profile_kind = _choice(step.parameters, "profile_kind", {"circle", "rectangle"})
    mode = _choice(step.parameters, "mode", {"add", "cut"})
    path_policy = _choice(
        step.parameters,
        "path_policy",
        {"single_edge", "tangent_chain"},
    )
    resolution = _resolve_path(
        root,
        step.target_handles,
        cast(PathPolicy, path_policy),
    )
    wire = _path_wire(resolution.edges)
    origin = resolution.edges[0].positionAt(0.0)
    tangent = _unit(resolution.edges[0].tangentAt(0.0))
    frame_x, frame_y = _normal_plane_axes(tangent)
    profile = _make_profile(
        cast(ProfileKind, profile_kind),
        step.parameters,
        origin,
        frame_x,
        tangent,
    )
    try:
        raw_tool = profile.sweep(
            wire,
            makeSolid=True,
            isFrenet=True,
            combine=False,
            clean=True,
            transition="transformed",
        ).val()
    except Exception as exc:  # noqa: BLE001 - normalize kernel diagnostics
        raise SemanticOperationError(f"Profile sweep kernel failure: {exc}") from exc
    if not isinstance(raw_tool, cq.Shape):
        raise SemanticOperationError("Profile sweep did not return CAD geometry")
    tool = raw_tool
    if not tool.isValid() or len(tool.Solids()) != 1:
        raise SemanticOperationError(
            "Profile sweep did not produce one valid solid tool"
        )

    source_solids = _solids(root)
    owner = source_solids[resolution.owner_index]
    intersection_volume = float(owner.intersect(tool).Volume())
    if intersection_volume <= _VOLUME_TOLERANCE_MM3:
        raise SemanticOperationError(
            "Profile sweep must have positive source intersection with its path owner"
        )
    try:
        edited = owner.fuse(tool) if mode == "add" else owner.cut(tool)
    except Exception as exc:  # noqa: BLE001 - normalize kernel diagnostics
        raise SemanticOperationError(
            f"Profile sweep {mode} kernel failure: {exc}"
        ) from exc
    _require_one_connected_valid_solid(edited, f"profile sweep {mode}")
    volume_delta = float(edited.Volume()) - float(owner.Volume())
    if mode == "add" and volume_delta <= _VOLUME_TOLERANCE_MM3:
        raise SemanticOperationError("Profile sweep addition added no material")
    if mode == "cut" and volume_delta >= -_VOLUME_TOLERANCE_MM3:
        raise SemanticOperationError("Profile sweep cut removed no material")

    rebuilt = list(source_solids)
    rebuilt[resolution.owner_index] = edited
    candidate = _pack(rebuilt)
    if not candidate.isValid() or len(candidate.Solids()) != len(source_solids):
        raise SemanticOperationError(
            "Profile sweep did not preserve valid source-solid cardinality"
        )
    _verify_other_solids_preserved(source_solids, rebuilt, resolution.owner_index)

    applied: dict[str, JsonValue] = {
        "profile_kind": profile_kind,
        "mode": mode,
        "path_policy": path_policy,
        "ordered_path_handles": list(resolution.handles),
        "path_edge_count": len(resolution.edges),
        "path_closed": resolution.closed,
        "path_length_mm": round(float(wire.Length()), 6),
        "owner_solid_index": resolution.owner_index,
        "frame_origin_xyz_mm": _rounded(origin),
        "frame_tangent_xyz": _rounded(tangent),
        "frame_x_xyz": _rounded(frame_x),
        "frame_y_xyz": _rounded(frame_y),
        "source_intersection_volume_mm3": round(intersection_volume, 6),
        "operation_volume_delta_mm3": round(volume_delta, 6),
    }
    if profile_kind == "circle":
        applied["radius_mm"] = _positive_number(step.parameters, "radius_mm")
    else:
        applied["width_mm"] = _positive_number(step.parameters, "width_mm")
        applied["height_mm"] = _positive_number(step.parameters, "height_mm")
    return SemanticOperationExecution(
        candidate=candidate,
        applied_parameters=applied,
        applied_target_handles=resolution.handles,
        expected_solids=len(source_solids),
    )


def _resolve_path(
    root: cq.Shape,
    handles: tuple[str, ...],
    policy: PathPolicy,
) -> _PathResolution:
    if not handles:
        raise SemanticOperationError("Profile sweep requires at least one edge handle")
    if len(handles) != len(set(handles)):
        raise SemanticOperationError("Profile sweep edge handles must be unique")
    records = {
        handle: cast(cq.Edge, edge)
        for handle, _, edge in _shape_records("edge", list(root.Edges()))
    }
    missing = [handle for handle in handles if handle not in records]
    if missing:
        raise SemanticOperationError(
            "Profile sweep selected unknown current edges: " + ", ".join(missing)
        )
    selected = tuple((handle, records[handle]) for handle in handles)
    source_solids = _solids(root)
    owner_indices = {
        _edge_owner_index(source_solids, edge, handle) for handle, edge in selected
    }
    if len(owner_indices) != 1:
        raise SemanticOperationError(
            "Profile sweep path edges must have one shared owner"
        )
    owner_index = next(iter(owner_indices))
    if policy == "single_edge":
        if len(selected) != 1:
            raise SemanticOperationError(
                "single_edge path_policy requires exactly one edge"
            )
        handle, edge = selected[0]
        return _PathResolution((edge,), (handle,), owner_index, _is_closed_edge(edge))
    return _order_tangent_chain(selected, owner_index)


def _order_tangent_chain(
    selected: tuple[tuple[str, cq.Edge], ...],
    owner_index: int,
) -> _PathResolution:
    """Return an oriented chain, refusing disconnected, branched, or kinked paths."""

    if len(selected) < 2:
        raise SemanticOperationError(
            "tangent_chain path_policy requires at least two edges"
        )
    endpoints: dict[int, tuple[str, cq.Edge, tuple[Vector3, Vector3]]] = {}
    node_edges: dict[Vector3, list[int]] = {}
    for index, (handle, edge) in enumerate(selected):
        vertices = edge.Vertices()
        if len(vertices) != 2:
            raise SemanticOperationError(
                "tangent_chain does not accept a closed or endpoint-ambiguous edge"
            )
        start = _point_key(vertices[0].toTuple())
        end = _point_key(vertices[1].toTuple())
        if start == end:
            raise SemanticOperationError("tangent_chain does not accept a closed edge")
        endpoints[index] = (handle, edge, (start, end))
        node_edges.setdefault(start, []).append(index)
        node_edges.setdefault(end, []).append(index)

    branch_nodes = [node for node, edges in node_edges.items() if len(edges) > 2]
    if branch_nodes:
        raise SemanticOperationError("Profile sweep tangent_chain is branching")
    _require_connected_chain(node_edges, endpoints)
    end_nodes = sorted(node for node, edges in node_edges.items() if len(edges) == 1)
    if len(end_nodes) not in {0, 2}:
        raise SemanticOperationError(
            "Profile sweep tangent_chain has invalid endpoint degree"
        )
    closed = not end_nodes
    start_node = end_nodes[0] if end_nodes else min(node_edges)

    ordered_edges: list[cq.Edge] = []
    ordered_handles: list[str] = []
    used: set[int] = set()
    current = start_node
    while len(used) < len(selected):
        candidates = sorted(index for index in node_edges[current] if index not in used)
        if not candidates:
            raise SemanticOperationError("Profile sweep tangent_chain is discontinuous")
        index = candidates[0]
        handle, edge, (start, end) = endpoints[index]
        oriented = edge if current == start else cast(cq.Edge, edge.reverse())
        next_node = end if current == start else start
        ordered_edges.append(oriented)
        ordered_handles.append(handle)
        used.add(index)
        current = next_node

    if not closed and current != end_nodes[1]:
        raise SemanticOperationError("Profile sweep tangent_chain is discontinuous")
    _require_tangent(ordered_edges, closed)
    return _PathResolution(
        tuple(ordered_edges),
        tuple(ordered_handles),
        owner_index,
        closed,
    )


def _require_connected_chain(
    node_edges: dict[Vector3, list[int]],
    endpoints: dict[int, tuple[str, cq.Edge, tuple[Vector3, Vector3]]],
) -> None:
    start = next(iter(node_edges))
    seen_nodes = {start}
    pending = [start]
    while pending:
        node = pending.pop()
        for index in node_edges[node]:
            _, _, pair = endpoints[index]
            other = pair[1] if pair[0] == node else pair[0]
            if other not in seen_nodes:
                seen_nodes.add(other)
                pending.append(other)
    if len(seen_nodes) != len(node_edges):
        raise SemanticOperationError("Profile sweep tangent_chain is discontinuous")


def _require_tangent(edges: list[cq.Edge], closed: bool) -> None:
    pairs = list(zip(edges, edges[1:], strict=False))
    if closed:
        pairs.append((edges[-1], edges[0]))
    for first, second in pairs:
        outgoing = _unit(first.tangentAt(1.0))
        incoming = _unit(second.tangentAt(0.0))
        if _dot(outgoing, incoming) < 1.0 - 1e-5:
            raise SemanticOperationError(
                "Profile sweep tangent_chain has a non-tangent join"
            )


def _path_wire(edges: tuple[cq.Edge, ...]) -> cq.Wire:
    try:
        wire = cq.Wire.assembleEdges(list(edges))
    except Exception as exc:  # noqa: BLE001 - normalize wire construction diagnostics
        raise SemanticOperationError(
            f"Could not assemble profile sweep path: {exc}"
        ) from exc
    if not wire.isValid() or wire.Length() <= _TOLERANCE_MM:
        raise SemanticOperationError(
            "Profile sweep path must be valid and non-zero length"
        )
    return wire


def _make_profile(
    kind: ProfileKind,
    parameters: dict[str, JsonValue],
    origin: cq.Vector,
    frame_x: cq.Vector,
    normal: cq.Vector,
) -> cq.Workplane:
    plane = cq.Plane(origin=origin, xDir=frame_x, normal=normal)
    workplane = cq.Workplane(plane)
    if kind == "circle":
        return workplane.circle(_positive_number(parameters, "radius_mm"))
    return workplane.rect(
        _positive_number(parameters, "width_mm"),
        _positive_number(parameters, "height_mm"),
    )


def _normal_plane_axes(tangent: cq.Vector) -> tuple[cq.Vector, cq.Vector]:
    reference = cq.Vector(0.0, 0.0, 1.0)
    if abs(_dot(tangent, reference)) > 0.9:
        reference = cq.Vector(1.0, 0.0, 0.0)
    frame_x = _unit(reference.cross(tangent))
    frame_y = _unit(tangent.cross(frame_x))
    return frame_x, frame_y


def _choice(
    parameters: dict[str, JsonValue],
    name: str,
    allowed: set[str],
) -> str:
    value = parameters.get(name)
    if not isinstance(value, str) or value not in allowed:
        raise SemanticOperationError(
            f"Profile sweep {name} must be one of: " + ", ".join(sorted(allowed))
        )
    return value


def _positive_number(parameters: dict[str, JsonValue], name: str) -> float:
    value = parameters.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SemanticOperationError(f"Profile sweep {name} must be a positive number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise SemanticOperationError(f"Profile sweep {name} must be a positive number")
    return numeric


def _edge_owner_index(
    solids: list[cq.Shape],
    edge: cq.Edge,
    handle: str,
) -> int:
    owners = [
        index
        for index, solid in enumerate(solids)
        if any(edge.wrapped.IsSame(candidate.wrapped) for candidate in solid.Edges())
    ]
    if len(owners) != 1:
        raise SemanticOperationError(
            f"Profile sweep edge {handle!r} has {len(owners)} solid owners"
        )
    return owners[0]


def _require_one_connected_valid_solid(shape: cq.Shape, label: str) -> None:
    if not shape.isValid() or len(shape.Solids()) != 1:
        raise SemanticOperationError(
            f"{label} must produce one valid connected owner solid"
        )


def _verify_other_solids_preserved(
    source: list[cq.Shape],
    rebuilt: list[cq.Shape],
    owner_index: int,
) -> None:
    for index, (before, after) in enumerate(zip(source, rebuilt, strict=True)):
        if index != owner_index and not before.wrapped.IsSame(after.wrapped):
            raise SemanticOperationError(
                "Profile sweep modified an unrelated source solid"
            )


def _solids(shape: cq.Shape) -> list[cq.Shape]:
    return [cast(cq.Shape, solid) for solid in shape.Solids()]


def _pack(solids: list[cq.Shape]) -> cq.Shape:
    if not solids:
        raise SemanticOperationError("Profile sweep cannot remove every source solid")
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _is_closed_edge(edge: cq.Edge) -> bool:
    vertices = edge.Vertices()
    return len(vertices) == 1 or (
        len(vertices) == 2
        and _point_key(vertices[0].toTuple()) == _point_key(vertices[1].toTuple())
    )


def _point_key(point: tuple[float, float, float]) -> Vector3:
    return cast(
        Vector3,
        tuple(round(float(value) / _TOLERANCE_MM) * _TOLERANCE_MM for value in point),
    )


def _unit(vector: cq.Vector) -> cq.Vector:
    if vector.Length <= _TOLERANCE_MM:
        raise SemanticOperationError("Profile sweep path has a degenerate tangent")
    return vector / vector.Length


def _dot(left: cq.Vector, right: cq.Vector) -> float:
    return left.x * right.x + left.y * right.y + left.z * right.z


def _rounded(vector: cq.Vector) -> list[float]:
    return [round(float(value), 6) for value in vector.toTuple()]
