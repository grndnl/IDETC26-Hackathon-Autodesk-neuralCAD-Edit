"""Bounded deterministic isolation of OCC edge-feature incompatibilities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Generic, Sequence, TypeVar

import cadquery as cq


EdgeT = TypeVar("EdgeT")
ShapeT = TypeVar("ShapeT")


@dataclass(frozen=True, slots=True)
class PartitionedFeatureResult(Generic[ShapeT]):
    shape: ShapeT
    applied_edge_indices: tuple[int, ...]
    rejected_edge_indices: tuple[int, ...]
    attempt_count: int
    failures: tuple[str, ...]
    edge_signatures: tuple[str, ...] = ()
    attempted_subsets: tuple[tuple[int, ...], ...] = ()
    rejection_failures: tuple[tuple[int, str], ...] = ()
    maximality_verified: bool = False


def isolate_compatible_subset(
    edges: Sequence[EdgeT],
    apply_subset: Callable[[tuple[EdgeT, ...]], ShapeT],
    *,
    max_attempts: int = 64,
    stable_key: Callable[[EdgeT], str] | None = None,
) -> PartitionedFeatureResult[ShapeT]:
    """Find a bounded inclusion-maximal subset in a declared stable order."""

    if type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")
    original = tuple(edges)
    if not original:
        raise ValueError("at least one edge is required")
    indexed = list(enumerate(original))
    if stable_key is None:
        keyed = [
            (f"input-index:{index:08d}", index, edge)
            for index, edge in indexed
        ]
    else:
        keyed = []
        for index, edge in indexed:
            signature = stable_key(edge)
            if not isinstance(signature, str) or not signature:
                raise ValueError("stable_key must return non-empty text")
            keyed.append((signature, index, edge))
        keyed.sort(key=lambda item: (item[0], item[1]))
    attempts = 0
    failures: list[str] = []
    attempted_subsets: list[tuple[int, ...]] = []
    last_failure_by_index: dict[int, str] = {}

    def attempt(positions: tuple[int, ...]) -> ShapeT | None:
        nonlocal attempts
        if attempts >= max_attempts:
            return None
        indices = tuple(keyed[position][1] for position in positions)
        attempted_subsets.append(indices)
        attempts += 1
        try:
            return apply_subset(tuple(keyed[position][2] for position in positions))
        except Exception as error:
            failure = (
                f"indices={list(indices)}: {type(error).__name__}: {error}"[:1000]
            )
            failures.append(failure)
            for index in indices:
                last_failure_by_index[index] = failure
            return None

    all_positions = tuple(range(len(keyed)))
    shape = attempt(all_positions)
    if shape is not None:
        return PartitionedFeatureResult(
            shape=shape,
            applied_edge_indices=tuple(item[1] for item in keyed),
            rejected_edge_indices=(),
            attempt_count=attempts,
            failures=tuple(failures),
            edge_signatures=tuple(item[0] for item in keyed),
            attempted_subsets=tuple(attempted_subsets),
            maximality_verified=True,
        )

    compatible: tuple[int, ...] = ()
    best_shape: ShapeT | None = None
    for position in all_positions:
        proposed = (*compatible, position)
        candidate = attempt(proposed)
        if candidate is not None:
            compatible = proposed
            best_shape = candidate
    if best_shape is None:
        raise RuntimeError(
            "no compatible edge subset succeeded; " + "; ".join(failures[-4:])
        )
    maximality_verified = False
    while attempts < max_attempts:
        rejected_positions = tuple(
            position for position in all_positions if position not in compatible
        )
        if not rejected_positions:
            maximality_verified = True
            break
        added = False
        completed_pass = True
        for position in rejected_positions:
            if attempts >= max_attempts:
                completed_pass = False
                break
            candidate = attempt((*compatible, position))
            if candidate is not None:
                compatible = (*compatible, position)
                best_shape = candidate
                added = True
                break
        if added:
            continue
        maximality_verified = completed_pass
        break
    applied = tuple(keyed[position][1] for position in compatible)
    rejected = tuple(
        keyed[position][1]
        for position in all_positions
        if position not in compatible
    )
    return PartitionedFeatureResult(
        shape=best_shape,
        applied_edge_indices=applied,
        rejected_edge_indices=rejected,
        attempt_count=attempts,
        failures=tuple(failures),
        edge_signatures=tuple(item[0] for item in keyed),
        attempted_subsets=tuple(attempted_subsets),
        rejection_failures=tuple(
            (index, last_failure_by_index[index])
            for index in rejected
            if index in last_failure_by_index
        ),
        maximality_verified=maximality_verified,
    )


def apply_edge_feature_partitioned(
    shape: cq.Shape,
    edges: Sequence[cq.Edge],
    operation: str,
    size: float,
    *,
    max_attempts: int = 64,
) -> PartitionedFeatureResult[cq.Shape]:
    """Apply a fillet/chamfer to a stable bounded inclusion-maximal subset."""

    if operation not in {"fillet", "chamfer"}:
        raise ValueError("operation must be 'fillet' or 'chamfer'")
    if not isinstance(size, (int, float)) or isinstance(size, bool) or size <= 0:
        raise ValueError("size must be positive")

    def apply_subset(subset: tuple[cq.Edge, ...]) -> cq.Shape:
        if operation == "fillet":
            return shape.fillet(float(size), list(subset))
        return shape.chamfer(float(size), list(subset))

    return isolate_compatible_subset(
        edges,
        apply_subset,
        max_attempts=max_attempts,
        stable_key=_edge_signature,
    )


def _number(value: float) -> float:
    rounded = round(float(value), 9)
    return 0.0 if abs(rounded) < 1e-9 else rounded


def _edge_signature(edge: cq.Edge) -> str:
    center = edge.Center()
    bounds = edge.BoundingBox()
    descriptor = {
        "geometry_type": str(edge.geomType()).upper(),
        "length": _number(edge.Length()),
        "center": [_number(center.x), _number(center.y), _number(center.z)],
        "bounds": [
            _number(bounds.xmin),
            _number(bounds.ymin),
            _number(bounds.zmin),
            _number(bounds.xmax),
            _number(bounds.ymax),
            _number(bounds.zmax),
        ],
    }
    return hashlib.sha256(
        json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
