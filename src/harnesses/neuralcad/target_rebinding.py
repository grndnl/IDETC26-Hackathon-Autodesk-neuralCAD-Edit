"""Durable source-to-current topology correspondence for transactional execution."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from .models import GeometricFeature, SceneSnapshot, Vector3

_GEOMETRY_TOLERANCE_MM = 2e-5


@dataclass(frozen=True, slots=True)
class SolidSuccession:
    """What one executed step did to every solid it was handed.

    ``carried`` names the solids the step left untouched, mapped from the handle
    they had before to the handle they have after.  Those two handles usually
    differ: a handle carries an ordinal over the whole inventory, and that
    ordinal shifts for every solid whenever any one solid's bounding box changes.
    ``consumed`` and ``produced`` are what is left over - the geometry the step
    actually rewrote, and the geometry it wrote in its place.
    """

    carried: Mapping[str, str]
    consumed: tuple[str, ...]
    produced: tuple[str, ...]


def solid_succession(
    before: SceneSnapshot,
    after: SceneSnapshot,
) -> SolidSuccession:
    """Measure how one executed step carried, consumed, and produced solids.

    Correspondence is decided by :func:`features_equivalent`, the same test the
    executor already uses to name a step's new solids, so an untouched solid is
    recognised through the renumbering and only the geometry behind a handle has
    to be stable.
    """

    before_solids = [item for item in before.features if item.kind == "solid"]
    unmatched_after = [item for item in after.features if item.kind == "solid"]
    carried: dict[str, str] = {}
    consumed: list[str] = []
    for feature in before_solids:
        matches = [
            index
            for index, candidate in enumerate(unmatched_after)
            if features_equivalent(feature, candidate)
        ]
        if not matches:
            consumed.append(feature.handle)
            continue
        carried[feature.handle] = unmatched_after.pop(matches[0]).handle
    return SolidSuccession(
        carried=MappingProxyType(carried),
        consumed=tuple(consumed),
        produced=tuple(item.handle for item in unmatched_after),
    )


@dataclass(frozen=True, slots=True)
class SolidLineage:
    """Where each source solid lives in the geometry the current step sees.

    A planned step names its targets with source handles.  Every executed step
    re-exports and re-observes the whole model, which renumbers the inventory and
    rewrites the digest of whatever it changed, so the second edit to one solid
    can no longer find the handle the planner wrote.  This map carries the
    correspondence forward one measured step at a time; an entry it cannot follow
    is dropped rather than guessed, and a caller that asks for a dropped entry is
    told nothing is known instead of being handed a plausible neighbour.
    """

    mapping: Mapping[str, str]

    @classmethod
    def identity(cls, source: SceneSnapshot) -> SolidLineage:
        """Seed the map from the source observation the plan was written against."""

        return cls(
            MappingProxyType(
                {
                    feature.handle: feature.handle
                    for feature in source.features
                    if feature.kind == "solid"
                }
            )
        )

    def resolve(
        self,
        handles: Sequence[str],
        current: SceneSnapshot,
    ) -> tuple[str, ...]:
        """Return live handles for source handles, or ``()`` when unproven."""

        if not handles:
            return ()
        live = {
            feature.handle for feature in current.features if feature.kind == "solid"
        }
        rebound: list[str] = []
        for handle in handles:
            successor = self.mapping.get(handle)
            if successor is None or successor not in live:
                return ()
            rebound.append(successor)
        if len(rebound) != len(set(rebound)):
            return ()
        return tuple(rebound)

    def advance(self, before: SceneSnapshot, after: SceneSnapshot) -> SolidLineage:
        """Carry the map across one executed step, dropping what it cannot prove.

        An untouched solid follows its measured renumbering.  The one solid a
        step rewrote follows to its replacement, but only when the step consumed
        exactly one solid and produced exactly one: any other shape of succession
        - a fuse that swallowed a second solid, a cut that split one in two - has
        no single answer, so the entry is dropped and the caller falls back to
        re-running the query.
        """

        succession = solid_succession(before, after)
        forward = dict(succession.carried)
        if len(succession.consumed) == 1 and len(succession.produced) == 1:
            forward[succession.consumed[0]] = succession.produced[0]
        return SolidLineage(
            MappingProxyType(
                {
                    key: forward[value]
                    for key, value in self.mapping.items()
                    if value in forward
                }
            )
        )


def rebind_target_handles(
    source: SceneSnapshot,
    current: SceneSnapshot,
    handles: tuple[str, ...],
) -> tuple[str, ...]:
    """Rebind exact source handles, failing closed on ambiguous correspondence."""

    if not handles:
        return ()
    if source.source_sha256 == current.source_sha256:
        current_handles = {feature.handle for feature in current.features}
        return handles if all(handle in current_handles for handle in handles) else ()
    source_by_handle = {feature.handle: feature for feature in source.features}
    rebound: list[str] = []
    for handle in handles:
        feature = source_by_handle.get(handle)
        if feature is None:
            return ()
        equivalent = [
            candidate
            for candidate in current.features
            if features_equivalent(feature, candidate)
        ]
        if len(equivalent) == 1:
            rebound.append(equivalent[0].handle)
            continue
        successor = _modified_planar_successor(feature, current)
        if successor is None:
            return ()
        rebound.append(successor.handle)
    if len(rebound) != len(set(rebound)):
        return ()
    return tuple(rebound)


def features_equivalent(
    left: GeometricFeature,
    right: GeometricFeature,
) -> bool:
    """Return whether two observations describe unchanged bounded topology."""

    if left.kind != right.kind or left.geometry_type != right.geometry_type:
        return False
    if left.face_count != right.face_count:
        return False
    if not _vectors_close(left.center_xyz_mm, right.center_xyz_mm):
        return False
    if not _vectors_close(left.bbox_size_xyz_mm, right.bbox_size_xyz_mm):
        return False
    for left_value, right_value in (
        (left.volume_mm3, right.volume_mm3),
        (left.area_mm2, right.area_mm2),
        (left.length_mm, right.length_mm),
        (left.radius_mm, right.radius_mm),
    ):
        if left_value is None or right_value is None:
            if left_value != right_value:
                return False
        elif not math.isclose(
            left_value,
            right_value,
            rel_tol=1e-9,
            abs_tol=2e-6,
        ):
            return False
    return True


def _modified_planar_successor(
    source: GeometricFeature,
    current: SceneSnapshot,
) -> GeometricFeature | None:
    if (
        source.kind != "face"
        or source.geometry_type != "PLANE"
        or source.direction_xyz is None
    ):
        return None
    candidates: list[tuple[float, float, GeometricFeature]] = []
    for candidate in current.features:
        if (
            candidate.kind != "face"
            or candidate.geometry_type != "PLANE"
            or candidate.direction_xyz is None
        ):
            continue
        alignment = _dot(source.direction_xyz, candidate.direction_xyz)
        if alignment < 1.0 - 1e-7:
            continue
        delta: Vector3 = (
            candidate.center_xyz_mm[0] - source.center_xyz_mm[0],
            candidate.center_xyz_mm[1] - source.center_xyz_mm[1],
            candidate.center_xyz_mm[2] - source.center_xyz_mm[2],
        )
        offset = abs(_dot(delta, source.direction_xyz))
        if offset > _GEOMETRY_TOLERANCE_MM:
            continue
        overlap = _projected_bbox_overlap(source, candidate)
        if overlap <= 0.0:
            continue
        center_distance = math.dist(
            source.center_xyz_mm,
            candidate.center_xyz_mm,
        )
        candidates.append((center_distance, -overlap, candidate))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2].handle))
    best = candidates[0]
    if (
        len(candidates) > 1
        and math.isclose(
            best[0],
            candidates[1][0],
            abs_tol=_GEOMETRY_TOLERANCE_MM,
        )
        and math.isclose(
            best[1],
            candidates[1][1],
            abs_tol=_GEOMETRY_TOLERANCE_MM,
        )
    ):
        return None
    return best[2]


def _projected_bbox_overlap(
    left: GeometricFeature,
    right: GeometricFeature,
) -> float:
    direction = left.direction_xyz
    assert direction is not None
    normal_axis = max(
        range(3),
        key=lambda index: abs(direction[index]),
    )
    overlap = 1.0
    for axis in range(3):
        if axis == normal_axis:
            continue
        left_half = left.bbox_size_xyz_mm[axis] / 2.0
        right_half = right.bbox_size_xyz_mm[axis] / 2.0
        amount = (
            left_half
            + right_half
            - abs(left.center_xyz_mm[axis] - right.center_xyz_mm[axis])
        )
        if amount <= _GEOMETRY_TOLERANCE_MM:
            return 0.0
        overlap *= amount
    return overlap


def _vectors_close(left: Vector3, right: Vector3) -> bool:
    return all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=2e-6)
        for a, b in zip(left, right, strict=True)
    )


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))
