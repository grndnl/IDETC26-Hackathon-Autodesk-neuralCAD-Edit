"""Solids of one source that are instances of a single repeated feature.

``_compact_inventory`` groups solids by an axis-aligned signature - geometry
type, bounding-box size, volume, face count - so a rotated instance never joins
its own family and no orientation is published for any solid at all.  A planner
asked to add "a third rotor blade" therefore has to guess that two of the solids
in front of it are copies of each other, and has nothing at all to tell it which
way the third one should face.

This module answers that question deterministically.  Solids are matched two
ways:

* **rigid congruence** - equal volume, equal surface area, equal face count, and
  equal sorted principal moments of inertia.  Those four are invariant under
  rotation and translation, so a rotated copy matches its original exactly;
* **co-axial equivalence** - two solids that the rotational-symmetry solver
  places on one axis at the same radial extent.  This path matters because real
  instances are not always congruent: the two blades of the public benchmark's
  rotor differ by 9% in volume yet share their radial extent to six decimals.

For every family the module then asks the existing placement solver where the
next instances belong, and publishes only the counts that actually improve the
part's symmetry.

Nothing here reads a request, a request id, or ground-truth geometry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import cadquery as cq
from OCP.BRepGProp import BRepGProp  # ty: ignore[unresolved-import]
from OCP.GProp import GProp_GProps  # ty: ignore[unresolved-import]
from pydantic import JsonValue

from .bore_families import COORDINATE_DECIMALS
from .feature_construction import (
    RotationalSymmetryPlacement,
    solve_rotational_symmetry_placement,
)
from .models import SolidPlacementOption, SolidRepetitionFamily, Vector3
from .observer import _shape_records

RELATIVE_CONGRUENCE_TOLERANCE = 1.0e-6
"""Volume, area, and moments must agree to one part in a million.

A rigid copy is bit-for-bit congruent up to STEP round-trip noise, so the test is
deliberately tight: anything looser starts matching parts that are merely
similar, and a wrong family produces a confidently misplaced copy.
"""

RADIAL_EXTENT_TOLERANCE_MM = 1.0e-3
"""Two instances count as sharing a radius below this difference.

One micrometre: the rotor blades that motivate this path agree to six decimal
places, and no designer places two copies of one feature a micrometre apart on
different radii.
"""

MAX_SOLIDS_CONSIDERED = 12
"""Repetition is only searched on parts with at most this many solids.

The co-axial path costs one solver call per candidate pair, and each call ranks
axis hypotheses over every face of the part.  Twelve solids is 66 pairs, which is
the most that stays inside a prompt-building budget; above it the part is an
assembly whose repetition question is a different one.
"""

MAX_FACES_CONSIDERED = 600
"""Repetition is only searched on parts with at most this many faces.

Every placement solve ranks axis hypotheses over every face of the part, and the
co-axial path runs one solve per candidate pair, so the cost is the product of
the two.  Measured on the public sources, a 300-face twelve-solid linkage takes
9.6 s and a 2000-face assembly does not finish inside a prompt-building budget at
all.  Six hundred faces keeps the worst measured case near ten seconds, paid once
per source because the entry point is cached.
"""

MAX_ADDED_INSTANCES = 3
"""How many "what if we added n more" placements are solved per family."""

PLANNER_REPETITION_LIMIT = 3
"""Cap on the families transmitted to a model."""


@lru_cache(maxsize=16)
def source_solid_repetition_families(
    source_path: str,
    source_sha256: str,
) -> tuple[SolidRepetitionFamily, ...]:
    """Detect repeated solids for one source, cached by path and content hash.

    ``source_sha256`` never enters the computation; it is the cache key that
    makes a changed file a different observation, exactly as the observer's own
    geometry cache is keyed.
    """

    del source_sha256
    imported = cq.importers.importStep(source_path).val()
    if not isinstance(imported, cq.Shape):
        return ()
    return solid_repetition_families(imported)


def solid_repetition_families(root: cq.Shape) -> tuple[SolidRepetitionFamily, ...]:
    """Return the repeated-solid families this source actually supports.

    A family is published only when at least two solids match and the placement
    solver can name an addition that lowers the part's residual asymmetry below
    what the source already has, so the block can never invent a family out of
    two unrelated solids.
    """

    records = _shape_records("solid", root.Solids())
    if len(records) < 2 or len(records) > MAX_SOLIDS_CONSIDERED:
        return ()
    if len(root.Faces()) > MAX_FACES_CONSIDERED:
        return ()
    handles = [handle for handle, _, _ in records]
    signatures = {handle: _rigid_signature(shape) for handle, _, shape in records}

    groups = _congruence_groups(handles, signatures)
    groups.extend(_coaxial_groups(root, handles, groups))

    families: list[SolidRepetitionFamily] = []
    for group in groups:
        family = _family_for(root, group, signatures)
        if family is not None:
            families.append(family)
    ranked = sorted(families, key=_family_order)
    return tuple(
        family.model_copy(update={"family_id": f"SR{index:02d}"})
        for index, family in enumerate(ranked, start=1)
    )


def solid_repetition_payload(
    families: Sequence[SolidRepetitionFamily],
    reference_by_handle: dict[str, str],
    *,
    limit: int = PLANNER_REPETITION_LIMIT,
) -> list[dict[str, JsonValue]]:
    """Return the ranked, capped evidence block keyed by public solid refs.

    Exact solid handles are withheld the way every other planner-facing payload
    withholds them; members are named by the ``S001``-style references the
    inventory already publishes.
    """

    payload: list[dict[str, JsonValue]] = []
    for family in list(families)[: max(limit, 0)]:
        references = [
            reference_by_handle[handle]
            for handle in family.member_handles
            if handle in reference_by_handle
        ]
        if len(references) != len(family.member_handles):
            continue
        payload.append(
            {
                "family_ref": family.family_id,
                "member_source_refs": references,
                "member_count": len(references),
                "match_basis": family.match_basis,
                "rotation_axis_direction_xyz": list(family.axis_direction_xyz),
                "rotation_axis_point_xyz_mm": list(family.axis_point_xyz_mm),
                "existing_angles_deg": list(family.existing_angles_deg),
                "source_asymmetry_deg": family.source_asymmetry_deg,
                "placement_by_added_count": [
                    {
                        "added_count": option.added_count,
                        "placed_angles_deg": list(option.placed_angles_deg),
                        "regularity_placement_deg": option.residual_asymmetry_deg,
                    }
                    for option in family.placements
                ],
            }
        )
    return payload


def _congruence_groups(
    handles: Sequence[str],
    signatures: dict[str, tuple[float, ...]],
) -> list[tuple[str, ...]]:
    buckets: list[list[str]] = []
    for handle in handles:
        for bucket in buckets:
            if _signatures_match(signatures[bucket[0]], signatures[handle]):
                bucket.append(handle)
                break
        else:
            buckets.append([handle])
    return [tuple(bucket) for bucket in buckets if len(bucket) >= 2]


def _coaxial_groups(
    root: cq.Shape,
    handles: Sequence[str],
    congruent: Sequence[tuple[str, ...]],
) -> list[tuple[str, ...]]:
    """Pair non-congruent solids that the solver places at one radial extent."""

    already = {handle for group in congruent for handle in group}
    candidates = [handle for handle in handles if handle not in already]
    if len(candidates) < 2:
        return []
    merged: list[list[str]] = []
    for left_index, left in enumerate(candidates):
        for right in candidates[left_index + 1 :]:
            if not _shares_radial_extent(root, (left, right)):
                continue
            for bucket in merged:
                if left in bucket or right in bucket:
                    for handle in (left, right):
                        if handle not in bucket:
                            bucket.append(handle)
                    break
            else:
                merged.append([left, right])
    return [tuple(bucket) for bucket in merged if len(bucket) >= 2]


def _shares_radial_extent(root: cq.Shape, handles: tuple[str, ...]) -> bool:
    placement = _solve(root, handles, 1)
    if placement is None:
        return False
    extents = [instance.radial_extent_mm for instance in placement.instances]
    return max(extents) - min(extents) <= RADIAL_EXTENT_TOLERANCE_MM


def _family_for(
    root: cq.Shape,
    handles: tuple[str, ...],
    signatures: dict[str, tuple[float, ...]],
) -> SolidRepetitionFamily | None:
    options: list[SolidPlacementOption] = []
    first: RotationalSymmetryPlacement | None = None
    for added in range(1, MAX_ADDED_INSTANCES + 1):
        placement = _solve(root, handles, added)
        if placement is None:
            continue
        if placement.residual_asymmetry_deg >= placement.source_asymmetry_deg:
            continue
        first = first or placement
        options.append(
            SolidPlacementOption(
                added_count=added,
                placed_angles_deg=tuple(
                    round(value, COORDINATE_DECIMALS)
                    for value in placement.placed_angles_deg
                ),
                residual_asymmetry_deg=round(
                    placement.residual_asymmetry_deg, COORDINATE_DECIMALS
                ),
            )
        )
    if first is None or not options:
        return None
    congruent = all(
        _signatures_match(signatures[handles[0]], signatures[handle])
        for handle in handles[1:]
    )
    return SolidRepetitionFamily(
        family_id="",
        match_basis=(
            "congruent_volume_area_moments" if congruent else "coaxial_radial_extent"
        ),
        member_handles=tuple(handles),
        axis_direction_xyz=_rounded(first.axis.direction_xyz),
        axis_point_xyz_mm=_rounded(first.axis.point_xyz_mm),
        existing_angles_deg=tuple(
            round(instance.angle_deg, COORDINATE_DECIMALS)
            for instance in first.instances
        ),
        radial_extent_mm=round(
            math.fsum(instance.radial_extent_mm for instance in first.instances)
            / len(first.instances),
            COORDINATE_DECIMALS,
        ),
        source_asymmetry_deg=round(first.source_asymmetry_deg, COORDINATE_DECIMALS),
        placements=tuple(options),
    )


def _solve(
    root: cq.Shape,
    handles: tuple[str, ...],
    added: int,
) -> RotationalSymmetryPlacement | None:
    try:
        result = solve_rotational_symmetry_placement(
            root, handles, additional_count=added
        )
    except Exception:  # noqa: BLE001 - an unsolvable family is simply not published
        return None
    if isinstance(result, RotationalSymmetryPlacement):
        return result
    return None


def _rigid_signature(shape: cq.Shape) -> tuple[float, ...]:
    """Return the rotation- and translation-invariant identity of one solid."""

    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, properties)
    moments = sorted(
        float(value) for value in properties.PrincipalProperties().Moments()
    )
    return (
        float(len(shape.Faces())),
        float(properties.Mass()),
        float(shape.Area()),
        *moments,
    )


def _signatures_match(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    if left[0] != right[0]:
        return False
    return all(
        math.isclose(a, b, rel_tol=RELATIVE_CONGRUENCE_TOLERANCE, abs_tol=1e-9)
        for a, b in zip(left[1:], right[1:], strict=True)
    )


def _family_order(family: SolidRepetitionFamily) -> tuple[Any, ...]:
    return (
        -len(family.member_handles),
        -family.radial_extent_mm,
        family.axis_direction_xyz,
        family.member_handles,
    )


def _rounded(vector: Sequence[float]) -> Vector3:
    values = [round(float(item), COORDINATE_DECIMALS) for item in vector]
    return (values[0], values[1], values[2])
