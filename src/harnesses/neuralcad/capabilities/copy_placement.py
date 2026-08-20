"""Placement dialects and interference relief for copied solids.

Two things live here, both owned by the ``copy``/``pattern`` executors:

* the placements a copy step may declare -- an explicit translation, or a
  rotation about a declared axis through a declared centre -- read from the
  model dialect into one canonical record per created copy;
* what to do when a placed copy meets material that already exists.

The second is the interesting one.  A copy that lands inside a *different*
source body is judged against the donor's own precedent: the original instance
shows how much of that body a correctly placed instance occupies, and a copy
that occupies more of it has been placed wrong.  A copy that lands inside *its
own donor* has no such precedent to appeal to, because no body establishes
contact with itself, and refusing every such copy refuses correct geometry --
a rotational copy of a feature that reaches the rotation axis shares the
material at the axis with every other instance of that feature, exactly as a
rotor blade shares the hub.  The relief for that is a merge, not a refusal.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import cadquery as cq
from pydantic import JsonValue

from ..models import Vector3


class CopyPlacementError(ValueError):
    """A copy placement cannot be read, applied, or relieved without guessing."""


#: The placement parameters :func:`execute_generic_copy` reads.  The catalog
#: contract for ``copy`` is checked against this tuple, so a dialect advertised
#: to the planner cannot drift away from the one the executor implements.
COPY_PLACEMENT_PARAMETERS: tuple[str, ...] = (
    "translations_xyz_mm",
    "rotation_copies",
)

_AXIS_POINT_NAMES: tuple[str, ...] = ("axis_start_xyz_mm", "axis_point_xyz_mm")
_AXIS_DIRECTION_NAMES: tuple[str, ...] = (
    "axis_direction_xyz",
    "unit_axis_direction_xyz",
)
_SINGLE_ANGLE_NAMES: tuple[str, ...] = ("angle_deg",)
_ANGLE_LIST_NAMES: tuple[str, ...] = ("angles_deg",)

_FULL_TURN_DEG = 360.0
_ANGLE_TOLERANCE_DEG = 1e-9
_VOLUME_TOLERANCE_MM3 = 1e-6


@dataclass(frozen=True)
class RotationCopy:
    """One copy placed by rotating its donor about a declared world axis."""

    axis_start_xyz_mm: Vector3
    axis_direction_xyz: Vector3
    angle_deg: float

    def place(self, donor: cq.Shape) -> cq.Shape:
        """Return ``donor`` rotated onto this placement."""

        end: Vector3 = (
            self.axis_start_xyz_mm[0] + self.axis_direction_xyz[0],
            self.axis_start_xyz_mm[1] + self.axis_direction_xyz[1],
            self.axis_start_xyz_mm[2] + self.axis_direction_xyz[2],
        )
        return donor.rotate(self.axis_start_xyz_mm, end, self.angle_deg)

    def record(self) -> dict[str, JsonValue]:
        """Return the canonical, auditable form of this placement."""

        return {
            "axis_start_xyz_mm": list(self.axis_start_xyz_mm),
            "axis_direction_xyz": list(self.axis_direction_xyz),
            "angle_deg": self.angle_deg,
        }


def read_rotation_copies(
    parameters: Mapping[str, JsonValue],
) -> tuple[RotationCopy, ...]:
    """Read ``rotation_copies`` into one canonical record per created copy.

    The canonical form is a list of ``{axis_start_xyz_mm, axis_direction_xyz,
    angle_deg}`` records, one per copy.  Two further spellings are read because
    the harness itself uses both of them: a single record instead of a list of
    one, and ``angles_deg`` holding several angles that share one axis.  A
    record that declares ``copy_count`` must agree with the number of angles it
    carries, and ``keep_original`` may only confirm what the executor does --
    nothing here invents an angle, an axis, or a count.
    """

    raw = parameters.get("rotation_copies")
    if raw is None:
        return ()
    entries: list[Any]
    if isinstance(raw, Mapping):
        entries = [raw]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        entries = list(raw)
    else:
        raise CopyPlacementError(
            "Parameter 'rotation_copies' must be a rotation record or a list of them."
        )
    if not entries:
        raise CopyPlacementError("Parameter 'rotation_copies' must not be empty.")
    placements: list[RotationCopy] = []
    for index, entry in enumerate(entries):
        placements.extend(_read_rotation_entry(entry, f"rotation_copies[{index}]"))
    return tuple(placements)


def _read_rotation_entry(entry: Any, path: str) -> tuple[RotationCopy, ...]:
    if not isinstance(entry, Mapping):
        raise CopyPlacementError(f"{path} must be an object.")
    point = _named_vector(entry, _AXIS_POINT_NAMES, path)
    direction = _unit(_named_vector(entry, _AXIS_DIRECTION_NAMES, path), path)
    angles = _read_angles(entry, path)
    declared_count = entry.get("copy_count")
    if declared_count is not None:
        if isinstance(declared_count, bool) or not isinstance(declared_count, int):
            raise CopyPlacementError(f"{path}.copy_count must be an integer.")
        if declared_count != len(angles):
            raise CopyPlacementError(
                f"{path}.copy_count is {declared_count} but {len(angles)} rotation "
                "angles are declared; the count and the angles must agree."
            )
    keep_original = entry.get("keep_original")
    if keep_original is not None:
        if not isinstance(keep_original, bool):
            raise CopyPlacementError(f"{path}.keep_original must be boolean.")
        if not keep_original:
            raise CopyPlacementError(
                f"{path}.keep_original=false asks the copy operation to remove its "
                "donor; use a transform operation to move a solid instead."
            )
    return tuple(
        RotationCopy(
            axis_start_xyz_mm=point,
            axis_direction_xyz=direction,
            angle_deg=angle,
        )
        for angle in angles
    )


def _read_angles(entry: Mapping[str, Any], path: str) -> tuple[float, ...]:
    single = _first_present(entry, _SINGLE_ANGLE_NAMES)
    listed = _first_present(entry, _ANGLE_LIST_NAMES)
    if single is not None and listed is not None:
        raise CopyPlacementError(
            f"{path} declares both a single angle and an angle list; declare one."
        )
    if single is not None:
        angles = [_finite(entry[single], f"{path}.{single}")]
    elif listed is not None:
        raw = entry[listed]
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
            raise CopyPlacementError(f"{path}.{listed} must be a non-empty list.")
        angles = [
            _finite(item, f"{path}.{listed}[{index}]") for index, item in enumerate(raw)
        ]
    else:
        raise CopyPlacementError(f"{path} must declare 'angle_deg' or 'angles_deg'.")
    for angle in angles:
        if abs(angle % _FULL_TURN_DEG) <= _ANGLE_TOLERANCE_DEG:
            raise CopyPlacementError(
                f"{path} declares a whole-turn rotation of {angle:g} deg, which "
                "places the copy on its donor instead of adding an instance."
            )
    return tuple(angles)


def _first_present(entry: Mapping[str, Any], names: Sequence[str]) -> str | None:
    present = [name for name in names if entry.get(name) is not None]
    if len(present) > 1:
        raise CopyPlacementError(
            "Conflicting spellings for one rotation field: " + ", ".join(present)
        )
    return present[0] if present else None


def _named_vector(
    entry: Mapping[str, Any],
    names: Sequence[str],
    path: str,
) -> Vector3:
    name = _first_present(entry, names)
    if name is None:
        raise CopyPlacementError(f"{path} must declare {names[0]!r}.")
    value = entry[name]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise CopyPlacementError(f"{path}.{name} must contain three numbers.")
    items = list(value)
    if len(items) != 3:
        raise CopyPlacementError(f"{path}.{name} must contain three numbers.")
    numbers = [_finite(item, f"{path}.{name}") for item in items]
    return numbers[0], numbers[1], numbers[2]


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CopyPlacementError(f"{name} must be numeric.")
    number = float(value)
    if not math.isfinite(number):
        raise CopyPlacementError(f"{name} must be finite.")
    return number


def _unit(vector: Vector3, path: str) -> Vector3:
    length = math.sqrt(sum(component * component for component in vector))
    if length <= 1e-12:
        raise CopyPlacementError(f"{path} declares a zero-length rotation axis.")
    return (
        vector[0] / length,
        vector[1] / length,
        vector[2] / length,
    )


# ---------------------------------------------------------------------------
# Interference between a placed copy and the material that already exists
# ---------------------------------------------------------------------------

#: An overlap below this fraction of the copied solid's own volume is a
#: placement rounding artifact rather than a modelling error, for a copy that
#: meets a body other than its donor.
COPY_PLACEMENT_ROUNDING_FRACTION = 0.02

_PRECEDENT_ALLOWANCE = 1.01


@dataclass(frozen=True)
class CopyInterferenceResolution:
    """The solids a copy step publishes, and what it did about interference."""

    solids: list[cq.Shape]
    relief_records: tuple[dict[str, JsonValue], ...]

    def evidence(self) -> dict[str, JsonValue]:
        """Return the auditable record of the interference decisions."""

        return {
            "interference_policy": "merge_shared_donor_material",
            "relieved_copy_count": len(self.relief_records),
            "interference_relief": [
                cast(JsonValue, record) for record in self.relief_records
            ],
        }


def resolve_copy_interference(
    source_solids: Sequence[cq.Shape],
    copies: Sequence[tuple[cq.Shape, cq.Shape]],
) -> CopyInterferenceResolution:
    """Return the published solids for ``copies``, relieving donor overlap.

    ``copies`` pairs every created copy with the donor it was placed from.

    A copy that meets a body other than its donor is bounded by that donor's own
    precedent -- the contact the original instance already establishes with the
    same body, plus a sub-percent placement-rounding allowance.  Nothing about
    that rule changes here: exceeding a precedent that the source itself
    demonstrates is a placement error and is refused.

    A copy that meets its own donor has no precedent, so the question is not how
    much contact is allowed but whether the shared material is relievable.  It
    is, exactly when the donor and the copy merge into one valid solid and the
    copy still contributes more new material than it shares -- the majority
    boundary at which a copy stops being predominantly new material and starts
    restating the body it came from.  Below it the pair is fused and the merge
    is recorded; at or above it the copy is not an added instance and is
    refused with the volumes that decided it.
    """

    live: dict[int, cq.Shape] = dict(enumerate(source_solids))
    placed: dict[int, cq.Shape] = {
        index: copy for index, (_, copy) in enumerate(copies)
    }
    relief_records: list[dict[str, JsonValue]] = []

    for copy_index, (parent, copy) in enumerate(copies):
        copy_volume = float(copy.Volume())
        donor_overlap = 0.0
        donor_indices: list[int] = []
        for index, source in enumerate(source_solids):
            overlap = float(source.intersect(copy).Volume())
            if overlap <= _VOLUME_TOLERANCE_MM3:
                continue
            if _is_same(source, parent):
                donor_overlap += overlap
                donor_indices.append(index)
                continue
            _require_precedent(
                source=source,
                parent=parent,
                overlap=overlap,
                copy_volume=copy_volume,
            )
        if not donor_indices:
            continue
        relief_records.append(
            _relieve_donor_overlap(
                copy_index=copy_index,
                donor_indices=donor_indices,
                donor_overlap=donor_overlap,
                copy_volume=copy_volume,
                live=live,
                placed=placed,
            )
        )

    solids = [live[index] for index in sorted(live)]
    solids.extend(placed[index] for index in sorted(placed))
    return CopyInterferenceResolution(
        solids=solids,
        relief_records=tuple(relief_records),
    )


def _relieve_donor_overlap(
    *,
    copy_index: int,
    donor_indices: Sequence[int],
    donor_overlap: float,
    copy_volume: float,
    live: dict[int, cq.Shape],
    placed: dict[int, cq.Shape],
) -> dict[str, JsonValue]:
    """Fuse one copy into its donor, or refuse when the copy adds no instance."""

    new_material = copy_volume - donor_overlap
    if new_material <= donor_overlap:
        raise CopyPlacementError(
            f"New copy overlaps its source by {donor_overlap:.6f} mm3 and adds only "
            f"{new_material:.6f} mm3 of new material from a {copy_volume:.6f} mm3 "
            "copy, so the placement restates the donor instead of adding an "
            "instance."
        )
    anchor = min(donor_indices)
    merged = placed.pop(copy_index)
    for index in donor_indices:
        merged = merged.fuse(live[index])
    for index in donor_indices:
        if index != anchor:
            live.pop(index)
    if not merged.isValid() or len(merged.Solids()) != 1:
        raise CopyPlacementError(
            f"New copy overlaps its source by {donor_overlap:.6f} mm3 and the two "
            f"do not merge into one valid solid ({len(merged.Solids())} solids, "
            f"valid={merged.isValid()})."
        )
    live[anchor] = merged
    return {
        "copy_index": copy_index,
        "donor_source_indices": [int(index) for index in donor_indices],
        "donor_overlap_mm3": round(donor_overlap, 6),
        "copy_volume_mm3": round(copy_volume, 6),
        "new_material_mm3": round(new_material, 6),
        "shared_fraction_of_copy": round(donor_overlap / copy_volume, 9)
        if copy_volume > 0.0
        else 0.0,
        "relief": "fused_with_donor",
    }


def _require_precedent(
    *,
    source: cq.Shape,
    parent: cq.Shape,
    overlap: float,
    copy_volume: float,
) -> None:
    """Bound a copy's contact with another body by the donor's own contact."""

    source_contact = float(source.intersect(parent).Volume())
    allowed = max(
        source_contact * _PRECEDENT_ALLOWANCE,
        copy_volume * COPY_PLACEMENT_ROUNDING_FRACTION,
        _VOLUME_TOLERANCE_MM3,
    )
    if overlap > allowed:
        raise CopyPlacementError(
            "New copy creates material overlap that the source feature did "
            f"not establish ({overlap:.6f} mm3 exceeds the allowed "
            f"{allowed:.6f} mm3 for a {copy_volume:.6f} mm3 copy with "
            f"{source_contact:.6f} mm3 of source contact)."
        )


def _is_same(left: cq.Shape, right: cq.Shape) -> bool:
    return bool(left.wrapped.IsSame(right.wrapped))
