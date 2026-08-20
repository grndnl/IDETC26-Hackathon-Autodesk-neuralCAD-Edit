"""Which solids of a source stick out, in which direction, and by how much.

Request 22 is "prolong black lever **sticking out to the front** by 5cm".  The
harness answered it with a 3.53 mm^2 face on a 9 mm panel tab instead of the
671 mm^2 face on the 140 mm post the human reference actually extends.  The
geometry names that post without ambiguity -- it is the solid that reaches
farthest along +Z, its centroid is the farthest along +Z, and it is the most
elongated solid in the part -- and none of those three facts was published
anywhere, so no stage of the pipeline could use them.

The inventory already carries each solid's bounding-box *size* and its centre of
mass.  It does not carry where each solid's box *ends*, so "which one sticks out
past the others" is not derivable from what a planner is shown, however
carefully it reads.  This module measures exactly that.

Three things are published per axis direction:

* the solids that reach farthest along it, and the coordinate the part reaches;
* the solids whose centroid lies farthest along it;
* the leading solid's box, and how far its lead over the next solid is.

``lead_over_next_mm`` is a measurement, not a verdict: it is how much farther
the leading solid's box reaches along that direction than the next solid's.  An
earlier draft of this module tried to decide which leads counted as "a
protrusion" using an absolute floor and a fraction of the part's extent, and a
plate with one post on it immediately falsified it -- the plate leads the post
by 46 mm along +X, and calling the plate a protrusion is exactly backwards.  Any
rule that separates "sticking out" from "simply larger" needs to know which
solid is the body, which is the question the caller is trying to answer.  So the
number is published with the leading solid's box beside it and no rule is
applied: 82 mm of lead on a 29 x 29 x 140 post reads as a protrusion, and 10 mm
of lead on a 20 x 20 x 10 slab reads as a stacked layer, to any reader that can
see both numbers.

Nothing here reads a request, a request id, or ground-truth geometry, and
nothing here ranks or filters a candidate.  It publishes a measurement.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import cadquery as cq
from pydantic import Field, JsonValue

from .models import StrictModel, Vector3
from .observer import _shape_records

Axis = Literal["x", "y", "z"]
Direction = Literal["+x", "-x", "+y", "-y", "+z", "-z"]

DIRECTIONS: tuple[Direction, ...] = ("+x", "-x", "+y", "-y", "+z", "-z")
AXIS_INDEX: dict[Axis, int] = {"x": 0, "y": 1, "z": 2}

COORDINATE_DECIMALS = 6

RANKED_PER_DIRECTION = 3
"""How many solids are named per direction, in each of the two rankings.

Three is enough to show the winner and the two it beat.  Six directions times
two rankings times three names is the whole cost of the block on a part with any
number of solids.
"""

ELONGATED_ASPECT_RATIO = 2.5
"""Longest box side over the next longest, above which a solid is called elongated.

A lever, rod, pin, or handle is long against its own cross-section; a plate is
long against one side and equally long against the other.  Two and a half is
where the public sources separate: request 22's post is 4.79 and the panel it
sits on is 1.17.
"""


class SolidExtent(StrictModel):
    """One solid's box, centroid, and elongation, keyed by its existing handle."""

    handle: str = Field(min_length=1)
    min_xyz_mm: Vector3
    max_xyz_mm: Vector3
    size_xyz_mm: Vector3
    centroid_xyz_mm: Vector3
    elongation_axis: Axis
    aspect_ratio: float = Field(ge=1.0)

    @property
    def elongated(self) -> bool:
        return self.aspect_ratio >= ELONGATED_ASPECT_RATIO

    def extent_along(self, direction: Direction) -> float:
        """The coordinate this solid reaches in one direction, signed outward."""

        index = AXIS_INDEX[_axis_of(direction)]
        if direction.startswith("+"):
            return self.max_xyz_mm[index]
        return -self.min_xyz_mm[index]

    def centroid_along(self, direction: Direction) -> float:
        index = AXIS_INDEX[_axis_of(direction)]
        value = self.centroid_xyz_mm[index]
        return value if direction.startswith("+") else -value


class DirectionalExtreme(StrictModel):
    """What lies farthest along one axis direction, and by how much it leads."""

    direction: Direction
    part_limit_mm: float
    ranked_by_extent: tuple[str, ...]
    ranked_by_centroid: tuple[str, ...]
    lead_handle: str
    lead_over_next_mm: float = Field(ge=0.0)


class ProtrusionAnalysis(StrictModel):
    """Every directional extreme of one source, plus the per-solid boxes."""

    source_sha256: str = Field(min_length=64, max_length=64)
    solids: tuple[SolidExtent, ...] = ()
    directions: tuple[DirectionalExtreme, ...] = ()

    @property
    def by_handle(self) -> dict[str, SolidExtent]:
        return {item.handle: item for item in self.solids}

    @property
    def leading_handles(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(entry.lead_handle for entry in self.directions))

    def elongated_handles(self) -> tuple[str, ...]:
        return tuple(item.handle for item in self.solids if item.elongated)


def _axis_of(direction: Direction) -> Axis:
    axis = direction[1]
    assert axis in ("x", "y", "z")
    return axis


def _round(value: float) -> float:
    return round(float(value), COORDINATE_DECIMALS)


def _extent(handle: str, shape: Any) -> SolidExtent:
    box = shape.BoundingBox()
    centre = shape.Center()
    size = (_round(box.xlen), _round(box.ylen), _round(box.zlen))
    ordered = sorted(size, reverse=True)
    axis: Axis = ("x", "y", "z")[size.index(ordered[0])]
    ratio = ordered[0] / ordered[1] if ordered[1] > 1e-9 else 1.0
    return SolidExtent(
        handle=handle,
        min_xyz_mm=(_round(box.xmin), _round(box.ymin), _round(box.zmin)),
        max_xyz_mm=(_round(box.xmax), _round(box.ymax), _round(box.zmax)),
        size_xyz_mm=size,
        centroid_xyz_mm=(_round(centre.x), _round(centre.y), _round(centre.z)),
        elongation_axis=axis,
        aspect_ratio=round(max(1.0, ratio), 4),
    )


def solid_extents(root: cq.Shape) -> tuple[SolidExtent, ...]:
    """Measure every solid of one shape, keyed by the harness's own handles."""

    return tuple(
        _extent(handle, shape)
        for handle, _payload, shape in _shape_records("solid", list(root.Solids()))
    )


def directional_extremes(
    extents: tuple[SolidExtent, ...],
) -> tuple[DirectionalExtreme, ...]:
    """Rank the solids along each axis direction and measure the leader's lead."""

    if len(extents) < 2:
        return ()
    output: list[DirectionalExtreme] = []
    for direction in DIRECTIONS:
        by_extent = sorted(
            extents,
            key=lambda item: (-item.extent_along(direction), item.handle),
        )
        by_centroid = sorted(
            extents,
            key=lambda item: (-item.centroid_along(direction), item.handle),
        )
        leader = by_extent[0]
        runner_up = by_extent[1]
        lead = leader.extent_along(direction) - runner_up.extent_along(direction)
        output.append(
            DirectionalExtreme(
                direction=direction,
                part_limit_mm=_round(leader.extent_along(direction))
                if direction.startswith("+")
                else _round(-leader.extent_along(direction)),
                ranked_by_extent=tuple(
                    item.handle for item in by_extent[:RANKED_PER_DIRECTION]
                ),
                ranked_by_centroid=tuple(
                    item.handle for item in by_centroid[:RANKED_PER_DIRECTION]
                ),
                lead_handle=leader.handle,
                lead_over_next_mm=_round(max(0.0, lead)),
            )
        )
    return tuple(output)


@lru_cache(maxsize=16)
def source_protrusion_analysis(
    source_path: str,
    source_sha256: str,
) -> ProtrusionAnalysis:
    """Measure one source's directional extremes, cached by path and content hash.

    ``source_sha256`` never enters the computation; it is the cache key that
    makes a changed file a different observation, exactly as the observer's own
    geometry cache is keyed.
    """

    imported = cq.importers.importStep(source_path).val()
    if not isinstance(imported, cq.Shape):
        return ProtrusionAnalysis(source_sha256=source_sha256)
    extents = solid_extents(imported)
    return ProtrusionAnalysis(
        source_sha256=source_sha256,
        solids=extents,
        directions=directional_extremes(extents),
    )


def protrusion_payload(
    analysis: ProtrusionAnalysis,
    solid_reference_by_handle: dict[str, str],
) -> list[dict[str, JsonValue]]:
    """Publish the six directional entries with public refs instead of handles.

    A part whose solids all share one bounding box leads nowhere in any
    direction, and publishes nothing at all rather than six rows of zeros.
    """

    by_handle = analysis.by_handle
    payload: list[dict[str, JsonValue]] = []
    for entry in analysis.directions:
        ranked = [
            solid_reference_by_handle[handle]
            for handle in entry.ranked_by_extent
            if handle in solid_reference_by_handle
        ]
        centroid_ranked = [
            solid_reference_by_handle[handle]
            for handle in entry.ranked_by_centroid
            if handle in solid_reference_by_handle
        ]
        if not ranked or entry.lead_handle not in solid_reference_by_handle:
            continue
        leader = by_handle[entry.lead_handle]
        payload.append(
            {
                "direction": entry.direction,
                "part_limit_mm": entry.part_limit_mm,
                "farthest_by_extent_source_refs": ranked,
                "farthest_by_centroid_source_refs": centroid_ranked,
                "farthest_solid": {
                    "source_ref": solid_reference_by_handle[entry.lead_handle],
                    "lead_over_next_mm": entry.lead_over_next_mm,
                    "size_xyz_mm": list(leader.size_xyz_mm),
                    "elongation_axis": leader.elongation_axis,
                    "aspect_ratio": leader.aspect_ratio,
                },
            }
        )
    if not any(entry.lead_over_next_mm > 0.0 for entry in analysis.directions):
        return []
    return payload


def elongated_payload(
    analysis: ProtrusionAnalysis,
    solid_reference_by_handle: dict[str, str],
    *,
    limit_per_axis: int,
) -> list[dict[str, JsonValue]]:
    """Publish the most elongated solids per axis: the rods, levers, pins, handles.

    The cap is per axis, not global, and that is the whole point.  Request 22's
    coffee machine holds twenty wires 218 mm long and 4.47 mm thick, aspect
    ratio 48.8, all elongated along X.  A single global list ranked by aspect
    ratio is twenty wires deep before it reaches the 140 mm portafilter post at
    4.79 -- which is the only solid in the part elongated along Z, and the one
    the request is about.  Grouping by axis puts that fact on the first line of
    its group instead of past a cap nobody would raise far enough.
    """

    by_axis: dict[Axis, list[SolidExtent]] = {}
    for item in analysis.solids:
        if not item.elongated or item.handle not in solid_reference_by_handle:
            continue
        by_axis.setdefault(item.elongation_axis, []).append(item)
    payload: list[dict[str, JsonValue]] = []
    for axis in ("x", "y", "z"):
        members = by_axis.get(axis)
        if not members:
            continue
        members.sort(key=lambda item: (-item.aspect_ratio, item.handle))
        payload.append(
            {
                "elongation_axis": axis,
                "count": len(members),
                "solids": [
                    {
                        "source_ref": solid_reference_by_handle[item.handle],
                        "aspect_ratio": item.aspect_ratio,
                    }
                    for item in members[:limit_per_axis]
                ],
            }
        )
    return payload
