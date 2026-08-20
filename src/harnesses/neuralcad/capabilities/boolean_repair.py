"""Bounded repairs and measured refusal evidence for the boolean capability.

Two exact-arithmetic accidents make a boolean that is geometrically right come
back wrong, and both have a bounded answer.  A tool that lands exactly on a
support plane shares a surface with its host instead of crossing it, so the fuse
returns two bodies; embedding it by one recorded micron crosses the plane.  A cut
that reaches exactly to a lateral wall severs its host into two, so keeping a
one-micron lip on the walls the cut was not aimed at holds the host together.
Each repair reports the micron it moved, and the caller records that number in
the step's applied parameters.

When no bounded repair applies the refusal still stands - a tool that does not
reach its target is a real defect, not a tolerance question - but it carries the
measurement that produced it, so the reader can tell a tangency artefact apart
from a tool aimed at the wrong solid.  The second is what request 2 turned out to
be: eight caps planned onto four pins, and the second cap fused against a pin
42.85 mm away because the handle it named had been renumbered underneath it.
"""

from __future__ import annotations

import math

import cadquery as cq

#: How far a tangent tool is pushed across the plane it merely touches.
EMBED_MM = 0.001

#: How much lateral wall a severing cut leaves behind on the axes it was not
#: aimed at, so its host survives as one body.
LIP_MM = 0.001

_COINCIDENT_TOLERANCE_MM = 1e-7

Vector3 = tuple[float, float, float]


def embedded_tangent_box(
    target: cq.Shape,
    minimum: Vector3,
    size: Vector3,
) -> tuple[cq.Shape, float] | None:
    """Push a box across every support plane of ``target`` it exactly touches.

    Returns ``None`` when the box touches nothing, which is the signal that the
    fuse failed for some reason other than tangency and must not be retried.
    """

    low = list(minimum)
    span = list(size)
    box = target.BoundingBox()
    target_min = (box.xmin, box.ymin, box.zmin)
    target_max = (box.xmax, box.ymax, box.zmax)
    changed = False
    for axis in range(3):
        tool_min = low[axis]
        tool_max = tool_min + span[axis]
        if math.isclose(tool_min, target_max[axis], abs_tol=_COINCIDENT_TOLERANCE_MM):
            low[axis] -= EMBED_MM
            span[axis] += EMBED_MM
            changed = True
        elif math.isclose(tool_max, target_min[axis], abs_tol=_COINCIDENT_TOLERANCE_MM):
            span[axis] += EMBED_MM
            changed = True
    if not changed:
        return None
    return (
        cq.Solid.makeBox(span[0], span[1], span[2], cq.Vector(low[0], low[1], low[2])),
        EMBED_MM,
    )


def shrunken_tangent_cut_box(
    minimum: Vector3,
    size: Vector3,
) -> tuple[cq.Shape, float]:
    """Keep a one-micron lateral lip so an exact box cut cannot sever its host."""

    low = list(minimum)
    span = list(size)
    depth_axis = min(range(3), key=span.__getitem__)
    for axis in range(3):
        if axis == depth_axis or span[axis] <= 2.0 * LIP_MM:
            continue
        low[axis] += LIP_MM
        span[axis] -= 2.0 * LIP_MM
    return (
        cq.Solid.makeBox(span[0], span[1], span[2], cq.Vector(low[0], low[1], low[2])),
        LIP_MM,
    )


def disconnected_fuse_reason(
    target: cq.Shape,
    tools: list[cq.Shape],
    edited: cq.Shape,
) -> str:
    """Say why a fuse left more than one body, in numbers the reader can check."""

    solids = len(edited.Solids())
    shared = _shared_volume_mm3(target, tools)
    gap = _bounding_box_gap_mm(target, tools)
    if gap > 0.0:
        placement = (
            f"nearest tool is {gap:.4f} mm clear of the target bounding box, "
            "so the fuse produced a detached body"
        )
    elif shared is not None and shared <= 0.0:
        placement = (
            "tool meets the target only on a shared surface and encloses no "
            "volume of it"
        )
    elif shared is None:
        placement = "shared volume could not be measured"
    else:
        placement = f"tool shares {shared:.6f} mm3 with the target"
    return (
        "Boolean add did not connect the declared tool to its target: "
        f"the fuse returned {solids} solids and the {placement}."
    )


def _shared_volume_mm3(target: cq.Shape, tools: list[cq.Shape]) -> float | None:
    total = 0.0
    for tool in tools:
        try:
            common = target.intersect(tool)
        except Exception:  # noqa: BLE001 - a failed probe is missing evidence
            return None
        if not common.Solids():
            continue
        total += float(common.Volume())
    return total


def _bounding_box_gap_mm(target: cq.Shape, tools: list[cq.Shape]) -> float:
    if not tools:
        return 0.0
    return min(_pair_gap_mm(target, tool) for tool in tools)


def _pair_gap_mm(left: cq.Shape, right: cq.Shape) -> float:
    first = left.BoundingBox()
    second = right.BoundingBox()
    separations = (
        max(first.xmin - second.xmax, second.xmin - first.xmax),
        max(first.ymin - second.ymax, second.ymin - first.ymax),
        max(first.zmin - second.zmax, second.zmin - first.zmax),
    )
    return max(0.0, max(separations))
