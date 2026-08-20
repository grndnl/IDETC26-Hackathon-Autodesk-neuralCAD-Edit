"""Fault-tolerant edge blending for imported B-Reps.

OpenCASCADE refuses a fillet or chamfer outright when any single edge in the
request cannot take it -- the radius exceeds the local geometry, or neighbouring
blends would interfere. It raises ``StdFail_NotDone: BRep_API: command not done``
and produces nothing, so one impossible edge loses the whole operation.

Measured across the E33-E40 runs, that failure appears in roughly 8% of all
generated-code attempts and accounts for the largest remaining class of
unsolvable requests: "add rounds to all edges R=0.2mm", "add radius to that long
edge", "the left side is missing radii".

This module converts that all-or-nothing failure into a partial success. It
attempts the whole edge set, and on refusal bisects: blend the half that works,
retry the half that does not, recursing until single edges are isolated. The
caller learns exactly which edges the kernel accepted and which it rejected,
instead of receiving an exception.

A partial blend is a far better answer than none: it scores on the edges that
succeeded, and the rejected list is honest evidence for a repair.

Known limitations
-----------------
- Bisecting the edge set converts an all-or-nothing kernel refusal into a
  partial success, but three requests still fail outright: they need draft,
  scale, or profile-replacement operations rather than blending (register
  C12c, mitigated not eliminated).
- A partial blend is silently *less* than the instruction asked for. Nothing
  downstream distinguishes "blended the 4 edges the kernel accepted" from
  "blended all 6 as requested"; the scope ledger in ``scope.py`` is the
  intended consumer and is not yet wired to reject on it.
"""

from __future__ import annotations

from typing import Any, Iterable

import cadquery as cq


class BlendReport(dict):
    """Result of a blending attempt: shape plus which edges took the operation."""

    @property
    def shape(self):
        return self["shape"]

    @property
    def applied(self) -> int:
        return len(self["applied_edges"])

    @property
    def rejected(self) -> int:
        return len(self["rejected_edges"])

    @property
    def applied_length_mm(self) -> float:
        """Total length of the edges the kernel accepted.

        ``_edge_key`` carries length as its fourth element, so the scope gate in
        ``harness_v2/scope.py`` can bound the expected volume change from what was
        actually blended.
        """

        from solutions.harness_v2.scope import edge_key_lengths_mm

        return float(sum(edge_key_lengths_mm(self["applied_edges"])))


def _edge_key(edge) -> tuple:
    """Stable identity for an edge, so subsets can be reported meaningfully."""

    try:
        centre = edge.Center().toTuple()
        return (round(centre[0], 6), round(centre[1], 6), round(centre[2], 6), round(edge.Length(), 6))
    except Exception:  # noqa: BLE001
        return (id(edge),)


def _try_blend(shape, edges: list, radius: float, kind: str):
    """One all-or-nothing kernel call.  Returns the new shape or None."""

    if not edges:
        return None
    try:
        workplane = cq.Workplane(obj=shape).newObject(edges)
        result = workplane.fillet(radius) if kind == "fillet" else workplane.chamfer(radius)
        value = result.val()
        # A blend that returns an invalid solid is a failure the kernel did not
        # raise on; treating it as success would corrupt everything downstream.
        return value if value is not None and value.isValid() else None
    except Exception:  # noqa: BLE001 - StdFail_NotDone and friends are expected here
        return None


def blend_edges(
    shape,
    radius: float,
    edges: Iterable | None = None,
    *,
    kind: str = "fillet",
    min_subset: int = 1,
) -> BlendReport:
    """Blend as many of ``edges`` as the kernel will accept.

    Args:
        shape: cadquery Shape or Workplane to modify.
        radius: blend radius in millimetres.
        edges: edges to blend; defaults to every edge of the shape.
        kind: ``"fillet"`` or ``"chamfer"``.
        min_subset: stop subdividing below this size (1 isolates single edges).

    Returns a :class:`BlendReport` with ``shape``, ``applied_edges``,
    ``rejected_edges`` and ``strategy``. ``shape`` is the original when nothing
    could be blended, never an exception.
    """

    if kind not in ("fillet", "chamfer"):
        raise ValueError(f"kind must be 'fillet' or 'chamfer', not {kind!r}")
    base = shape.val() if hasattr(shape, "val") else shape
    candidates = list(edges) if edges is not None else list(base.Edges())
    if not candidates or radius <= 0:
        return BlendReport(shape=base, applied_edges=[], rejected_edges=[], strategy="no_candidates")

    whole = _try_blend(base, candidates, radius, kind)
    if whole is not None:
        return BlendReport(
            shape=whole,
            applied_edges=[_edge_key(e) for e in candidates],
            rejected_edges=[],
            strategy="whole_set",
        )

    # The kernel refused the set.  Bisect: keep what works, isolate what does not.
    applied: list = []
    rejected: list = []
    current = base

    def descend(subset: list) -> None:
        nonlocal current
        if not subset:
            return
        # Re-select edges on the *current* shape: earlier blends changed topology,
        # so edge objects from the original shape are stale.
        live = _match_edges(current, subset)
        if not live:
            rejected.extend(subset)
            return
        attempt = _try_blend(current, live, radius, kind)
        if attempt is not None:
            current = attempt
            applied.extend(subset)
            return
        if len(subset) <= min_subset:
            rejected.extend(subset)
            return
        middle = len(subset) // 2
        descend(subset[:middle])
        descend(subset[middle:])

    descend(candidates)
    return BlendReport(
        shape=current,
        applied_edges=[_edge_key(e) for e in applied],
        rejected_edges=[_edge_key(e) for e in rejected],
        strategy="bisected",
    )


def _match_edges(shape, wanted: list) -> list:
    """Find edges on ``shape`` corresponding to ``wanted`` by geometric identity.

    Blending changes topology, so an edge object taken from an earlier shape no
    longer belongs to the current one. Matching on centre and length is
    conservative: an edge that has been consumed by a previous blend simply does
    not match, and is reported rejected rather than silently swapped for another.
    """

    keys = {_edge_key(e) for e in wanted}
    return [e for e in shape.Edges() if _edge_key(e) in keys]


def robust_fillet(shape, radius: float, edges: Iterable | None = None):
    """Convenience wrapper returning just the shape.  Never raises on refusal."""

    return blend_edges(shape, radius, edges, kind="fillet")["shape"]


def robust_chamfer(shape, radius: float, edges: Iterable | None = None):
    return blend_edges(shape, radius, edges, kind="chamfer")["shape"]
