"""Scope and extent consistency for blend operations (target-free).

Measured 19 Aug 2026: of E33's 25 near-zero Diff F1 tasks, **1** is a genuine
localization error and **16** have an edit volume more than 3x or less than 1/3
of the ground truth's.  The dominant failure is applying the right *kind* of
operation at the wrong *scope* -- blending every edge instead of the one named,
chamfering all six holes instead of the two intended.  Nothing in the pipeline
notices, because ``equivalence.py`` only asks whether the geometry changed at
all, not whether it changed by a plausible amount.

This module supplies the missing quantity.  For a blend of radius ``r`` applied
along an edge of length ``L``, the volume displaced is fixed by the cross-section
the tool sweeps:

    fillet  (quarter round on a 90-degree edge)   (1 - pi/4) * r^2 * L
    chamfer (45-degree leg r on a 90-degree edge)  (1/2)      * r^2 * L

Both are exact for straight 90-degree edges and are the right order of magnitude
elsewhere, so measured-versus-declared disagreement of more than a small factor
means the executed code did something other than the blend it reported.

The check is **target-free**: it compares the candidate's own declared operation
against its own measured volume change.  It never consults the human edit.

Contract is versioned separately from ``geometric-equivalence-1.0`` and does not
alter any verdict that contract produces -- a scope violation is advisory
evidence for the repair loop and the selector, not a validity verdict.

CALIBRATION STATUS
------------------
``blend_volume_bounds`` is exact geometry and is unit-tested against the kernel.

``instruction_scope_violation`` -- bounding a candidate by the radius parsed from
the *instruction* and the source's *total* edge length -- was calibrated on the
48-request benchmark and **rejected**: only 6 requests expose a parseable blend
radius, the human ground truth sits at 0.2%-34% of the bound on 4 of those (too
loose to catch anything), and on the other 2 the human *exceeds* the bound
because the stated radius is incidental to a much larger operation ("Scale the
part 10x. Add drafts ... Add rounds R=1mm" measures 131x the blend envelope).
It is therefore NOT exported for gating; see ``solutions/CRITICAL_ISSUES.md`` A7.

``declared_scope_violation`` -- bounding a candidate by the edges the generated
code *actually blended*, which ``blend.py`` reports -- is sound by construction
and is the intended gate.  It has not yet been run against live attempts, so it
must not be quoted as a measured result until it has.

Known limitations
-----------------
- ``declared_scope_violation`` is unit-tested against the kernel to 0.1% but has
  **not** been run against live attempts. It must not be quoted as a measured
  improvement until it has (register A7).
- The instruction-derived envelope this replaced failed calibration on two
  counts: only 6 of 48 requests expose a parseable blend radius, and on 2 of
  those 6 the human ground truth exceeds the bound. Do not reintroduce gating
  on inferred intent.
- Only blend-shaped operations are covered. Draft, scale, and profile
  replacement have no scope model here.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

CONTRACT_VERSION = "scope-envelope-1.0"

# Volume displaced per unit edge length, per unit radius squared.
FILLET_COEFFICIENT = 1.0 - math.pi / 4.0   # ~0.2146
CHAMFER_COEFFICIENT = 0.5

# A real blend on imported geometry trims adjacent faces, meets neighbouring
# blends at corners, and follows curved edges, so the analytic figure is a
# centre estimate rather than a hard limit.  This factor is the allowance either
# side of it.  It is deliberately generous: the mode we are catching is
# order-of-magnitude over-application, not a 20% discrepancy.
DEFAULT_TOLERANCE_FACTOR = 4.0


def blend_volume_bounds(
    radius_mm: float,
    edge_length_mm: float,
    *,
    tolerance_factor: float = DEFAULT_TOLERANCE_FACTOR,
) -> tuple[float, float]:
    """Plausible ``|dV|`` in mm^3 for blending ``edge_length_mm`` at ``radius_mm``.

    The lower bound uses the fillet coefficient (the smaller cross-section) and
    the upper bound the chamfer coefficient (the larger), each widened by
    ``tolerance_factor``.  Returns ``(lo, hi)``.
    """

    if radius_mm <= 0.0 or edge_length_mm <= 0.0:
        raise ValueError("radius_mm and edge_length_mm must both be positive")
    if tolerance_factor < 1.0:
        raise ValueError("tolerance_factor must be >= 1.0")
    centre_lo = FILLET_COEFFICIENT * radius_mm * radius_mm * edge_length_mm
    centre_hi = CHAMFER_COEFFICIENT * radius_mm * radius_mm * edge_length_mm
    return centre_lo / tolerance_factor, centre_hi * tolerance_factor


def total_edge_length_mm(shape: Any) -> float:
    """Summed length of every edge of a CadQuery/OCC shape."""

    return float(sum(edge.Length() for edge in shape.Edges()))


def declared_scope_violation(
    *,
    radius_mm: float,
    applied_edge_lengths_mm: Iterable[float],
    measured_volume_delta_mm3: float,
    tolerance_factor: float = DEFAULT_TOLERANCE_FACTOR,
) -> dict[str, Any] | None:
    """Check a blend candidate against the edges it reports having blended.

    ``applied_edge_lengths_mm`` are the lengths of the edges the generated code
    actually blended -- ``blend.py`` returns the accepted edge set, so this is
    the candidate's own account of what it did.  ``measured_volume_delta_mm3`` is
    ``abs(candidate_volume - source_volume)`` from ``equivalence.measure_step``.

    Returns ``None`` when the measurement is consistent with the declaration, or
    a dict naming the discrepancy.  Returns ``None`` (not a violation) when the
    inputs cannot support a judgement, so an unmeasurable case is never reported
    as a failure.
    """

    lengths = [float(value) for value in applied_edge_lengths_mm if float(value) > 0.0]
    if radius_mm <= 0.0 or not lengths:
        return None
    total = sum(lengths)
    lo, hi = blend_volume_bounds(radius_mm, total, tolerance_factor=tolerance_factor)
    measured = abs(float(measured_volume_delta_mm3))
    if lo <= measured <= hi:
        return None
    over = measured > hi
    return {
        "contract": CONTRACT_VERSION,
        "kind": "over_application" if over else "under_application",
        "reason": (
            f"blending {len(lengths)} edge(s) totalling {total:.2f} mm at R={radius_mm:g} mm "
            f"displaces {lo:.4f}-{hi:.4f} mm^3, but the candidate moved {measured:.4f} mm^3"
        ),
        "radius_mm": radius_mm,
        "applied_edge_count": len(lengths),
        "applied_edge_length_mm": total,
        "expected_lo_mm3": lo,
        "expected_hi_mm3": hi,
        "measured_mm3": measured,
        "excess_factor": (measured / hi) if over and hi > 0 else None,
        "shortfall_factor": (lo / measured) if (not over and measured > 0) else None,
    }


def edge_key_lengths_mm(edge_keys: Iterable[Any]) -> list[float]:
    """Lengths carried by ``blend.py``'s edge keys, ``(cx, cy, cz, length)``.

    Keys for edges the kernel could not identify degrade to ``(id,)``; those
    carry no length and are skipped rather than counted as zero, so a partially
    unidentifiable set narrows the envelope instead of corrupting it.
    """

    lengths: list[float] = []
    for key in edge_keys:
        if isinstance(key, (tuple, list)) and len(key) >= 4:
            try:
                lengths.append(float(key[3]))
            except (TypeError, ValueError):
                continue
    return lengths


def blend_report_violation(
    report: Any,
    *,
    radius_mm: float,
    measured_volume_delta_mm3: float,
    tolerance_factor: float = DEFAULT_TOLERANCE_FACTOR,
) -> dict[str, Any] | None:
    """``declared_scope_violation`` driven straight off a ``blend.BlendReport``.

    Uses the report's ``applied_edges`` -- the edges the kernel actually accepted
    -- so a bisected partial blend is judged against what it really did, not what
    it was asked to do.
    """

    applied = report["applied_edges"] if "applied_edges" in report else []
    return declared_scope_violation(
        radius_mm=radius_mm,
        applied_edge_lengths_mm=edge_key_lengths_mm(applied),
        measured_volume_delta_mm3=measured_volume_delta_mm3,
        tolerance_factor=tolerance_factor,
    )


def feedback_text(violation: dict[str, Any]) -> str:
    """Repair-loop message for a scope violation."""

    if violation["kind"] == "over_application":
        return (
            f"Scope check failed: {violation['reason']}. The volume moved is "
            f"{violation['excess_factor']:.1f}x more than blending those edges can "
            "account for, so the code changed geometry beyond the blend it reported. "
            "Re-read which entities the request names and operate only on those."
        )
    return (
        f"Scope check failed: {violation['reason']}. The volume moved is far less "
        "than blending those edges would displace, so the operation did not take on "
        "the edges reported. Print the edges selected and confirm each accepted the blend."
    )
