"""Target-free online candidate selection (proposal §4.7).

Until now the pipeline accepted the first candidate that cleared the geometric
gate. The proposal instead requires several candidates to be scored on evidence
that never touches ground truth, then compared lexicographically:

    1. hard generic validity
    2. blocking intended-change completion
    3. protected-entity / relation preservation
    4. semantic instruction compliance
    5. lower unexplained change
    6. lower code complexity and cost

This module implements that ordering with the evidence we can actually compute.
Two positions are unfilled and say so rather than pretending: there is no
validated request-assertion executor for arbitrary requests, and no calibrated
critic, so slots 2 and 4 fall back to the intended-change gate alone.

The discriminating signal in slot 3 is *containment*: what fraction of the
geometry a candidate changed lies inside the region localization resolved for
the request. That is not an arbitrary heuristic -- measured over 41 scored
Dev-33 tasks, candidates whose edit matched the resolved target scored a mean
Diff F1 of 0.2302 against 0.0710 for those that did not, a 3.2x separation. It
is the only online quantity we have found that predicts quality, and it uses
only the request, the source and the candidate.

Known limitations
-----------------
- Containment measures agreement with the region *localisation resolved*, not
  correctness. Localisation is right about 63% of the time, so on the remainder
  this confidently promotes a well-executed wrong edit (register C13).
- It separated candidates in only 13 of 29 pools: 7 tied at 1.00 and 4 sat at
  0.00 where every candidate had missed the target. Unanimous 0.00 is evidence
  the localiser is wrong, and is not yet used as such.
- Slots 2 and 4 of the §4.7 vector cannot be filled: no validated per-request
  assertion executor and no calibrated critic exist. Both collapse into the
  intended-change gate (register C14).
"""

from __future__ import annotations

import math
from typing import Any

# Measured on Dev-33: see solutions/experiments/reports/e37_locate/.
CONTAINMENT_PREDICTIVE_RATIO = 3.2


def score_candidate(
    *,
    verdict: dict[str, Any],
    region: dict[str, Any] | None,
    target: dict[str, Any] | None,
    attempts_used: int,
    tokens: int,
) -> dict[str, Any]:
    """Compute the target-free selection vector for one candidate.

    Every field is derived from the request, the source model and the candidate.
    Nothing here may consult the human edit (proposal P9).
    """

    generic_valid = verdict.get("verdict") == "valid_changed"
    evidence = verdict.get("evidence") or {}

    contained = None
    unexplained = None
    if generic_valid and region and region.get("located") and target and target.get("center_mm"):
        try:
            centre = [float(v) for v in target["center_mm"]]
            radius = float(target.get("radius_mm") or 0.0)
        except (TypeError, ValueError):
            centre, radius = None, 0.0
        points = region.get("points") or []
        if centre is not None and radius > 0 and points:
            # Scored against the resolved radius itself.  A 2x margin made every
            # candidate score 1.00 and the vector stopped discriminating.
            allowed = radius
            inside = sum(1 for point in points if math.dist(point, centre) <= allowed)
            contained = inside / len(points)
            unexplained = 1.0 - contained

    # Unexplained change is penalised only once an intended change exists, so a
    # candidate cannot win by doing almost nothing (proposal §4.6).
    return {
        "generic_valid": bool(generic_valid),
        "intended_change": bool(generic_valid),
        "containment": contained,
        "unexplained_change": unexplained,
        "volume_ratio": evidence.get("volume_ratio"),
        "attempts_used": attempts_used,
        "tokens": tokens,
    }


def _containment_rank(score: dict[str, Any]) -> float:
    """Higher is better; unmeasurable containment sorts between good and bad.

    Abstention must not be rewarded over measured success nor punished below
    measured failure, so an unknown lands mid-scale rather than at either end.
    """

    value = score.get("containment")
    return 0.5 if value is None else float(value)


def select(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Choose one candidate lexicographically.  Returns (winner, ranked).

    ``candidates`` are dicts carrying at least ``score`` (from
    ``score_candidate``) and whatever payload the caller needs back.
    """

    eligible = [c for c in candidates if c["score"]["generic_valid"]]
    if not eligible:
        return None, candidates

    ranked = sorted(
        eligible,
        key=lambda c: (
            -1.0 if c["score"]["intended_change"] else 0.0,   # 2: intended change
            -_containment_rank(c["score"]),                    # 3+5: on target, less collateral
            c["score"]["attempts_used"],                       # 6: simpler derivation
            c["score"]["tokens"],                              # 6: cheaper
        ),
    )
    return ranked[0], ranked


def selection_reason(winner: dict[str, Any], ranked: list[dict[str, Any]]) -> str:
    """Explain the choice in terms of the vector, for the manifest."""

    if len(ranked) == 1:
        return "only candidate clearing the generic gate"
    containment = winner["score"].get("containment")
    if containment is None:
        return (
            f"tie on containment (unmeasurable) among {len(ranked)} candidates; "
            f"chose the one needing fewest attempts ({winner['score']['attempts_used']})"
        )
    runner_up = ranked[1]["score"].get("containment")
    if runner_up is None:
        return f"containment {containment:.2f} measured against unmeasurable alternative"
    return (
        f"highest containment {containment:.2f} vs {runner_up:.2f} runner-up "
        f"across {len(ranked)} eligible candidates"
    )


# Consensus selection -------------------------------------------------------
# Measured on E40's candidate pools (solutions/experiments/reports/consensus/):
# picking the medoid of the candidates' changed-region centroids improved Diff F1
# from 0.0421 to 0.0745 on the 15 pools where candidates genuinely disagreed
# (>5 mm apart), and slightly *hurt* on pools where all candidates landed within
# a millimetre of each other -- there the choice is arbitrary and a bimodal
# metric turns an arbitrary choice into a coin flip.  Hence the threshold: vote
# only when there is something to vote about.
CONSENSUS_SPREAD_MM = 5.0


def consensus_spread(regions: list[dict[str, Any]]) -> float:
    """Mean pairwise distance between candidates' changed-region centroids."""

    pts = [r["centroid_mm"] for r in regions if r and r.get("located")]
    if len(pts) < 2:
        return 0.0
    dists = [math.dist(a, b) for i, a in enumerate(pts) for b in pts[i + 1:]]
    return sum(dists) / len(dists) if dists else 0.0


def select_by_consensus(
    candidates: list[dict[str, Any]], regions: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str]:
    """Pick the candidate nearest the others: independent agreement as evidence.

    Uses no ground truth and no localiser.  When several independent generations
    change the same region, that agreement is evidence about which feature the
    request meant; when they scatter, the metric's bimodality means the choice
    matters most.  Returns (winner, reason); winner is None when nothing is
    eligible, and the caller falls back to its own ordering when the pool agrees
    too closely for a vote to carry information.
    """

    eligible = [
        (c, r) for c, r in zip(candidates, regions)
        if c["score"]["generic_valid"] and r and r.get("located")
    ]
    if not eligible:
        return None, "no candidate with a locatable change"
    if len(eligible) == 1:
        return eligible[0][0], "only one locatable candidate"

    spread = consensus_spread([r for _, r in eligible])
    if spread < CONSENSUS_SPREAD_MM:
        return None, f"candidates agree to {spread:.2f} mm - no disagreement to arbitrate"

    centres = [r["centroid_mm"] for _, r in eligible]
    totals = [sum(math.dist(a, b) for b in centres) for a in centres]
    index = min(range(len(centres)), key=lambda i: totals[i])
    return (
        eligible[index][0],
        f"medoid of {len(eligible)} candidates spread {spread:.1f} mm apart",
    )
