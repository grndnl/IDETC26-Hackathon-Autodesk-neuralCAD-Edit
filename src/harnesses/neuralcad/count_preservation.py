"""Reject a candidate that silently changed how many times a feature repeats.

A human reviewer stated the invariant directly: *if the number of the teeth is
not the same as the source, we should reject and fix - such a number should be
consistent across the edits.*  Generalised: **if the source carries a periodic
feature family of order N and the request does not ask for a different count,
then a candidate whose corresponding family has order != N is wrong.**

The conditional half is load-bearing.  Several requests in the public set exist
precisely to change a count - "add third rotor blade", "bearing plus seven
radial copies", "amount of patterns can be chosen by editor" - and an
unconditional predicate would destroy every one of them.  So this module fails
**open** twice over:

* it declines entirely whenever the instruction shows any sign of being about
  quantity - a numeral, a number word, an instance-creating or instance-removing
  verb, or a delegation of the count to the editor; and
* it declines per axis whenever the candidate shows no measurable pattern on an
  axis the source had one on, because a detector that cannot see the candidate's
  teeth has not proved they changed.

A missed bad candidate costs one request.  A false rejection of a good candidate
costs a request that was already working, so every ambiguity resolves toward
silence.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .models import CheckIssue, PeriodicFamily, SceneSnapshot, Vector3
from .periodicity import MIN_ROTATIONAL_ORDER

COUNT_MISMATCH_CODE = "periodic_count_changed"
"""Issue code emitted when a candidate's repetition order left the source's."""

RING_RADIUS_MATCH_FRACTION = 0.25
"""How far a candidate ring may move radially and still be the same family.

An edit that reshapes a repeated feature moves its instances a little: the
sprocket ground truth pulls the tooth tips in by 1.6% of the ring radius.  A
quarter of the radius is far wider than any such reshaping and far narrower than
the separation between two distinct concentric rings on the parts examined, so
the match is decided by which ring, not by how much it moved.
"""

_COUNT_INTENT = re.compile(
    r"""
      \d
    | \b(?:
        one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|
        first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|
        once|twice|thrice|dozen|single|double|triple|quadruple
      )\b
    | \b(?:
        add|adds|added|adding|insert|inserts|inserted|inserting|
        remove|removes|removed|removing|delete|deletes|deleted|deleting|
        duplicate|duplicates|duplicated|duplicating|
        copy|copies|copied|copying|clone|clones|cloned|cloning|
        multiply|multiplies|multiplied|multiplying|
        repeat|repeats|repeated|repeating|
        pattern|patterns|patterned|array|arrays|
        cut|cuts|drill|drills|drilled|drilling|punch|punches
      )\b
    | \b(?:
        amount|amounts|number|numbers|count|counts|quantity|quantities|
        more|fewer|less|extra|additional|another|other|
        several|many|multiple|each|every|all|both|pair|pairs|times|per
      )\b
    | \b(?:choose|chooses|chosen|choice|editor|any|optional|preferred)\b
    """,
    re.VERBOSE | re.IGNORECASE,
)
"""Cues that an instruction may be about how many instances exist.

Deliberately over-inclusive.  Matching one of these does not mean the request
changes a count; it means this module cannot prove it does not, which is enough
to stand down.
"""


def count_change_intent(instruction: str) -> bool:
    """Return whether the instruction may be asking about instance counts."""

    return bool(_COUNT_INTENT.search(instruction))


def count_preservation_issues(
    source: SceneSnapshot,
    candidate: SceneSnapshot,
    instruction: str,
) -> tuple[CheckIssue, ...]:
    """Return one issue per rotational family whose order the candidate moved."""

    return count_preservation_issues_for_families(
        source.periodic_families,
        candidate.periodic_families,
        instruction,
    )


def count_preservation_issues_for_families(
    source_families: Sequence[PeriodicFamily],
    candidate_families: Sequence[PeriodicFamily],
    instruction: str,
) -> tuple[CheckIssue, ...]:
    """Compare two published family sets under the request's count intent.

    Empty whenever the instruction may concern counts, whenever the source has
    no published pattern, or whenever the candidate has no pattern on the same
    axis - all of which are cases where silence is the only defensible answer.
    """

    if count_change_intent(instruction):
        return ()
    source_rings = _rings(source_families)
    if not source_rings:
        return ()
    candidate_rings = _rings(candidate_families)
    if not candidate_rings:
        return ()
    issues: list[CheckIssue] = []
    for ring in source_rings:
        match = _matching_ring(ring, candidate_rings)
        if match is None or match.order == ring.order:
            continue
        issues.append(
            CheckIssue(
                code=COUNT_MISMATCH_CODE,
                message=(
                    f"The source repeats a feature {ring.order} times about axis "
                    f"{_format_vector(ring.axis_direction_xyz)} at ring radius "
                    f"{ring.ring_radius_mm:.3f} mm; the candidate repeats it "
                    f"{match.order} times. The instruction does not ask for a "
                    "different count, so the count must be preserved."
                ),
            )
        )
    return tuple(issues)


def _rings(families: Sequence[PeriodicFamily]) -> tuple[PeriodicFamily, ...]:
    return tuple(
        family
        for family in families
        if family.kind == "rotational"
        and family.ring_radius_mm is not None
        and family.order >= MIN_ROTATIONAL_ORDER
    )


def _matching_ring(
    ring: PeriodicFamily,
    candidates: Sequence[PeriodicFamily],
) -> PeriodicFamily | None:
    """Return the candidate ring on the same axis and radius, if there is one."""

    reference = ring.ring_radius_mm
    assert reference is not None
    best: PeriodicFamily | None = None
    best_distance = float("inf")
    for other in candidates:
        radius = other.ring_radius_mm
        assert radius is not None
        if abs(_dot(ring.axis_direction_xyz, other.axis_direction_xyz)) < 0.999:
            continue
        distance = abs(radius - reference)
        if distance > reference * RING_RADIUS_MATCH_FRACTION:
            continue
        if distance < best_distance or (
            distance == best_distance and best is not None and other.order > best.order
        ):
            best_distance = distance
            best = other
    return best


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _format_vector(vector: Vector3) -> str:
    return "(" + ", ".join(f"{value:.4f}" for value in vector) + ")"
