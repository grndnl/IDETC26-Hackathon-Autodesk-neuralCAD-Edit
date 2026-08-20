"""Resolve *how many* and *which* entities an instruction names (target-free).

Measured 19 Aug 2026 (E42): of E33's 25 near-zero Diff F1 tasks, **1** is a
genuine localization error and **16** move a volume more than 3x or less than 1/3
of the ground truth's.  The pipeline aims well enough; it operates on the wrong
*number* of entities.  E17 is the archetype -- told to "chamfer the hole edges",
it chamfered all six detected cylinders instead of the two intended, and scored
0.6496 instead of ~1.0.

The failing blend requests share a grammatical shape.  None of them gives a
coordinate; every one gives a **quantifier** and often a **superlative**:

    "Remove the largest radius that is all around the part"
    "Add chamfer to main/biggest cylindrical section"
    "One of the long edges of the blade does not have a radius"
    "Add rounds to all edges of the part. R=0,2mm"
    "Insert screws to both holes"

These are resolvable from the entity inventory ``observer.inspect_step`` already
produces -- each face carries ``area_mm2`` and each edge ``length_mm``, with
``radius_mm`` on circular entities -- without any model call and without ground
truth.  This module turns the phrase into (a) an explicit expected count and
(b) a ranked entity subset, so the generated code can be told which entities to
touch and the result can be checked against how many it actually touched.

``plurality_violation`` is the gate that pairs with ``scope.py``'s volume
envelope: that one asks whether the volume moved matches the edges blended, this
one asks whether the edges blended match the entities requested.

STATUS
------
Pure geometry and grammar, unit-tested offline, and exercised against all 48 real
requests with real ``inspect_step`` observations.

**MEASURED AND REJECTED — do not wire this into the generation path.**

Coverage is good: 31 of 48 requests resolve, 15 of 16 blend tasks. Accuracy is not.
Measured against ground truth in ``solutions/experiments/e43_resolver_accuracy.py``
by intersecting the resolved entities with the region the human edit actually
changed:

    top-1 accuracy      21.4%
    mean precision      0.1926
    random baseline     0.1639   (same inventory, same tasks)
    lift over chance    1.18x

``all`` sits at 1.04x by construction -- selecting every entity cannot beat chance.
``singular`` reaches 1.50x, ``exactly_n`` 1.16x. E36's dedicated localization call
reached 63% top-1 on its own target set and still did not convert into better edits
(E37, CI [-0.043, +0.151]); 21.4% has no path to mattering.

The module is exact where a request is a true superlative reference to an existing
entity -- *"Remove the largest radius that is all around the part"* scores precision
1.00 against a 0.46 baseline, *"One of the long edges of the blade"* 1.00 against
0.05 -- but that is 2 clean hits in 28 scored requests. Ranking by raw area, length
or radius does not capture what "largest" or "main" mean to an engineer.

Retained as a measured negative: the grammar and the plurality gate are correct and
tested, and are reusable if a better entity ranking ever exists. See
``solutions/CRITICAL_ISSUES.md`` A8 for the record, B13 for why 34 passing tests
proved nothing about the real benchmark, and A5/A6 for what promoting an unmeasured
mechanism costs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

CONTRACT_VERSION = "entity-scope-1.0"

# --- grammar ---------------------------------------------------------------
# Ordered: the first match wins, so "all" must be tested before the bare
# singular article.  Each pattern maps to (quantifier, expected_count).
_QUANTIFIERS: tuple[tuple[str, str, str, int | None], ...] = (
    # "all around" describes the extent of ONE feature ("the largest radius that
    # is all around the part"), not a quantifier over many, so it is excluded here.
    (r"\ball\b(?!\s+around\b)|\bevery\b|\beach\b", "explicit_all", "all", None),
    (r"\bboth\b|\btwo\b|\bpair\s+of\b", "count", "exactly_n", 2),
    (r"\bthree\b", "count", "exactly_n", 3),
    (r"\bfour\b", "count", "exactly_n", 4),
    (r"\bone\s+of\b|\ba\s+single\b", "one_of", "singular", 1),
    (r"\bthe\b|\bthat\b|\bthis\b", "definite_article", "singular", 1),
)

# A definite article in front of a PLURAL noun covers the whole kind: "chamfer
# the hole edges" means every hole edge, not one of them. Distinguishing this
# from "the long edge" is exactly the E17 over-selection failure, inverted.
_PLURAL_NOUNS = (
    r"\bedges\b|\bfaces\b|\bsurfaces\b|\bholes\b|\bbores\b|\bcorners\b"
    r"|\bsections\b|\bwalls\b|\bsides\b|\bfillets\b|\brounds\b|\bchamfers\b"
    r"|\bradii\b|\bcylinders\b|\bpockets\b|\brims\b"
)

# (pattern, direction, measure_hint). "largest"/"main" rank descending,
# "smallest" ascending. The hint matters because the adjective describes the
# TARGET while a radius in the same sentence is usually the OPERATION parameter:
# in "one of the long edges ... add radius R=0.635" the entity is ranked by
# length, and the 0.635 is what to apply, not what to search for.
_SUPERLATIVES: tuple[tuple[str, str, str | None], ...] = (
    (r"\blongest\b|\blong\b|\bshortest\b", "max", "length_mm"),
    (r"\blargest\b|\bbiggest\b|\bmain\b|\bprimary\b|\bmajor\b|\bwidest\b|\bthickest\b", "max", None),
    (r"\bsmallest\b|\bminor\b|\bnarrowest\b|\bthinnest\b", "min", None),
)

# Which inventory list the phrase is about, and what to rank it by.
_EDGE_WORDS = r"\bedge\b|\bedges\b|\bcorner\b|\bcorners\b|\brim\b"
# A hole *is* a cylindrical face, so the hole nouns classify as faces. Edge words
# still win when both appear ("the hole edges" is an edge set on those holes).
_FACE_WORDS = (
    r"\bface\b|\bfaces\b|\bsurface\b|\bsurfaces\b|\bsection\b|\bwall\b|\bside\b"
    r"|\bhole\b|\bholes\b|\bbore\b|\bbores\b|\bcylinder\b|\bcylindrical\b|\bpocket\b"
    # An existing fillet or chamfer is itself a face, so these nouns name faces
    # when no edge word is present ("remove the largest radius all around").
    r"|\bfillet\b|\bfillets\b|\bround\b|\brounds\b|\bchamfer\b|\bchamfers\b"
    r"|\bradius\b|\bradii\b"
)
_ROUND_WORDS = r"\bhole\b|\bholes\b|\bbore\b|\bcylindrical\b|\bcylinder\b|\bradius\b|\bround\b|\bcircular\b"


@dataclass(frozen=True)
class ScopeResolution:
    """What the instruction asks for, and which entities satisfy it."""

    quantifier: str                 # "all" | "exactly_n" | "singular" | "unresolved"
    expected_count: int | None      # None means "all of them"
    entity_kind: str                # "edge" | "face" | "unresolved"
    superlative: str | None         # "max" | "min" | None
    measure: str | None             # the inventory key ranked on
    entity_ids: tuple[str, ...]
    candidate_pool: int
    reason: str

    @property
    def resolved(self) -> bool:
        return self.entity_kind != "unresolved" and bool(self.entity_ids)

    def payload(self) -> dict[str, Any]:
        return {
            "contract": CONTRACT_VERSION,
            "quantifier": self.quantifier,
            "expected_count": self.expected_count,
            "entity_kind": self.entity_kind,
            "superlative": self.superlative,
            "measure": self.measure,
            "entity_ids": list(self.entity_ids),
            "candidate_pool": self.candidate_pool,
            "reason": self.reason,
        }


# Requests are multi-clause, and quantifiers leak between clauses. Measured on
# the real 48: "Remove the largest radius that is all around the part ... That
# means in cross section ALL radiuses will be the same" resolved to *all* faces,
# because the explanatory second sentence carries a bare "all". And "IF EDGE with
# bigger radius is considered as top, add supporting structure to the bottom"
# resolved over every edge, because a subordinate clause defining the reference
# frame was read as the target. Resolution is therefore scoped to the primary
# imperative clause.
_OPERATION_VERBS = (
    r"\badd\b|\bremove\b|\bcreate\b|\bcut\b|\bchamfer\b|\bfillet\b|\bround\b"
    r"|\bmake\b|\bchange\b|\breplace\b|\binsert\b|\bextend\b|\benlarge\b"
    r"|\breduce\b|\bscale\b|\bmirror\b|\bconvert\b|\bdesign\b|\bprolong\b"
    r"|\bdelete\b|\bincrease\b|\bdecrease\b|\bapply\b"
)
# A leading conditional or temporal clause sets context, not the target.
_LEADING_SUBORDINATE = re.compile(
    r"^\s*(?:if|when|whenever|since|because|although|though|assuming|given|considering)\b[^,.]*,\s*",
    re.IGNORECASE,
)
# Trailing sentences that restate the intent rather than name a target. These are
# what leaked a bare "all" into "Remove the largest radius ... That means in cross
# section all radiuses will be the same."
_EXPLANATORY = re.compile(
    r"^(?:that\s+means|this\s+(?:will|should|would|allows?|creates?|gives?|makes?)"
    r"|it\s+(?:will|should)|which\s+will|the\s+result|so\s+that)\b",
    re.IGNORECASE,
)


def operative_text(instruction: str) -> str:
    """The instruction with context and explanatory clauses removed.

    Subtractive rather than selective: a target is often named in one sentence
    and the operation given in the next ("One of the long edges does not have a
    radius. Add radius R=0,635"), so picking only the clause containing the verb
    loses the target. Instead we drop the two clause types measured to contaminate
    the resolution, and keep everything else.
    """

    text = (instruction or "").strip()
    if not text:
        return text
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text):
        if not sentence.strip():
            continue
        stripped = _LEADING_SUBORDINATE.sub("", sentence).strip()
        if not stripped or _EXPLANATORY.match(stripped):
            continue
        kept.append(stripped)
    return " ".join(kept) if kept else text


def _entity_records(observation: Any, kind: str) -> list[dict[str, Any]]:
    """Pull the face or edge inventory out of whatever the observer handed us.

    ``observer.inspect_step`` returns a ``GeometryReport`` **dataclass** exposing
    ``.faces`` / ``.edges``, while cached audit payloads and test fixtures are
    plain dicts, sometimes nested under ``"entities"``. Accepting all three is the
    difference between a resolver that works in tests and one that works on the
    benchmark -- an earlier version only handled the dict form and silently
    resolved 0 of 48 real requests.
    """

    if observation is None:
        return []
    field = "faces" if kind == "face" else "edges"
    raw: Any = None
    if isinstance(observation, dict):
        nested = observation.get("entities")
        container = nested if isinstance(nested, dict) else observation
        # ``compact_prompt_report`` -- the projection actually sent to the model
        # -- names these ``ranked_faces`` / ``ranked_edges``. Accepting only the
        # bare names is the B13 gap in a narrower form: the shapes someone
        # enumerated, not the shape the pipeline produces at this boundary.
        raw = container.get(field)
        if raw is None:
            raw = container.get(f"ranked_{field}")
    else:
        raw = getattr(observation, field, None)
        if raw is None:
            payload = getattr(observation, "audit_payload", None)
            if callable(payload):
                try:
                    raw = (payload() or {}).get(field)
                except Exception:  # noqa: BLE001 - a broken payload is just absent
                    raw = None
    if not isinstance(raw, list):
        return []
    return [r for r in raw if isinstance(r, dict) and r.get("id")]


def _first_match(patterns: Iterable[tuple[str, ...]], text: str):
    for entry in patterns:
        if re.search(entry[0], text):
            return entry
    return None


def _classify_kind(text: str) -> tuple[str, bool]:
    """(entity_kind, wants_round). Edge words win: a blend acts on edges."""

    edge = re.search(_EDGE_WORDS, text) is not None
    face = re.search(_FACE_WORDS, text) is not None
    wants_round = re.search(_ROUND_WORDS, text) is not None
    if edge:
        return "edge", wants_round
    if face:
        return "face", wants_round
    return "unresolved", wants_round


def _measure_for(kind: str, wants_round: bool, records: Sequence[dict[str, Any]]) -> str | None:
    """Rank circular entities by radius when the phrase is about roundness.

    Falls back to the entity's extent measure, and to nothing when the inventory
    does not carry it -- an unrankable pool must not be silently ordered by
    dictionary insertion.
    """

    if wants_round and any("radius_mm" in r or "radius" in r for r in records):
        return "radius_mm" if any("radius_mm" in r for r in records) else "radius"
    key = "length_mm" if kind == "edge" else "area_mm2"
    return key if any(key in r for r in records) else None


def _value(record: dict[str, Any], measure: str) -> float | None:
    raw = record.get(measure)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def resolve_scope(
    instruction: str,
    observation: dict[str, Any],
    *,
    round_only: bool | None = None,
) -> ScopeResolution:
    """Resolve an instruction's entity scope against an observation inventory.

    ``observation`` is an ``observer.inspect_step`` payload, or anything carrying
    ``faces`` and ``edges`` lists of records with ``id`` plus a measure.
    ``round_only`` forces (or forbids) restricting the pool to circular entities;
    by default it follows the instruction's wording.

    The result always states its own reasoning, and an unresolvable phrase returns
    ``quantifier="unresolved"`` rather than a guess -- a wrong confident subset is
    worse than an admitted abstention, because the caller can fall back.
    """

    text = operative_text(instruction).lower()
    kind, wants_round = _classify_kind(text)
    if round_only is not None:
        wants_round = round_only

    records = _entity_records(observation, kind)

    if kind == "unresolved" or not records:
        return ScopeResolution(
            quantifier="unresolved", expected_count=None, entity_kind=kind,
            superlative=None, measure=None, entity_ids=(), candidate_pool=len(records),
            reason="instruction names no entity kind" if kind == "unresolved"
                   else f"observation carries no {kind} records",
        )

    # Grammar first: the quantifier and superlative decide both what to rank BY
    # and whether the pool is the circular subset, so they are read before either.
    quant = _first_match(_QUANTIFIERS, text)
    rule, quantifier, expected = (
        (quant[1], quant[2], quant[3]) if quant else ("none", "unresolved", None)
    )
    sup = _first_match(_SUPERLATIVES, text)
    superlative = sup[1] if sup else None
    measure_hint = sup[2] if sup else None
    if superlative is not None and re.search(r"\bshortest\b", text):
        superlative = "min"

    # "the hole edges" / "the edges of the part" cover the kind, not one member.
    # A superlative overrides: "the longest edge" still ranks and takes the top.
    if rule == "definite_article" and superlative is None and re.search(_PLURAL_NOUNS, text):
        quantifier, expected = "all", None

    # A bare superlative is already a definite singular: "add chamfer to the
    # biggest cylindrical section" names exactly one entity even with no article.
    if superlative is not None and quantifier == "unresolved":
        quantifier, expected = "singular", 1

    # A length descriptor names a linear entity, so a radius elsewhere in the
    # sentence is the operation's parameter and must not narrow the pool:
    # "one of the long edges ... add radius R=0,635" targets the longest edge,
    # not a circular one.
    if measure_hint == "length_mm":
        wants_round = False

    pool = records
    if wants_round:
        circular = [r for r in pool
                    if str(r.get("type", "")).upper() in {"CIRCLE", "ELLIPSE", "CYLINDER"}
                    or "radius_mm" in r or "radius" in r]
        if circular:
            pool = circular

    measure = _measure_for(kind, wants_round, pool)
    if measure_hint and any(measure_hint in r for r in pool):
        measure = measure_hint
    if measure is None:
        return ScopeResolution(
            quantifier="unresolved", expected_count=None, entity_kind=kind,
            superlative=superlative, measure=None, entity_ids=(),
            candidate_pool=len(pool),
            reason=f"no rankable measure present on {kind} records",
        )

    measured = [(r, _value(r, measure)) for r in pool]
    measured = [(r, v) for r, v in measured if v is not None]
    if not measured:
        return ScopeResolution(
            quantifier="unresolved", expected_count=None, entity_kind=kind,
            superlative=superlative, measure=measure, entity_ids=(),
            candidate_pool=len(pool),
            reason=f"every {kind} record is missing {measure}",
        )

    # Ties broken by id so the same inventory always yields the same subset.
    measured.sort(key=lambda pair: (-pair[1] if superlative != "min" else pair[1],
                                    str(pair[0]["id"])))

    if quantifier == "all":
        chosen = [r for r, _ in measured]
        reason = f"quantifier 'all' over {len(chosen)} {kind}(s)"
    elif expected is not None:
        chosen = [r for r, _ in measured[:expected]]
        rank = superlative or "max"
        reason = (f"quantifier '{quantifier}' takes {expected} of {len(measured)} "
                  f"{kind}(s) ranked {rank} by {measure}")
        if superlative is None and quantifier == "singular":
            reason += " (no superlative given; ranked by extent as a default)"
    else:
        chosen = [r for r, _ in measured]
        reason = f"no quantifier found; returning all {len(chosen)} candidate {kind}(s)"

    return ScopeResolution(
        quantifier=quantifier, expected_count=expected, entity_kind=kind,
        superlative=superlative, measure=measure,
        entity_ids=tuple(str(r["id"]) for r in chosen),
        candidate_pool=len(measured), reason=reason,
    )


def plurality_violation(
    resolution: ScopeResolution, applied_count: int
) -> dict[str, Any] | None:
    """Did the code operate on the number of entities the instruction asked for?

    Returns ``None`` when consistent or unjudgeable, else a dict naming the
    mismatch.  ``quantifier="all"`` is checked against the candidate pool, an
    explicit count against itself, and an unresolved scope is never a violation.
    """

    if not resolution.resolved or applied_count < 0:
        return None
    if resolution.quantifier == "all":
        expected = resolution.candidate_pool
    elif resolution.expected_count is not None:
        expected = resolution.expected_count
    else:
        return None
    if applied_count == expected:
        return None
    return {
        "contract": CONTRACT_VERSION,
        "kind": "over_selection" if applied_count > expected else "under_selection",
        "expected_count": expected,
        "applied_count": applied_count,
        "entity_kind": resolution.entity_kind,
        "reason": (
            f"instruction resolves to {expected} {resolution.entity_kind}(s) "
            f"({resolution.reason}), but the operation touched {applied_count}"
        ),
    }


def feedback_text(violation: dict[str, Any]) -> str:
    """Repair-loop message for a plurality violation."""

    if violation["kind"] == "over_selection":
        return (
            f"Scope check failed: {violation['reason']}. You operated on more "
            f"{violation['entity_kind']}s than the request names. Select exactly "
            f"{violation['expected_count']}, print the ids you chose, and justify each "
            "against the wording before re-running."
        )
    return (
        f"Scope check failed: {violation['reason']}. You operated on fewer "
        f"{violation['entity_kind']}s than the request names. List every candidate "
        f"{violation['entity_kind']} with its measure, then operate on all "
        f"{violation['expected_count']} the request covers."
    )
