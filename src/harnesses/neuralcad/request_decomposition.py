"""Split one multi-clause Edit Request into ordered, separately executable steps.

An Edit Request may carry several independently required Obligations.  The
harness historically compiled every request into one plan, so a request whose
second Obligation must be grounded against the geometry produced by the first
could not be expressed at all, and a partly satisfied request published nothing.

This module partitions the *verbatim* request text.  It never paraphrases: each
:class:`RequestStep` clause is a contiguous substring of the instruction, and the
clauses concatenated in order reproduce the whitespace-normalised request.  The
optional model path is validated against the same invariant and falls back to the
deterministic splitter when a returned clause is not traceable to the request.

Sequential execution reuses the existing checkpoint machinery: each step runs the
ordinary harness against the previous step's published STEP file, so
:func:`src.harnesses.neuralcad.observer.inspect_step` re-observes fresh topology
under a new source hash and every Grounding is re-resolved.  A step that fails
leaves the previous checkpoint as a ``PARTIAL`` candidate rather than nothing.
"""

from __future__ import annotations

import re
import shutil
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field, JsonValue, model_validator

from .models import (
    CandidateDisposition,
    EditTask,
    HarnessResult,
    HarnessStatus,
    SceneSnapshot,
    TokenUsage,
)
from .strict_model import StrictModel
from .trace import TraceRecorder, file_sha256
from .usage import sum_token_usage, token_usage_from_trace

__all__ = [
    "DecomposedRun",
    "RequestDecomposer",
    "RequestDecomposition",
    "RequestDecompositionRequest",
    "RequestStep",
    "RequestStepOutcome",
    "SequentialExecution",
    "decompose_request",
    "execute_request_steps",
    "publish_decomposed_candidate",
    "run_decomposed",
    "unmet_clause_report",
]


# ---------------------------------------------------------------------------
# Typed decomposition evidence
# ---------------------------------------------------------------------------


class RequestStep(StrictModel):
    """One separately executable clause of a multi-clause Edit Request."""

    step_id: str = Field(pattern=r"^R\d+$")
    clause: str = Field(min_length=1)
    depends_on: tuple[str, ...] = ()
    operation_hint: str | None = None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def reject_self_dependency(self) -> RequestStep:
        if self.step_id in self.depends_on:
            raise ValueError(f"Step {self.step_id!r} depends on itself")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError(f"Step {self.step_id!r} repeats a dependency")
        return self


class RequestDecomposition(StrictModel):
    """The ordered clause partition of one Edit Request."""

    request_id: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    steps: tuple[RequestStep, ...] = Field(min_length=1)
    single_step: bool
    method: Literal["deterministic", "model"]

    @model_validator(mode="after")
    def validate_order(self) -> RequestDecomposition:
        if self.single_step != (len(self.steps) == 1):
            raise ValueError("single_step must agree with the step count")
        seen: set[str] = set()
        for step in self.steps:
            if step.step_id in seen:
                raise ValueError(f"Duplicate step id {step.step_id!r}")
            missing = [item for item in step.depends_on if item not in seen]
            if missing:
                raise ValueError(
                    f"Step {step.step_id!r} depends on later or unknown steps: "
                    + ", ".join(missing)
                )
            seen.add(step.step_id)
        return self

    def covers(self, instruction: str) -> bool:
        """Report whether the clauses reproduce the whitespace-normalised text."""

        return _normalize(" ".join(step.clause for step in self.steps)) == _normalize(
            instruction
        )


class RequestDecompositionRequest(StrictModel):
    """Handle-free evidence offered to an external decomposition model."""

    request_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    deterministic_step_count: int = Field(ge=1)


class RequestDecomposer(Protocol):
    """True-external seam for model-authored request decomposition."""

    name: str

    def decompose(
        self,
        request: RequestDecompositionRequest,
    ) -> RequestDecomposition: ...


# ---------------------------------------------------------------------------
# Deterministic clause partition
# ---------------------------------------------------------------------------

_ACTION_VERBS = frozenset(
    {
        "add",
        "adjust",
        "align",
        "apply",
        "attach",
        "bore",
        "build",
        "chamfer",
        "change",
        "close",
        "connect",
        "construct",
        "convert",
        "copy",
        "cover",
        "create",
        "cut",
        "deepen",
        "defeature",
        "define",
        "delete",
        "design",
        "erase",
        "divide",
        "drill",
        "duplicate",
        "emboss",
        "enlarge",
        "engrave",
        "extend",
        "extrude",
        "fill",
        "fillet",
        "flatten",
        "generate",
        "hollow",
        "increase",
        "insert",
        "join",
        "lengthen",
        "level",
        "lower",
        "make",
        "merge",
        "mirror",
        "modify",
        "mount",
        "move",
        "multiply",
        "narrow",
        "offset",
        "open",
        "pattern",
        "place",
        "position",
        "produce",
        "prolong",
        "put",
        "raise",
        "reduce",
        "reinforce",
        "remove",
        "replace",
        "resize",
        "revolve",
        "rotate",
        "round",
        "scale",
        "secure",
        "set",
        "shift",
        "shorten",
        "shrink",
        "smooth",
        "split",
        "swap",
        "sweep",
        "taper",
        "thicken",
        "thin",
        "translate",
        "trim",
        "unite",
        "update",
        "use",
        "widen",
    }
)

# A leading constraint qualifies a neighbouring action; it is not an edit itself.
_CONSTRAINT_HEADS = (
    "exclude",
    "excluding",
    "avoid",
    "do not",
    "don't",
    "dont",
    "never",
    "leave out",
    "leave",
    "omit",
    "skip",
    "keep",
    "retain",
    "preserve",
    "maintain",
    "ensure",
    "make sure",
    "note that",
)

# A leading framing clause announces intent; the concrete edit follows it.
_FRAMING_HEADS = (
    "let's",
    "lets",
    "let us",
    "imagine",
    "assume",
    "consider",
    "hi",
    "hello",
    "hey",
    "i want",
    "i would like",
    "i'd like",
    "we want",
    "the goal is",
    "the idea is",
    "the aim is",
    "please note",
)

_SUBORDINATORS = (
    "if",
    "when",
    "while",
    "after",
    "before",
    "since",
    "although",
    "though",
    "because",
    "assuming",
    "given",
    "once",
    "as",
)

# Skipped before the head verb is read; they signal discourse, not an operation.
_DISCOURSE_HEADS = (
    "after that",
    "as well",
    "additionally",
    "afterwards",
    "again",
    "also",
    "and",
    "but",
    "finally",
    "first",
    "firstly",
    "further",
    "furthermore",
    "lastly",
    "later",
    "likewise",
    "moreover",
    "next",
    "now",
    "plus",
    "please",
    "second",
    "secondly",
    "so",
    "subsequently",
    "then",
    "third",
    "thirdly",
    "try to",
)

_SEQUENCE_HEADS = (
    "then",
    "after that",
    "afterwards",
    "next",
    "finally",
    "subsequently",
    "later",
    "lastly",
)

_REMOVAL_VERBS = frozenset({"remove", "delete", "defeature", "erase"})

# Function words that must not count as evidence of a shared geometric subject.
_STOPWORDS = frozenset(
    {
        "about",
        "above",
        "after",
        "again",
        "against",
        "along",
        "already",
        "also",
        "although",
        "always",
        "another",
        "approximately",
        "around",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "cannot",
        "could",
        "does",
        "done",
        "down",
        "during",
        "each",
        "either",
        "else",
        "enough",
        "even",
        "ever",
        "every",
        "existing",
        "from",
        "further",
        "have",
        "here",
        "into",
        "itself",
        "just",
        "like",
        "many",
        "more",
        "most",
        "much",
        "must",
        "near",
        "need",
        "needs",
        "neither",
        "never",
        "next",
        "none",
        "onto",
        "only",
        "over",
        "please",
        "rather",
        "regarding",
        "respect",
        "shall",
        "should",
        "since",
        "some",
        "still",
        "such",
        "than",
        "that",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "toward",
        "towards",
        "under",
        "until",
        "upon",
        "very",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "without",
        "would",
        "your",
    }
)

_FINISH_NOUN = re.compile(
    r"\b(?:fillet|fillets|radius|radiuses|radii|round|rounds|chamfer|chamfers|blend"
    r"|blends)\b",
    re.IGNORECASE,
)

# An earlier step whose directive creates geometry may be a prerequisite of a
# later step that names the same thing.
_ADDITIVE_VERBS = frozenset(
    {
        "add",
        "attach",
        "build",
        "construct",
        "copy",
        "create",
        "design",
        "duplicate",
        "emboss",
        "engrave",
        "extrude",
        "generate",
        "insert",
        "join",
        "merge",
        "mount",
        "multiply",
        "pattern",
        "place",
        "produce",
        "put",
        "sweep",
    }
)

_GLOBAL_TRANSFORM_HINTS = frozenset({"scale_part", "mirror_part"})

# A later clause that says *when* it happens declares an ordering dependency.
_ORDERING_MARKER = re.compile(
    r"\b(?:afterwards|accordingly|after\s+that|subsequently)\b",
    re.IGNORECASE,
)

# An imperative is never immediately followed by a modal or copula, so this
# separates ``Position the button`` from ``Position should be centered``.
_DECLARATIVE = re.compile(
    r"^[a-z'-]+\s+(?:should|shall|must|will|would|can|may|might|is|are|was|were"
    r"|has|have|had|remains|remain|stays|stay|becomes|become)\b",
    re.IGNORECASE,
)

# Nouns too common to evidence that a later step needs an earlier step's output.
_GENERIC_NOUNS = frozenset(
    {
        "amount",
        "area",
        "areas",
        "back",
        "body",
        "bottom",
        "center",
        "centre",
        "device",
        "edge",
        "edges",
        "face",
        "faces",
        "flat",
        "front",
        "inner",
        "inside",
        "left",
        "line",
        "lines",
        "middle",
        "model",
        "other",
        "others",
        "outer",
        "outside",
        "part",
        "parts",
        "piece",
        "plane",
        "point",
        "position",
        "profile",
        "right",
        "same",
        "shape",
        "shapes",
        "side",
        "sides",
        "size",
        "structure",
        "surface",
        "surfaces",
        "them",
        "thing",
        "this",
        "top",
        "wall",
        "walls",
        "way",
        "whole",
    }
)

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;:])\s+|\n+")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


@dataclass(frozen=True, slots=True)
class _Segment:
    """One candidate clause with its classification evidence."""

    text: str
    directive_text: str
    actionable: bool
    constraint: bool
    head_verb: str | None
    sequence_cue: bool
    reapplies_previous: bool
    adjusts_previous: bool


def decompose_request(
    task: EditTask,
    snapshot: SceneSnapshot | None = None,
    *,
    interpreter: RequestDecomposer | None = None,
) -> RequestDecomposition:
    """Partition one Edit Request into ordered, separately executable steps.

    ``snapshot`` supplies the source hash when it is already available; the
    partition itself is text-only, so a caller without a snapshot may omit it.
    An ``interpreter`` is consulted first and its answer is accepted only when
    every clause is traceable to the verbatim request.
    """

    source_sha256 = (
        snapshot.source_sha256
        if snapshot is not None
        else file_sha256(task.step_path.expanduser().resolve())
    )
    deterministic = _deterministic_decomposition(task, source_sha256)
    if interpreter is None:
        return deterministic
    try:
        proposed = interpreter.decompose(
            RequestDecompositionRequest(
                request_id=task.request_id,
                instruction=task.instruction,
                source_sha256=source_sha256,
                deterministic_step_count=len(deterministic.steps),
            )
        )
    except Exception:  # noqa: BLE001 - a model fault must not lose the request
        return deterministic
    if not _model_partition_is_traceable(proposed, task.instruction):
        return deterministic
    return proposed.model_copy(
        update={
            "request_id": task.request_id,
            "source_sha256": source_sha256,
            "method": "model",
            "single_step": len(proposed.steps) == 1,
        }
    )


def _model_partition_is_traceable(
    decomposition: RequestDecomposition,
    instruction: str,
    *,
    minimum_coverage: float = 0.85,
) -> bool:
    """Reject a model partition that invents, reorders, or duplicates text."""

    normalized = _normalize(instruction)
    cursor = 0
    covered = 0
    for step in decomposition.steps:
        clause = _normalize(step.clause)
        if not clause:
            return False
        position = normalized.find(clause, cursor)
        if position < 0:
            return False
        cursor = position + len(clause)
        covered += len(clause.replace(" ", ""))
    substantive = len(normalized.replace(" ", ""))
    if substantive == 0:
        return False
    return covered / substantive >= minimum_coverage


def _deterministic_decomposition(
    task: EditTask,
    source_sha256: str,
) -> RequestDecomposition:
    segments = _segments(task.instruction)
    groups = _group_segments(segments)
    steps = _steps_from_groups(segments, groups)
    if not steps:
        steps = (
            RequestStep(
                step_id="R1",
                clause=task.instruction.strip(),
                rationale="No clause boundary was found; the request is one step.",
            ),
        )
    return RequestDecomposition(
        request_id=task.request_id,
        source_sha256=source_sha256,
        steps=steps,
        single_step=len(steps) == 1,
        method="deterministic",
    )


def _segments(instruction: str) -> list[_Segment]:
    """Split the verbatim request into classified, contiguous clause candidates."""

    segments: list[_Segment] = []
    for sentence in _SENTENCE_BOUNDARY.split(instruction.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        for piece, reapply_verb, adjust in _split_sentence(sentence):
            segments.append(_classify(piece, reapply_verb, adjust))
    return segments


def _split_sentence(sentence: str) -> list[tuple[str, str | None, bool]]:
    """Split one sentence at explicit sequencing and remove-then-reapply cues."""

    pieces: list[tuple[str, str | None, bool]] = []
    remaining = sentence
    reapply_verb: str | None = None
    adjusts = False
    while True:
        removes = _directive_body(remaining)[1] in _REMOVAL_VERBS
        match = _next_split(remaining, removes)
        if match is None:
            pieces.append((remaining.strip(), reapply_verb, adjusts))
            return pieces
        position, next_reapply, next_adjust = match
        left = remaining[:position].strip()
        right = remaining[position:].strip()
        if not left or not right:
            pieces.append((remaining.strip(), reapply_verb, adjusts))
            return pieces
        pieces.append((left, reapply_verb, adjusts))
        remaining = right
        reapply_verb, adjusts = next_reapply, next_adjust


def _next_split(
    sentence: str,
    removal_open: bool,
) -> tuple[int, str | None, bool] | None:
    """Return the first split offset plus the cue that justified it."""

    candidates: list[tuple[int, str | None, bool]] = []
    for pattern in (
        r",?\s+(?=and\s+then\s+\w)",
        r",?\s+(?=then\s+\w)",
        r",?\s+(?=after\s+that\b)",
        r",?\s+(?=afterwards\b)",
    ):
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if match is not None:
            candidates.append((match.end(), None, False))
    adjust = re.search(
        r"\s+(?=and\s+adjust\b[^.]*\baccordingly\b)",
        sentence,
        flags=re.IGNORECASE,
    )
    if adjust is not None:
        candidates.append((adjust.end(), None, True))
    if removal_open:
        reapply = re.search(
            r"\s+(?=and\s+(replace|add|apply|create|insert|put|new)\b)",
            sentence,
            flags=re.IGNORECASE,
        )
        if reapply is not None:
            candidates.append((reapply.end(), reapply.group(1).casefold(), False))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])


def _directive_body(text: str) -> tuple[str, str | None, bool]:
    """Return the directive body, its head verb, and whether framing swallowed it.

    A leading framing announcement (``Let's ...``) or subordinate condition
    (``If ..., add ...``) is skipped so the imperative behind it can be read.
    """

    stripped = _strip_discourse(text.casefold())
    framing = _starts_with_word(stripped, _FRAMING_HEADS)
    subordinate = _starts_with_word(stripped, _SUBORDINATORS)
    body = stripped
    if (framing or subordinate) and "," in stripped:
        body = _strip_discourse(stripped.split(",", 1)[1].strip())
    return body, _head_verb(body), framing and body == stripped


def _classify(text: str, reapply_verb: str | None, adjusts: bool) -> _Segment:
    lowered = text.casefold()
    opening = lowered.lstrip(" ,")
    stripped = _strip_discourse(lowered)
    constraint = _starts_with_word(stripped, _CONSTRAINT_HEADS)
    body, head_verb, framing_only = _directive_body(text)
    directive = head_verb is not None and not constraint
    if directive and _DECLARATIVE.match(body) is not None:
        # ``Position should be ...`` states a specification, not an operation.
        directive = False
        head_verb = None
    if not directive and not constraint:
        head_verb = head_verb or _second_person_directive(body)
        directive = head_verb is not None
    if framing_only:
        directive = False
    if reapply_verb is not None:
        # ``... and new ones`` re-applies what the previous clause removed even
        # though its own head word is not an imperative verb.
        directive = True
        constraint = False
        head_verb = reapply_verb if reapply_verb in _ACTION_VERBS else "add"
    return _Segment(
        text=text,
        directive_text=body,
        actionable=directive,
        constraint=constraint,
        head_verb=head_verb,
        sequence_cue=(
            _starts_with_word(opening, _SEQUENCE_HEADS)
            or _starts_with_word(
                opening.removeprefix("and").lstrip(" ,"), _SEQUENCE_HEADS
            )
        ),
        reapplies_previous=reapply_verb is not None,
        adjusts_previous=adjusts,
    )


def _strip_discourse(text: str) -> str:
    """Drop leading discourse markers so the head verb can be read."""

    stripped = text.lstrip(" ,")
    changed = True
    while changed:
        changed = False
        for marker in _DISCOURSE_HEADS:
            if _starts_with_word(stripped, (marker,)):
                stripped = stripped[len(marker) :].lstrip(" ,")
                changed = True
                break
    return stripped


def _starts_with_word(text: str, heads: Sequence[str]) -> bool:
    for head in heads:
        if text == head:
            return True
        if text.startswith(head) and not text[len(head)].isalpha():
            return True
    return False


def _head_verb(text: str) -> str | None:
    stripped = _strip_discourse(text.casefold())
    match = _WORD.match(stripped)
    if match is None:
        return None
    word = match.group(0)
    return word if word in _ACTION_VERBS else None


def _second_person_directive(text: str) -> str | None:
    """Accept ``you need to add ...`` as a directive with an action verb."""

    match = re.search(
        r"\b(?:you|we)\s+(?:need\s+to|have\s+to|should|must|can|shall)\s+"
        r"(?:\w+\s+){0,2}?([a-z]+)",
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    verb = match.group(1).casefold()
    return verb if verb in _ACTION_VERBS else None


def _group_segments(segments: Sequence[_Segment]) -> list[list[int]]:
    """Cut the segment list into one contiguous span per directive clause.

    Spans stay contiguous so that a step's clause is a verbatim slice of the
    request and the ordered clauses reproduce the request exactly.  A support
    segment therefore joins the directive before it, except that a *constraint*
    may pull the remainder of its block forward to the directive it qualifies.
    """

    actionable = [index for index, item in enumerate(segments) if item.actionable]
    if len(actionable) <= 1:
        return [list(range(len(segments)))] if segments else []
    boundaries = [0]
    for current, following in zip(actionable, actionable[1:]):
        split = following
        for index in range(current + 1, following):
            if segments[index].constraint and _prefers_forward(
                segments, index, current, following
            ):
                split = index
                break
        boundaries.append(split)
    boundaries.append(len(segments))
    return [list(range(start, end)) for start, end in zip(boundaries, boundaries[1:])]


def _prefers_forward(
    segments: Sequence[_Segment],
    index: int,
    previous: int,
    following: int,
) -> bool:
    """Decide whether a constraint qualifies the next directive, not the last."""

    nouns = _content_nouns(segments[index].text)
    if not nouns:
        return False
    back = len(nouns & _content_nouns(segments[previous].text))
    forward = len(nouns & _content_nouns(segments[following].text))
    return forward > back


def _steps_from_groups(
    segments: Sequence[_Segment],
    groups: Sequence[Sequence[int]],
) -> tuple[RequestStep, ...]:
    if not groups:
        return ()
    clauses = [
        " ".join(segments[index].text for index in group).strip() for group in groups
    ]
    heads = [
        next(
            (
                segments[index]
                for index in group
                if segments[index].actionable and segments[index].head_verb
            ),
            segments[group[0]],
        )
        for group in groups
    ]
    hints = [
        _operation_hint(
            head.head_verb,
            clause if head.reapplies_previous else head.directive_text,
        )
        for head, clause in zip(heads, clauses)
    ]
    steps: list[RequestStep] = []
    for position, (clause, head, hint) in enumerate(zip(clauses, heads, hints)):
        depends, reasons = _dependencies(
            position,
            head,
            clause,
            clauses,
            heads,
            hints,
            groups,
            segments,
        )
        steps.append(
            RequestStep(
                step_id=f"R{position + 1}",
                clause=clause,
                depends_on=depends,
                operation_hint=hint,
                rationale=_rationale(position, head, reasons),
            )
        )
    return tuple(steps)


def _dependencies(
    position: int,
    head: _Segment,
    clause: str,
    clauses: Sequence[str],
    heads: Sequence[_Segment],
    hints: Sequence[str | None],
    groups: Sequence[Sequence[int]],
    segments: Sequence[_Segment],
) -> tuple[tuple[str, ...], list[str]]:
    depends: list[str] = []
    reasons: list[str] = []

    def record(target: int, reason: str) -> None:
        step_id = f"R{target + 1}"
        if 0 <= target < position and step_id not in depends:
            depends.append(step_id)
            reasons.append(reason)

    if position:
        first = groups[position][0]
        if segments[first].reapplies_previous:
            record(position - 1, "it re-applies what the previous step removed")
        if segments[first].adjusts_previous:
            record(position - 1, "it adjusts geometry the previous step changed")
        if head.sequence_cue or _ORDERING_MARKER.search(clause) is not None:
            record(position - 1, "an explicit sequencing cue orders it later")
    for earlier in range(position):
        if hints[earlier] in _GLOBAL_TRANSFORM_HINTS:
            record(earlier, f"R{earlier + 1} transforms the whole part")
            continue
        if heads[earlier].head_verb not in _ADDITIVE_VERBS:
            continue
        shared = _content_nouns(clause) & _content_nouns(clauses[earlier])
        if shared:
            record(
                earlier,
                f"it names {sorted(shared)[0]!r}, which R{earlier + 1} creates",
            )
    return tuple(depends), reasons


def _rationale(position: int, head: _Segment, reasons: Sequence[str]) -> str:
    verb = head.head_verb or "unclassified"
    opening = (
        f"Directive clause {position + 1} headed by {verb!r}"
        if head.head_verb
        else f"Directive clause {position + 1} with no recognised head verb"
    )
    if not reasons:
        return f"{opening}; no earlier step's output geometry is required."
    return f"{opening}; depends on earlier steps because " + "; ".join(reasons) + "."


def _operation_hint(head_verb: str | None, clause: str) -> str | None:
    if head_verb is None:
        return None
    finish = _FINISH_NOUN.search(clause) is not None
    if head_verb in _REMOVAL_VERBS:
        return "remove_edge_finish" if finish else "remove_feature"
    if finish and head_verb in {
        "add",
        "apply",
        "chamfer",
        "create",
        "fillet",
        "replace",
        "round",
    }:
        return "apply_edge_finish"
    if head_verb in {"scale", "resize", "enlarge", "shrink"}:
        return "scale_part"
    if head_verb == "mirror":
        return "mirror_part"
    if head_verb in {"copy", "duplicate", "multiply", "pattern"}:
        return "pattern_feature"
    if head_verb in {"cut", "drill", "bore", "hollow", "open", "trim", "split"}:
        return "cut_material"
    if head_verb in {
        "move",
        "shift",
        "translate",
        "level",
        "align",
        "flatten",
        "offset",
    }:
        return "move_face"
    if head_verb in {
        "add",
        "apply",
        "attach",
        "build",
        "construct",
        "create",
        "design",
        "emboss",
        "engrave",
        "extrude",
        "generate",
        "insert",
        "join",
        "merge",
        "mount",
        "place",
        "position",
        "put",
        "sweep",
        "unite",
    }:
        return "construct_feature"
    if head_verb in {
        "change",
        "convert",
        "modify",
        "replace",
        "swap",
        "update",
        "adjust",
        "set",
    }:
        return "replace_feature"
    if head_verb in {
        "extend",
        "prolong",
        "lengthen",
        "shorten",
        "reduce",
        "increase",
        "widen",
        "narrow",
        "thicken",
        "thin",
        "deepen",
        "raise",
        "lower",
        "taper",
    }:
        return "resize_feature"
    return None


def _content_nouns(text: str) -> frozenset[str]:
    words = set()
    for match in _WORD.finditer(text.casefold()):
        word = match.group(0)
        if len(word) < 4:
            continue
        if word in _ACTION_VERBS or word in _GENERIC_NOUNS or word in _STOPWORDS:
            continue
        if word in _CONSTRAINT_HEADS or word in _FRAMING_HEADS:
            continue
        words.add(_stem(word))
    return frozenset(words)


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes", "zes", "ses")):
        return word[:-2]
    if word.endswith(("ss", "us", "is")):
        return word
    if len(word) > 4 and word.endswith("s"):
        return word[:-1]
    return word


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


# ---------------------------------------------------------------------------
# Sequential execution with re-observation between steps
# ---------------------------------------------------------------------------

# Grounding is valid only for the snapshot it was resolved from, so every
# source-bound metadata key is dropped once the geometry has changed.
_SOURCE_BOUND_METADATA = frozenset(
    {
        "active_perception",
        "candidate_target_groups",
        "clarification_contract",
        "interaction_resume",
        "interaction_target_choice",
        "planner_markers",
        "semantic_interpretation",
        "semantic_target_contract",
        "source_stl_path",
        "target_choice",
        "target_semantics",
    }
)

_DISPOSITION_STRENGTH = {
    CandidateDisposition.CERTIFIED: 4,
    CandidateDisposition.BEST_EFFORT: 3,
    CandidateDisposition.PARTIAL: 2,
    CandidateDisposition.SOURCE_FALLBACK: 1,
    CandidateDisposition.NONE: 0,
}


class RequestStepOutcome(StrictModel):
    """What one :class:`RequestStep` achieved against its own checkpoint."""

    step_id: str = Field(min_length=1)
    clause: str = Field(min_length=1)
    status: Literal["satisfied", "unsatisfied", "skipped"]
    input_sha256: str = Field(min_length=64, max_length=64)
    output_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    observation_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    checkpoint_step: str | None = None
    checkpoint_stl: str | None = None
    harness_status: HarnessStatus | None = None
    disposition: CandidateDisposition = CandidateDisposition.NONE
    selected_route: str | None = None
    artifact_dir: str | None = None
    note: str | None = None


class SequentialExecution(StrictModel):
    """The published checkpoint plus per-step evidence for one decomposed run."""

    request_id: str = Field(min_length=1)
    decomposition: RequestDecomposition
    outcomes: tuple[RequestStepOutcome, ...] = Field(min_length=1)
    satisfied_step_ids: tuple[str, ...] = ()
    unsatisfied_step_ids: tuple[str, ...] = ()
    checkpoint_step: str = Field(min_length=1)
    checkpoint_stl: str | None = None
    checkpoint_sha256: str = Field(min_length=64, max_length=64)
    disposition: CandidateDisposition
    complete: bool


@dataclass(frozen=True, slots=True)
class DecomposedRun:
    """Serializable step evidence plus the harness result to republish."""

    execution: SequentialExecution
    result: HarnessResult | None
    token_usage: TokenUsage | None = None


def execute_request_steps(
    task: EditTask,
    decomposition: RequestDecomposition,
    output_dir: Path,
    *,
    run_step: Callable[[EditTask, Path], HarnessResult],
) -> DecomposedRun:
    """Run every step against fresh geometry, keeping each checkpoint valid.

    ``run_step`` is the ordinary single-request harness entry point.  Step *n*
    receives the STEP file step *n-1* published, so the harness re-observes the
    checkpoint under its own source hash and re-resolves every handle.  The
    first step that produces no geometric change stops the run and the previous
    checkpoint is published as the ``PARTIAL`` candidate.
    """

    steps_dir = output_dir / "request_steps"
    current_step = task.step_path.expanduser().resolve()
    current_sha = file_sha256(current_step)
    current_stl = _initial_stl(task)
    outcomes: list[RequestStepOutcome] = []
    satisfied: list[str] = []
    unsatisfied: list[str] = []
    dispositions: list[CandidateDisposition] = []
    usages: list[TokenUsage | None] = []
    published: HarnessResult | None = None
    first_result: HarnessResult | None = None

    for index, step in enumerate(decomposition.steps, start=1):
        step_task = _step_task(task, step, index, current_step, current_stl)
        step_dir = steps_dir / step.step_id
        result: HarnessResult | None = None
        note: str | None = None
        try:
            result = run_step(step_task, step_dir)
        except Exception:  # noqa: BLE001 - a step fault must keep the checkpoint
            note = traceback.format_exc()
        if first_result is None:
            first_result = result
        if result is not None:
            usages.append(result.token_usage)
        checkpoint = _produced_step(result)
        output_sha = file_sha256(checkpoint) if checkpoint is not None else None
        changed = (
            checkpoint is not None
            and output_sha != current_sha
            and result is not None
            and result.candidate_disposition != CandidateDisposition.SOURCE_FALLBACK
        )
        outcomes.append(
            RequestStepOutcome(
                step_id=step.step_id,
                clause=step.clause,
                status="satisfied" if changed else "unsatisfied",
                input_sha256=current_sha,
                output_sha256=output_sha,
                observation_sha256=(
                    result.snapshot.source_sha256
                    if result is not None and result.snapshot is not None
                    else None
                ),
                checkpoint_step=str(checkpoint) if checkpoint is not None else None,
                checkpoint_stl=(
                    result.candidate_stl if changed and result is not None else None
                ),
                harness_status=result.status if result is not None else None,
                disposition=(
                    result.candidate_disposition
                    if result is not None
                    else CandidateDisposition.NONE
                ),
                selected_route=result.selected_route if result is not None else None,
                artifact_dir=str(step_dir.resolve()),
                note=note or (None if changed else _unsatisfied_note(result)),
            )
        )
        if not changed:
            unsatisfied.append(step.step_id)
            outcomes.extend(
                _skipped(later, current_sha) for later in decomposition.steps[index:]
            )
            unsatisfied.extend(later.step_id for later in decomposition.steps[index:])
            break
        assert checkpoint is not None and output_sha is not None and result is not None
        satisfied.append(step.step_id)
        dispositions.append(result.candidate_disposition)
        published = result
        current_step = checkpoint
        current_sha = output_sha
        current_stl = (
            Path(result.candidate_stl)
            if result.candidate_stl is not None and Path(result.candidate_stl).is_file()
            else None
        )

    complete = len(satisfied) == len(decomposition.steps)
    if not satisfied:
        disposition = CandidateDisposition.SOURCE_FALLBACK
    elif complete:
        disposition = min(dispositions, key=lambda item: _DISPOSITION_STRENGTH[item])
    else:
        disposition = CandidateDisposition.PARTIAL
    execution = SequentialExecution(
        request_id=task.request_id,
        decomposition=decomposition,
        outcomes=tuple(outcomes),
        satisfied_step_ids=tuple(satisfied),
        unsatisfied_step_ids=tuple(unsatisfied),
        checkpoint_step=str(current_step),
        checkpoint_stl=str(current_stl) if current_stl is not None else None,
        checkpoint_sha256=current_sha,
        disposition=disposition,
        complete=complete,
    )
    return DecomposedRun(
        execution=execution,
        result=published or first_result,
        token_usage=token_usage_from_trace(output_dir) or sum_token_usage(usages),
    )


def run_decomposed(
    task: EditTask,
    output_dir: Path,
    *,
    decomposer: RequestDecomposer | None,
    run_once: Callable[[EditTask, Path], HarnessResult],
) -> HarnessResult:
    """Decompose one request, then either defer or run its clauses in order.

    A single-clause request is handed straight to ``run_once`` with the caller's
    own task and directory, so its behaviour and artifacts are exactly what the
    undecomposed harness produces.  Only a genuinely multi-clause request takes
    the sequential checkpoint path.
    """

    decomposition = decompose_request(task, interpreter=decomposer)
    if decomposition.single_step:
        return run_once(task, output_dir)
    recorder = TraceRecorder(output_dir)
    run = execute_request_steps(
        task,
        decomposition,
        recorder.output_dir,
        run_step=run_once,
    )
    recorder.write_model("request_decomposition.json", decomposition)
    recorder.write_model("request_steps.json", run.execution)
    unmet = unmet_clause_report(run.execution)
    if unmet:
        recorder.write_json("unmet_clauses.json", list(unmet))
    result = publish_decomposed_candidate(task, run, recorder.output_dir)
    recorder.write_model("result.json", result)
    return result


def publish_decomposed_candidate(
    task: EditTask,
    run: DecomposedRun,
    output_dir: Path,
) -> HarnessResult:
    """Copy the retained checkpoint into ``output_dir`` and state its status."""

    execution = run.execution
    candidate_step = output_dir / "candidate.step"
    shutil.copyfile(execution.checkpoint_step, candidate_step)
    candidate_stl: str | None = None
    if (
        execution.checkpoint_stl is not None
        and Path(execution.checkpoint_stl).is_file()
    ):
        destination = output_dir / "candidate.stl"
        shutil.copyfile(execution.checkpoint_stl, destination)
        candidate_stl = str(destination)
    status = _published_status(execution, run.result)
    base = run.result or HarnessResult(
        request_id=task.request_id,
        status=status,
        artifact_dir=str(output_dir.resolve()),
    )
    return base.model_copy(
        update={
            "request_id": task.request_id,
            "status": status,
            "artifact_dir": str(output_dir.resolve()),
            "candidate_step": str(candidate_step),
            "candidate_stl": candidate_stl,
            "candidate_disposition": execution.disposition,
            "token_usage": run.token_usage,
        }
    )


def _published_status(
    execution: SequentialExecution,
    result: HarnessResult | None,
) -> HarnessStatus:
    if execution.complete and result is not None:
        return result.status
    if execution.satisfied_step_ids:
        return HarnessStatus.PARTIAL
    return result.status if result is not None else HarnessStatus.EXECUTED


def _step_task(
    task: EditTask,
    step: RequestStep,
    index: int,
    step_path: Path,
    source_stl: Path | None,
) -> EditTask:
    """Bind one clause to the current checkpoint, dropping stale source evidence."""

    metadata: dict[str, JsonValue] = {
        key: value
        for key, value in task.metadata.items()
        if index == 1 or key not in _SOURCE_BOUND_METADATA
    }
    if index > 1 and source_stl is not None:
        metadata["source_stl_path"] = str(source_stl)
    metadata["request_step_id"] = step.step_id
    metadata["request_step_index"] = index
    metadata["request_step_depends_on"] = list(step.depends_on)
    metadata["request_full_instruction"] = task.instruction
    return EditTask(
        request_id=f"{task.request_id}::{step.step_id}",
        instruction=step.clause,
        step_path=step_path,
        source_views=dict(task.source_views) if index == 1 else {},
        metadata=metadata,
    )


def _initial_stl(task: EditTask) -> Path | None:
    raw = task.metadata.get("source_stl_path")
    if not isinstance(raw, str):
        return None
    path = Path(raw).expanduser().resolve()
    return path if path.is_file() else None


def _produced_step(result: HarnessResult | None) -> Path | None:
    if result is None or result.candidate_step is None:
        return None
    path = Path(result.candidate_step)
    return path if path.is_file() else None


def _unsatisfied_note(result: HarnessResult | None) -> str:
    if result is None:
        return "The step produced no harness result."
    if result.candidate_step is None:
        return f"The step published no candidate (status {result.status.value})."
    if result.candidate_disposition == CandidateDisposition.SOURCE_FALLBACK:
        return "The step fell back to its unedited input geometry."
    return "The step returned geometry identical to its input checkpoint."


def _skipped(step: RequestStep, input_sha256: str) -> RequestStepOutcome:
    return RequestStepOutcome(
        step_id=step.step_id,
        clause=step.clause,
        status="skipped",
        input_sha256=input_sha256,
        note="Not attempted after an earlier step failed to change the geometry.",
    )


def unmet_clause_report(execution: SequentialExecution) -> tuple[str, ...]:
    """State plainly which request clauses the published checkpoint does not cover."""

    if execution.complete:
        return ()
    lines = [
        f"Published the checkpoint after "
        f"{len(execution.satisfied_step_ids)} of "
        f"{len(execution.decomposition.steps)} request steps."
    ]
    lines.extend(
        f"Unsatisfied {outcome.step_id} ({outcome.status}): {outcome.clause}"
        for outcome in execution.outcomes
        if outcome.status != "satisfied"
    )
    return tuple(lines)
