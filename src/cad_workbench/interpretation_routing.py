"""Cheap, deterministic routing for optional interpretation review."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .edit_decision import EditDecision

_RELATIONAL = re.compile(
    r"\b(?:same\s+as|match(?:es|ing)?|other\s+side|opposite|corresponding|"
    r"larger|smaller|nearest|farthest|align(?:ed)?\s+with|relative\s+to)\b",
    re.IGNORECASE,
)
_DISCRETION = re.compile(
    r"\b(?:appropriate|suitable|best|approximately|approximate|about|near|"
    r"as\s+needed|reasonable|your\s+discretion|evenly\s+spaced)\b",
    re.IGNORECASE,
)
_EXTERNAL_REFERENCE = re.compile(
    r"(?:https?://|www\.|\b(?:product\s+reference|manufacturer|catalog)\b|"
    r"\b[A-Z][A-Za-z0-9-]+\s+[A-Z]{1,5}-?\d+[A-Za-z0-9-]*\b)"
)


@dataclass(frozen=True, slots=True)
class InterpretationRoute:
    challenge_required: bool
    reasons: tuple[str, ...]
    material_choice_ids: tuple[str, ...]

    def to_data(self) -> dict[str, object]:
        return {
            "challenge_required": self.challenge_required,
            "reasons": list(self.reasons),
            "material_choice_ids": list(self.material_choice_ids),
        }


def route_interpretation(
    request_text: str, decision: EditDecision
) -> InterpretationRoute:
    """Route semantic risk without attempting entity grounding in code.

    Lexical signals only decide whether a fresh-context model review is worth its
    cost. The Solver and Critic remain responsible for interpreting and grounding
    the request against actual model evidence.
    """

    if not isinstance(request_text, str) or not request_text.strip():
        raise ValueError("request_text must be non-empty text")
    if not isinstance(decision, EditDecision):
        raise TypeError("decision must be an EditDecision")
    reasons: list[str] = []
    if _RELATIONAL.search(request_text):
        reasons.append("relational_language")
    if _DISCRETION.search(request_text):
        reasons.append("editor_discretion")
    if _EXTERNAL_REFERENCE.search(request_text):
        reasons.append("external_reference")
    material_choice_ids = tuple(
        choice.choice_id
        for choice in decision.material_choices
        if choice.materiality == "GEOMETRY_CHANGING"
    )
    if material_choice_ids:
        reasons.append("declared_material_choice")
    return InterpretationRoute(bool(reasons), tuple(reasons), material_choice_ids)
