"""Minimal deterministic applicability policy for candidate-Critic checks."""

from __future__ import annotations

import re

from .edit_decision import EditDecision


_EXPLICIT_LENGTH = re.compile(
    r"(?<![A-Za-z0-9.])(?:\d+(?:\.\d+)?|\.\d+)\s*"
    r"(?:mm|millimet(?:er|re)s?|cm|centimet(?:er|re)s?|"
    r"met(?:er|re)s?|inches|inch|ft|feet|foot|microns?|"
    r"micromet(?:er|re)s?)\b",
    flags=re.IGNORECASE,
)


def required_candidate_checks(decision: EditDecision) -> set[str]:
    """Compile check applicability without interpreting CAD entities or intent."""

    if not isinstance(decision, EditDecision):
        raise TypeError("decision must be an EditDecision")
    required = {"structural_validity"}
    literal_text = "\n".join(
        clause.text for clause in decision.source_clauses if clause.explicit
    )
    parameter_text = "\n".join(decision.parameters)
    if _EXPLICIT_LENGTH.search(literal_text) or _EXPLICIT_LENGTH.search(parameter_text):
        required.add("explicit_dimensions")
    if decision.feature_count is not None:
        required.add("feature_count")
    if decision.preservation:
        required.add("preservation")
    return required
