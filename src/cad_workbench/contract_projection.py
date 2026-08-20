"""Derive compact, non-authoritative request-contract projections."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence

from .grounding import GroundedClause
from .request_contract import (
    RequestClause,
    RequestContract,
    RequestEnvelope,
    _DIMENSIONS,
)


def _question_clauses(
    questions: object, *, prefix: str
) -> list[RequestClause]:
    if not isinstance(questions, list):
        return []
    clauses: list[RequestClause] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(questions):
        if not isinstance(raw, Mapping):
            continue
        dimension = raw.get("dimension")
        statement = raw.get("statement")
        if dimension not in _DIMENSIONS or not isinstance(statement, str) or not statement.strip():
            continue
        key = (str(dimension), statement)
        if key in seen:
            continue
        seen.add(key)
        materiality = raw.get("decision_materiality", "GEOMETRY_CHANGING")
        if materiality not in {"GEOMETRY_CHANGING", "LOW_IMPACT", "INFORMATIONAL"}:
            materiality = "GEOMETRY_CHANGING"
        clauses.append(
            RequestClause(
                clause_id=f"{prefix}-{index:06d}",
                source="ASSUMPTION",
                source_start=None,
                source_end=None,
                source_text="",
                dimension=str(dimension),
                statement=statement,
                materiality=str(materiality),
            )
        )
    return clauses


def _grounding_dimension(clause: GroundedClause) -> str:
    if clause.operation_intent:
        return "OPERATION_TYPE"
    target = clause.target_type.lower()
    if any(token in target for token in ("set", "multiple", "pair", "group")):
        return "ENTITY_SET"
    if any(token in target for token in ("component", "body", "solid")):
        return "TARGET_COMPONENT"
    if target:
        return "TARGET_ENTITY"
    return "UNKNOWN"


def derive_shadow_contract(
    envelope: RequestEnvelope,
    grounding_records: Sequence[GroundedClause],
    scout_report: Mapping[str, object] | None,
    question_state: Mapping[str, object],
) -> RequestContract:
    """Project current evidence while preserving every literal request character."""

    text = envelope.request_text
    clauses: list[RequestClause] = []
    covered: set[int] = set()
    for index, grounded in enumerate(grounding_records):
        start, end = grounded.instruction_span
        if start < 0 or end > len(text) or end <= start:
            continue
        clauses.append(
            RequestClause(
                clause_id=f"grounded-{index:06d}",
                source="REQUEST",
                source_start=start,
                source_end=end,
                source_text=text[start:end],
                dimension=_grounding_dimension(grounded),
                statement=grounded.operation_intent or grounded.target_type,
                materiality="GEOMETRY_CHANGING",
            )
        )
        covered.update(range(start, end))
    cursor = 0
    gap_index = 0
    while cursor < len(text):
        if cursor in covered:
            cursor += 1
            continue
        end = cursor + 1
        while end < len(text) and end not in covered:
            end += 1
        clauses.append(
            RequestClause(
                clause_id=f"unparsed-{gap_index:06d}",
                source="REQUEST",
                source_start=cursor,
                source_end=end,
                source_text=text[cursor:end],
                dimension="UNKNOWN",
                statement=text[cursor:end],
                materiality="GEOMETRY_CHANGING",
            )
        )
        gap_index += 1
        cursor = end
    if not clauses:
        clauses.append(
            RequestClause(
                clause_id="unparsed-000000",
                source="REQUEST",
                source_start=0,
                source_end=len(text),
                source_text=text,
                dimension="UNKNOWN",
                statement=text,
                materiality="GEOMETRY_CHANGING",
            )
        )
    scout_questions = (
        scout_report.get("material_questions")
        if isinstance(scout_report, Mapping)
        else None
    )
    assumptions = [
        *_question_clauses(scout_questions, prefix="scout"),
        *_question_clauses(question_state.get("questions"), prefix="question"),
    ]
    seen_assumptions: set[tuple[str, str, str]] = set()
    for clause in assumptions:
        key = (clause.dimension, clause.statement, clause.materiality)
        if key not in seen_assumptions:
            seen_assumptions.add(key)
            clauses.append(clause)
    clauses.append(RequestClause.preservation_default())
    return RequestContract.create(envelope, clauses=tuple(clauses))


def active_contract_projection(contract: RequestContract) -> dict[str, object]:
    active = [
        {
            "clause_id": clause.clause_id,
            "source": clause.source,
            "dimension": clause.dimension,
            "statement": clause.statement,
            "materiality": clause.materiality,
        }
        for clause in contract.clauses
    ]
    return {
        "authoritative": False,
        "schema_version": contract.schema_version,
        "envelope_sha256": contract.envelope_sha256,
        "active_clauses": active,
        "unknown_dimensions": sorted(
            {clause.dimension for clause in contract.clauses if clause.dimension == "UNKNOWN"}
        ),
        "evidence_ids": [],
    }


def shadow_contract_metrics(
    contract: RequestContract,
    *,
    request_text: str,
    legacy_question_state: Mapping[str, object],
) -> dict[str, object]:
    covered: set[int] = set()
    for clause in contract.clauses:
        if clause.source == "REQUEST":
            assert clause.source_start is not None and clause.source_end is not None
            covered.update(range(clause.source_start, clause.source_end))
    projection = active_contract_projection(contract)
    serialized = json.dumps(projection, ensure_ascii=False, sort_keys=True)
    legacy_blocking = sorted(
        {
            str(question.get("dimension"))
            for question in legacy_question_state.get("questions", [])
            if isinstance(question, Mapping)
            and question.get("blocking") is True
            and question.get("status") == "OPEN"
        }
    )
    shadow_unknowns = projection["unknown_dimensions"]
    return {
        "clause_count": len(contract.clauses),
        "unknown_count": sum(
            clause.dimension == "UNKNOWN" for clause in contract.clauses
        ),
        "source_span_coverage": len(covered) / len(request_text),
        "legacy_blocking_dimensions": legacy_blocking,
        "shadow_unknown_dimensions": shadow_unknowns,
        "derived_vs_legacy_blocking_difference": sorted(
            set(shadow_unknowns) ^ set(legacy_blocking)
        ),
        "serialized_characters": len(serialized),
        "estimated_input_tokens": math.ceil(len(serialized) / 4),
    }
