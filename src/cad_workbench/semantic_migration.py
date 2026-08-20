"""Project legacy question/finding artifacts into shadow obligations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .intent_questions import upgrade_question_state
from .obligations import DecisionObligation
from .request_contract import RequestContract, _DIMENSIONS

_FINDING_DIMENSIONS = {
    "scope": "PRESERVATION",
    "target": "TARGET_ENTITY",
    "dimension": "DIMENSION_VALUE",
    "validity": "UNKNOWN",
    "preservation": "PRESERVATION",
    "evidence": "UNKNOWN",
    "function": "FUNCTIONAL_OUTCOME",
}


def _clause_ids(contract: RequestContract, dimension: str) -> tuple[str, ...]:
    matching = tuple(
        clause.clause_id for clause in contract.clauses if clause.dimension == dimension
    )
    if matching:
        return matching
    unknown = tuple(
        clause.clause_id for clause in contract.clauses if clause.dimension == "UNKNOWN"
    )
    if unknown:
        return unknown
    return (contract.clauses[0].clause_id,)


def _flatten_proposal_evidence(proposals: object) -> tuple[str, ...]:
    evidence: list[str] = []
    if isinstance(proposals, list):
        for proposal in proposals:
            if not isinstance(proposal, Mapping):
                continue
            source = proposal.get("source_id")
            if isinstance(source, str) and source:
                evidence.append(source)
            raw = proposal.get("evidence_ids")
            if isinstance(raw, list):
                evidence.extend(item for item in raw if isinstance(item, str) and item)
    return tuple(dict.fromkeys(evidence))


def project_legacy_obligations(
    contract: RequestContract,
    question_state: Mapping[str, object],
    finding_state: Mapping[str, object],
    snapshot,
) -> tuple[DecisionObligation, ...]:
    """Normalize legacy semantics without granting the projection authority."""

    projected: list[DecisionObligation] = []
    covered_clause_ids: set[str] = set()
    normalized_questions = upgrade_question_state(question_state)
    questions = normalized_questions.get("questions", [])
    if isinstance(questions, list):
        for index, question in enumerate(questions):
            if not isinstance(question, Mapping) or question.get("blocking") is not True:
                continue
            question_id = str(question.get("question_id") or f"question-{index}")
            dimension = str(question.get("dimension"))
            if dimension not in _DIMENSIONS:
                dimension = "UNKNOWN"
            clause_ids = _clause_ids(contract, dimension)
            covered_clause_ids.update(clause_ids)
            alternatives = tuple(
                str(item.get("alternative_id"))
                for item in question.get("alternatives", [])
                if isinstance(item, Mapping)
                and isinstance(item.get("alternative_id"), str)
            )
            attempted = _flatten_proposal_evidence(question.get("solver_proposals"))
            dispositions = question.get("critic_dispositions", [])
            latest = (
                dispositions[-1]
                if isinstance(dispositions, list)
                and dispositions
                and isinstance(dispositions[-1], Mapping)
                else None
            )
            exact_candidate = (
                latest is not None
                and latest.get("candidate_snapshot_id") == snapshot.snapshot_id
            )
            selected = latest.get("selected_alternative_id") if latest else None
            rejected = tuple(latest.get("rejected_alternative_ids", [])) if latest else ()
            evidence = tuple(latest.get("evidence_ids", [])) if latest else ()
            critic_id = latest.get("critic_evidence_id") if latest else None
            if isinstance(critic_id, str) and critic_id:
                evidence = (*evidence, critic_id)
            complete = (
                set(filter(None, (selected,))) | set(rejected) == set(alternatives)
                and not set(filter(None, (selected,))) & set(rejected)
            )
            if (
                question.get("status") == "CLOSED"
                and exact_candidate
                and evidence
                and complete
            ):
                projected.append(
                    DecisionObligation(
                        f"legacy-{question_id}",
                        clause_ids,
                        dimension,
                        str(question.get("decision_materiality") or "GEOMETRY_CHANGING"),
                        snapshot.snapshot_id,
                        alternatives,
                        "RESOLVED",
                        selected if isinstance(selected, str) else None,
                        rejected,
                        tuple(dict.fromkeys(str(item) for item in evidence if item)),
                        attempted,
                        "MODEL_JUDGMENT",
                        None,
                    )
                )
            else:
                projected.append(
                    DecisionObligation.open(
                        obligation_id=f"legacy-{question_id}",
                        clause_ids=clause_ids,
                        dimension=dimension,
                        materiality=str(
                            question.get("decision_materiality")
                            or "GEOMETRY_CHANGING"
                        ),
                        candidate_snapshot_id=snapshot.snapshot_id,
                        alternatives=alternatives,
                        attempted_evidence_ids=tuple(
                            dict.fromkeys((*attempted, *evidence))
                        ),
                    )
                )
    findings = finding_state.get("findings", [])
    if isinstance(findings, list):
        for index, finding in enumerate(findings):
            if not isinstance(finding, Mapping) or finding.get("blocking") is not True:
                continue
            finding_id = str(finding.get("finding_id") or f"finding-{index}")
            dimension = _FINDING_DIMENSIONS.get(str(finding.get("category")), "UNKNOWN")
            clause_ids = _clause_ids(contract, dimension)
            covered_clause_ids.update(clause_ids)
            alternatives = tuple(
                item
                for item in finding.get("unresolved_alternatives", [])
                if isinstance(item, str) and item
            )
            evidence = tuple(
                item
                for item in finding.get("supporting_evidence", [])
                if isinstance(item, str) and item
            )
            projected.append(
                DecisionObligation.open(
                    obligation_id=f"legacy-{finding_id}",
                    clause_ids=clause_ids,
                    dimension=dimension,
                    materiality="GEOMETRY_CHANGING",
                    candidate_snapshot_id=snapshot.snapshot_id,
                    alternatives=alternatives,
                    attempted_evidence_ids=evidence,
                )
            )
    for clause in contract.clauses:
        if (
            clause.materiality == "GEOMETRY_CHANGING"
            and clause.clause_id not in covered_clause_ids
        ):
            projected.append(
                DecisionObligation.open(
                    obligation_id=f"contract-{clause.clause_id}",
                    clause_ids=(clause.clause_id,),
                    dimension=clause.dimension,
                    materiality=clause.materiality,
                    candidate_snapshot_id=snapshot.snapshot_id,
                    alternatives=(),
                )
            )
    return tuple(projected)


def compare_authorities(
    legacy: Mapping[str, object], shadow: Sequence[DecisionObligation]
) -> dict[str, object]:
    shadow_ids = {item.obligation_id for item in shadow}
    candidate = legacy.get("candidate_snapshot_id")
    missing: list[str] = []
    stale: list[str] = []
    unknown: list[str] = []
    for question in legacy.get("questions", []):
        if not isinstance(question, Mapping) or question.get("blocking") is not True:
            continue
        question_id = str(question.get("question_id"))
        if f"legacy-{question_id}" not in shadow_ids:
            missing.append(question_id)
        if question.get("dimension") == "UNKNOWN":
            unknown.append(question_id)
        dispositions = question.get("critic_dispositions", [])
        if (
            isinstance(dispositions, list)
            and dispositions
            and isinstance(dispositions[-1], Mapping)
            and dispositions[-1].get("candidate_snapshot_id") != candidate
        ):
            stale.append(question_id)
    for finding in legacy.get("findings", []):
        if (
            not isinstance(finding, Mapping)
            or finding.get("blocking") is not True
            or finding.get("status") != "OPEN"
        ):
            continue
        finding_id = str(finding.get("finding_id"))
        if f"legacy-{finding_id}" not in shadow_ids:
            missing.append(finding_id)
    legacy_intent_revision_id = legacy.get("intent_revision_id")
    candidate_intent_revision_id = legacy.get("candidate_intent_revision_id")
    return {
        "authoritative": False,
        "missing_legacy_blocker_ids": sorted(missing),
        "stale_candidate_disposition_ids": sorted(stale),
        "unknown_dimension_ids": sorted(unknown),
        "legacy_intent_revision_id": legacy_intent_revision_id,
        "candidate_intent_revision_id": candidate_intent_revision_id,
        "stale_intent_revision": (
            legacy_intent_revision_id is not None
            and legacy_intent_revision_id != candidate_intent_revision_id
        ),
        "legacy_final_recommendation": legacy.get("final_recommendation"),
        "shadow_open_obligation_ids": sorted(
            item.obligation_id for item in shadow if item.status == "OPEN"
        ),
    }
