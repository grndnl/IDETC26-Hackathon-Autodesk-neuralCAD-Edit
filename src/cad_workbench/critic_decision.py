"""Normalize a compact model critic decision into authoritative review state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .contracts import WorkbenchFailure
from .critic_findings import validate_finding_state
from .obligations import DecisionObligation

_VERDICTS = frozenset({"finalize", "revise", "investigate", "select_unverified"})
_DECISION_STATUSES = frozenset({"open", "resolved", "unverified"})
_GRADE_RANK = {"MODEL_JUDGMENT": 0, "ARTIFACT": 1, "KERNEL": 2}


def _failure(code: str, message: str, **details: object) -> WorkbenchFailure:
    return WorkbenchFailure(code, message, details=details)


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise _failure("critic_invalid_decision", f"{name} must be an array of strings")
    result = tuple(dict.fromkeys(value))
    if len(result) != len(value):
        raise _failure("critic_invalid_decision", f"{name} contains duplicates")
    return result


def _catalog_record(
    evidence_id: str,
    *,
    catalog: Mapping[str, Mapping[str, object]],
    candidate_snapshot_id: str,
) -> Mapping[str, object]:
    record = catalog.get(evidence_id)
    if record is None:
        raise _failure(
            "critic_unknown_evidence",
            "critic decision cites unregistered evidence",
            evidence_id=evidence_id,
        )
    linked = record.get("candidate_snapshot_id")
    if linked not in {None, candidate_snapshot_id}:
        raise _failure(
            "critic_evidence_candidate_mismatch",
            "critic decision cites evidence for another candidate",
            evidence_id=evidence_id,
            candidate_snapshot_id=candidate_snapshot_id,
            evidence_candidate_snapshot_id=linked,
        )
    return record


def _validated_evidence(
    values: object,
    *,
    name: str,
    catalog: Mapping[str, Mapping[str, object]],
    candidate_snapshot_id: str,
) -> tuple[str, ...]:
    result = _strings(values, name)
    for evidence_id in result:
        _catalog_record(
            evidence_id,
            catalog=catalog,
            candidate_snapshot_id=candidate_snapshot_id,
        )
    return result


def _evidence_grade(
    evidence_ids: Sequence[str],
    catalog: Mapping[str, Mapping[str, object]],
) -> str:
    grades = [
        str(catalog[evidence_id].get("grade", "MODEL_JUDGMENT"))
        for evidence_id in evidence_ids
    ]
    recognized = [grade for grade in grades if grade in _GRADE_RANK]
    return max(recognized or ["MODEL_JUDGMENT"], key=_GRADE_RANK.__getitem__)


def _alternatives(question_or_obligation: object) -> tuple[str, ...]:
    if isinstance(question_or_obligation, DecisionObligation):
        return question_or_obligation.alternatives
    if not isinstance(question_or_obligation, Mapping):
        return ()
    raw = question_or_obligation.get("alternatives", [])
    if not isinstance(raw, list):
        return ()
    return tuple(
        item["alternative_id"]
        for item in raw
        if isinstance(item, Mapping)
        and isinstance(item.get("alternative_id"), str)
        and item["alternative_id"]
    )


def _normalized_decisions(
    decision: Mapping[str, object],
    *,
    subject_ids: set[str],
    candidate_snapshot_id: str,
    evidence_catalog: Mapping[str, Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    raw = decision.get("decisions")
    if not isinstance(raw, list):
        raise _failure("critic_invalid_decision", "decisions must be an array")
    normalized: dict[str, dict[str, object]] = {}
    for item in raw:
        if not isinstance(item, Mapping):
            raise _failure("critic_invalid_decision", "decision item must be an object")
        subject_id = item.get("subject_id")
        status = item.get("status")
        if not isinstance(subject_id, str) or subject_id not in subject_ids:
            raise _failure(
                "critic_unknown_subject",
                "critic decision references an unknown subject",
                subject_id=subject_id,
            )
        if subject_id in normalized:
            raise _failure(
                "critic_invalid_decision",
                "critic decision contains a duplicate subject",
                subject_id=subject_id,
            )
        if status not in _DECISION_STATUSES:
            raise _failure(
                "critic_invalid_decision",
                "critic decision status is invalid",
                subject_id=subject_id,
            )
        selected = item.get("selected_alternative_id")
        if selected is not None and not isinstance(selected, str):
            raise _failure(
                "critic_invalid_decision", "selected alternative must be text or null"
            )
        evidence_ids = _validated_evidence(
            item.get("evidence_ids"),
            name="evidence_ids",
            catalog=evidence_catalog,
            candidate_snapshot_id=candidate_snapshot_id,
        )
        attempted = _validated_evidence(
            item.get("attempted_evidence_ids"),
            name="attempted_evidence_ids",
            catalog=evidence_catalog,
            candidate_snapshot_id=candidate_snapshot_id,
        )
        limitations = _strings(item.get("limitations"), "limitations")
        rationale = item.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise _failure("critic_invalid_decision", "decision rationale is required")
        normalized[subject_id] = {
            "status": status,
            "selected_alternative_id": selected,
            "evidence_ids": evidence_ids,
            "attempted_evidence_ids": attempted,
            "limitations": limitations,
            "rationale": rationale.strip(),
        }
    return normalized


def _default_open(rationale: str) -> dict[str, object]:
    return {
        "status": "open",
        "selected_alternative_id": None,
        "evidence_ids": (),
        "attempted_evidence_ids": (),
        "limitations": (rationale,),
        "rationale": rationale,
    }


def normalize_critic_decision(
    *,
    decision: Mapping[str, object],
    candidate_snapshot_id: str,
    critic_evidence_id: str,
    inherited_finding_state: Mapping[str, object],
    questions: Sequence[Mapping[str, object]],
    obligations: Sequence[DecisionObligation],
    evidence_catalog: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    """Compile the model's small decision object into the current review contract."""

    verdict = decision.get("verdict")
    summary = decision.get("summary")
    if verdict not in _VERDICTS:
        raise _failure("critic_invalid_decision", "critic verdict is invalid")
    if not isinstance(summary, str) or not summary.strip():
        raise _failure("critic_invalid_decision", "critic summary is required")
    finding_state = validate_finding_state(dict(inherited_finding_state))
    open_findings = tuple(
        item
        for item in finding_state["findings"]
        if isinstance(item, Mapping) and item.get("status") == "OPEN"
    )
    open_questions = tuple(
        item
        for item in questions
        if isinstance(item.get("question_id"), str)
        and item.get("status", "OPEN") == "OPEN"
    )
    open_obligations = tuple(item for item in obligations if item.status == "OPEN")
    subject_ids = {
        *(str(item["finding_id"]) for item in open_findings),
        *(str(item["question_id"]) for item in open_questions),
        *(item.obligation_id for item in open_obligations),
    }
    decisions = _normalized_decisions(
        decision,
        subject_ids=subject_ids,
        candidate_snapshot_id=candidate_snapshot_id,
        evidence_catalog=evidence_catalog,
    )
    fallback_evidence = next(
        (
            evidence_id
            for evidence_id, record in evidence_catalog.items()
            if record.get("candidate_snapshot_id") in {None, candidate_snapshot_id}
            and evidence_id != critic_evidence_id
        ),
        critic_evidence_id,
    )

    def prior_registered(values: Sequence[str]) -> list[str]:
        result = [value for value in values if value != critic_evidence_id]
        return result or [fallback_evidence]

    finding_dispositions: list[dict[str, object]] = []
    for finding in open_findings:
        finding_id = str(finding["finding_id"])
        item = decisions.get(
            finding_id,
            _default_open("The inherited critic finding remains unresolved."),
        )
        status = str(item["status"])
        evidence = prior_registered(item["evidence_ids"])
        finding_dispositions.append(
            {
                "finding_id": finding_id,
                "status": "CLOSED" if status in {"resolved", "unverified"} else "OPEN",
                "rationale": item["rationale"],
                "evidence": evidence,
                "replacement_finding_id": None,
            }
        )

    question_dispositions: list[dict[str, object]] = []
    for question in open_questions:
        question_id = str(question["question_id"])
        item = decisions.get(
            question_id,
            _default_open("The material question remains unresolved."),
        )
        status = str(item["status"])
        alternatives = _alternatives(question)
        selected = item["selected_alternative_id"]
        if status != "open" and alternatives and selected not in alternatives:
            raise _failure(
                "critic_invalid_decision",
                "resolved question must select a declared alternative",
                subject_id=question_id,
            )
        rejected = [value for value in alternatives if value != selected]
        evidence_ids = prior_registered(item["evidence_ids"])
        if status != "open" and not evidence_ids:
            evidence_ids = [critic_evidence_id]
        question_dispositions.append(
            {
                "question_id": question_id,
                "status": "CLOSED" if status in {"resolved", "unverified"} else "OPEN",
                "selected_alternative_id": selected if status != "open" else None,
                "rejected_alternative_ids": rejected if status != "open" else [],
                "evidence_ids": evidence_ids if status != "open" else [],
                "rationale": item["rationale"],
                "replacement_question_id": None,
            }
        )

    obligation_dispositions: list[dict[str, object]] = []
    for obligation in open_obligations:
        item = decisions.get(
            obligation.obligation_id,
            _default_open("The decision obligation remains unresolved."),
        )
        status = str(item["status"])
        selected = item["selected_alternative_id"]
        if status != "open" and obligation.alternatives and selected not in obligation.alternatives:
            raise _failure(
                "critic_invalid_decision",
                "resolved obligation must select a declared alternative",
                subject_id=obligation.obligation_id,
            )
        final_evidence = list(item["evidence_ids"])
        if status != "open" and not final_evidence:
            final_evidence = [critic_evidence_id]
        attempted = tuple(
            dict.fromkeys(
                (
                    *item["attempted_evidence_ids"],
                    *obligation.attempted_evidence_ids,
                    *(item["evidence_ids"] if status == "open" else ()),
                )
            )
        )
        internal_status = {
            "open": "OPEN",
            "resolved": "RESOLVED",
            "unverified": "UNVERIFIED_SELECTION",
        }[status]
        obligation_dispositions.append(
            {
                "obligation_id": obligation.obligation_id,
                "status": internal_status,
                "selected_alternative_id": selected if status != "open" else None,
                "rejected_alternative_ids": (
                    [value for value in obligation.alternatives if value != selected]
                    if status != "open"
                    else []
                ),
                "evidence_ids": final_evidence if status != "open" else [],
                "attempted_evidence_ids": list(attempted),
                "evidence_grade": _evidence_grade(
                    final_evidence or list(attempted), evidence_catalog
                ),
                "limitations": list(item["limitations"]),
            }
        )

    raw_findings = decision.get("findings")
    if not isinstance(raw_findings, list):
        raise _failure("critic_invalid_decision", "findings must be an array")
    findings: list[dict[str, object]] = []
    for raw in raw_findings:
        if not isinstance(raw, Mapping):
            raise _failure("critic_invalid_decision", "finding must be an object")
        severity = raw.get("severity")
        category = raw.get("category")
        description = raw.get("description")
        blocking = raw.get("blocking")
        if (
            severity not in {"low", "medium", "high"}
            or category
            not in {
                "scope",
                "target",
                "dimension",
                "validity",
                "preservation",
                "evidence",
                "function",
            }
            or not isinstance(description, str)
            or not description.strip()
            or type(blocking) is not bool
        ):
            raise _failure("critic_invalid_decision", "critic finding is malformed")
        evidence_ids = _validated_evidence(
            raw.get("evidence_ids"),
            name="finding evidence_ids",
            catalog=evidence_catalog,
            candidate_snapshot_id=candidate_snapshot_id,
        )
        evidence_ids = tuple(prior_registered(evidence_ids))
        check = "Acquire additional registered evidence and compare material alternatives."
        findings.append(
            {
                "severity": severity,
                "category": category,
                "description": description.strip(),
                "suggested_check": check,
                "blocking": blocking,
                "intent_strength": "STRONGLY_IMPLIED",
                "claim_requiring_resolution": description.strip(),
                "unresolved_alternatives": [],
                "required_resolution": check,
                "supporting_evidence": list(evidence_ids),
            }
        )

    missing_evidence = list(
        dict.fromkeys(
            limitation
            for item in decisions.values()
            if item["status"] == "open"
            for limitation in item["limitations"]
        )
    )
    selected = [
        str(item["selected_alternative_id"])
        for item in decisions.values()
        if item["selected_alternative_id"] is not None
    ]
    return {
        "recommendation": verdict,
        "summary": summary.strip(),
        "intent_interpretation": summary.strip(),
        "target_selection": summary.strip(),
        "constraint_satisfaction": summary.strip(),
        "functional_plausibility": summary.strip(),
        "ambiguity_resolution": summary.strip(),
        "unrelated_geometry_preservation": summary.strip(),
        "strongest_alternative": selected[0] if selected else "No selection recorded.",
        "missing_evidence": missing_evidence,
        "findings": findings,
        "finding_dispositions": finding_dispositions,
        "question_dispositions": question_dispositions,
        "new_obligations": [],
        "obligation_dispositions": obligation_dispositions,
    }
