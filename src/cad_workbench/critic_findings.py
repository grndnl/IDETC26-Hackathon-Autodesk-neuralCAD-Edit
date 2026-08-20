"""Deterministic cross-review state for autonomous critic findings."""

from __future__ import annotations

import json
from collections.abc import Callable

from .contracts import WorkbenchFailure

FINDING_CATEGORIES = {
    "scope",
    "target",
    "dimension",
    "validity",
    "preservation",
    "evidence",
    "function",
}
FINDING_SEVERITIES = {"low", "medium", "high"}
INTENT_STRENGTHS = {"EXPLICIT", "STRONGLY_IMPLIED", "SPECULATIVE"}
DISPOSITION_STATUSES = {"OPEN", "CLOSED", "SUPERSEDED"}


def validate_finding_state(state: object) -> dict[str, object]:
    """Return a detached, normalized critic state or fail closed."""

    return _copy(_validate_state(_copy(state)))


def build_inherited_finding_state(
    artifacts: list[dict[str, object]],
) -> dict[str, object]:
    """Return a detached copy of the latest registered normalized state."""

    candidates = [
        artifact
        for artifact in artifacts
        if isinstance(artifact.get("evidence_id"), str)
        and isinstance(artifact.get("finding_state"), dict)
    ]
    if not candidates:
        return {
            "findings": [],
            "open_blocking_findings": [],
            "disposition_history": [],
        }
    latest = max(candidates, key=lambda item: item["evidence_id"])
    return _copy(latest["finding_state"])


def apply_critic_review(
    evidence_id: str,
    inherited_state: dict[str, object],
    review: dict[str, object],
    *,
    evidence_exists: Callable[[str], bool] | None = None,
) -> dict[str, object]:
    """Apply one critic's complete dispositions and introduce stable findings."""

    if not isinstance(evidence_id, str) or not evidence_id.startswith("cr-"):
        raise _failure("critic_invalid_finding", "invalid critic evidence ID")
    inherited = _validate_state(_copy(inherited_state))
    raw_findings = review.get("findings")
    raw_dispositions = review.get("finding_dispositions")
    if not isinstance(raw_findings, list) or not isinstance(raw_dispositions, list):
        raise _failure(
            "critic_invalid_finding",
            "critic findings and finding_dispositions must be arrays",
        )

    new_findings = [
        _normalize_finding(evidence_id, index, item, evidence_exists)
        for index, item in enumerate(raw_findings)
    ]
    inherited_open = {
        item["finding_id"]: item
        for item in inherited["findings"]
        if item["status"] == "OPEN"
    }
    dispositions = [
        _normalize_disposition(item, evidence_exists) for item in raw_dispositions
    ]
    disposition_ids = [item["finding_id"] for item in dispositions]
    if len(disposition_ids) != len(set(disposition_ids)) or set(disposition_ids) != set(
        inherited_open
    ):
        raise _failure(
            "critic_finding_disposition_required",
            "every inherited open finding requires exactly one disposition",
            details={
                "required_finding_ids": sorted(inherited_open),
                "received_finding_ids": disposition_ids,
            },
        )

    new_ids = {item["finding_id"] for item in new_findings}
    for disposition in dispositions:
        replacement_id = disposition["replacement_finding_id"]
        if disposition["status"] == "SUPERSEDED":
            if replacement_id not in new_ids:
                raise _failure(
                    "critic_invalid_disposition",
                    "SUPERSEDED requires a replacement finding introduced by this review",
                    details={"replacement_finding_id": replacement_id},
                )
        elif replacement_id is not None:
            raise _failure(
                "critic_invalid_disposition",
                "only SUPERSEDED may name a replacement finding",
            )

    by_id = {item["finding_id"]: item for item in inherited["findings"]}
    history = list(inherited["disposition_history"])
    for disposition in dispositions:
        finding_record = by_id[disposition["finding_id"]]
        finding_record["status"] = disposition["status"]
        finding_record["latest_disposition"] = {
            **disposition,
            "critic_evidence_id": evidence_id,
        }
        history.append(
            {
                **disposition,
                "critic_evidence_id": evidence_id,
            }
        )

    findings = list(inherited["findings"]) + new_findings
    open_blocking = [
        item
        for item in findings
        if item["status"] == "OPEN" and item["blocking"] is True
    ]
    state = {
        "findings": findings,
        "open_blocking_findings": _copy(open_blocking),
        "disposition_history": history,
    }
    if review.get("recommendation") in {"finalize", "select_unverified"} and open_blocking:
        raise _failure(
            "critic_unresolved_findings",
            "critic cannot recommend finalization while blocking findings remain open",
            details={
                "open_finding_ids": [item["finding_id"] for item in open_blocking]
            },
        )
    return _copy(state)


def _normalize_finding(
    evidence_id: str,
    index: int,
    value: object,
    evidence_exists: Callable[[str], bool] | None,
) -> dict[str, object]:
    required = {
        "severity",
        "category",
        "description",
        "suggested_check",
        "blocking",
        "intent_strength",
        "claim_requiring_resolution",
        "unresolved_alternatives",
        "required_resolution",
        "supporting_evidence",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise _failure("critic_invalid_finding", "critic finding fields are invalid")
    if value["severity"] not in FINDING_SEVERITIES:
        raise _failure("critic_invalid_finding", "critic finding severity is invalid")
    if value["category"] not in FINDING_CATEGORIES:
        raise _failure("critic_invalid_finding", "critic finding category is invalid")
    if value["intent_strength"] not in INTENT_STRENGTHS:
        raise _failure("critic_invalid_finding", "critic intent strength is invalid")
    for name in (
        "description",
        "suggested_check",
        "claim_requiring_resolution",
        "required_resolution",
    ):
        if not isinstance(value[name], str) or not value[name].strip():
            raise _failure("critic_invalid_finding", f"{name} must be non-empty text")
    for name in ("unresolved_alternatives", "supporting_evidence"):
        if not isinstance(value[name], list) or not all(
            isinstance(item, str) for item in value[name]
        ):
            raise _failure("critic_invalid_finding", f"{name} must be strings")
    _require_registered(value["supporting_evidence"], evidence_exists)
    if type(value["blocking"]) is not bool:
        raise _failure("critic_invalid_finding", "blocking must be boolean")
    normalized = _copy(value)
    return {
        "finding_id": f"{evidence_id}-f-{index:03d}",
        "introduced_by": evidence_id,
        "status": "OPEN",
        "latest_disposition": None,
        **normalized,
    }


def _normalize_disposition(
    value: object, evidence_exists: Callable[[str], bool] | None
) -> dict[str, object]:
    required = {
        "finding_id",
        "status",
        "rationale",
        "evidence",
        "replacement_finding_id",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise _failure("critic_invalid_disposition", "critic disposition fields are invalid")
    if value["status"] not in DISPOSITION_STATUSES:
        raise _failure("critic_invalid_disposition", "critic disposition status is invalid")
    if not isinstance(value["finding_id"], str) or not value["finding_id"]:
        raise _failure("critic_invalid_disposition", "finding_id is invalid")
    if not isinstance(value["rationale"], str) or not value["rationale"].strip():
        raise _failure("critic_invalid_disposition", "disposition rationale is required")
    if not isinstance(value["evidence"], list) or not all(
        isinstance(item, str) and item for item in value["evidence"]
    ):
        raise _failure("critic_invalid_disposition", "disposition evidence is invalid")
    if not value["evidence"]:
        raise _failure(
            "critic_invalid_disposition", "disposition requires registered evidence"
        )
    _require_registered(value["evidence"], evidence_exists)
    replacement = value["replacement_finding_id"]
    if replacement is not None and not isinstance(replacement, str):
        raise _failure("critic_invalid_disposition", "replacement finding ID is invalid")
    return _copy(value)


def _validate_state(state: object) -> dict[str, object]:
    if not isinstance(state, dict) or set(state) != {
        "findings",
        "open_blocking_findings",
        "disposition_history",
    }:
        raise _failure("critic_invalid_finding_state", "finding state is invalid")
    if not all(isinstance(state[name], list) for name in state):
        raise _failure("critic_invalid_finding_state", "finding state arrays are invalid")
    finding_ids: set[str] = set()
    for item in state["findings"]:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("finding_id"), str)
            or item.get("status") not in DISPOSITION_STATUSES
            or type(item.get("blocking")) is not bool
        ):
            raise _failure("critic_invalid_finding_state", "finding record is invalid")
        if item["finding_id"] in finding_ids:
            raise _failure(
                "critic_invalid_finding_state", "finding IDs must be unique"
            )
        finding_ids.add(item["finding_id"])
    expected_open = [
        item
        for item in state["findings"]
        if item["status"] == "OPEN" and item["blocking"] is True
    ]
    if state["open_blocking_findings"] != expected_open or not all(
        isinstance(item, dict) for item in state["disposition_history"]
    ):
        raise _failure(
            "critic_invalid_finding_state",
            "critic finding projection or disposition history is invalid",
        )
    return state


def _copy(value: object):
    return json.loads(json.dumps(value))


def _require_registered(
    evidence_ids: list[str], evidence_exists: Callable[[str], bool] | None
) -> None:
    if evidence_exists is None:
        return
    for evidence_id in evidence_ids:
        if not evidence_exists(evidence_id):
            raise _failure(
                "critic_unknown_evidence",
                "critic state references unregistered evidence",
                details={"evidence_id": evidence_id},
            )


def _failure(
    code: str, message: str, *, details: dict[str, object] | None = None
) -> WorkbenchFailure:
    return WorkbenchFailure(code, message, details=details or {})
