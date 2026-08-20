"""Validate one critic response against the authoritative obligation state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .contracts import WorkbenchFailure
from .finalization_authority import unverified_selection_eligibility
from .obligations import (
    DecisionObligation,
    ObligationStore,
    PreparedObligationRevision,
)
from .request_contract import RequestContract, _DIMENSIONS


def _strings(value: object, name: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise WorkbenchFailure(
            "critic_invalid_obligation", f"{name} must be an array of non-empty strings"
        )
    result = tuple(value)
    if len(result) != len(set(result)) or (not allow_empty and not result):
        raise WorkbenchFailure(
            "critic_invalid_obligation", f"{name} is empty or contains duplicates"
        )
    return result


def prepare_critic_obligations(
    store: ObligationStore,
    *,
    review: Mapping[str, object],
    contract: RequestContract,
    candidate_snapshot_id: str,
    critic_evidence_id: str,
    run_mode: str,
    registered_evidence: Mapping[str, Mapping[str, object]] | None = None,
) -> PreparedObligationRevision | None:
    additions_raw = review.get("new_obligations")
    dispositions_raw = review.get("obligation_dispositions")
    if not isinstance(additions_raw, list) or not isinstance(dispositions_raw, list):
        raise WorkbenchFailure(
            "critic_invalid_obligation",
            "critic must return obligation additions and dispositions",
        )
    clause_ids = {clause.clause_id for clause in contract.clauses}
    current = store.current
    existing_ids = {item.obligation_id for item in current}
    additions: list[DecisionObligation] = []
    for raw in additions_raw:
        if not isinstance(raw, Mapping):
            raise WorkbenchFailure(
                "critic_invalid_obligation", "new obligation must be an object"
            )
        obligation_id = raw.get("obligation_id")
        linked = _strings(raw.get("clause_ids"), "clause_ids", allow_empty=False)
        dimension = raw.get("dimension")
        materiality = raw.get("materiality")
        alternatives = _strings(raw.get("alternatives"), "alternatives")
        attempted = _strings(
            raw.get("attempted_evidence_ids"), "attempted_evidence_ids"
        )
        if (
            not isinstance(obligation_id, str)
            or not obligation_id
            or obligation_id in existing_ids
            or obligation_id in {item.obligation_id for item in additions}
            or not set(linked).issubset(clause_ids)
            or dimension not in _DIMENSIONS
            or materiality
            not in {"GEOMETRY_CHANGING", "LOW_IMPACT", "INFORMATIONAL"}
        ):
            raise WorkbenchFailure(
                "critic_invalid_obligation",
                "new obligation identity, clauses, dimension, or materiality is invalid",
            )
        additions.append(
            DecisionObligation.open(
                obligation_id=obligation_id,
                clause_ids=linked,
                dimension=dimension,
                materiality=materiality,
                candidate_snapshot_id=candidate_snapshot_id,
                alternatives=alternatives,
                attempted_evidence_ids=attempted,
            )
        )

    open_items = {
        item.obligation_id: item
        for item in (*current, *additions)
        if item.status == "OPEN"
    }
    required = {
        obligation_id
        for obligation_id, item in open_items.items()
        if item.materiality == "GEOMETRY_CHANGING"
    }
    received: list[str] = []
    resolutions: list[dict[str, object]] = []
    statuses: dict[str, str] = {}
    limitations: dict[str, tuple[str, ...]] = {}
    all_items = {item.obligation_id: item for item in (*current, *additions)}
    catalog = {
        **(registered_evidence or {}),
        critic_evidence_id: {
            "grade": "MODEL_JUDGMENT",
            "candidate_snapshot_id": candidate_snapshot_id,
        },
    }
    for raw in dispositions_raw:
        if not isinstance(raw, Mapping):
            raise WorkbenchFailure(
                "critic_invalid_obligation", "obligation disposition must be an object"
            )
        obligation_id = raw.get("obligation_id")
        status = raw.get("status")
        if not isinstance(obligation_id, str) or status not in {
            "OPEN",
            "RESOLVED",
            "UNVERIFIED_SELECTION",
        }:
            raise WorkbenchFailure(
                "critic_invalid_obligation", "obligation disposition identity or status is invalid"
            )
        received.append(obligation_id)
        statuses[obligation_id] = status
        evidence_ids = _strings(raw.get("evidence_ids"), "evidence_ids")
        attempted = _strings(
            raw.get("attempted_evidence_ids"), "attempted_evidence_ids"
        )
        rejected = _strings(
            raw.get("rejected_alternative_ids"), "rejected_alternative_ids"
        )
        item_limitations = _strings(raw.get("limitations"), "limitations")
        limitations[obligation_id] = item_limitations
        selected = raw.get("selected_alternative_id")
        grade = raw.get("evidence_grade")
        if selected is not None and not isinstance(selected, str):
            raise WorkbenchFailure(
                "critic_invalid_obligation", "selected alternative is invalid"
            )
        if status == "OPEN":
            if selected is not None or rejected or evidence_ids:
                raise WorkbenchFailure(
                    "critic_invalid_obligation",
                    "open disposition cannot claim a final decision",
                )
            continue
        if grade not in {"KERNEL", "ARTIFACT", "MODEL_JUDGMENT"}:
            raise WorkbenchFailure(
                "critic_invalid_obligation", "evidence grade is invalid"
            )
        resolutions.append(
            {
                "obligation_id": obligation_id,
                "status": status,
                "candidate_snapshot_id": candidate_snapshot_id,
                "selected_alternative_id": selected,
                "rejected_alternative_ids": rejected,
                "evidence_ids": evidence_ids,
                "attempted_evidence_ids": attempted,
                "evidence_grade": grade,
            }
        )
    if (
        len(received) != len(set(received))
        or not required.issubset(received)
        or not set(received).issubset(open_items)
    ):
        raise WorkbenchFailure(
            "critic_obligation_disposition_required",
            "every open material obligation requires exactly one disposition",
            details={"required_obligation_ids": sorted(required), "received": received},
        )
    recommendation = review.get("recommendation")
    remaining_open = [
        obligation_id
        for obligation_id in required
        if statuses.get(obligation_id) == "OPEN"
    ]
    unverified_ids = [
        item for item, status in statuses.items() if status == "UNVERIFIED_SELECTION"
    ]
    if recommendation in {"finalize", "select_unverified"} and remaining_open:
        raise WorkbenchFailure(
            "critic_unresolved_obligations",
            "critic cannot finish while decision obligations remain open",
            details={"obligation_ids": remaining_open},
        )
    if recommendation == "finalize" and unverified_ids:
        raise WorkbenchFailure(
            "critic_unverified_selection_required",
            "unverified dispositions require the select_unverified recommendation",
        )
    if recommendation == "select_unverified":
        if run_mode != "submission" or not unverified_ids:
            raise WorkbenchFailure(
                "unverified_selection_forbidden",
                "critic may select unverified only in submission mode",
            )
        ineligible: list[str] = []
        for obligation_id in unverified_ids:
            base = all_items.get(obligation_id)
            resolution = next(
                item for item in resolutions if item["obligation_id"] == obligation_id
            )
            assert base is not None
            prospective = DecisionObligation(
                obligation_id=base.obligation_id,
                clause_ids=base.clause_ids,
                dimension=base.dimension,
                materiality=base.materiality,
                candidate_snapshot_id=candidate_snapshot_id,
                alternatives=base.alternatives,
                status="UNVERIFIED_SELECTION",
                selected_alternative_id=resolution["selected_alternative_id"],
                rejected_alternative_ids=resolution["rejected_alternative_ids"],
                evidence_ids=resolution["evidence_ids"],
                attempted_evidence_ids=tuple(
                    dict.fromkeys(
                        (*base.attempted_evidence_ids, *resolution["attempted_evidence_ids"])
                    )
                ),
                evidence_grade=resolution["evidence_grade"],
                superseded_by=None,
            )
            eligible, reasons = unverified_selection_eligibility(
                prospective, contract.clauses, ()
            )
            infeasible_comparison = (
                reasons == ("material_alternatives_not_compared",)
                and any(
                    "infeasible" in limitation.lower()
                    or "could not construct" in limitation.lower()
                    for limitation in limitations[obligation_id]
                )
            )
            if not limitations[obligation_id] or not (
                eligible or infeasible_comparison
            ):
                ineligible.append(obligation_id)
        if ineligible:
            raise WorkbenchFailure(
                "unverified_selection_forbidden",
                "unverified selection lacks eligibility or explicit limitations",
                details={"obligation_ids": ineligible},
            )
    if not additions and not resolutions:
        return None
    return store.prepare_transaction(
        additions=tuple(additions),
        resolutions=tuple(resolutions),
        evidence_catalog=catalog,
        authority="critic",
    )
