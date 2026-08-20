"""Single semantic authority for strict and submission finalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from .clause_verifier import ClauseCheck
from .contracts import WorkbenchFailure
from .obligations import DecisionObligation
from .request_contract import RequestClause, clause_has_explicit_numeric_authority


@dataclass(frozen=True, slots=True)
class FinalizationDecision:
    outcome: Literal["VERIFIED", "UNVERIFIED_SELECTION"]
    candidate_snapshot_id: str
    critic_evidence_id: str
    unresolved_obligation_ids: tuple[str, ...]
    limitations: tuple[str, ...]
    unverified_selections: tuple[dict[str, object], ...] = ()

    def to_data(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "candidate_snapshot_id": self.candidate_snapshot_id,
            "critic_evidence_id": self.critic_evidence_id,
            "unresolved_obligation_ids": list(self.unresolved_obligation_ids),
            "limitations": list(self.limitations),
            "unverified_selections": [dict(item) for item in self.unverified_selections],
        }


def eligible_for_unverified_selection(obligation: DecisionObligation) -> bool:
    eligible, _ = unverified_selection_eligibility(obligation, (), ())
    return eligible


def unverified_selection_eligibility(
    obligation: DecisionObligation,
    clauses: Sequence[RequestClause],
    checks: Sequence[ClauseCheck],
) -> tuple[bool, tuple[str, ...]]:
    """Explain whether autonomous submission may retain this uncertainty."""

    reasons: list[str] = []
    allowed_dimensions = {
        "TARGET_COMPONENT",
        "TARGET_ENTITY",
        "ENTITY_SET",
        "PLACEMENT",
        "ORIENTATION",
        "CONSTRUCTION_FRAME",
        "ASSEMBLY_RELATIONSHIP",
        "PATTERN",
        "CORRESPONDENCE",
        "FUNCTIONAL_OUTCOME",
        "FEATURE_COUNT",
    }
    if obligation.materiality != "GEOMETRY_CHANGING":
        reasons.append("not_geometry_changing")
    if obligation.dimension not in allowed_dimensions:
        reasons.append("dimension_requires_verification")
    linked_clauses = [
        clause for clause in clauses if clause.clause_id in obligation.clause_ids
    ]
    if obligation.dimension == "FEATURE_COUNT" and any(
        clause_has_explicit_numeric_authority(clause) for clause in linked_clauses
    ):
        reasons.append("explicit_numeric_feature_count")
    if not obligation.attempted_evidence_ids:
        reasons.append("no_attempted_evidence")
    if obligation.candidate_snapshot_id is None:
        reasons.append("candidate_unbound")
    if not obligation.alternatives:
        reasons.append("alternatives_not_declared")
    elif (
        obligation.selected_alternative_id not in obligation.alternatives
        or set(obligation.rejected_alternative_ids)
        != set(obligation.alternatives) - {obligation.selected_alternative_id}
    ):
        reasons.append("alternative_selection_incomplete")
    if len(obligation.alternatives) > 1 and not any(
        evidence_id.startswith(("cmp-", "me-"))
        for evidence_id in obligation.attempted_evidence_ids
    ):
        reasons.append("material_alternatives_not_compared")
    linked_checks = [check for check in checks if check.clause_id in obligation.clause_ids]
    if any(check.result == "FAIL" for check in linked_checks):
        reasons.append("linked_clause_failed")
    return not reasons, tuple(dict.fromkeys(reasons))


def evaluate_finalization(
    *,
    candidate_snapshot_id: str,
    run_mode: str,
    clauses: Sequence[RequestClause],
    checks: Sequence[ClauseCheck],
    obligations: Sequence[DecisionObligation],
    critic_evidence_id: str,
    critic_recommendation: str,
    critic_limitations: Mapping[str, Sequence[str]] | None = None,
) -> FinalizationDecision:
    """Evaluate clauses and obligations without consulting legacy semantic stores."""

    if run_mode not in {"strict", "submission"}:
        raise WorkbenchFailure(
            "semantic_authority_disabled",
            "authoritative semantic finalization requires strict or submission mode",
        )
    if not isinstance(critic_evidence_id, str) or not critic_evidence_id.startswith("cr-"):
        raise WorkbenchFailure(
            "invalid_critic_record", "authoritative finalization requires critic evidence"
        )
    if critic_recommendation in {"revise", "investigate"}:
        raise WorkbenchFailure(
            "critic_revision_required",
            "critic did not recommend finalization",
            details={"recommendation": critic_recommendation},
        )
    checks_by_clause: dict[str, ClauseCheck] = {}
    for check in checks:
        if check.candidate_snapshot_id != candidate_snapshot_id:
            raise WorkbenchFailure(
                "clause_check_candidate_mismatch",
                "clause check belongs to another candidate",
                details={"clause_id": check.clause_id},
            )
        if check.clause_id in checks_by_clause:
            raise WorkbenchFailure(
                "duplicate_clause_check", "candidate has duplicate clause checks"
            )
        checks_by_clause[check.clause_id] = check
        if check.result == "FAIL":
            raise WorkbenchFailure(
                "request_clause_failed",
                "candidate deterministically disagrees with a request clause",
                details={"clause_id": check.clause_id, "evidence_ids": list(check.evidence_ids)},
            )

    active = tuple(item for item in obligations if item.status != "SUPERSEDED")
    for item in active:
        if item.candidate_snapshot_id != candidate_snapshot_id:
            raise WorkbenchFailure(
                "obligation_candidate_mismatch",
                "decision obligation belongs to another candidate",
                details={"obligation_id": item.obligation_id},
            )

    material_clauses = tuple(
        clause for clause in clauses if clause.materiality == "GEOMETRY_CHANGING"
    )
    uncovered = [
        clause.clause_id
        for clause in material_clauses
        if not any(clause.clause_id in item.clause_ids for item in active)
    ]
    if uncovered:
        raise WorkbenchFailure(
            "missing_decision_obligation",
            "every material request clause requires obligation coverage",
            details={"clause_ids": uncovered},
        )

    open_items = tuple(
        item
        for item in active
        if item.status == "OPEN" and item.materiality == "GEOMETRY_CHANGING"
    )
    selected_unverified = tuple(
        item for item in active if item.status == "UNVERIFIED_SELECTION"
    )
    if open_items:
        raise WorkbenchFailure(
            "unresolved_decision_obligations",
            "material decision obligations remain open",
            details={"obligation_ids": [item.obligation_id for item in open_items]},
        )
    if selected_unverified:
        ineligible: list[str] = []
        for item in selected_unverified:
            eligible, reasons = unverified_selection_eligibility(
                item, clauses, checks
            )
            item_limitations = tuple(
                (critic_limitations or {}).get(item.obligation_id, ())
            )
            infeasible_comparison = (
                reasons == ("material_alternatives_not_compared",)
                and any(
                    "infeasible" in limitation.lower()
                    or "could not construct" in limitation.lower()
                    for limitation in item_limitations
                )
            )
            if not item_limitations or not (eligible or infeasible_comparison):
                ineligible.append(item.obligation_id)
        if run_mode != "submission" or ineligible:
            raise WorkbenchFailure(
                "unverified_selection_forbidden",
                "unverified selection is not eligible for this run or obligation",
                details={"obligation_ids": ineligible},
            )
        if critic_recommendation != "select_unverified":
            raise WorkbenchFailure(
                "critic_unverified_selection_required",
                "critic must explicitly select the unverified outcome",
            )
    elif critic_recommendation != "finalize":
        raise WorkbenchFailure(
            "critic_revision_required",
            "critic did not recommend verified finalization",
            details={"recommendation": critic_recommendation},
        )

    limitations: list[str] = []
    for item in selected_unverified:
        limitations.extend((critic_limitations or {}).get(item.obligation_id, ()))
    for clause in material_clauses:
        check = checks_by_clause.get(clause.clause_id)
        if check is None:
            limitations.append(f"{clause.clause_id}: no candidate clause check")
        elif check.result == "UNKNOWN":
            limitations.append(f"{clause.clause_id}: not mechanically verified")
            limitations.extend(
                f"{clause.clause_id}: {item}" for item in check.limitations
            )
        elif check.result == "SUPPORTED":
            limitations.extend(
                f"{clause.clause_id}: {item}" for item in check.limitations
            )
    outcome = "UNVERIFIED_SELECTION" if selected_unverified else "VERIFIED"
    return FinalizationDecision(
        outcome=outcome,
        candidate_snapshot_id=candidate_snapshot_id,
        critic_evidence_id=critic_evidence_id,
        unresolved_obligation_ids=tuple(
            item.obligation_id for item in selected_unverified
        ),
        limitations=tuple(dict.fromkeys(limitations)),
        unverified_selections=tuple(
            {
                "obligation_id": item.obligation_id,
                "selected_alternative_id": item.selected_alternative_id,
                "rejected_alternative_ids": list(item.rejected_alternative_ids),
                "attempted_evidence_ids": list(item.attempted_evidence_ids),
            }
            for item in selected_unverified
        ),
    )
