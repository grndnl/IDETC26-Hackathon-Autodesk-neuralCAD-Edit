"""One bounded planner repair turn from semantic certification evidence.

The certification engine owns proof.  This module owns only the publication
decision that follows a failed proof: retain the candidate, translate repairable
evidence into the existing planner feedback shape, and allow at most one retry.
Infrastructure-integrity failures are held rather than blamed on the planner.
"""

from __future__ import annotations

from pydantic import JsonValue

from .models import (
    CertificationRepairAction,
    CertificationRepairDecision,
    CertificationResult,
    CertificationStatus,
    CheckIssue,
    PredicateOutcome,
)

_NON_REPAIRABLE_CODES = frozenset(
    {
        "candidate_hash_mismatch",
        "candidate_reobservation_failed",
        "certification_engine_error",
    }
)
_MAX_FEEDBACK_ITEMS = 8


class CertificationRepairEngine:
    """Route uncertified evidence through the existing planner feedback seam."""

    def __init__(self, *, max_repairs: int = 1) -> None:
        if max_repairs != 1:
            raise ValueError("The experimental certification loop allows one repair")
        self._max_repairs = max_repairs

    def decide(
        self,
        certification: CertificationResult,
        *,
        repairs_used: int,
        attempts_remaining: int,
    ) -> CertificationRepairDecision:
        if certification.status == CertificationStatus.CERTIFIED:
            return _hold(certification, "The candidate is already request-complete.")
        if repairs_used >= self._max_repairs:
            return _hold(
                certification,
                "The single certification-driven repair turn has already been used.",
            )
        if attempts_remaining < 1:
            return _hold(
                certification,
                "No planner attempt remains for certification-driven repair.",
            )

        feedback = _repair_feedback(certification)
        if not feedback:
            return _hold(
                certification,
                "Certification failed only on evidence that a planner retry cannot repair.",
            )
        return CertificationRepairDecision(
            action=CertificationRepairAction.RETRY,
            candidate_sha256=certification.candidate_sha256,
            reason=(
                "Retain the current candidate and permit one planner revision from "
                "hash-bound semantic evidence."
            ),
            feedback=feedback[:_MAX_FEEDBACK_ITEMS],
        )


def _hold(
    certification: CertificationResult,
    reason: str,
) -> CertificationRepairDecision:
    return CertificationRepairDecision(
        action=CertificationRepairAction.HOLD,
        candidate_sha256=certification.candidate_sha256,
        reason=reason,
    )


def _repair_feedback(
    certification: CertificationResult,
) -> tuple[CheckIssue, ...]:
    feedback: list[CheckIssue] = []
    predicate_keys: set[tuple[str, str]] = set()
    for obligation in certification.obligations:
        step_id = obligation.mapped_step_ids[0] if obligation.mapped_step_ids else None
        for evidence in obligation.predicate_evidence:
            if not evidence.hard or evidence.outcome == PredicateOutcome.PASS:
                continue
            predicate_keys.add((obligation.obligation_id, evidence.predicate_id))
            details: dict[str, JsonValue] = {
                "source": "semantic_certification",
                "candidate_sha256": certification.candidate_sha256,
                "obligation_id": obligation.obligation_id,
                "predicate_id": evidence.predicate_id,
                "predicate": evidence.predicate.value,
                "outcome": evidence.outcome.value,
                "expected": evidence.expected,
                "observed": evidence.observed,
            }
            feedback.append(
                CheckIssue(
                    code=f"certification_predicate_{evidence.outcome.value}",
                    message=(
                        f"Obligation {obligation.obligation_id} did not satisfy "
                        f"{evidence.predicate.value}: {evidence.message} Revise the "
                        "geometry-producing plan; do not weaken the request or its "
                        "expected predicate value."
                    ),
                    step_id=step_id,
                    details=details,
                )
            )

    for issue in certification.issues:
        if issue.code in _NON_REPAIRABLE_CODES:
            continue
        if (
            issue.obligation_id is not None
            and issue.predicate_id is not None
            and (issue.obligation_id, issue.predicate_id) in predicate_keys
        ):
            continue
        details = {
            "source": "semantic_certification",
            "candidate_sha256": certification.candidate_sha256,
            "obligation_id": issue.obligation_id,
            "predicate_id": issue.predicate_id,
            "certification_issue_code": issue.code,
        }
        feedback.append(
            CheckIssue(
                code=f"certification_{issue.code}",
                message=(
                    f"Semantic certification blocked publication: {issue.message} "
                    "Revise the plan without weakening the human request."
                ),
                details=details,
            )
        )
    return tuple(feedback)
