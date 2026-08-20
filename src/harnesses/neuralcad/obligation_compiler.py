"""Compiler-owned validation of request-obligation coverage."""

from __future__ import annotations

from .models import CheckIssue, EditTask, ObligationStatus, PlanDraft


def check_draft_obligations(
    task: EditTask,
    draft: PlanDraft,
) -> tuple[CheckIssue, ...]:
    """Require complete clause accounting when the task enables the ledger."""

    required = task.metadata.get("require_obligation_ledger") is True
    if not draft.obligations:
        if not required:
            return ()
        return (
            CheckIssue(
                code="missing_obligation_ledger",
                message="This run requires a request-obligation ledger before planning.",
            ),
        )

    issues: list[CheckIssue] = []
    identifiers = [item.obligation_id for item in draft.obligations]
    duplicates = sorted(
        identifier
        for identifier in set(identifiers)
        if identifiers.count(identifier) > 1
    )
    for identifier in duplicates:
        issues.append(
            CheckIssue(
                code="duplicate_obligation",
                message=f"Obligation {identifier!r} is declared more than once.",
            )
        )

    by_id = {item.obligation_id: item for item in draft.obligations}
    referenced_by: dict[str, list[str]] = {}
    for step in draft.steps:
        for obligation_id in step.obligation_ids:
            if obligation_id not in by_id:
                issues.append(
                    CheckIssue(
                        code="unknown_obligation_reference",
                        message=(
                            f"Step {step.step_id!r} references unknown obligation "
                            f"{obligation_id!r}."
                        ),
                        step_id=step.step_id,
                    )
                )
                continue
            referenced_by.setdefault(obligation_id, []).append(step.step_id)

    for obligation in draft.obligations:
        mapped_steps = referenced_by.get(obligation.obligation_id, [])
        if obligation.status == ObligationStatus.BLOCKED:
            if mapped_steps:
                issues.append(
                    CheckIssue(
                        code="blocked_obligation_has_step",
                        message=(
                            f"Blocked obligation {obligation.obligation_id!r} cannot "
                            "also be claimed by an executable step."
                        ),
                    )
                )
            question = obligation.clarification_question or (
                f"Clarify this blocked requirement: {obligation.requirement}"
            )
            issues.append(CheckIssue(code="blocked_obligation", message=question))
        elif not mapped_steps:
            issues.append(
                CheckIssue(
                    code="uncovered_obligation",
                    message=(
                        f"Obligation {obligation.obligation_id!r} is not mapped to "
                        f"any edit step: {obligation.requirement}"
                    ),
                )
            )
    return tuple(issues)
