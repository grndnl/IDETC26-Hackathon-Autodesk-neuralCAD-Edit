"""Recover something defensible from a plan the obligation gate rejected.

``obligation_compiler.check_draft_obligations`` refuses a draft whose ledger
still contains a *blocked* request clause.  That refusal is correct as far as it
goes -- a blocked clause really is unanswered -- but the harness runs with
``InteractionPolicy(enabled=False)`` on this benchmark, so nobody will ever
answer the question.  Refusing then means shipping the unedited source, which
the benchmark scores 0.0 on the diff metric.  Doing nothing is never the answer
the requester wanted.

This module owns the two ways out, and keeps both of them honest:

``read_blocked_obligations``
    Decides whether a compilation failure is *a blocked clause* (which the
    planner can be asked to resolve autonomously, by committing to explicit
    assumptions) or *a malformed ledger* (which it cannot -- a duplicate ID or a
    dangling reference is an authoring defect, and the right feedback for it is
    the defect itself).

``reduce_to_satisfied_obligations`` / ``recover_partial_candidate``
    Salvage the part of the plan that was never blocked.  A draft with three
    satisfied clauses and one blocked clause carries three clauses' worth of
    executable work; the all-or-nothing gate throws all four away.  The reduced
    draft is re-compiled through the *same* compiler, so the runner never
    re-implements the compiler's rules -- it only removes the blocked clauses
    and asks again.

Nothing here decides whether the recovered candidate is good enough to publish.
That judgment belongs to the portfolio ranker, which weighs the candidate
against the ``passthrough`` floor on source-derived evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .certification import certify_candidate
from .compiler import CompilationError, compile_semantic_plan
from .executor import execute_plan
from .models import (
    CertificationResult,
    CheckIssue,
    DraftVariant,
    EditContract,
    EditPlan,
    EditTask,
    ExecutionResult,
    IntentDraftProposal,
    ObligationStatus,
    PlanDraft,
    SceneSnapshot,
)

#: Issue code for one request clause the planner could not answer from evidence.
BLOCKED_OBLIGATION_CODE = "blocked_obligation"

#: Issue code for a *blocked* clause that a step nonetheless claims.  The
#: compiler raises it alongside ``blocked_obligation`` for the same clause, so it
#: never appears alone.  It reports a wiring slip in an otherwise coherent
#: ledger -- the planner was being transparent about which step it *would* have
#: run -- and must not, by itself, disqualify the recovery path.
BLOCKED_OBLIGATION_WITH_STEP_CODE = "blocked_obligation_has_step"

#: The obligation-gate issue codes that describe a blocked request clause rather
#: than an invalid ledger.  ``duplicate_obligation``,
#: ``unknown_obligation_reference`` and ``missing_obligation_ledger`` are
#: deliberately absent: they mean the ledger itself is malformed, and asking the
#: planner to "replace every blocked obligation with variants" would answer a
#: question it did not ask.  ``uncovered_obligation`` is absent for the same
#: reason from the other side -- the planner declared a clause *executable* and
#: then failed to plan a step for it, which is an internal contradiction, not an
#: unanswerable question.
AUTONOMOUS_RECOVERABLE_CODES = frozenset(
    {
        BLOCKED_OBLIGATION_CODE,
        BLOCKED_OBLIGATION_WITH_STEP_CODE,
    }
)

#: How many extra planner attempts one route may spend committing autonomously.
#: One is enough to turn "I need an answer" into "here are my assumptions"; more
#: would multiply cost against a planner that has already refused twice.
MAX_AUTONOMOUS_ROUNDS = 1


@dataclass(frozen=True)
class BlockedObligationReport:
    """What a compilation failure says about unanswered request clauses."""

    questions: tuple[str, ...] = ()
    structural_notes: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        """True when the failure is recoverable by autonomous commitment."""

        return bool(self.questions)


def read_blocked_obligations(
    issues: tuple[CheckIssue, ...],
) -> BlockedObligationReport:
    """Classify one obligation-gate failure as blocked-clause or invalid.

    Returns a falsy report unless *every* issue describes a blocked clause and
    at least one of them carries a clarification question.  The questions are
    taken only from ``blocked_obligation`` issues so that a human-facing ticket
    never contains a validator complaint; the wiring complaints are returned
    separately as structural notes for the planner's own feedback.
    """

    if not issues:
        return BlockedObligationReport()
    if any(issue.code not in AUTONOMOUS_RECOVERABLE_CODES for issue in issues):
        return BlockedObligationReport()
    return BlockedObligationReport(
        questions=tuple(
            issue.message for issue in issues if issue.code == BLOCKED_OBLIGATION_CODE
        ),
        structural_notes=tuple(
            issue.message
            for issue in issues
            if issue.code == BLOCKED_OBLIGATION_WITH_STEP_CODE
        ),
    )


def autonomous_completion_feedback(
    report: BlockedObligationReport,
    *,
    max_variants: int,
) -> tuple[CheckIssue, ...]:
    """Build the replan instruction used when no requester can be asked."""

    message = (
        "Interaction is unavailable. Replace every blocked obligation with two "
        "or three assumption-explicit, source-feasible variants. Questions: "
        + " | ".join(report.questions)
    )
    if report.structural_notes:
        message += (
            " Also: never map an executable step to an obligation you leave "
            "blocked -- either resolve the obligation and keep the step, or "
            "drop the step. " + " ".join(report.structural_notes)
        )
    return (
        CheckIssue(
            code="autonomous_completion_required",
            message=message,
            details={
                "maximum_variants": max_variants,
                "blocked_obligation_count": len(report.questions),
                "blocked_obligations_with_steps": len(report.structural_notes),
            },
        ),
    )


class AutonomousAttemptBudget:
    """Attempt bookkeeping that can extend *only* for an autonomous round.

    The normal retry budget answers "how many times may the planner be wrong?".
    The autonomous round answers a different question -- "may the planner, once,
    convert its questions into assumptions?" -- and a route configured with
    ``max_attempts=1`` has no room for it, which makes the whole autonomous path
    dead code for the highest-quality route in the system.

    Raising ``max_attempts`` instead would buy that one round by also paying for
    an extra planner call on every *other* failure mode, for every route, on
    every request.  So the extension is granted here, at the single point that
    needs it, at most :data:`MAX_AUTONOMOUS_ROUNDS` times per route.  Every other
    retry site keeps comparing against the unextended ``max_attempts``.
    """

    def __init__(
        self,
        max_attempts: int,
        *,
        extra_rounds: int = MAX_AUTONOMOUS_ROUNDS,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if extra_rounds < 0:
            raise ValueError("extra_rounds must not be negative")
        self._extra_rounds = extra_rounds
        self._limit = max_attempts
        self._granted = 0

    @property
    def limit(self) -> int:
        """The highest attempt number the loop may currently reach."""

        return self._limit

    @property
    def rounds_granted(self) -> int:
        """How many extra autonomous attempts this route has been given."""

        return self._granted

    def grant(self, attempt: int) -> bool:
        """Report whether another attempt is available for an autonomous round.

        A normal attempt is used when one remains, so the extension is spent
        only by a route that would otherwise stop with nothing to show.
        """

        if attempt < self._limit:
            return True
        if self._granted >= self._extra_rounds:
            return False
        self._granted += 1
        self._limit += 1
        return True


@dataclass(frozen=True)
class ReducedPayload:
    """A planner payload with every blocked request clause removed."""

    payload: PlanDraft | IntentDraftProposal
    dropped_obligation_ids: tuple[str, ...]
    dropped_questions: tuple[str, ...]
    kept_obligation_ids: tuple[str, ...]
    dropped_step_ids: tuple[str, ...]


def reduce_to_satisfied_obligations(
    payload: object,
) -> ReducedPayload | None:
    """Drop blocked clauses and the steps that exist only to serve them.

    Returns ``None`` -- meaning "nothing partial to publish" -- whenever the
    remainder would not be a plan: no blocked clause to remove, no satisfied
    clause left, or no step left to execute.  The surviving draft is *not*
    validated here; it is handed back to the compiler, which owns the rules.
    """

    if isinstance(payload, PlanDraft):
        return _reduce_draft(payload)
    if isinstance(payload, IntentDraftProposal):
        return _reduce_proposal(payload)
    return None


def _reduce_draft(draft: PlanDraft) -> ReducedPayload | None:
    blocked = {
        obligation.obligation_id
        for obligation in draft.obligations
        if obligation.status == ObligationStatus.BLOCKED
    }
    if not blocked:
        return None
    kept_obligations = tuple(
        obligation
        for obligation in draft.obligations
        if obligation.obligation_id not in blocked
    )
    if not kept_obligations:
        return None
    kept_ids = {obligation.obligation_id for obligation in kept_obligations}
    kept_steps = []
    dropped_step_ids: list[str] = []
    for step in draft.steps:
        retained = tuple(
            obligation_id
            for obligation_id in step.obligation_ids
            if obligation_id in kept_ids
        )
        if not retained:
            dropped_step_ids.append(step.step_id)
            continue
        kept_steps.append(step.model_copy(update={"obligation_ids": retained}))
    if not kept_steps:
        return None
    dropped_questions = tuple(
        obligation.clarification_question
        or f"Clarify this blocked requirement: {obligation.requirement}"
        for obligation in draft.obligations
        if obligation.obligation_id in blocked
    )
    reduced = draft.model_copy(
        update={
            "obligations": kept_obligations,
            "steps": tuple(kept_steps),
        }
    )
    return ReducedPayload(
        payload=reduced,
        dropped_obligation_ids=tuple(sorted(blocked)),
        dropped_questions=dropped_questions,
        kept_obligation_ids=tuple(
            obligation.obligation_id for obligation in kept_obligations
        ),
        dropped_step_ids=tuple(dropped_step_ids),
    )


def _reduce_proposal(proposal: IntentDraftProposal) -> ReducedPayload | None:
    """Reduce every branch, or none of them.

    ``IntentDraftProposal`` validates its own variant count against the intent
    route, so dropping a branch would turn a bounded-variants proposal into an
    invalid one.  Keeping the branch count fixed avoids inventing a route the
    planner did not choose.
    """

    variants: list[DraftVariant] = []
    dropped_obligation_ids: set[str] = set()
    dropped_questions: list[str] = []
    kept_obligation_ids: set[str] = set()
    dropped_step_ids: set[str] = set()
    for variant in proposal.variants:
        reduced = _reduce_draft(variant.plan)
        if reduced is None:
            return None
        assert isinstance(reduced.payload, PlanDraft)
        variants.append(variant.model_copy(update={"plan": reduced.payload}))
        dropped_obligation_ids.update(reduced.dropped_obligation_ids)
        dropped_questions.extend(reduced.dropped_questions)
        kept_obligation_ids.update(reduced.kept_obligation_ids)
        dropped_step_ids.update(reduced.dropped_step_ids)
    return ReducedPayload(
        payload=proposal.model_copy(update={"variants": tuple(variants)}),
        dropped_obligation_ids=tuple(sorted(dropped_obligation_ids)),
        dropped_questions=tuple(dict.fromkeys(dropped_questions)),
        kept_obligation_ids=tuple(sorted(kept_obligation_ids)),
        dropped_step_ids=tuple(sorted(dropped_step_ids)),
    )


@dataclass(frozen=True)
class PartialObligationCandidate:
    """Executed geometry for the satisfied part of a partly blocked request."""

    plan: EditPlan
    execution: ExecutionResult
    certification: CertificationResult
    edit_contract: EditContract | None
    reduction: ReducedPayload

    def record(self) -> dict[str, object]:
        """Auditable evidence of what was published and what was left undone."""

        return {
            "published_obligation_ids": list(self.reduction.kept_obligation_ids),
            "dropped_obligation_ids": list(self.reduction.dropped_obligation_ids),
            "dropped_obligation_questions": list(self.reduction.dropped_questions),
            "dropped_step_ids": list(self.reduction.dropped_step_ids),
            "executed_step_ids": [step.step_id for step in self.execution.steps],
            "execution_complete": self.execution.complete,
            "certification_status": self.certification.status.value,
            "request_complete": self.certification.request_complete,
        }


def recover_partial_candidate(
    task: EditTask,
    snapshot: SceneSnapshot,
    reduction: ReducedPayload,
    output_dir: Path,
) -> PartialObligationCandidate | None:
    """Compile, execute and certify the satisfied part of a blocked plan.

    Returns ``None`` when the remainder does not compile or does not execute:
    a partly blocked plan is only worth publishing if the part that survives is
    real geometry, and the caller's existing failure path is the right answer
    otherwise. Every such refusal writes its own reason next to the attempt, so
    a route that recovered nothing still says *why* instead of only that it
    tried -- the difference between a diagnosable miss and a silent one.
    """

    try:
        compilation, contract = compile_semantic_plan(
            task,
            snapshot,
            reduction.payload,
        )
    except (CompilationError, ValueError, TypeError) as exc:
        _record_refusal(output_dir, "compilation", exc)
        return None
    try:
        execution = execute_plan(task, snapshot, compilation.plan, output_dir)
    except Exception as exc:  # noqa: BLE001 - kernel failures fall back to caller
        _record_refusal(output_dir, "execution", exc)
        return None
    if not execution.valid:
        _record_refusal(output_dir, "execution", None)
        return None
    certification = certify_candidate(task, snapshot, compilation.plan, execution)
    return PartialObligationCandidate(
        plan=compilation.plan,
        execution=execution,
        certification=certification,
        edit_contract=contract,
        reduction=reduction,
    )


def _record_refusal(
    output_dir: Path,
    stage: str,
    error: Exception | None,
) -> None:
    """Write why the reduced plan could not be published, beside the attempt.

    Recording evidence must never be the reason a run fails, so an unwritable
    artifact directory is swallowed: the caller's ``None`` already carries the
    outcome, and this only carries the reason.
    """

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "recovery_refusal.json").write_text(
            json.dumps(
                {
                    "stage": stage,
                    "error": (
                        f"{type(error).__name__}: {error}"
                        if error is not None
                        else "The reduced plan executed into invalid geometry."
                    ),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError:
        return
