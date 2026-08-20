"""Execute and rank bounded ambiguity branches without reference geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .certification import (
    CandidateReviewer,
    build_candidate_review_packet,
    certify_candidate,
)
from .executor import execute_plan
from .models import (
    CandidateReview,
    CheckIssue,
    EditTask,
    PlanVariant,
    ReviewDecision,
    SceneSnapshot,
    VariantAssessment,
    VariantTrial,
)


@dataclass(frozen=True)
class VariantEvaluation:
    """Private selection result consumed by :class:`Harness`."""

    trials: tuple[VariantTrial, ...]
    selected_variant: PlanVariant | None

    @property
    def selected_trial(self) -> VariantTrial | None:
        return next((trial for trial in self.trials if trial.selected), None)


def evaluate_variants(
    task: EditTask,
    snapshot: SceneSnapshot,
    variants: tuple[PlanVariant, ...],
    assessments: tuple[VariantAssessment, ...],
    hard_issues: dict[str, tuple[CheckIssue, ...]],
    output_dir: Path,
    *,
    reviewer: CandidateReviewer | None = None,
) -> VariantEvaluation:
    """Run every hard-valid branch, then apply the frozen priority order."""

    assessment_by_id = {item.variant_id: item for item in assessments}
    trials: list[VariantTrial] = []
    for variant_index, variant in enumerate(variants, start=1):
        assessment = assessment_by_id.get(variant.variant_id)
        source_preflight = assessment is not None and assessment.preflight_passed
        issues = hard_issues.get(variant.variant_id, ())
        if not source_preflight or issues:
            trials.append(
                VariantTrial(
                    variant_id=variant.variant_id,
                    source_preflight_passed=source_preflight,
                    hard_constraints_passed=False,
                    issues=(assessment.issues if assessment is not None else ())
                    + issues,
                    error="Variant failed source preflight or a hard harness constraint.",
                )
            )
            continue

        trial_dir = output_dir / (
            f"{variant_index:02d}-{_safe_variant_dirname(variant.variant_id)}"
        )
        execution_dir = trial_dir / "execution"
        execution_dir.mkdir(parents=True, exist_ok=False)
        try:
            execution = execute_plan(task, snapshot, variant.plan, execution_dir)
        except Exception as exc:  # noqa: BLE001 - one failed branch is evidence
            trials.append(
                VariantTrial(
                    variant_id=variant.variant_id,
                    source_preflight_passed=True,
                    hard_constraints_passed=True,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        certification = certify_candidate(task, snapshot, variant.plan, execution)
        deterministic_checks = certification.deterministic_checks
        deterministic_passed = (
            execution.valid
            and execution.complete
            and all(check.passed for check in deterministic_checks)
        )
        review: CandidateReview | None = None
        review_passed: bool | None = None
        review_error: str | None = None
        if reviewer is not None:
            try:
                packet = build_candidate_review_packet(
                    task,
                    snapshot,
                    variant.plan,
                    execution,
                    trial_dir / "review",
                )
                review = reviewer.review(packet)
                review_passed = review.decision == ReviewDecision.ACCEPT
            except Exception as exc:  # noqa: BLE001 - retain the useful candidate
                review_passed = False
                review_error = f"{type(exc).__name__}: {exc}"

        trials.append(
            VariantTrial(
                variant_id=variant.variant_id,
                source_preflight_passed=True,
                hard_constraints_passed=True,
                deterministic_geometry_passed=deterministic_passed,
                semantic_postconditions_passed=certification.request_complete,
                visual_review_passed=review_passed,
                edit_magnitude_mm3=abs(execution.volume_delta_mm3),
                execution=execution,
                certification=certification,
                review=review,
                error=review_error,
            )
        )

    selected_index = _selected_index(trials)
    if selected_index is None:
        return VariantEvaluation(trials=tuple(trials), selected_variant=None)
    trials[selected_index] = trials[selected_index].model_copy(
        update={"selected": True}
    )
    selected_id = trials[selected_index].variant_id
    selected_variant = next(
        variant for variant in variants if variant.variant_id == selected_id
    )
    return VariantEvaluation(
        trials=tuple(trials),
        selected_variant=selected_variant,
    )


def _selected_index(trials: list[VariantTrial]) -> int | None:
    executable = [
        (index, trial)
        for index, trial in enumerate(trials)
        if trial.execution is not None and trial.hard_constraints_passed
    ]
    if not executable:
        return None
    return max(
        executable,
        key=lambda item: (
            item[1].deterministic_geometry_passed,
            item[1].semantic_postconditions_passed,
            item[1].visual_review_passed is not False,
            -(item[1].edit_magnitude_mm3 or 0.0),
            -item[0],
        ),
    )[0]


def _safe_variant_dirname(variant_id: str) -> str:
    safe = "".join(
        character if character.isalnum() else "-" for character in variant_id
    )
    return safe.strip("-") or "variant"


__all__ = ["VariantEvaluation", "evaluate_variants"]
