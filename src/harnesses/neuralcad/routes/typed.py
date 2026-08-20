"""Route adapter for the existing typed single-chain harness."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..models import (
    CandidateDisposition,
    EditTask,
    PredicateOutcome,
    RouteStatus,
    RouteTrial,
)
from ..observation import SharedObservation
from ..trace import file_sha256
from .base import Route
from .geometry import source_similarity

if TYPE_CHECKING:
    from ..runner import Harness


class TypedRoute(Route):
    """Convert one configured legacy Harness invocation into a route trial."""

    requires_snapshot = True

    def __init__(
        self,
        *,
        name: str,
        harness: Harness,
        requires_canonical_views: bool = True,
    ) -> None:
        if getattr(harness, "_routes", None) is not None:
            raise ValueError("TypedRoute requires a legacy Harness with routes=None")
        self.name = name
        self.harness = harness
        self.requires_canonical_views = requires_canonical_views

    def run_route(
        self,
        task: EditTask,
        output_dir: Path,
        observation: SharedObservation | None,
    ) -> RouteTrial:
        if observation is None:
            raise ValueError("Typed routes require a shared source observation")
        route_task = observation.task_for_typed_route(task)
        result = self.harness._attempt_single_chain(
            route_task,
            output_dir,
            snapshot=observation.snapshot,
        )
        execution = result.execution
        candidate_step = result.candidate_step or (
            execution.output_step_path if execution is not None else None
        )
        candidate_stl = result.candidate_stl or (
            execution.output_stl_path if execution is not None else None
        )
        if candidate_step is None and result.certification_attempts:
            preserved = Path(result.certification_attempts[-1].candidate_step_path)
            preserved_stl = preserved.with_suffix(".stl")
            if preserved.is_file():
                candidate_step = str(preserved)
                candidate_stl = str(preserved_stl) if preserved_stl.is_file() else None
        produced = candidate_step is not None and Path(candidate_step).is_file()
        candidate_stl_path = Path(candidate_stl) if candidate_stl is not None else None
        disposition = result.candidate_disposition
        if produced and disposition == CandidateDisposition.NONE:
            disposition = (
                CandidateDisposition.PARTIAL
                if execution is not None and not execution.complete
                else CandidateDisposition.BEST_EFFORT
            )
        obligation_total, obligation_executed = _obligation_counts(result)
        hard_total, hard_passed = _predicate_counts(result)
        usage = result.token_usage
        return RouteTrial(
            route=self.name,
            status=RouteStatus.PRODUCED if produced else RouteStatus.EMPTY,
            disposition=disposition if produced else CandidateDisposition.NONE,
            candidate_step=candidate_step if produced else None,
            candidate_stl=candidate_stl if produced else None,
            candidate_sha256=(file_sha256(Path(candidate_step)) if produced else None),
            harness_status=result.status,
            failure_stage=result.failure_stage,
            error=result.error,
            obligation_total=obligation_total,
            obligation_executed=obligation_executed,
            hard_predicates_total=hard_total,
            hard_predicates_passed=hard_passed,
            source_similarity=(
                source_similarity(task, output_dir, candidate_stl_path)
                if produced
                else None
            ),
            model_calls=usage.model_calls if usage is not None else 0,
            attempt_count=len(result.attempts),
            input_tokens=usage.input_tokens if usage is not None else 0,
            output_tokens=usage.output_tokens if usage is not None else 0,
            duration_ms=usage.duration_ms if usage is not None else 0,
            artifact_dir=str(output_dir.resolve()),
            result=result,
        )


def _obligation_counts(result) -> tuple[int, int]:  # type: ignore[no-untyped-def]
    if result.certification is not None:
        obligations = result.certification.obligations
        return len(obligations), sum(
            bool(item.executed_step_ids) for item in obligations
        )
    if result.plan is None:
        return 0, 0
    total = len(result.plan.obligations)
    executed_ids = (
        {
            obligation_id
            for step in result.execution.steps
            for obligation_id in step.obligation_ids
        }
        if result.execution is not None
        else set()
    )
    return total, len(
        {item.obligation_id for item in result.plan.obligations} & executed_ids
    )


def _predicate_counts(result) -> tuple[int, int]:  # type: ignore[no-untyped-def]
    if result.certification is None:
        return 0, 0
    evidence = [
        predicate
        for obligation in result.certification.obligations
        for predicate in obligation.predicate_evidence
        if predicate.hard
    ]
    return len(evidence), sum(
        predicate.outcome == PredicateOutcome.PASS for predicate in evidence
    )
