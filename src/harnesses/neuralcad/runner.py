"""Deep harness implementation behind the public ``Harness.run`` interface."""

from __future__ import annotations

import concurrent.futures
import json
import shutil
import traceback
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import ValidationError

from .active_perception import FocusOutcome, PerceptionPacket
from .candidate_groups import CandidateGroupError, load_candidate_target_groups
from .capabilities import CAPABILITY_REGISTRY
from .certification import (
    CandidateReviewer,
    build_candidate_review_packet,
    certify_candidate,
)
from .certification_repair import CertificationRepairEngine
from .checker import check_plan
from .compiler import CompilationError, compile_semantic_plan
from .executor import ExecutionError, execute_plan
from .intent_router import (
    IntentStructureError,
    check_intent_structure,
    select_intent_variant,
)
from .interaction import (
    InteractionError,
    apply_interaction_resume,
    design_interaction_ticket,
    perception_interaction_ticket,
    target_interaction_ticket,
)
from .lifecycle import RunLifecycle
from .models import (
    AttemptSummary,
    CandidateReview,
    CandidateDisposition,
    ClarificationContract,
    CertificationAttempt,
    CertificationRepairAction,
    CheckIssue,
    EditContract,
    EditPlan,
    EditTask,
    GroundedEditTask,
    HarnessResult,
    HarnessStatus,
    IntentDraftProposal,
    IntentProposal,
    InteractionPolicy,
    InteractionReason,
    InteractionState,
    PlanDraft,
    PlanVariant,
    PlannerMetadata,
    ReviewDecision,
    SceneSnapshot,
    RouteStatus,
    RouteTrial,
    SourceView,
    VariantAssessment,
)
from .obligation_recovery import (
    AutonomousAttemptBudget,
    ReducedPayload,
    autonomous_completion_feedback,
    read_blocked_obligations,
    recover_partial_candidate,
    reduce_to_satisfied_obligations,
)
from .portfolio import publish_route_candidates, rank_portfolio
from .plan_normalization import normalize_plan_payload
from .request_decomposition import RequestDecomposer, run_decomposed
from .routes import Route
from .routes.cross_review import CrossRouteReviewer, review_route_trials
from .routes.passthrough import PassthroughRoute
from .observer import inspect_step
from .observation import prepare_shared_observation
from .target_arbitration import build_target_challenge
from .trace import TraceRecorder, file_sha256, harness_code_sha256
from .usage import sum_token_usage, token_usage_from_trace
from .target_audit import build_target_audit
from .target_contract import (
    SemanticTargetContract,
    SemanticTargetContractor,
    TargetContractStatus,
)
from .variant_evaluation import evaluate_variants

PlanPayload = (
    EditPlan
    | IntentProposal
    | PlanDraft
    | IntentDraftProposal
    | Mapping[str, Any]
    | str
)


class ClarificationRequired(RuntimeError):
    """Stop safely when supplied evidence does not identify one edit."""

    def __init__(
        self,
        questions: tuple[str, ...],
        *,
        unresolved_parameters: tuple[str, ...] = (),
    ) -> None:
        if not questions:
            raise ValueError("At least one clarification question is required")
        self.questions = questions
        self.unresolved_parameters = unresolved_parameters
        super().__init__(" ".join(questions))


class Planner(Protocol):
    """Model adapter seam used by live and deterministic planners."""

    name: str
    metadata: PlannerMetadata

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> PlanPayload: ...


class PerceptionAdapter(Protocol):
    """Minimal active-perception seam accepted by the harness."""

    def perceive(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        output_dir: Path,
    ) -> PerceptionPacket: ...


class SemanticDiscoveryAdapter(Protocol):
    """Interpret the scene, then install source-frozen candidate groups."""

    name: str

    def prepare(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        output_dir: Path,
    ) -> EditTask: ...


def _parse_payload(
    payload: PlanPayload,
    *,
    waive_single_branch: bool = False,
) -> EditPlan | IntentProposal | PlanDraft | IntentDraftProposal:
    if isinstance(payload, (EditPlan, IntentProposal, PlanDraft, IntentDraftProposal)):
        return payload
    if isinstance(payload, str):
        parsed = json.loads(payload)
        if not isinstance(parsed, Mapping):
            raise TypeError(
                f"Planner returned {type(parsed).__name__}, expected an object"
            )
        payload = parsed
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Planner returned {type(payload).__name__}, expected an object"
        )
    data = dict(payload)
    if "contract" in data or "variants" in data:
        structure_issues = check_intent_structure(
            data,
            waive_single_branch=waive_single_branch,
        )
        if structure_issues:
            raise IntentStructureError(structure_issues)
        variants = data.get("variants")
        if isinstance(variants, (list, tuple)) and variants:
            first = variants[0]
            if isinstance(first, Mapping):
                draft = first.get("plan")
                if isinstance(draft, Mapping) and "task_summary" in draft:
                    return IntentDraftProposal.model_validate(
                        data,
                        context={"waive_single_branch": waive_single_branch},
                    )
        return IntentProposal.model_validate(
            data,
            context={"waive_single_branch": waive_single_branch},
        )
    if "task_summary" in data:
        return PlanDraft.model_validate(data)
    return EditPlan.model_validate(data)


def _normalization_mapping(payload: PlanPayload) -> Mapping[str, Any]:
    if isinstance(payload, (EditPlan, IntentProposal, PlanDraft, IntentDraftProposal)):
        return payload.model_dump(mode="json")
    if isinstance(payload, str):
        parsed = json.loads(payload)
        if not isinstance(parsed, Mapping):
            raise TypeError(f"Planner returned non-object {type(parsed).__name__}")
        return parsed
    if not isinstance(payload, Mapping):
        raise TypeError(f"Planner returned {type(payload).__name__}, expected object")
    return payload


def _issue(code: str, message: str) -> tuple[CheckIssue, ...]:
    return (CheckIssue(code=code, message=message),)


def _record_autonomous_round(
    recorder: TraceRecorder,
    attempt: int,
    budget: AutonomousAttemptBudget,
    stage: Literal["design", "obligation"],
) -> None:
    """Record that a replan was asked to commit rather than to ask."""

    recorder.write_json(
        f"autonomous_round_attempt_{attempt:02d}.json",
        {
            "stage": stage,
            "attempt": attempt,
            "next_attempt": attempt + 1,
            "attempt_limit": budget.limit,
            "extra_rounds_granted": budget.rounds_granted,
        },
    )


def _record_adapter_calls(
    recorder: TraceRecorder,
    adapter: object,
    prefix: str,
) -> None:
    """Drain optional live-provider evidence without widening core protocols."""

    drain = getattr(adapter, "drain_call_records", None)
    if not callable(drain):
        return
    for index, record in enumerate(drain(), start=1):
        recorder.write_model(f"{prefix}_model_call_{index:02d}.json", record)


def _validate_semantic_discovery_task(before: EditTask, after: EditTask) -> None:
    """Allow evidence enrichment while preserving the request and source boundary."""

    if before.request_id != after.request_id:
        raise ValueError("Semantic discovery changed the request ID")
    if before.instruction != after.instruction:
        raise ValueError("Semantic discovery changed the instruction")
    if (
        before.step_path.expanduser().resolve()
        != after.step_path.expanduser().resolve()
    ):
        raise ValueError("Semantic discovery changed the source STEP path")


def _snapshot_with_task_views(
    snapshot: SceneSnapshot,
    task: EditTask,
) -> SceneSnapshot:
    """Rebind only immutable view evidence without re-inspecting source geometry."""

    source_path = task.step_path.expanduser().resolve()
    if file_sha256(source_path) != snapshot.source_sha256:
        raise ValueError("Enriched task no longer matches the injected source snapshot")
    views = []
    for name, raw_path in sorted(task.source_views.items()):
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Source view does not exist: {path}")
        views.append(SourceView(name=name, path=str(path), sha256=file_sha256(path)))
    return snapshot.model_copy(update={"views": tuple(views)})


class Harness:
    """Observe, preflight, and optionally execute one CAD edit task."""

    def __init__(
        self,
        planner: Planner | None = None,
        max_attempts: int = 3,
        *,
        execute: bool = False,
        reviewer: CandidateReviewer | None = None,
        semantic_discovery: SemanticDiscoveryAdapter | None = None,
        perception: PerceptionAdapter | None = None,
        target_contractor: SemanticTargetContractor | None = None,
        certification_repair: bool = False,
        interaction_policy: InteractionPolicy | None = None,
        routes: Sequence[Route] | None = None,
        early_exit_on_certified: bool = False,
        cross_route_reviewer: CrossRouteReviewer | None = None,
        normalize_plans: bool = False,
        decompose_requests: bool = False,
        request_decomposer: RequestDecomposer | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if request_decomposer is not None and not decompose_requests:
            raise ValueError("A request decomposer requires decompose_requests=True")
        if reviewer is not None and not execute:
            raise ValueError("Candidate review requires execute=True")
        if target_contractor is not None and perception is None:
            raise ValueError("Semantic target contracting requires active perception")
        if certification_repair and not execute:
            raise ValueError("Certification repair requires execute=True")
        self._planner = planner
        self._max_attempts = max_attempts
        self._execute = execute
        self._reviewer = reviewer
        self._semantic_discovery = semantic_discovery
        self._perception = perception
        self._target_contractor = target_contractor
        self._interaction_policy = interaction_policy or InteractionPolicy()
        self._certification_repair = (
            CertificationRepairEngine() if certification_repair else None
        )
        if routes is None:
            self._routes = None
        else:
            configured_routes = tuple(routes)
            names = [route.name for route in configured_routes]
            if len(names) != len(set(names)):
                raise ValueError("Portfolio route names must be unique")
            self._routes = (
                configured_routes
                if "passthrough" in names
                else (*configured_routes, PassthroughRoute())
            )
        self._early_exit_on_certified = early_exit_on_certified
        self._cross_route_reviewer = cross_route_reviewer
        self._normalize_plans = normalize_plans
        # The planner adapter runs the first strict parse, upstream of the pass
        # below. Propagate the same setting so a payload the harness can repair
        # is repaired there too, and so an ablation with the flag off keeps
        # normalization off at every layer.
        follow_normalize_plans = getattr(planner, "set_normalize_plans", None)
        if callable(follow_normalize_plans):
            follow_normalize_plans(normalize_plans)
        self._decompose_requests = decompose_requests
        self._request_decomposer = request_decomposer

    def run(self, task: EditTask, output_dir: Path) -> HarnessResult:
        if not self._decompose_requests:
            return self._run_once(task, output_dir)
        return run_decomposed(
            task,
            output_dir,
            decomposer=self._request_decomposer,
            run_once=self._run_once,
        )

    def _run_once(self, task: EditTask, output_dir: Path) -> HarnessResult:
        if self._routes is None:
            return self._attempt_single_chain(task, output_dir)
        recorder = TraceRecorder(output_dir)
        requires_snapshot = self._cross_route_reviewer is not None or any(
            route.requires_snapshot for route in self._routes
        )
        observation = None
        if requires_snapshot:
            try:
                observation = prepare_shared_observation(
                    task,
                    recorder.output_dir,
                    require_canonical_views=any(
                        route.requires_canonical_views for route in self._routes
                    ),
                    use_disk_cache=(
                        task.metadata.get("no_observation_cache") is not True
                    ),
                )
            except Exception:  # noqa: BLE001 - independent routes still run
                recorder.write_json(
                    "observation_failure.json",
                    {
                        "error": traceback.format_exc(),
                        "stage": "observation",
                    },
                )
        trials = self._attempt_portfolio_routes(
            task,
            recorder.output_dir,
            observation,
        )
        trials = list(
            publish_route_candidates(trials, recorder.output_dir / "candidates")
        )
        if self._cross_route_reviewer is not None:
            trials = list(
                review_route_trials(
                    task,
                    observation.snapshot if observation is not None else None,
                    trials,
                    self._cross_route_reviewer,
                    recorder.output_dir / "cross_route_review",
                )
            )
        selection = rank_portfolio(trials, request_text=task.instruction)
        winner = selection.winner
        candidate_step = recorder.output_dir / "candidate.step"
        candidate_stl = recorder.output_dir / "candidate.stl"
        assert winner.candidate_step is not None
        shutil.copyfile(winner.candidate_step, candidate_step)
        published_stl: str | None = None
        if winner.candidate_stl is not None:
            shutil.copyfile(winner.candidate_stl, candidate_stl)
            published_stl = str(candidate_stl)
        if winner.result is None:
            raise RuntimeError("A produced route must carry a HarnessResult")
        result = winner.result.model_copy(
            update={
                "artifact_dir": str(recorder.output_dir),
                "route_trials": tuple(trials),
                "selected_route": winner.route,
                "selection_rule": selection.deciding_rule,
                "candidate_disposition": winner.disposition,
                "candidate_step": str(candidate_step),
                "candidate_stl": published_stl,
                "token_usage": token_usage_from_trace(recorder.output_dir)
                or sum_token_usage(
                    trial.result.token_usage
                    for trial in trials
                    if trial.result is not None
                ),
            }
        )
        recorder.write_json(
            "portfolio.json",
            {
                "selected_route": winner.route,
                "deciding_rule": selection.deciding_rule,
                "magnitude_tiebreak_decision_count": int(
                    selection.deciding_rule == "magnitude_tiebreak"
                ),
                "ranking": selection.ranking,
                "trials": [trial.model_dump(mode="json") for trial in trials],
            },
        )
        recorder.write_model("result.json", result)
        return result

    def _attempt_portfolio_routes(
        self,
        task: EditTask,
        output_dir: Path,
        observation: object | None,
    ) -> list[RouteTrial]:
        assert self._routes is not None
        worker_routes = tuple(
            route for route in self._routes if route.name != "passthrough"
        )
        passthrough = next(
            route for route in self._routes if route.name == "passthrough"
        )
        if not worker_routes:
            return [
                passthrough.attempt(
                    task,
                    output_dir / "routes" / passthrough.name,
                    observation,
                )
            ]
        trials_by_route: dict[str, RouteTrial] = {}
        futures: dict[str, concurrent.futures.Future[RouteTrial]] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(worker_routes),
            thread_name_prefix="neuralcad-route",
        ) as executor:
            for route in worker_routes:
                route_dir = output_dir / "routes" / route.name
                futures[route.name] = executor.submit(
                    route.attempt,
                    task,
                    route_dir,
                    observation,
                )
            trials_by_route[passthrough.name] = passthrough.attempt(
                task,
                output_dir / "routes" / passthrough.name,
                observation,
            )
            for route in worker_routes:
                try:
                    trials_by_route[route.name] = futures[route.name].result()
                except Exception:  # noqa: BLE001 - preserve escaped worker evidence
                    route_dir = output_dir / "routes" / route.name
                    error = traceback.format_exc()
                    route_dir.mkdir(parents=True, exist_ok=True)
                    (route_dir / "error.txt").write_text(error, encoding="utf-8")
                    trials_by_route[route.name] = RouteTrial(
                        route=route.name,
                        status=RouteStatus.ERROR,
                        disposition=CandidateDisposition.NONE,
                        error=error,
                        artifact_dir=str(route_dir.resolve()),
                    )
        return [trials_by_route[route.name] for route in self._routes]

    def _attempt_single_chain(
        self,
        task: EditTask,
        output_dir: Path,
        *,
        snapshot: SceneSnapshot | None = None,
    ) -> HarnessResult:
        recorder = TraceRecorder(output_dir)
        planner_name = (
            self._planner.name if self._planner is not None else "observation-only"
        )
        reviewer_name = self._reviewer.name if self._reviewer is not None else None
        lifecycle = RunLifecycle(
            recorder,
            task.request_id,
            planner_name,
            reviewer_name,
        )
        try:
            return self._attempt_single_chain_body(
                task,
                recorder,
                lifecycle,
                planner_name,
                reviewer_name,
                snapshot=snapshot,
            )
        except Exception:  # noqa: BLE001 - outermost experiment evidence net
            error = traceback.format_exc()
            recorder.write_json(
                "orchestration_failure.json",
                {"error": error, "stage": "orchestration"},
            )
            return lifecycle.finish(
                HarnessStatus.FAILED,
                failure_stage="orchestration",
                error=error,
            )

    def _attempt_single_chain_body(
        self,
        task: EditTask,
        recorder: TraceRecorder,
        lifecycle: RunLifecycle,
        planner_name: str,
        reviewer_name: str | None,
        *,
        snapshot: SceneSnapshot | None,
    ) -> HarnessResult:
        snapshot_was_injected = snapshot is not None
        perception_name = (
            type(self._perception).__name__ if self._perception is not None else None
        )
        semantic_discovery_name = (
            self._semantic_discovery.name
            if self._semantic_discovery is not None
            else None
        )
        source_path = task.step_path.expanduser().resolve()
        recorder.write_json(
            "run.json",
            {
                "planner_name": planner_name,
                "planner_metadata": (
                    self._planner.metadata.model_dump(mode="json")
                    if self._planner is not None
                    else None
                ),
                "max_attempts": self._max_attempts,
                "execute": self._execute,
                "reviewer_name": reviewer_name,
                "perception_name": perception_name,
                "semantic_discovery_name": semantic_discovery_name,
                "certification_repair": self._certification_repair is not None,
                "interaction_policy": self._interaction_policy.model_dump(mode="json"),
                "harness_code_sha256": harness_code_sha256(),
                "input_sha256": file_sha256(source_path)
                if source_path.is_file()
                else None,
            },
        )
        recorder.write_model("task.json", task)
        if snapshot is None:
            try:
                snapshot = inspect_step(task)
            except Exception as exc:  # noqa: BLE001 - failures are experiment evidence
                return lifecycle.finish(
                    HarnessStatus.FAILED,
                    failure_stage="inspect",
                    error=f"{type(exc).__name__}: {exc}",
                )
        elif snapshot.source_sha256 != file_sha256(source_path):
            return lifecycle.finish(
                HarnessStatus.FAILED,
                failure_stage="inspect",
                error="Injected snapshot does not match the source STEP hash",
            )

        recorder.write_model("snapshot.json", snapshot)
        try:
            interaction_resolution = apply_interaction_resume(
                task,
                snapshot,
                self._interaction_policy,
            )
        except InteractionError as exc:
            return lifecycle.finish(
                HarnessStatus.FAILED,
                snapshot=snapshot,
                failure_stage="interaction",
                error=str(exc),
            )
        resolved_task = interaction_resolution.task
        if self._semantic_discovery is not None:
            try:
                semantic_task = self._semantic_discovery.prepare(
                    resolved_task,
                    snapshot,
                    recorder.output_dir / "semantic_discovery",
                )
                _record_adapter_calls(
                    recorder,
                    self._semantic_discovery,
                    "semantic_discovery",
                )
                _validate_semantic_discovery_task(resolved_task, semantic_task)
                semantic_snapshot = (
                    _snapshot_with_task_views(snapshot, semantic_task)
                    if snapshot_was_injected
                    else inspect_step(semantic_task)
                )
                if semantic_snapshot.source_sha256 != snapshot.source_sha256:
                    raise ValueError("Semantic discovery replaced the source geometry")
                load_candidate_target_groups(semantic_task, semantic_snapshot)
                resolved_task = semantic_task
                snapshot = semantic_snapshot
                recorder.write_model("semantic_discovery_task.json", resolved_task)
                recorder.write_model(
                    "semantic_discovery_snapshot.json",
                    snapshot,
                )
            except Exception as exc:  # noqa: BLE001 - discovery failures are evidence
                _record_adapter_calls(
                    recorder,
                    self._semantic_discovery,
                    "semantic_discovery",
                )
                return lifecycle.finish(
                    HarnessStatus.FAILED,
                    snapshot=snapshot,
                    interaction_state=interaction_resolution.state,
                    clarification_contract=interaction_resolution.contract,
                    failure_stage="semantic_discovery",
                    error=f"{type(exc).__name__}: {exc}",
                )
        perception_outcome: Literal["focused", "ambiguous", "unavailable"] | None = None
        perception_artifact: str | None = None
        focused_group_ids: tuple[str, ...] | None = None
        semantic_target_contract: SemanticTargetContract | None = None
        target_contract_status: (
            Literal["locked", "clarification_required", "abstained"] | None
        ) = None
        target_contract_artifact: str | None = None
        interaction_state = interaction_resolution.state
        clarification_contract: ClarificationContract | None = (
            interaction_resolution.contract
        )
        interaction_assumptions: tuple[str, ...] = ()
        planning_task = resolved_task
        perception_source_task = resolved_task
        perception_source_snapshot = snapshot
        if self._perception is not None:
            try:
                packet = self._perception.perceive(
                    resolved_task,
                    snapshot,
                    recorder.output_dir / "active_perception",
                )
                _record_adapter_calls(recorder, self._perception, "perception")
            except Exception as exc:  # noqa: BLE001 - perception failures are evidence
                _record_adapter_calls(recorder, self._perception, "perception")
                return lifecycle.finish(
                    HarnessStatus.FAILED,
                    snapshot=snapshot,
                    interaction_state=interaction_state,
                    clarification_contract=clarification_contract,
                    failure_stage="perception",
                    error=f"{type(exc).__name__}: {exc}",
                )
            perception_outcome = packet.outcome.value
            perception_artifact = str(
                recorder.output_dir / "active_perception" / "04_perception_packet.json"
            )
            # A candidate that survived on a reduced group set is still a
            # candidate; record which groups the renderer could not show so a
            # downstream consumer can discount it. Recorded, not yet relied on.
            lifecycle.remember(perception_pruned_group_ids=packet.pruned_group_ids)
            if (
                self._target_contractor is None
                and packet.outcome != FocusOutcome.FOCUSED
            ):
                ambiguous = packet.outcome == FocusOutcome.AMBIGUOUS
                message = (
                    "Active perception retained multiple target hypotheses: "
                    + ", ".join(packet.selected_group_ids)
                    if ambiguous
                    else packet.report.error_message
                    or "Active perception could not ground a target."
                )
                if not ambiguous:
                    return lifecycle.finish(
                        HarnessStatus.FAILED,
                        snapshot=snapshot,
                        perception_outcome=perception_outcome,
                        perception_artifact=perception_artifact,
                        failure_stage="perception",
                        error=message,
                    )
                resumed_choice = resolved_task.metadata.get("interaction_target_choice")
                if isinstance(resumed_choice, str):
                    if resumed_choice not in packet.selected_group_ids:
                        return lifecycle.finish(
                            HarnessStatus.FAILED,
                            snapshot=snapshot,
                            perception_outcome=perception_outcome,
                            perception_artifact=perception_artifact,
                            interaction_state=interaction_state,
                            clarification_contract=clarification_contract,
                            failure_stage="interaction",
                            error="The resumed target is absent from fresh perception.",
                        )
                    focused_group_ids = (resumed_choice,)
                else:
                    next_round = (
                        clarification_contract.round + 1
                        if clarification_contract is not None
                        else 1
                    )
                    can_ask = (
                        self._interaction_policy.enabled
                        and interaction_state != InteractionState.FALLBACK
                        and next_round <= self._interaction_policy.max_rounds
                    )
                    if can_ask:
                        interaction_ticket = perception_interaction_ticket(
                            resolved_task,
                            snapshot,
                            packet,
                            round_number=next_round,
                            prior_contract=clarification_contract,
                        )
                        return lifecycle.finish(
                            HarnessStatus.CLARIFICATION_REQUIRED,
                            snapshot=snapshot,
                            perception_outcome=perception_outcome,
                            perception_artifact=perception_artifact,
                            interaction_ticket=interaction_ticket,
                            interaction_state=InteractionState.AWAITING_RESPONSE,
                            clarification_contract=clarification_contract,
                            clarification_questions=(message,),
                            unresolved_parameters=("target_choice",),
                            failure_stage="perception",
                            error=message,
                        )
                    interaction_state = (
                        InteractionState.FALLBACK
                        if interaction_state == InteractionState.FALLBACK
                        or next_round > self._interaction_policy.max_rounds
                        else InteractionState.AUTONOMOUS
                    )
                    focused_group_ids = packet.selected_group_ids
            if self._target_contractor is not None:
                target_outcome = self._target_contractor.resolve(
                    resolved_task,
                    snapshot,
                    packet,
                )
                recorder.write_model("target_contract.json", target_outcome)
                target_contract_status = target_outcome.status.value
                target_contract_artifact = str(
                    recorder.output_dir / "target_contract.json"
                )
                if target_outcome.status == TargetContractStatus.CLARIFICATION_REQUIRED:
                    assert target_outcome.clarification is not None
                    ticket = target_outcome.clarification
                    choices = "; ".join(
                        f"{candidate.group_id}: {candidate.description}"
                        for candidate in ticket.candidates
                    )
                    question = f"{ticket.question} Choices: {choices}"
                    next_round = (
                        clarification_contract.round + 1
                        if clarification_contract is not None
                        else 1
                    )
                    can_ask = (
                        self._interaction_policy.enabled
                        and interaction_state != InteractionState.FALLBACK
                        and next_round <= self._interaction_policy.max_rounds
                    )
                    if can_ask:
                        interaction_ticket = target_interaction_ticket(
                            resolved_task,
                            snapshot,
                            ticket,
                            packet,
                            round_number=next_round,
                            prior_contract=clarification_contract,
                        )
                        return lifecycle.finish(
                            HarnessStatus.CLARIFICATION_REQUIRED,
                            snapshot=snapshot,
                            perception_outcome=perception_outcome,
                            perception_artifact=perception_artifact,
                            target_contract_status=target_contract_status,
                            target_contract_artifact=target_contract_artifact,
                            target_clarification_ticket_id=ticket.ticket_id,
                            target_clarification_candidate_ids=tuple(
                                candidate.group_id for candidate in ticket.candidates
                            ),
                            interaction_ticket=interaction_ticket,
                            interaction_state=InteractionState.AWAITING_RESPONSE,
                            clarification_contract=clarification_contract,
                            clarification_questions=(question,),
                            unresolved_parameters=("target_choice",),
                            failure_stage="target_contract",
                            error=question,
                        )
                    interaction_state = (
                        InteractionState.FALLBACK
                        if interaction_state == InteractionState.FALLBACK
                        or next_round > self._interaction_policy.max_rounds
                        else InteractionState.AUTONOMOUS
                    )
                    focused_group_ids = packet.selected_group_ids
                elif target_outcome.status == TargetContractStatus.ABSTAINED:
                    assert target_outcome.failure is not None
                    return lifecycle.finish(
                        HarnessStatus.FAILED,
                        snapshot=snapshot,
                        perception_outcome=perception_outcome,
                        perception_artifact=perception_artifact,
                        target_contract_status=target_contract_status,
                        target_contract_artifact=target_contract_artifact,
                        interaction_state=interaction_state,
                        clarification_contract=clarification_contract,
                        failure_stage="target_contract",
                        error=target_outcome.failure.message,
                    )
                else:
                    assert target_outcome.contract is not None
                    semantic_target_contract = target_outcome.contract
                    focused_group_ids = (semantic_target_contract.selected_group_id,)
            else:
                focused_group_ids = focused_group_ids or packet.selected_group_ids
            planning_task, snapshot = _apply_perception(
                resolved_task,
                snapshot,
                packet,
                selected_group_ids=focused_group_ids,
                semantic_target_contract=semantic_target_contract,
            )
            recorder.write_model("planning_task.json", planning_task)
            recorder.write_model("planning_snapshot.json", snapshot)
        lifecycle.remember(
            snapshot=snapshot,
            perception_outcome=perception_outcome,
            perception_artifact=perception_artifact,
            target_contract_status=target_contract_status,
            target_contract_artifact=target_contract_artifact,
            interaction_state=interaction_state,
            clarification_contract=clarification_contract,
        )
        if self._planner is None:
            return lifecycle.finish(HarnessStatus.OBSERVED)

        attempts: list[AttemptSummary] = []
        candidate_reviews: list[CandidateReview] = []
        certification_attempts: list[CertificationAttempt] = []
        certification_repairs_used = 0
        attempt_scoped_execution = (
            self._reviewer is not None or self._certification_repair is not None
        )
        feedback: tuple[CheckIssue, ...] = ()
        last_stage: Literal[
            "planner",
            "schema",
            "preflight",
            "obligation",
            "feature_binding",
            "parameter_binding",
            "grounding",
            "execution",
            "verification",
        ] = "planner"
        last_error: str | None = None
        active_contract: EditContract | None = None
        active_variants: tuple[PlanVariant, ...] = ()
        active_assessments: tuple[VariantAssessment, ...] = ()
        active_selected_variant_id: str | None = None
        structured_repair_attempt: int | None = None
        target_challenge_used = False
        plan_normalizations = []
        # ``_max_attempts`` bounds how many times the planner may be *wrong*.
        # An autonomous round is not another wrong answer -- it is the one
        # chance to convert unanswerable questions into explicit assumptions --
        # so it draws on its own bounded extension instead of inflating the
        # retry budget every other failure mode also spends.
        attempt_budget = AutonomousAttemptBudget(self._max_attempts)
        obligation_partial: ReducedPayload | None = None
        attempt = 0
        while attempt < attempt_budget.limit:
            attempt += 1
            parsed_draft: PlanDraft | IntentDraftProposal | None = None
            try:
                raw = self._planner.propose(planning_task, snapshot, feedback)
            except ClarificationRequired as exc:
                next_round = (
                    clarification_contract.round + 1
                    if clarification_contract is not None
                    else 1
                )
                issue = CheckIssue(
                    code="clarification_required",
                    message=str(exc),
                )
                attempts.append(
                    AttemptSummary(
                        attempt=attempt,
                        terminal_stage="grounding",
                        passed=False,
                        issues=(issue,),
                    )
                )
                recorder.write_model(f"attempt_{attempt:02d}_result.json", attempts[-1])
                can_ask = (
                    self._interaction_policy.enabled
                    and interaction_state != InteractionState.FALLBACK
                    and next_round <= self._interaction_policy.max_rounds
                )
                if can_ask:
                    interaction_ticket = design_interaction_ticket(
                        resolved_task,
                        snapshot,
                        exc.questions,
                        self._interaction_policy,
                        round_number=next_round,
                        prior_contract=clarification_contract,
                    )
                    return lifecycle.finish(
                        HarnessStatus.CLARIFICATION_REQUIRED,
                        snapshot=snapshot,
                        attempts=tuple(attempts),
                        certification_attempts=tuple(certification_attempts),
                        interaction_ticket=interaction_ticket,
                        interaction_state=InteractionState.AWAITING_RESPONSE,
                        clarification_contract=clarification_contract,
                        clarification_questions=exc.questions,
                        unresolved_parameters=exc.unresolved_parameters,
                        failure_stage="grounding",
                        error=str(exc),
                        perception_outcome=perception_outcome,
                        perception_artifact=perception_artifact,
                        target_contract_status=target_contract_status,
                        target_contract_artifact=target_contract_artifact,
                    )
                interaction_state = (
                    InteractionState.FALLBACK
                    if interaction_state == InteractionState.FALLBACK
                    or next_round > self._interaction_policy.max_rounds
                    else InteractionState.AUTONOMOUS
                )
                feedback = (
                    CheckIssue(
                        code="autonomous_completion_required",
                        message=(
                            "Interaction is unavailable. Resolve the missing decisions "
                            "with two or three assumption-explicit variants, then let "
                            "the harness select a source-feasible candidate. Questions: "
                            + " | ".join(exc.questions)
                        ),
                        details={
                            "unresolved_parameters": list(exc.unresolved_parameters),
                            "maximum_variants": self._interaction_policy.max_variants,
                        },
                    ),
                )
                if attempt_budget.grant(attempt):
                    _record_autonomous_round(
                        recorder, attempt, attempt_budget, "design"
                    )
                    continue
                last_stage = "grounding"
                last_error = str(exc)
                break
            except Exception as exc:  # noqa: BLE001 - remote/model errors are evidence
                _record_adapter_calls(
                    recorder,
                    self._planner,
                    f"attempt_{attempt:02d}_planner",
                )
                last_stage = "planner"
                last_error = f"{type(exc).__name__}: {exc}"
                issues = _issue("planner_error", last_error)
                attempts.append(
                    AttemptSummary(
                        attempt=attempt,
                        terminal_stage="planner",
                        passed=False,
                        issues=issues,
                    )
                )
                recorder.write_model(f"attempt_{attempt:02d}_result.json", attempts[-1])
                if structured_repair_attempt == attempt:
                    break
                feedback = issues
                continue

            _record_adapter_calls(
                recorder,
                self._planner,
                f"attempt_{attempt:02d}_planner",
            )

            recorder.write_raw(attempt, raw)

            try:
                parse_payload = raw
                waive_single_branch = False
                if self._normalize_plans:
                    normalization = normalize_plan_payload(
                        _normalization_mapping(raw),
                        snapshot,
                        catalog=CAPABILITY_REGISTRY,
                    )
                    recorder.write_model(
                        f"attempt_{attempt:02d}_normalization.json",
                        normalization,
                    )
                    plan_normalizations.extend(normalization.normalizations)
                    lifecycle.remember(plan_normalizations=tuple(plan_normalizations))
                    parse_payload = normalization.payload
                    waive_single_branch = any(
                        item.rule == "variant_count_from_route"
                        for item in normalization.normalizations
                    )
                parsed = _parse_payload(
                    parse_payload,
                    waive_single_branch=waive_single_branch,
                )
                selection_issues: tuple[CheckIssue, ...] = ()
                if isinstance(parsed, (PlanDraft, IntentDraftProposal)):
                    parsed_draft = parsed
                    compilation, active_contract = compile_semantic_plan(
                        planning_task,
                        snapshot,
                        parsed,
                    )
                    active_variants = compilation.variants
                    active_assessments = compilation.variant_assessments
                    active_selected_variant_id = compilation.selected_variant_id
                    if interaction_state in {
                        InteractionState.AUTONOMOUS,
                        InteractionState.FALLBACK,
                    }:
                        interaction_assumptions = _selected_variant_assumptions(
                            active_variants,
                            active_selected_variant_id,
                        )
                    recorder.write_model(
                        f"attempt_{attempt:02d}_draft.json",
                        parsed,
                    )
                    recorder.write_model(
                        f"attempt_{attempt:02d}_compilation.json",
                        compilation,
                    )
                    plan = compilation.plan
                elif isinstance(parsed, IntentProposal):
                    selection = select_intent_variant(snapshot, parsed)
                    active_contract = parsed.contract
                    active_variants = parsed.variants
                    active_assessments = selection.assessments
                    active_selected_variant_id = (
                        selection.selected.variant_id
                        if selection.selected is not None
                        else None
                    )
                    if interaction_state in {
                        InteractionState.AUTONOMOUS,
                        InteractionState.FALLBACK,
                    }:
                        interaction_assumptions = _selected_variant_assumptions(
                            active_variants,
                            active_selected_variant_id,
                        )
                    recorder.write_model(
                        f"attempt_{attempt:02d}_proposal.json",
                        parsed,
                    )
                    recorder.write_json(
                        f"attempt_{attempt:02d}_variant_assessments.json",
                        [
                            assessment.model_dump(mode="json")
                            for assessment in selection.assessments
                        ],
                    )
                    selection_issues = selection.issues
                    if selection.selected is None:
                        plan = parsed.variants[0].plan
                    else:
                        plan = selection.selected.plan
                else:
                    active_contract = None
                    active_variants = ()
                    active_assessments = ()
                    active_selected_variant_id = None
                    plan = parsed
                recorder.write_model(f"attempt_{attempt:02d}_plan.json", plan)
                if task.metadata.get("render_target_audit") is True:
                    audit_dir = (
                        recorder.output_dir / f"target_audit_attempt_{attempt:02d}"
                    )
                    try:
                        build_target_audit(planning_task, snapshot, plan, audit_dir)
                    except Exception as exc:  # noqa: BLE001 - retain render evidence
                        audit_dir.mkdir(parents=True, exist_ok=True)
                        recorder.write_json(
                            f"target_audit_attempt_{attempt:02d}/failure.json",
                            {"error": f"{type(exc).__name__}: {exc}"},
                        )
            except CompilationError as exc:
                last_stage = _compilation_stage(exc.issues)
                last_error = str(exc)
                issues = exc.issues
                attempts.append(
                    AttemptSummary(
                        attempt=attempt,
                        terminal_stage=last_stage,
                        passed=False,
                        issues=issues,
                    )
                )
                recorder.write_model(f"attempt_{attempt:02d}_result.json", attempts[-1])
                blocked = read_blocked_obligations(issues)
                if blocked:
                    reduction = reduce_to_satisfied_obligations(parsed_draft)
                    if reduction is not None:
                        obligation_partial = reduction
                    questions = blocked.questions
                    next_round = (
                        clarification_contract.round + 1
                        if clarification_contract is not None
                        else 1
                    )
                    can_ask = (
                        self._interaction_policy.enabled
                        and interaction_state != InteractionState.FALLBACK
                        and next_round <= self._interaction_policy.max_rounds
                    )
                    if can_ask:
                        interaction_ticket = design_interaction_ticket(
                            resolved_task,
                            snapshot,
                            questions,
                            self._interaction_policy,
                            round_number=next_round,
                            prior_contract=clarification_contract,
                        )
                        return lifecycle.finish(
                            HarnessStatus.CLARIFICATION_REQUIRED,
                            snapshot=snapshot,
                            attempts=tuple(attempts),
                            certification_attempts=tuple(certification_attempts),
                            interaction_ticket=interaction_ticket,
                            interaction_state=InteractionState.AWAITING_RESPONSE,
                            clarification_contract=clarification_contract,
                            clarification_questions=questions,
                            failure_stage="obligation",
                            error=last_error,
                            perception_outcome=perception_outcome,
                            perception_artifact=perception_artifact,
                            target_contract_status=target_contract_status,
                            target_contract_artifact=target_contract_artifact,
                        )
                    interaction_state = (
                        InteractionState.FALLBACK
                        if interaction_state == InteractionState.FALLBACK
                        or next_round > self._interaction_policy.max_rounds
                        else InteractionState.AUTONOMOUS
                    )
                    feedback = autonomous_completion_feedback(
                        blocked,
                        max_variants=self._interaction_policy.max_variants,
                    )
                    if attempt_budget.grant(attempt):
                        _record_autonomous_round(
                            recorder,
                            attempt,
                            attempt_budget,
                            "obligation",
                        )
                        continue
                    break
                if structured_repair_attempt == attempt:
                    break
                feedback = issues
                continue
            except IntentStructureError as exc:
                last_stage = "schema"
                last_error = str(exc)
                issues = exc.issues
                attempts.append(
                    AttemptSummary(
                        attempt=attempt,
                        terminal_stage="schema",
                        passed=False,
                        issues=issues,
                    )
                )
                recorder.write_model(f"attempt_{attempt:02d}_result.json", attempts[-1])
                if structured_repair_attempt == attempt:
                    break
                if attempt < self._max_attempts:
                    structured_repair_attempt = attempt + 1
                feedback = issues
                continue
            except (TypeError, ValueError, ValidationError) as exc:
                last_stage = "schema"
                last_error = f"{type(exc).__name__}: {exc}"
                issues = _issue("schema_error", last_error)
                attempts.append(
                    AttemptSummary(
                        attempt=attempt,
                        terminal_stage="schema",
                        passed=False,
                        issues=issues,
                    )
                )
                recorder.write_model(f"attempt_{attempt:02d}_result.json", attempts[-1])
                if structured_repair_attempt == attempt:
                    break
                feedback = issues
                continue

            focus_issues = _focused_target_lock_issues(
                plan,
                focused_group_ids,
                allow_subset=interaction_state
                in {InteractionState.AUTONOMOUS, InteractionState.FALLBACK},
            )
            reconsider = getattr(self._perception, "reconsider", None)
            if (
                focus_issues
                and not target_challenge_used
                and attempt < self._max_attempts
                and semantic_target_contract is None
                and focused_group_ids
                and callable(reconsider)
            ):
                challenge = build_target_challenge(
                    perception_source_task,
                    perception_source_snapshot,
                    plan,
                    focused_group_ids,
                )
                if challenge is not None:
                    challenge_task = challenge.task
                    challenger_ids = challenge.challenger_group_ids
                    challenge_dir = (
                        recorder.output_dir / f"target_challenge_attempt_{attempt:02d}"
                    )
                    try:
                        challenge_packet = reconsider(
                            challenge_task,
                            perception_source_snapshot,
                            challenge_dir,
                            prior_rationale=(
                                "The planner resolved a unique source target outside "
                                "the incumbent focus lock. Compare both identities."
                            ),
                        )
                        _record_adapter_calls(
                            recorder,
                            self._perception,
                            f"target_challenge_attempt_{attempt:02d}",
                        )
                    except Exception:  # noqa: BLE001 - challenge remains fail-closed
                        _record_adapter_calls(
                            recorder,
                            self._perception,
                            f"target_challenge_attempt_{attempt:02d}",
                        )
                    else:
                        if (
                            challenge_packet.outcome == FocusOutcome.FOCUSED
                            and challenge_packet.selected_group_ids == challenger_ids
                        ):
                            accepted = CheckIssue(
                                code="planner_target_challenge_accepted",
                                message=(
                                    "Fresh target arbitration accepted "
                                    + ", ".join(challenger_ids)
                                    + "; replan using only the newly focused group."
                                ),
                                details={
                                    "incumbent_group_ids": list(focused_group_ids),
                                    "challenger_group_ids": list(challenger_ids),
                                },
                            )
                            attempts.append(
                                AttemptSummary(
                                    attempt=attempt,
                                    terminal_stage="preflight",
                                    passed=False,
                                    issues=(accepted,),
                                )
                            )
                            recorder.write_model(
                                f"attempt_{attempt:02d}_result.json",
                                attempts[-1],
                            )
                            focused_group_ids = challenger_ids
                            perception_outcome = challenge_packet.outcome.value
                            perception_artifact = str(
                                challenge_dir / "04_perception_packet.json"
                            )
                            lifecycle.remember(
                                perception_pruned_group_ids=(
                                    challenge_packet.pruned_group_ids
                                )
                            )
                            planning_task, snapshot = _apply_perception(
                                challenge_task,
                                perception_source_snapshot,
                                challenge_packet,
                                selected_group_ids=challenger_ids,
                            )
                            recorder.write_model(
                                "planning_task_after_target_challenge.json",
                                planning_task,
                            )
                            recorder.write_model(
                                "planning_snapshot_after_target_challenge.json",
                                snapshot,
                            )
                            feedback = (accepted,)
                            target_challenge_used = True
                            continue

            issues = (
                selection_issues
                or _requester_constraint_issues(
                    plan,
                    active_contract,
                    clarification_contract,
                )
                or _semantic_target_lock_issues(
                    plan,
                    semantic_target_contract,
                    planning_task,
                    snapshot,
                )
                or focus_issues
                or check_plan(snapshot, plan)
            )
            if issues:
                last_stage = "preflight"
                last_error = "; ".join(issue.message for issue in issues)
                attempts.append(
                    AttemptSummary(
                        attempt=attempt,
                        terminal_stage="preflight",
                        passed=False,
                        issues=issues,
                    )
                )
                recorder.write_model(f"attempt_{attempt:02d}_result.json", attempts[-1])
                if structured_repair_attempt == attempt:
                    break
                feedback = issues
                continue

            attempts.append(
                AttemptSummary(
                    attempt=attempt,
                    terminal_stage="success",
                    passed=True,
                )
            )
            recorder.write_model(f"attempt_{attempt:02d}_result.json", attempts[-1])
            lifecycle.remember(
                edit_contract=active_contract,
                plan_variants=active_variants,
                variant_assessments=active_assessments,
                selected_variant_id=active_selected_variant_id,
                plan=plan,
                attempts=tuple(attempts),
                certification_attempts=tuple(certification_attempts),
                interaction_state=interaction_state,
                interaction_assumptions=interaction_assumptions,
                clarification_contract=clarification_contract,
            )
            if not self._execute:
                return lifecycle.finish(HarnessStatus.PLAN_READY)

            should_evaluate_variants = (
                interaction_state
                in {InteractionState.AUTONOMOUS, InteractionState.FALLBACK}
                and len(active_variants) >= 2
                and self._certification_repair is None
            )
            if should_evaluate_variants:
                hard_issues = {
                    variant.variant_id: _variant_hard_issues(
                        variant.plan,
                        active_contract,
                        clarification_contract,
                        semantic_target_contract,
                        planning_task,
                        snapshot,
                        focused_group_ids,
                    )
                    for variant in active_variants
                }
                evaluation = evaluate_variants(
                    planning_task,
                    snapshot,
                    active_variants,
                    active_assessments,
                    hard_issues,
                    recorder.output_dir / "variant_trials",
                    reviewer=self._reviewer,
                )
                recorder.write_json(
                    "variant_trials.json",
                    [trial.model_dump(mode="json") for trial in evaluation.trials],
                )
                if self._reviewer is not None:
                    _record_adapter_calls(recorder, self._reviewer, "variant_reviewer")
                selected_trial = evaluation.selected_trial
                selected_variant = evaluation.selected_variant
                if (
                    selected_trial is None
                    or selected_variant is None
                    or selected_trial.execution is None
                    or selected_trial.certification is None
                ):
                    return lifecycle.finish(
                        HarnessStatus.FAILED,
                        variant_trials=evaluation.trials,
                        failure_stage="execution",
                        error="No hard-valid ambiguity branch produced geometry.",
                    )

                active_selected_variant_id = selected_variant.variant_id
                interaction_assumptions = selected_variant.assumptions
                plan = selected_variant.plan
                execution = selected_trial.execution
                certification = selected_trial.certification
                reviews = tuple(
                    trial.review
                    for trial in evaluation.trials
                    if trial.review is not None
                )
                certification_attempts.append(
                    CertificationAttempt(
                        attempt=attempt,
                        candidate_step_path=execution.output_step_path,
                        candidate_sha256=execution.output_step_sha256,
                        certification=certification,
                    )
                )
                recorder.write_model("certification.json", certification)
                lifecycle.remember(
                    variant_trials=evaluation.trials,
                    selected_variant_id=active_selected_variant_id,
                    plan=plan,
                    interaction_assumptions=interaction_assumptions,
                )
                return lifecycle.finish(
                    (
                        HarnessStatus.EXECUTED
                        if execution.complete
                        else HarnessStatus.PARTIAL
                    ),
                    execution=execution,
                    certification=certification,
                    candidate_disposition=(
                        CandidateDisposition.PARTIAL
                        if not execution.complete
                        else CandidateDisposition.CERTIFIED
                        if certification.request_complete
                        else CandidateDisposition.BEST_EFFORT
                    ),
                    certification_attempts=tuple(certification_attempts),
                    candidate_reviews=reviews,
                )

            execution_dir = (
                recorder.output_dir
                if not attempt_scoped_execution
                else recorder.output_dir / f"execution_attempt_{attempt:02d}"
            )
            execution_dir.mkdir(parents=True, exist_ok=True)
            try:
                execution = execute_plan(
                    planning_task,
                    snapshot,
                    plan,
                    execution_dir,
                )
            except Exception as exc:  # noqa: BLE001 - kernel failures are evidence
                error = f"{type(exc).__name__}: {exc}"
                last_stage = "execution"
                last_error = error
                failure_payload: dict[str, Any] = {
                    "error": error,
                    "stage": "execution",
                }
                if isinstance(exc, ExecutionError) and exc.kernel_attempts:
                    failure_payload["kernel_attempts"] = [
                        kernel_attempt.model_dump(mode="json")
                        for kernel_attempt in exc.kernel_attempts
                    ]
                failure_filename = (
                    "execution_failure.json"
                    if not attempt_scoped_execution
                    else f"execution_attempt_{attempt:02d}/failure.json"
                )
                recorder.write_json(
                    failure_filename,
                    failure_payload,
                )
                if (
                    self._reviewer is not None
                    and attempt < self._max_attempts
                    and structured_repair_attempt != attempt
                ):
                    feedback = _issue("execution_error", error)
                    continue
                return lifecycle.finish(
                    HarnessStatus.FAILED,
                    candidate_reviews=tuple(candidate_reviews),
                    certification_attempts=tuple(certification_attempts),
                    failure_stage="execution",
                    error=error,
                )

            execution_filename = (
                "execution.json"
                if not attempt_scoped_execution
                else f"execution_attempt_{attempt:02d}/execution.json"
            )
            recorder.write_model(execution_filename, execution)
            if self._reviewer is not None:
                review_dir = recorder.output_dir / f"review_attempt_{attempt:02d}"
                packet = build_candidate_review_packet(
                    planning_task,
                    snapshot,
                    plan,
                    execution,
                    review_dir,
                )
                recorder.write_model(
                    f"review_attempt_{attempt:02d}/packet.json",
                    packet,
                )
                try:
                    review = self._reviewer.review(packet)
                except Exception as exc:  # noqa: BLE001 - review failures are evidence
                    _record_adapter_calls(
                        recorder,
                        self._reviewer,
                        f"review_attempt_{attempt:02d}/reviewer",
                    )
                    error = f"{type(exc).__name__}: {exc}"
                    recorder.write_json(
                        f"review_attempt_{attempt:02d}/failure.json",
                        {"error": error, "stage": "verification"},
                    )
                    return lifecycle.finish(
                        HarnessStatus.FAILED,
                        execution=execution,
                        candidate_reviews=tuple(candidate_reviews),
                        certification_attempts=tuple(certification_attempts),
                        failure_stage="verification",
                        error=error,
                    )

                _record_adapter_calls(
                    recorder,
                    self._reviewer,
                    f"review_attempt_{attempt:02d}/reviewer",
                )

                source_paths = tuple(
                    view.plain_path for view in packet.source_views.views
                )
                candidate_paths = tuple(
                    view.plain_path for view in packet.candidate_views.views
                )
                review = review.model_copy(
                    update={
                        "issues": tuple(
                            issue.model_copy(
                                update={
                                    "source_view_paths": source_paths,
                                    "candidate_view_paths": candidate_paths,
                                }
                            )
                            for issue in review.issues
                        )
                    }
                )
                candidate_reviews.append(review)
                recorder.write_model(
                    f"review_attempt_{attempt:02d}/review.json",
                    review,
                )
                if review.decision == ReviewDecision.RETRY:
                    last_stage = "verification"
                    last_error = review.summary
                    if (
                        attempt < self._max_attempts
                        and structured_repair_attempt != attempt
                    ):
                        feedback = review.issues
                        continue
                if review.decision != ReviewDecision.ACCEPT:
                    certification = certify_candidate(
                        planning_task,
                        snapshot,
                        plan,
                        execution,
                    )
                    certification_attempt = CertificationAttempt(
                        attempt=attempt,
                        candidate_step_path=execution.output_step_path,
                        candidate_sha256=execution.output_step_sha256,
                        certification=certification,
                    )
                    certification_attempts.append(certification_attempt)
                    recorder.write_model(
                        f"certification_attempt_{attempt:02d}.json",
                        certification_attempt,
                    )
                    recorder.write_model("certification.json", certification)
                    return lifecycle.finish(
                        (
                            HarnessStatus.EXECUTED
                            if execution.complete
                            else HarnessStatus.PARTIAL
                        ),
                        execution=execution,
                        certification=certification,
                        candidate_disposition=(
                            CandidateDisposition.BEST_EFFORT
                            if execution.complete
                            else CandidateDisposition.PARTIAL
                        ),
                        candidate_reviews=tuple(candidate_reviews),
                        certification_attempts=tuple(certification_attempts),
                    )

            certification = certify_candidate(
                planning_task,
                snapshot,
                plan,
                execution,
            )
            repair_decision = (
                self._certification_repair.decide(
                    certification,
                    repairs_used=certification_repairs_used,
                    attempts_remaining=self._max_attempts - attempt,
                )
                if self._certification_repair is not None
                else None
            )
            repair_requested = (
                repair_decision is not None
                and repair_decision.action == CertificationRepairAction.RETRY
            )
            certification_attempt = CertificationAttempt(
                attempt=attempt,
                candidate_step_path=execution.output_step_path,
                candidate_sha256=execution.output_step_sha256,
                certification=certification,
                repair_requested=repair_requested,
                repair_feedback=(
                    repair_decision.feedback if repair_decision is not None else ()
                ),
            )
            certification_attempts.append(certification_attempt)
            recorder.write_model(
                f"certification_attempt_{attempt:02d}.json",
                certification_attempt,
            )
            if repair_decision is not None:
                recorder.write_model(
                    f"certification_repair_attempt_{attempt:02d}.json",
                    repair_decision,
                )
            if repair_requested:
                assert repair_decision is not None
                certification_repairs_used += 1
                structured_repair_attempt = attempt + 1
                feedback = repair_decision.feedback
                last_stage = "verification"
                last_error = repair_decision.reason
                continue

            recorder.write_model("certification.json", certification)
            return lifecycle.finish(
                (
                    HarnessStatus.EXECUTED
                    if execution.complete
                    else HarnessStatus.PARTIAL
                ),
                execution=execution,
                certification=certification,
                candidate_disposition=(
                    CandidateDisposition.PARTIAL
                    if not execution.complete
                    else CandidateDisposition.CERTIFIED
                    if certification.request_complete
                    else CandidateDisposition.BEST_EFFORT
                ),
                certification_attempts=tuple(certification_attempts),
                candidate_reviews=tuple(candidate_reviews),
            )

        if self._execute and obligation_partial is not None:
            # Every attempt is spent and the route is about to publish nothing.
            # A plan whose blocked clauses were only *some* of its clauses still
            # carries executable work for the rest; run that, and let the
            # portfolio decide whether it beats shipping the source unchanged.
            partial = recover_partial_candidate(
                planning_task,
                snapshot,
                obligation_partial,
                recorder.output_dir / "obligation_partial",
            )
            recorder.write_json(
                "obligation_partial_recovery.json",
                {
                    "attempted": True,
                    "recovered": partial is not None,
                    "dropped_obligation_ids": list(
                        obligation_partial.dropped_obligation_ids
                    ),
                    "kept_obligation_ids": list(obligation_partial.kept_obligation_ids),
                    **(partial.record() if partial is not None else {}),
                },
            )
            if partial is not None:
                certification_attempts.append(
                    CertificationAttempt(
                        attempt=attempt,
                        candidate_step_path=partial.execution.output_step_path,
                        candidate_sha256=partial.execution.output_step_sha256,
                        certification=partial.certification,
                    )
                )
                recorder.write_model("certification.json", partial.certification)
                return lifecycle.finish(
                    HarnessStatus.PARTIAL,
                    edit_contract=partial.edit_contract or active_contract,
                    plan=partial.plan,
                    execution=partial.execution,
                    certification=partial.certification,
                    candidate_disposition=CandidateDisposition.PARTIAL,
                    certification_attempts=tuple(certification_attempts),
                    candidate_reviews=tuple(candidate_reviews),
                    attempts=tuple(attempts),
                    failure_stage="obligation",
                    error=last_error,
                    interaction_state=interaction_state,
                    interaction_assumptions=interaction_assumptions,
                    clarification_contract=clarification_contract,
                    clarification_questions=obligation_partial.dropped_questions,
                )

        return lifecycle.finish(
            HarnessStatus.FAILED,
            edit_contract=active_contract,
            plan_variants=active_variants,
            variant_assessments=active_assessments,
            selected_variant_id=active_selected_variant_id,
            candidate_reviews=tuple(candidate_reviews),
            certification=(
                certification_attempts[-1].certification
                if certification_attempts
                else None
            ),
            certification_attempts=tuple(certification_attempts),
            attempts=tuple(attempts),
            failure_stage=last_stage,
            error=last_error,
            interaction_state=interaction_state,
            interaction_assumptions=interaction_assumptions,
            clarification_contract=clarification_contract,
        )


def _compilation_stage(
    issues: tuple[CheckIssue, ...],
) -> Literal["obligation", "feature_binding", "parameter_binding", "grounding"]:
    codes = {issue.code for issue in issues}
    if any("obligation" in code for code in codes):
        return "obligation"
    if codes & {
        "missing_target_selector",
        "wrong_selector_kind",
        "selector_resolution_error",
        "operation_target_cardinality",
    }:
        return "feature_binding"
    if codes & {"missing_operation_parameter", "invalid_operation_parameter"}:
        return "parameter_binding"
    return "grounding"


def _apply_perception(
    task: EditTask,
    snapshot: SceneSnapshot,
    packet: PerceptionPacket,
    *,
    selected_group_ids: tuple[str, ...] | None = None,
    semantic_target_contract: SemanticTargetContract | None = None,
) -> tuple[EditTask, SceneSnapshot]:
    """Constrain planning to the focused group and append its redacted views."""

    selected_ids = selected_group_ids or packet.selected_group_ids
    selected = set(selected_ids)
    grounding = task.grounding if isinstance(task, GroundedEditTask) else None
    if grounding is not None:
        filtered_groups = tuple(
            group for group in grounding.candidate_groups if group.group_id in selected
        )
        raw_markers = grounding.planner_markers
        selected_marker_handles = {
            handle
            for group in filtered_groups
            for handle in (
                group.context_marker_handles
                or group.marker_handles
                or group.member_handles
            )
        }
        filtered_markers = tuple(
            marker
            for marker in raw_markers
            if marker.get("handle") in selected_marker_handles
        )
        grounding = grounding.model_copy(
            update={
                "candidate_groups": filtered_groups,
                "planner_markers": filtered_markers,
                "selected_group_ids": selected_ids,
                "perception_outcome": packet.outcome.value,
                "target_contract": (
                    semantic_target_contract.model_dump(mode="json")
                    if semantic_target_contract is not None
                    else None
                ),
            }
        )
        metadata = task.metadata
    else:
        raw_groups = task.metadata.get("candidate_target_groups")
        if not isinstance(raw_groups, list):
            raise ValueError("Focused perception requires candidate target groups")
        filtered_groups = [
            group
            for group in raw_groups
            if isinstance(group, dict) and group.get("group_id") in selected
        ]
        raw_markers = task.metadata.get("planner_markers")
        metadata = dict(task.metadata)
        metadata["candidate_target_groups"] = filtered_groups
        if isinstance(raw_markers, list):
            selected_marker_handles = {
                handle
                for group in filtered_groups
                for handle in (
                    group.get("context_marker_handles")
                    or group.get("marker_handles")
                    or group.get("member_handles", [])
                )
                if isinstance(handle, str)
            }
            metadata["planner_markers"] = [
                marker
                for marker in raw_markers
                if isinstance(marker, dict)
                and marker.get("handle") in selected_marker_handles
            ]
        if semantic_target_contract is not None:
            metadata["semantic_target_contract"] = semantic_target_contract.model_dump(
                mode="json"
            )
    if len(filtered_groups) != len(selected):
        raise ValueError("Focused perception did not bind every selected target group")
    source_views = dict(task.source_views)
    existing_names = {view.name for view in snapshot.views}
    focused_views: list[SourceView] = []
    for index, view in enumerate(packet.focus_views, start=1):
        if view.group_ids and selected.isdisjoint(view.group_ids):
            continue
        name = view.name
        if name in existing_names:
            name = f"focus_{index:02d}_{name}"
        existing_names.add(name)
        path = Path(view.image_path)
        source_views[name] = path
        focused_views.append(
            SourceView(
                name=name,
                path=str(path),
                sha256=view.image_sha256,
            )
        )
    task_update: dict[str, object] = {
        "source_views": source_views,
        "metadata": metadata,
    }
    if grounding is not None:
        task_update["grounding"] = grounding
    planning_task = task.model_copy(update=task_update)
    planning_snapshot = snapshot.model_copy(
        update={"views": snapshot.views + tuple(focused_views)}
    )
    return planning_task, planning_snapshot


def _semantic_target_lock_issues(
    plan: EditPlan,
    contract: SemanticTargetContract | None,
    task: EditTask,
    snapshot: SceneSnapshot,
) -> tuple[CheckIssue, ...]:
    """Reject planner steps that bypass a pre-planning semantic target contract."""

    if contract is None:
        return ()
    required_groups = (contract.selected_group_id,)
    allowed_operations = set(contract.operation_intent.compatible_operations)
    try:
        groups = load_candidate_target_groups(task, snapshot)
        locked_group = groups[contract.selected_group_id]
    except (CandidateGroupError, KeyError) as exc:
        return (
            CheckIssue(
                code="semantic_target_lock_invalid",
                message=f"The locked target group cannot be rebound: {exc}",
            ),
        )
    issues: list[CheckIssue] = []
    for step in plan.steps:
        expected_handles = locked_group.operation_target_handles.get(
            step.operation.value,
            locked_group.member_handles,
        )
        if (
            step.operation not in allowed_operations
            or step.target_selector is None
            or step.target_selector.candidate_group_ids != required_groups
            or len(step.target_handles) != len(expected_handles)
            or set(step.target_handles) != set(expected_handles)
        ):
            issues.append(
                CheckIssue(
                    code="semantic_target_lock_violation",
                    message=(
                        f"Semantic target contract {contract.target_lock_id!r} "
                        f"requires step {step.step_id!r} to use group "
                        f"{contract.selected_group_id!r} and one of operations: "
                        + ", ".join(sorted(item.value for item in allowed_operations))
                        + "."
                    ),
                )
            )
    return tuple(issues)


def _requester_constraint_issues(
    plan: EditPlan,
    edit_contract: EditContract | None,
    clarification: ClarificationContract | None,
) -> tuple[CheckIssue, ...]:
    """Fail closed when a design answer disappears from the executable plan."""

    if clarification is None:
        return ()
    invariant_text = set(plan.invariants)
    hard_constraint_text = (
        set(edit_contract.hard_constraints) if edit_contract is not None else None
    )
    issues: list[CheckIssue] = []
    for constraint in clarification.constraints:
        if constraint.reason != InteractionReason.DESIGN_CHOICE:
            continue
        missing_from: list[str] = []
        if constraint.answer_text not in invariant_text:
            missing_from.append("plan.invariants")
        if (
            hard_constraint_text is not None
            and constraint.answer_text not in hard_constraint_text
        ):
            missing_from.append("edit_contract.hard_constraints")
        if missing_from:
            issues.append(
                CheckIssue(
                    code="requester_constraint_missing",
                    message=(
                        f"Requester answer {constraint.question_id} must be copied "
                        "verbatim into " + " and ".join(missing_from) + "."
                    ),
                    details={
                        "question_id": constraint.question_id,
                        "missing_from": missing_from,
                    },
                )
            )
    return tuple(issues)


def _focused_target_lock_issues(
    plan: EditPlan,
    focused_group_ids: tuple[str, ...] | None,
    *,
    allow_subset: bool = False,
) -> tuple[CheckIssue, ...]:
    """Reject target selectors that reach outside or fall short of the focus.

    The lock guards two things, and they are checked separately because a plan
    can honour one and break the other.  No step may bind a candidate group the
    focus did not select, and -- unless a caller opts out -- the steps must
    between them cover every group the focus did select.

    Coverage is deliberately collective rather than per-step.  A request such as
    "add a slot on the top and on the bottom" focuses two groups and is then
    correctly planned as two steps binding one group each; demanding that every
    step repeat the whole focused tuple rejects that plan for decomposing the
    work, which is a property the harness can derive rather than a real error.
    """

    if focused_group_ids is None:
        return ()
    allowed = set(focused_group_ids)
    issues: list[CheckIssue] = []
    covered: set[str] = set()
    bound_steps = 0
    for step in plan.steps:
        selector = step.target_selector
        if selector is None:
            continue
        if (
            selector.defer_to_runtime
            and not selector.candidate_group_ids
            and not step.target_handles
        ):
            continue
        bound_steps += 1
        groups = set(selector.candidate_group_ids)
        if not groups or not groups.issubset(allowed):
            issues.append(
                CheckIssue(
                    code="focused_target_lock_violation",
                    step_id=step.step_id,
                    message=(
                        f"Focused perception requires step {step.step_id!r} to bind "
                        "only the selected candidate target group IDs: "
                        + ", ".join(focused_group_ids)
                        + "."
                    ),
                )
            )
            continue
        covered |= groups
    if not allow_subset and bound_steps and not issues and covered != allowed:
        issues.append(
            CheckIssue(
                code="focused_target_lock_incomplete",
                message=(
                    "Focused perception selected candidate target groups "
                    + ", ".join(focused_group_ids)
                    + " but the plan steps only bind "
                    + ", ".join(sorted(covered))
                    + "."
                ),
            )
        )
    return tuple(issues)


def _selected_variant_assumptions(
    variants: tuple[PlanVariant, ...],
    selected_variant_id: str | None,
) -> tuple[str, ...]:
    if selected_variant_id is None:
        return ()
    return next(
        (
            variant.assumptions
            for variant in variants
            if variant.variant_id == selected_variant_id
        ),
        (),
    )


def _variant_hard_issues(
    plan: EditPlan,
    edit_contract: EditContract | None,
    clarification: ClarificationContract | None,
    semantic_target_contract: SemanticTargetContract | None,
    task: EditTask,
    snapshot: SceneSnapshot,
    focused_group_ids: tuple[str, ...] | None,
) -> tuple[CheckIssue, ...]:
    """Collect every fail-closed gate before an ambiguity branch executes."""

    return (
        _requester_constraint_issues(plan, edit_contract, clarification)
        + _semantic_target_lock_issues(
            plan,
            semantic_target_contract,
            task,
            snapshot,
        )
        + _focused_target_lock_issues(
            plan,
            focused_group_ids,
            allow_subset=True,
        )
        + check_plan(snapshot, plan)
    )
