"""Parent-owned state machine for one interactive CAD workbench task."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .actions import action_source
from .artifacts import SnapshotStore
from .atlases import AtlasStore
from .contracts import (
    SnapshotRecord,
    TaskSpec,
    TrialComparisonRecord,
    TrialRecord,
    TrialReviewRecord,
    WorkbenchFailure,
)
from .comparisons import TrialComparisonStore
from .finalizer import FinalizationResult, Finalizer
from .executions import ExecutionStore
from .intent import CandidateIntentLink, IntentLedgerStore, PreparedFinalDecision
from .intent_questions import MaterialQuestionStore
from .obligations import ObligationStore
from .inference_sandbox import InferenceSandboxPolicy
from .reviews import TrialReviewer
from .request_contract import RequestContractStore, RequestEnvelope
from .task_loader import allowed_input_manifest_sha256
from .trials import TrialExecutor


class WorkbenchController:
    def __init__(
        self,
        store: SnapshotStore,
        trials: TrialExecutor,
        finalizer: Finalizer,
        reviewer: TrialReviewer,
        comparisons: TrialComparisonStore,
        atlases: AtlasStore,
        intent: IntentLedgerStore,
        questions: MaterialQuestionStore,
        executions: ExecutionStore,
        request_contracts: RequestContractStore,
        obligations: ObligationStore,
    ) -> None:
        self.store = store
        self.trial_executor = trials
        self.finalizer = finalizer
        self.reviewer = reviewer
        self.comparisons = comparisons
        self.atlases = atlases
        self.intent = intent
        self.questions = questions
        self.executions = executions
        self.request_contracts = request_contracts
        self.obligations = obligations
        self._decisions: dict[str, str] = {}
        self._finished_snapshot_id: str | None = None

    @classmethod
    def start(
        cls,
        task: TaskSpec,
        case_root: Path,
        *,
        python_executable: Path,
        trial_timeout_seconds: float = 60.0,
        render_size: tuple[int, int] = (1024, 1024),
        packet_output_root: Path | None = None,
        packet_user_id: str = "cad-workbench",
        packet_edit_id: str | None = None,
        packet_start_time: float | None = None,
        packet_run_mode: str = "unconfigured",
    ) -> "WorkbenchController":
        store = SnapshotStore.initialize(task, case_root)
        trials = TrialExecutor(
            store,
            python_executable=python_executable,
            timeout_seconds=trial_timeout_seconds,
        )
        finalizer = Finalizer(
            store,
            python_executable=python_executable,
            render_size=render_size,
            packet_output_root=packet_output_root,
            packet_user_id=packet_user_id,
            packet_edit_id=packet_edit_id,
            packet_start_time=packet_start_time,
            packet_run_mode=packet_run_mode,
        )
        reviewer = TrialReviewer(
            store,
            trials,
            python_executable=python_executable,
            render_size=render_size,
        )
        comparisons = TrialComparisonStore(
            store,
            trials,
            python_executable=python_executable,
            render_size=render_size,
        )
        atlases = AtlasStore(
            store,
            trials,
            python_executable=python_executable,
            render_size=render_size,
        )
        intent = IntentLedgerStore.initialize(
            store.root, request_text=task.request_text
        )
        questions = MaterialQuestionStore.initialize(store.root)
        executions = ExecutionStore.initialize(store.root)
        request_contracts = RequestContractStore.initialize(
            store.root,
            RequestEnvelope.create(
                task.request_text,
                allowed_input_manifest_sha256=allowed_input_manifest_sha256(task),
            ),
        )
        obligations = ObligationStore.initialize(store.root)
        return cls(
            store,
            trials,
            finalizer,
            reviewer,
            comparisons,
            atlases,
            intent,
            questions,
            executions,
            request_contracts,
            obligations,
        )

    @property
    def current(self) -> SnapshotRecord:
        return self.store.current

    @property
    def snapshots(self) -> tuple[SnapshotRecord, ...]:
        return self.store.snapshots

    @property
    def trials(self) -> tuple[TrialRecord, ...]:
        return self.trial_executor.trials

    @property
    def reviews(self) -> tuple[TrialReviewRecord, ...]:
        return self.reviewer.reviews

    def try_code(self, source: str, *, label: str | None = None) -> TrialRecord:
        self._ensure_active()
        return self.trial_executor.try_code(
            self.current.snapshot_id, source, label=label
        )

    def configure_inference_sandbox(self, policy: InferenceSandboxPolicy) -> None:
        self.trial_executor.configure_sandbox_policy(policy)

    def try_action(self, name: str, **parameters: object) -> TrialRecord:
        self._ensure_active()
        source = action_source(
            name, parameters, snapshot_id=self.current.snapshot_id
        )
        return self.try_code(source, label=f"action:{name}")

    def review_trial(
        self, trial_id: str, *, view: str = "toprightiso"
    ) -> TrialReviewRecord:
        self._ensure_active()
        return self.reviewer.review(trial_id, view=view)

    def compare_trials(
        self, trial_ids: list[str], *, views: list[str]
    ) -> TrialComparisonRecord:
        self._ensure_active()
        return self.comparisons.compare(trial_ids, views=views)

    def atlas_snapshot(
        self,
        snapshot_id: str,
        *,
        framing_snapshot_ids: list[str] | None = None,
        before_render=None,
    ):
        self._ensure_active()
        return self.atlases.render_snapshot(
            snapshot_id,
            framing_snapshot_ids=framing_snapshot_ids or (),
            before_render=before_render,
        )

    def atlas_trial(self, trial_id: str, *, before_render=None):
        self._ensure_active()
        return self.atlases.render_trial(trial_id, before_render=before_render)

    def compare_trial_atlases(self, trial_ids: list[str], *, before_render=None):
        self._ensure_active()
        return self.atlases.render_trial_comparison(
            trial_ids, before_render=before_render
        )

    def keep(
        self,
        trial_id: str,
        *,
        intent_link: CandidateIntentLink | None = None,
    ) -> SnapshotRecord:
        self._ensure_active()
        trial = self.trial_executor.trial(trial_id)
        self._require_undecided(trial_id)
        if not trial.is_keepable or trial.candidate_step is None:
            raise WorkbenchFailure(
                "trial_not_keepable",
                "only a validated trial can be kept",
                details={"trial_id": trial_id, "status": trial.status},
            )
        if trial.base_snapshot_id != self.current.snapshot_id:
            raise WorkbenchFailure(
                "trial_parent_mismatch",
                "checkout the trial parent before keeping this branch",
                details={
                    "trial_parent": trial.base_snapshot_id,
                    "current_snapshot": self.current.snapshot_id,
                },
            )
        accepted = self.store.accept_step(
            trial.candidate_step,
            parent_snapshot_id=trial.base_snapshot_id,
            producer_trial_id=trial.trial_id,
            intent_revision_id=(
                None if intent_link is None else intent_link.revision_id
            ),
            intent_hypothesis_id=(
                None if intent_link is None else intent_link.hypothesis_id
            ),
            question_revision_id=(
                None
                if self.questions.current_revision is None
                else self.questions.current_revision.revision_id
            ),
        )
        self.store.append_event(
            {"kind": "trial_kept", "trial_id": trial_id, "snapshot_id": accepted.snapshot_id}
        )
        self._decisions[trial_id] = "kept"
        return accepted

    def discard(self, trial_id: str) -> TrialRecord:
        self._ensure_active()
        trial = self.trial_executor.trial(trial_id)
        self._require_undecided(trial_id)
        self._decisions[trial_id] = "discarded"
        self.store.append_event({"kind": "trial_discarded", "trial_id": trial_id})
        return trial

    def checkout(self, snapshot_id: str) -> SnapshotRecord:
        self._ensure_active()
        return self.store.checkout(snapshot_id)

    def finish(
        self,
        snapshot_id: str | None = None,
        *,
        intent_decision: PreparedFinalDecision | None = None,
        semantic_resolution: Mapping[str, object] | None = None,
    ) -> FinalizationResult:
        self._ensure_active()
        selected = self.store.snapshot(snapshot_id or self.current.snapshot_id)
        try:
            result = self.finalizer.finalize(
                selected, semantic_resolution=semantic_resolution
            )
        except BaseException:
            if intent_decision is not None:
                self.intent.discard_prepared_final_decision(intent_decision)
            raise
        decision_committed = False
        try:
            if intent_decision is not None:
                self.intent.commit_final_decision(intent_decision)
                decision_committed = True
            self.store.append_event(
                {"kind": "workbench_finished", "snapshot_id": selected.snapshot_id}
            )
        except BaseException as commit_error:
            rollback_errors: list[str] = []
            try:
                self.finalizer.rollback(result)
            except BaseException as rollback_error:
                rollback_errors.append(f"final packet: {rollback_error}")
            if intent_decision is not None:
                try:
                    if decision_committed:
                        self.intent.rollback_committed_final_decision(intent_decision)
                    else:
                        self.intent.discard_prepared_final_decision(intent_decision)
                except BaseException as rollback_error:
                    rollback_errors.append(f"final decision: {rollback_error}")
            if rollback_errors:
                raise WorkbenchFailure(
                    "finalization_transaction_failure",
                    "finalization failed and rollback was incomplete",
                    details={"rollback_errors": rollback_errors},
                ) from commit_error
            raise
        self._finished_snapshot_id = selected.snapshot_id
        return result

    def _ensure_active(self) -> None:
        if self._finished_snapshot_id is not None:
            raise WorkbenchFailure(
                "workbench_finished",
                "workbench is immutable after successful finalization",
                details={"snapshot_id": self._finished_snapshot_id},
            )

    def _require_undecided(self, trial_id: str) -> None:
        if trial_id in self._decisions:
            raise WorkbenchFailure(
                "trial_decided",
                "trial already has an explicit decision",
                details={"trial_id": trial_id, "decision": self._decisions[trial_id]},
            )
