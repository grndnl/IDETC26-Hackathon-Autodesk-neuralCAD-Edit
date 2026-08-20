"""Explicit parent services and worker-side model-facing proxy objects."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .actions import action_catalog
from .budget import BudgetGuard
from .components import bounded_component_records
from .contracts import AtlasRecord, AtlasReference, SelectionHandle, WorkbenchFailure
from .contract_projection import (
    active_contract_projection,
    derive_shadow_contract,
    shadow_contract_metrics,
)
from .clause_verifier import (
    ClauseCheck,
    read_clause_report,
    verify_clause,
    write_clause_report,
)
from .critic_findings import validate_finding_state
from .critic_check_policy import required_candidate_checks
from .controller import WorkbenchController
from .edit_decision import DecisionClause, EditDecision, EditDecisionStore
from .finalization_authority import evaluate_finalization
from .geometry import GeometryService, SnapshotGeometryIndex
from .grounding import GroundingTrace
from .interpretation_routing import route_interpretation
from .openai_config import (
    ARCHITECTURE_PROFILES,
    RUN_MODES,
    ArchitectureProfile,
    RunMode,
)
from .operation_receipts import OperationReceiptStore, prepare_physical_action
from .semantic_migration import compare_authorities, project_legacy_obligations
from .start_context import SharedStartContext, inspect_shared_start_context
from .task_loader import load_start_xcaf_inventory
from .viewport import PersistentViewport
from .render_runner import VIEW_DIRECTIONS


class WorkbenchService:
    """Allowlisted parent-owned methods callable from the Python worker."""

    def __init__(
        self,
        controller: WorkbenchController,
        *,
        viewport_size: tuple[int, int] = (1024, 1024),
        budget_guard: BudgetGuard | None = None,
        allow_worker_finish: bool = True,
        run_mode: RunMode = "off",
        architecture_profile: ArchitectureProfile = "late_commitment_portfolio_v2",
    ) -> None:
        if run_mode not in RUN_MODES:
            raise ValueError(f"run_mode must be one of {RUN_MODES}")
        if architecture_profile not in ARCHITECTURE_PROFILES:
            raise ValueError(
                f"architecture_profile must be one of {ARCHITECTURE_PROFILES}"
            )
        self.controller = controller
        self.geometry = GeometryService(controller)
        self.grounding = GroundingTrace(controller.store.root / "grounding.jsonl")
        self._model_evidence: dict[str, dict[str, object]] = {}
        self._model_evidence_paths: dict[str, Path] = {}
        self._model_evidence_hashes: dict[str, str] = {}
        self._model_evidence_sequence = 0
        self.viewport_size = viewport_size
        self.budget_guard = budget_guard
        self.allow_worker_finish = allow_worker_finish
        self.run_mode = run_mode
        self.architecture_profile = architecture_profile
        self.edit_decisions = EditDecisionStore(controller.store.root)
        self.operation_receipts = OperationReceiptStore(controller.store.root)
        self._decision_reviews: dict[str, dict[str, object]] = {}
        self._viewport: PersistentViewport | None = None
        self._guarded_viewport: _GuardedViewport | None = None
        self._intent_geometry_indexes: dict[str, SnapshotGeometryIndex] = {}
        self._critic_evidence: dict[str, dict[str, object]] = {}
        self._critic_evidence_paths: dict[str, Path] = {}
        self._critic_evidence_hashes: dict[str, str] = {}
        self._critic_sequence = 0
        self._scout_evidence: dict[str, dict[str, object]] = {}
        self._scout_evidence_paths: dict[str, Path] = {}
        self._scout_evidence_hashes: dict[str, str] = {}
        self._scout_sequence = 0
        self._packet_evidence: dict[str, dict[str, object]] = {}
        self._packet_evidence_paths: dict[str, Path] = {}
        self._packet_evidence_hashes: dict[str, str] = {}
        self._packet_sequence = 0
        self._component_evidence: dict[str, dict[str, object]] = {}
        self._component_evidence_paths: dict[str, Path] = {}
        self._component_evidence_hashes: dict[str, str] = {}
        self._start_metadata_evidence: dict[str, object] | None = None
        self._start_metadata_path: Path | None = None
        self._start_metadata_hash: str | None = None
        self._shared_start_context: SharedStartContext | None = None
        self._promotion_transaction_failure: dict[str, object] | None = None
        if self.legacy_semantic_gates_enabled:
            self.controller.intent.ensure_starter()

    @property
    def semantic_gates_enabled(self) -> bool:
        return self.run_mode in {"strict", "submission"}

    @property
    def legacy_semantic_gates_enabled(self) -> bool:
        return self.semantic_gates_enabled and self.architecture_profile == "legacy"

    @property
    def minimal_adaptive_enabled(self) -> bool:
        return self.architecture_profile == "minimal_adaptive"

    @property
    def late_commitment_enabled(self) -> bool:
        return self.architecture_profile == "late_commitment_portfolio_v2"

    @property
    def viewport(self) -> _GuardedViewport:
        if self._viewport is None:
            self._viewport = PersistentViewport(
                self.controller, self.geometry, size=self.viewport_size
            )
            self._guarded_viewport = _GuardedViewport(
                self._viewport, self.budget_guard
            )
        assert self._guarded_viewport is not None
        return self._guarded_viewport

    def dispatch(self, method: str, args: tuple[object, ...], kwargs: dict[str, object]):
        if self._promotion_transaction_failure is not None and method not in {
            "case_current",
            "case_request",
            "case_summary",
            "record_cell",
        }:
            self._require_promotion_transaction_healthy()
        methods = {
            "case_current": lambda: self.controller.current,
            "case_request": lambda: self.controller.store.task.request_text,
            "case_summary": lambda: self.controller.current.summary.to_data(),
            "case_start_context": lambda: self.shared_start_context().to_agent_data(),
            "geom_entities": self.geometry.entities,
            "geom_measure": self.geometry.measure,
            "geom_geometry_type": self.geometry.geometry_type,
            "geom_filter": self.geometry.filter,
            "geom_adjacent": self.geometry.adjacent,
            "geom_boundary_edges": self.geometry.boundary_edges,
            "geom_components": self.component_evidence,
            "geom_start_metadata": self.start_metadata_evidence,
            "workspace_try_code": self._try_code,
            "workspace_try_action": self._try_action,
            "workspace_actions": lambda: action_catalog(
                physical_units=(
                    self.minimal_adaptive_enabled or self.late_commitment_enabled
                )
            ),
            "workspace_help": self._workspace_help,
            "workspace_review_trial": self._review_trial,
            "workspace_compare_trials": self._compare_trials,
            "workspace_review_trial_atlas": self._review_trial_atlas,
            "workspace_compare_atlas": self._compare_trial_atlases,
            "workspace_keep": self.keep_trial,
            "workspace_discard": self.controller.discard,
            "workspace_checkout": self._checkout,
            "workspace_finish": self._worker_finish,
            "workspace_trials": lambda: self.controller.trials,
            "workspace_snapshots": lambda: self.controller.snapshots,
            "view_standard": lambda *a, **kw: self.viewport.standard(*a, **kw),
            "view_orbit": lambda *a, **kw: self.viewport.orbit(*a, **kw),
            "view_zoom": lambda *a, **kw: self.viewport.zoom(*a, **kw),
            "view_render": lambda *a, **kw: self.viewport.render(*a, **kw),
            "view_mark": lambda *a, **kw: self.viewport.mark(*a, **kw),
            "view_atlas": self._snapshot_atlas,
            "pick": lambda *a, **kw: self.viewport.pick(*a, **kw),
            "selection_confirm": lambda *a, **kw: self.viewport.confirm(*a, **kw),
            "selections": lambda: self.viewport.selections,
            "grounding_add": self._grounding_add,
            "grounding_revise": self._grounding_revise,
            "grounding_records": lambda: self.grounding.records,
            "evidence_note": self._evidence_note,
            "evidence_compare": self._evidence_compare,
            "intent_current": self.controller.intent.current,
            "intent_draft": self.controller.intent.draft,
            "intent_validate_draft": self._validate_intent_draft,
            "intent_commit_draft": self._commit_intent_draft,
            "intent_reset_draft": self.controller.intent.reset_draft,
            "questions_current": self.controller.questions.current_state,
            "questions_open": self.controller.questions.open_blocking_questions,
            "questions_propose": self._propose_question_resolution,
            "record_cell": self._record_cell,
        }
        try:
            target = methods[method]
        except KeyError as error:
            raise AttributeError(f"worker method is not allowlisted: {method}") from error
        if self.budget_guard is not None and method not in BudgetGuard.RENDER_METHODS:
            self.budget_guard.reserve_dispatch(method)
        return target(*args, **kwargs)

    def shared_start_context(self) -> SharedStartContext:
        """Return the one metadata-only context shared by every model role."""

        if self._shared_start_context is None:
            start = self.controller.snapshots[0]
            self._shared_start_context = inspect_shared_start_context(
                self.controller.store.task,
                start.step_path,
            )
        return self._shared_start_context

    def close(self) -> None:
        if self._viewport is not None:
            self._viewport.close()

    def record_edit_decision(self, payload: dict[str, object]) -> dict[str, object]:
        """Register one Solver decision with harness-owned request identity."""

        request_text = self.controller.store.task.request_text
        interpretation_review_id: str | None = None
        if self.edit_decisions.current_path.is_file():
            prior_revision_id = self.edit_decisions.current_revision_id()
            prior_review = self._decision_reviews.get(prior_revision_id)
            if (
                prior_review is not None
                and prior_review.get("status") == "REVISION_REQUIRED"
                and isinstance(prior_review.get("review_id"), str)
            ):
                interpretation_review_id = str(prior_review["review_id"])
        decision_data = dict(payload)
        decision_data.update(
            {
                "task_id": self.controller.store.task.task_id,
                "source_clauses": [
                    DecisionClause(
                        clause_id="request-000",
                        text=request_text,
                        materiality="GEOMETRY_CHANGING",
                        explicit=True,
                    ).to_data()
                ],
            }
        )
        decision = EditDecision.from_data(decision_data)
        if interpretation_review_id is not None:
            self.read_evidence(interpretation_review_id)
            decision = replace(
                decision, interpretation_review_id=interpretation_review_id
            )
        decision_evidence_ids = list(decision.evidence_ids)
        for choice in decision.material_choices:
            decision_evidence_ids.extend(choice.evidence_ids)
            for alternative in choice.alternatives:
                decision_evidence_ids.extend(alternative.evidence_ids)
        for evidence_id in decision_evidence_ids:
            try:
                self.read_evidence(evidence_id)
            except WorkbenchFailure as error:
                if error.code != "unknown_evidence":
                    raise
                raise ValueError(
                    f"evidence ID {evidence_id!r} is not registered"
                ) from error
        revision = self.edit_decisions.register(decision, source="solver")
        route = route_interpretation(request_text, decision)
        return {
            "revision_id": revision.revision_id,
            "content_sha256": revision.content_sha256,
            "interpretation_challenge_required": route.challenge_required,
            "interpretation_route": route.to_data(),
        }

    def _require_edit_decision(self) -> EditDecision:
        revision_id = self.edit_decisions.current_revision_id()
        decision = self.edit_decisions.read()
        if decision.task_id != self.controller.store.task.task_id:
            raise WorkbenchFailure(
                "edit_decision_task_mismatch",
                "canonical EditDecision belongs to another task",
            )
        route = route_interpretation(
            self.controller.store.task.request_text, decision
        )
        parent_review_requires_fresh_review = False
        if decision.interpretation_review_id is not None:
            parent_review = self.read_evidence(decision.interpretation_review_id)
            parent_review_requires_fresh_review = (
                parent_review.get("status") == "REVISION_REQUIRED"
            )
        if route.challenge_required or parent_review_requires_fresh_review:
            review = self._decision_reviews.get(revision_id)
            if review is None:
                raise WorkbenchFailure(
                    "decision_review_required",
                    "material interpretation or a prior revision request requires "
                    "a fresh decision review before editing",
                    details={
                        "decision_revision_id": revision_id,
                        "interpretation_challenge_required": route.challenge_required,
                        "parent_review_requires_fresh_review": (
                            parent_review_requires_fresh_review
                        ),
                    },
                )
            review_id = review.get("review_id")
            if not isinstance(review_id, str):
                raise WorkbenchFailure(
                    "invalid_decision_review",
                    "required decision review identity is invalid",
                    details={"decision_revision_id": revision_id},
                )
            verified_review = self.read_evidence(review_id)
            review_status = verified_review.get("status")
            if review_status == "REVISION_REQUIRED":
                raise WorkbenchFailure(
                    "decision_revision_required",
                    "decision Critic requires revision before candidate creation",
                    details={"decision_revision_id": revision_id},
                )
            if review_status == "UNAVAILABLE":
                raise WorkbenchFailure(
                    "decision_review_unavailable",
                    "required decision review is unavailable and cannot authorize editing",
                    details={
                        "decision_revision_id": revision_id,
                        "review_id": review_id,
                    },
                )
            if review_status != "ACCEPTED":
                raise WorkbenchFailure(
                    "invalid_decision_review",
                    "required decision review has an unknown status",
                    details={"decision_revision_id": revision_id},
                )
        return decision

    def register_decision_review(
        self,
        decision_revision_id: str,
        review_id: str,
        status: str,
        artifact_path: Path,
        content_sha256: str,
    ) -> None:
        if decision_revision_id in self._decision_reviews:
            raise WorkbenchFailure(
                "artifact_exists", "decision revision already has a registered review"
            )
        self._decision_reviews[decision_revision_id] = {
            "review_id": review_id,
            "status": status,
            "artifact_path": str(Path(artifact_path).resolve()),
            "content_sha256": content_sha256,
        }

    def refresh_shadow_contract(
        self, scout_report: dict[str, object] | None = None
    ) -> dict[str, object]:
        if scout_report is None:
            scout = self.latest_scout_evidence()
            scout_report = (
                scout.get("report") if isinstance(scout, dict) else None
            )
        envelope = self.controller.request_contracts.envelope
        question_state = self.controller.questions.current_state()
        contract = derive_shadow_contract(
            envelope,
            self.grounding.records,
            scout_report,
            question_state,
        )
        current = self.controller.request_contracts.current
        migration_rule = (
            "REFINE_INITIAL_UNKNOWN"
            if any(
                clause.clause_id == "request-whole-000000"
                for clause in current.clauses
            )
            else None
        )
        committed = self.controller.request_contracts.revise(
            contract, migration_rule=migration_rule
        )
        metrics = shadow_contract_metrics(
            committed,
            request_text=envelope.request_text,
            legacy_question_state=question_state,
        )
        self.controller.request_contracts.append_metrics(metrics)
        return self._refresh_shadow_obligations(committed)

    def shadow_contract_projection(
        self, snapshot_id: str | None = None
    ) -> dict[str, object]:
        snapshot = (
            self.controller.current
            if snapshot_id is None
            else self.controller.store.snapshot(snapshot_id)
        )
        return self._refresh_shadow_obligations(
            self.controller.request_contracts.current,
            snapshot=snapshot,
        )

    def _refresh_shadow_obligations(
        self, contract, *, snapshot=None
    ) -> dict[str, object]:
        snapshot = self.controller.current if snapshot is None else snapshot
        latest_critic = self.latest_critic_evidence(
            snapshot.snapshot_id,
            snapshot.intent_revision_id,
        )
        raw_finding_state = (
            latest_critic.get("finding_state")
            if isinstance(latest_critic, dict)
            else None
        )
        finding_state = (
            raw_finding_state
            if isinstance(raw_finding_state, dict)
            else {
                "findings": [],
                "open_blocking_findings": [],
                "disposition_history": [],
            }
        )
        question_state = self.controller.questions.current_state()
        projected = project_legacy_obligations(
            contract,
            question_state,
            finding_state if isinstance(finding_state, dict) else {},
            snapshot,
        )
        projected = self.controller.obligations.merge_projection(
            projected,
            candidate_snapshot_id=snapshot.snapshot_id,
        )
        legacy = {
            "candidate_snapshot_id": snapshot.snapshot_id,
            "candidate_intent_revision_id": snapshot.intent_revision_id,
            "questions": question_state.get("questions", []),
            "findings": finding_state.get("findings", []),
            "final_recommendation": (
                latest_critic.get("review", {}).get("recommendation")
                if isinstance(latest_critic, dict)
                and isinstance(latest_critic.get("review"), dict)
                else None
            ),
            "intent_revision_id": (
                latest_critic.get("linked_ledger_revision_id")
                if isinstance(latest_critic, dict)
                else None
            ),
        }
        comparison = compare_authorities(legacy, projected)
        self.controller.obligations.append_comparison(comparison)
        combined = active_contract_projection(contract)
        combined["authoritative"] = True
        combined["authority"] = "decision-obligations-v1"
        combined["legacy_authority"] = False
        combined["obligations"] = [item.to_data() for item in projected]
        combined["authority_comparison"] = comparison
        clause_evidence = self._registered_clause_evidence(projected)
        combined["clause_checks"] = [
            verify_clause(
                clause,
                snapshot,
                clause_evidence,
            ).to_data()
            for clause in contract.clauses
        ]
        return combined

    def _registered_clause_evidence(self, obligations) -> tuple[dict[str, object], ...]:
        evidence_ids: list[str] = []
        for obligation in obligations:
            evidence_ids.extend(obligation.evidence_ids)
            evidence_ids.extend(obligation.attempted_evidence_ids)
        wrapped: list[dict[str, object]] = []
        for evidence_id in dict.fromkeys(evidence_ids):
            try:
                record = self.read_evidence(evidence_id)
            except WorkbenchFailure:
                continue
            direct = record.get("clause_evidence")
            if isinstance(direct, dict):
                wrapped.append(json.loads(json.dumps(direct)))
            elif isinstance(direct, list):
                wrapped.extend(
                    json.loads(json.dumps(item))
                    for item in direct
                    if isinstance(item, dict)
                )
        return tuple(wrapped)

    def write_shadow_clause_report(
        self,
        evidence: tuple[dict[str, object], ...] | None = None,
        *,
        candidate_snapshot_id: str | None = None,
    ) -> dict[str, object]:
        """Persist the exact-candidate shadow check used by the later gate switch."""

        contract = self.controller.request_contracts.current
        projected = self.controller.obligations.current
        candidate = (
            self.controller.current
            if candidate_snapshot_id is None
            else self.controller.store.snapshot(candidate_snapshot_id)
        )
        records = (
            self._registered_clause_evidence(projected)
            if evidence is None
            else evidence
        )
        return write_clause_report(
            self.controller.store.root,
            contract.clauses,
            candidate,
            records,
            authoritative=True,
        )

    def _grounding_add(self, **fields: object):
        record = self.grounding.add(**fields)
        self.refresh_shadow_contract()
        return record

    def _grounding_revise(self, clause_id: str, **changes: object):
        record = self.grounding.revise(clause_id, **changes)
        self.refresh_shadow_contract()
        return record

    def _record_cell(self, result: dict[str, object]) -> dict[str, object]:
        execution_id = self.controller.executions.next_execution_id
        event_sequence = self.controller.store.next_event_sequence
        if self.semantic_gates_enabled:
            validation = self.controller.intent.validate_draft(
                evidence_exists=self.evidence_exists,
                validate_handle=self._validate_intent_handle,
            )
            revision = self.controller.intent.current_revision
            capture_data = {
                "status": "valid" if validation.valid else "invalid",
                "draft_status": "valid" if validation.valid else "invalid",
                "revision": None if revision is None else revision.to_data(),
                "current_revision_id": (
                    None if revision is None else revision.revision_id
                ),
                "invalid_path": (
                    None
                    if validation.invalid_path is None
                    else str(validation.invalid_path)
                ),
                "diagnostic_path": (
                    None
                    if validation.diagnostic_path is None
                    else str(validation.diagnostic_path)
                ),
                "error": (
                    None if validation.error is None else validation.error.to_data()
                ),
            }
        else:
            capture = self.controller.intent.capture(
                source_execution_id=execution_id,
                evidence_exists=self.evidence_exists,
                validate_handle=self._validate_intent_handle,
            )
            capture_data = capture.to_data()
        execution_data = {**result, "parent_event_sequence": event_sequence}
        execution = self.controller.executions.record(
            execution_data, intent_capture=capture_data
        )
        event = {
            "kind": "workbench_cell",
            "execution_id": execution.execution_id,
            "intent_capture": capture_data,
            **execution_data,
        }
        self.controller.store.append_event(event)
        return {
            "execution_id": execution.execution_id,
            "intent_capture": capture_data,
        }

    def _validate_intent_draft(self) -> dict[str, object]:
        return self.controller.intent.validate_draft(
            evidence_exists=self.evidence_exists,
            validate_handle=self._validate_intent_handle,
        ).to_data()

    def _commit_intent_draft(self):
        return self.controller.intent.commit_draft(
            evidence_exists=self.evidence_exists,
            validate_handle=self._validate_intent_handle,
        )

    def _propose_question_resolution(self, question_id: str, **fields: object):
        return self.controller.questions.propose_resolution(
            question_id,
            claim=fields.get("claim"),
            selected_alternative_id=fields.get("selected_alternative_id"),
            rejected_alternative_ids=fields.get("rejected_alternative_ids", ()),
            evidence_ids=fields.get("evidence_ids", ()),
            source_id=fields.get("source_id"),
            evidence_exists=self.evidence_exists,
        )

    def _evidence_note(
        self,
        claim: str,
        artifacts: tuple[str, ...],
        subject_ids: tuple[str, ...],
        limitations: tuple[str, ...] = (),
    ) -> dict[str, object]:
        return self._record_model_evidence(
            "note",
            claim=claim,
            artifacts=artifacts,
            subject_ids=subject_ids,
            limitations=limitations,
        )

    def _evidence_compare(
        self,
        subject_id: str,
        candidate_ids: tuple[str, ...],
        artifacts: tuple[str, ...],
        preferred_candidate_id: str,
        rationale: str,
    ) -> dict[str, object]:
        candidates = _nonempty_strings(candidate_ids, "candidate_ids")
        if len(candidates) < 2:
            raise WorkbenchFailure(
                "invalid_model_evidence", "comparison requires at least two candidates"
            )
        if preferred_candidate_id not in candidates:
            raise WorkbenchFailure(
                "invalid_model_evidence",
                "preferred candidate must be present in candidate_ids",
            )
        return self._record_model_evidence(
            "comparison",
            claim=rationale,
            artifacts=artifacts,
            subject_ids=(subject_id,),
            limitations=(),
            candidate_ids=candidates,
            preferred_candidate_id=preferred_candidate_id,
        )

    def _record_model_evidence(
        self,
        kind: str,
        *,
        claim: str,
        artifacts: tuple[str, ...],
        subject_ids: tuple[str, ...],
        limitations: tuple[str, ...],
        candidate_ids: tuple[str, ...] = (),
        preferred_candidate_id: str | None = None,
    ) -> dict[str, object]:
        if not isinstance(claim, str) or not claim.strip():
            raise WorkbenchFailure("invalid_model_evidence", "claim must be non-empty")
        artifact_ids = _nonempty_strings(artifacts, "artifacts", allow_empty=False)
        subjects = _nonempty_strings(subject_ids, "subject_ids", allow_empty=False)
        limits = _nonempty_strings(limitations, "limitations")
        unknown_artifacts = [item for item in artifact_ids if not self.evidence_exists(item)]
        if unknown_artifacts:
            raise WorkbenchFailure(
                "unknown_evidence",
                "model evidence cites unregistered artifacts",
                details={"evidence_ids": unknown_artifacts},
            )
        known_subjects = self._model_evidence_subject_ids()
        unknown_subjects = [item for item in subjects if item not in known_subjects]
        if unknown_subjects:
            raise WorkbenchFailure(
                "unknown_evidence_subject",
                "model evidence cites unknown semantic subjects",
                details={"subject_ids": unknown_subjects},
            )
        snapshot = self.controller.current
        revision = self.controller.intent.current_revision
        question_revision = self.controller.questions.current_revision
        evidence_id = f"me-{self._model_evidence_sequence:06d}"
        artifact_records = [self.read_evidence(item) for item in artifact_ids]
        payload: dict[str, object] = {
            "schema_version": 1,
            "evidence_id": evidence_id,
            "grade": "MODEL_JUDGMENT",
            "observation_type": f"model_evidence_{kind}",
            "claim": claim.strip(),
            "artifact_ids": list(artifact_ids),
            "subject_ids": list(subjects),
            "limitations": list(limits),
            "supporting_grades": sorted(
                {
                    str(item.get("grade", "ARTIFACT"))
                    for item in artifact_records
                }
            ),
            "candidate_snapshot_id": snapshot.snapshot_id,
            "intent_revision_id": None if revision is None else revision.revision_id,
            "question_revision_id": (
                None if question_revision is None else question_revision.revision_id
            ),
            "candidate_ids": list(candidate_ids),
            "preferred_candidate_id": preferred_candidate_id,
        }
        content = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        path = self.controller.store.root / "evidence" / "model" / f"{evidence_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self._model_evidence[evidence_id] = json.loads(json.dumps(payload))
            self._model_evidence_paths[evidence_id] = path
            self._model_evidence_hashes[evidence_id] = digest
            self.controller.store.append_event(
                {
                    "kind": "model_evidence_registered",
                    "evidence_id": evidence_id,
                    "observation_type": payload["observation_type"],
                    "candidate_snapshot_id": snapshot.snapshot_id,
                    "subject_ids": list(subjects),
                }
            )
        except BaseException:
            self._model_evidence.pop(evidence_id, None)
            self._model_evidence_paths.pop(evidence_id, None)
            self._model_evidence_hashes.pop(evidence_id, None)
            path.unlink(missing_ok=True)
            raise
        self._model_evidence_sequence += 1
        return json.loads(json.dumps(payload))

    def _model_evidence_subject_ids(self) -> set[str]:
        result = {
            str(item["question_id"])
            for item in self.controller.questions.current_state()["questions"]
            if isinstance(item, dict) and isinstance(item.get("question_id"), str)
        }
        result.update(item.obligation_id for item in self.controller.obligations.current)
        result.update(item.snapshot_id for item in self.controller.snapshots)
        result.update(item.trial_id for item in self.controller.trials)
        semantic_root = self.controller.store.root / "semantic"
        for relative, prefix in (
            ("hypotheses", "h-"),
            ("selections", "sc-"),
            ("issues", "iss-"),
        ):
            directory = semantic_root / relative
            if directory.is_dir():
                result.update(
                    path.stem
                    for path in directory.glob(f"{prefix}*.json")
                    if path.is_file()
                )
        latest = self.critic_evidence_history()
        if latest:
            state = latest[-1].get("finding_state", {})
            if isinstance(state, dict):
                result.update(
                    str(item["finding_id"])
                    for item in state.get("findings", [])
                    if isinstance(item, dict) and isinstance(item.get("finding_id"), str)
                )
        return result

    def evidence_exists(self, reference_id: str) -> bool:
        try:
            self.read_evidence(reference_id)
        except WorkbenchFailure:
            return False
        return True

    def read_evidence(self, reference_id: str) -> dict[str, object]:
        if reference_id == "request-text":
            return {
                "evidence_id": "request-text",
                "request_text": self.controller.store.task.request_text,
            }
        if reference_id.startswith("dc-"):
            matches = [
                (decision_revision_id, review)
                for decision_revision_id, review in self._decision_reviews.items()
                if review.get("review_id") == reference_id
            ]
            if len(matches) != 1:
                raise WorkbenchFailure(
                    "unknown_evidence",
                    "decision review evidence is not registered in this task",
                    details={"evidence_id": reference_id},
                )
            decision_revision_id, review = matches[0]
            path = Path(str(review["artifact_path"]))
            expected = review.get("content_sha256")
            try:
                payload = path.read_bytes()
            except OSError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered decision review is missing or unreadable",
                    details={"evidence_id": reference_id},
                ) from error
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered decision review changed after creation",
                    details={"evidence_id": reference_id},
                )
            artifact = json.loads(payload)
            if (
                not isinstance(artifact, dict)
                or artifact.get("review_id") != reference_id
                or artifact.get("decision_revision_id") != decision_revision_id
            ):
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered decision review identity is inconsistent",
                    details={"evidence_id": reference_id},
                )
            self._verify_analysis_evidence_bindings(
                artifact.get("analysis_evidence"), parent_evidence_id=reference_id
            )
            return artifact
        if reference_id.startswith("i-"):
            revision = self.controller.intent.revision(reference_id)
            return dict(revision.data)
        if reference_id.startswith("or-"):
            return self.operation_receipts.read(reference_id)
        if reference_id.startswith("me-"):
            value = self._model_evidence.get(reference_id)
            path = self._model_evidence_paths.get(reference_id)
            expected = self._model_evidence_hashes.get(reference_id)
            if value is None or path is None or expected is None:
                raise WorkbenchFailure(
                    "unknown_evidence", "model evidence is not registered in this task"
                )
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise WorkbenchFailure(
                    "evidence_integrity_error", "registered model evidence changed"
                )
            return json.loads(json.dumps(value))
        if reference_id.startswith("a-"):
            return self.controller.atlases.record(reference_id).to_data()
        if reference_id.startswith("cp-"):
            value = self._packet_evidence.get(reference_id)
            path = self._packet_evidence_paths.get(reference_id)
            expected = self._packet_evidence_hashes.get(reference_id)
            if value is None or path is None or expected is None:
                raise WorkbenchFailure(
                    "unknown_evidence",
                    "critic packet evidence is not registered in this task",
                    details={"evidence_id": reference_id},
                )
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered critic packet is missing or unreadable",
                    details={"evidence_id": reference_id},
                ) from error
            if actual != expected:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered critic packet changed after creation",
                    details={"evidence_id": reference_id},
                )
            return json.loads(json.dumps(value))
        if reference_id.startswith("co-"):
            value = self._component_evidence.get(reference_id)
            path = self._component_evidence_paths.get(reference_id)
            expected = self._component_evidence_hashes.get(reference_id)
            if value is None or path is None or expected is None:
                raise WorkbenchFailure(
                    "unknown_evidence",
                    "component evidence is not registered in this task",
                    details={"evidence_id": reference_id},
                )
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered component evidence is missing or unreadable",
                    details={"evidence_id": reference_id},
                ) from error
            if actual != expected:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered component evidence changed after creation",
                    details={"evidence_id": reference_id},
                )
            return json.loads(json.dumps(value))
        if reference_id == "xcaf-start":
            value = self._start_metadata_evidence
            path = self._start_metadata_path
            expected = self._start_metadata_hash
            if value is None or path is None or expected is None:
                raise WorkbenchFailure(
                    "unknown_evidence",
                    "starting XCAF evidence is not registered in this task",
                    details={"evidence_id": reference_id},
                )
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered starting XCAF evidence is missing or unreadable",
                    details={"evidence_id": reference_id},
                ) from error
            if actual != expected:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered starting XCAF evidence changed after creation",
                    details={"evidence_id": reference_id},
                )
            return json.loads(json.dumps(value))
        if reference_id.startswith("qrev-"):
            revision = self.controller.questions.revision(reference_id)
            return dict(revision.data)
        if reference_id.startswith("q-"):
            for question in self.controller.questions.current_state()["questions"]:
                if (
                    isinstance(question, dict)
                    and question.get("question_id") == reference_id
                ):
                    return json.loads(json.dumps(question))
            raise WorkbenchFailure(
                "unknown_evidence",
                "material question evidence is not registered in this task",
                details={"evidence_id": reference_id},
            )
        if reference_id.startswith("x-"):
            record = self.controller.executions.record_for_id(reference_id)
            return json.loads(record.path.read_text(encoding="utf-8"))
        if reference_id.startswith("rv-"):
            return self.controller.reviewer.review_record(reference_id).to_data()
        if reference_id.startswith("cmp-"):
            return self.controller.comparisons.record(reference_id).to_data()
        if reference_id.startswith("r-"):
            record = self.viewport.render_record(reference_id)
            return {
                "render_id": record.render_id,
                "snapshot_id": record.snapshot_id,
                "image_path": str(record.image_path),
                "camera": asdict(record.camera),
                "marks": {
                    label: asdict(handle) for label, handle in record.marks.items()
                },
            }
        if reference_id.startswith("t-"):
            record = self.controller.trial_executor.trial(reference_id)
            return {
                "trial_id": record.trial_id,
                "base_snapshot_id": record.base_snapshot_id,
                "status": record.status,
                "label": record.label,
                "summary": None if record.summary is None else record.summary.to_data(),
                "validation": (
                    None if record.validation is None else record.validation.to_data()
                ),
                "failure": None if record.failure is None else record.failure.to_data(),
            }
        if reference_id.startswith("s-"):
            record = self.controller.store.snapshot(reference_id)
            return {
                "snapshot_id": record.snapshot_id,
                "parent_snapshot_id": record.parent_snapshot_id,
                "producer_trial_id": record.producer_trial_id,
                "summary": record.summary.to_data(),
                "validation": record.validation.to_data(),
                "intent_revision_id": record.intent_revision_id,
                "intent_hypothesis_id": record.intent_hypothesis_id,
                "question_revision_id": record.question_revision_id,
            }
        if reference_id == "critic-review" or reference_id.startswith("cr-"):
            evidence_id = reference_id
            if reference_id == "critic-review":
                if not self._critic_evidence:
                    raise WorkbenchFailure(
                        "unknown_evidence",
                        "critic review evidence is not registered in this task",
                        details={"evidence_id": reference_id},
                    )
                evidence_id = max(self._critic_evidence, key=_critic_sequence)
            value = self._critic_evidence.get(evidence_id)
            path = self._critic_evidence_paths.get(evidence_id)
            expected = self._critic_evidence_hashes.get(evidence_id)
            if value is None or path is None or expected is None:
                raise WorkbenchFailure(
                    "unknown_evidence",
                    "critic review evidence is not registered in this task",
                    details={"evidence_id": reference_id},
                )
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered critic evidence is missing or unreadable",
                    details={"evidence_id": evidence_id},
                ) from error
            if actual != expected:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered critic evidence changed after creation",
                    details={
                        "evidence_id": evidence_id,
                        "expected_sha256": expected,
                        "actual_sha256": actual,
                    },
                )
            if isinstance(value.get("evidence_binding"), dict):
                self._verify_candidate_critic_bindings(value, evidence_id)
            return json.loads(json.dumps(value))
        if reference_id == "interpretation-scout" or reference_id.startswith("sc-"):
            evidence_id = reference_id
            if reference_id == "interpretation-scout":
                if not self._scout_evidence:
                    raise WorkbenchFailure(
                        "unknown_evidence",
                        "interpretation scout evidence is not registered in this task",
                        details={"evidence_id": reference_id},
                    )
                evidence_id = max(self._scout_evidence, key=_scout_sequence)
            value = self._scout_evidence.get(evidence_id)
            path = self._scout_evidence_paths.get(evidence_id)
            expected = self._scout_evidence_hashes.get(evidence_id)
            if value is None or path is None or expected is None:
                raise WorkbenchFailure(
                    "unknown_evidence",
                    "interpretation scout evidence is not registered in this task",
                    details={"evidence_id": reference_id},
                )
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered scout evidence is missing or unreadable",
                    details={"evidence_id": evidence_id},
                ) from error
            if actual != expected:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered scout evidence changed after creation",
                    details={
                        "evidence_id": evidence_id,
                        "expected_sha256": expected,
                        "actual_sha256": actual,
                    },
                )
            return json.loads(json.dumps(value))
        raise WorkbenchFailure(
            "unknown_evidence",
            "evidence ID is not registered in this task",
            details={"evidence_id": reference_id},
        )

    def _verify_analysis_evidence_bindings(
        self,
        bindings: object,
        *,
        parent_evidence_id: str,
    ) -> None:
        if bindings is None:
            return
        if not isinstance(bindings, list):
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "critic analysis evidence binding is malformed",
                details={"evidence_id": parent_evidence_id},
            )
        for binding in bindings:
            if not isinstance(binding, dict):
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "critic analysis evidence binding is malformed",
                    details={"evidence_id": parent_evidence_id},
                )
            cell_id = binding.get("cell_id")
            artifact_path = binding.get("artifact_path")
            expected = binding.get("content_sha256")
            if not all(
                isinstance(value, str) and value
                for value in (cell_id, artifact_path, expected)
            ):
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "critic analysis evidence binding is incomplete",
                    details={"evidence_id": parent_evidence_id},
                )
            path = Path(artifact_path)
            try:
                payload = path.read_bytes()
            except OSError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "bound critic analysis evidence is missing or unreadable",
                    details={"evidence_id": parent_evidence_id, "cell_id": cell_id},
                ) from error
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "bound critic analysis evidence changed after creation",
                    details={"evidence_id": parent_evidence_id, "cell_id": cell_id},
                )
            try:
                artifact = json.loads(payload)
            except json.JSONDecodeError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "bound critic analysis evidence is not valid JSON",
                    details={"evidence_id": parent_evidence_id, "cell_id": cell_id},
                ) from error
            if (
                not isinstance(artifact, dict)
                or artifact.get("cell_id") != cell_id
                or artifact.get("critic_role") != binding.get("critic_role")
                or artifact.get("model_bindings") != binding.get("model_bindings")
            ):
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "bound critic analysis evidence identity is inconsistent",
                    details={"evidence_id": parent_evidence_id, "cell_id": cell_id},
                )

    def _verify_candidate_critic_bindings(
        self,
        artifact: dict[str, object],
        evidence_id: str,
    ) -> None:
        binding = artifact["evidence_binding"]
        assert isinstance(binding, dict)
        self._verify_analysis_evidence_bindings(
            binding.get("analysis_evidence"), parent_evidence_id=evidence_id
        )
        packet_id = binding.get("packet_evidence_id")
        if isinstance(packet_id, str):
            self.read_evidence(packet_id)
        receipt_id = binding.get("operation_receipt_id")
        if isinstance(receipt_id, str):
            receipt = self.operation_receipts.read(receipt_id)
            if receipt.get("candidate_snapshot_id") != artifact.get(
                "candidate_snapshot_id"
            ):
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "bound operation receipt belongs to another candidate",
                    details={"evidence_id": evidence_id, "receipt_id": receipt_id},
                )

    def component_evidence(
        self, *, operation_timeout_seconds: float | None = None
    ) -> dict[str, object]:
        snapshot = self.controller.current
        evidence_id = f"co-{snapshot.snapshot_id}"
        registered = self._component_evidence.get(evidence_id)
        if registered is not None:
            return self.read_evidence(evidence_id)
        records = (
            self.geometry.components()
            if operation_timeout_seconds is None
            else bounded_component_records(
                snapshot, timeout_seconds=operation_timeout_seconds
            )
        )
        artifact = {
            "schema_version": 1,
            "evidence_id": evidence_id,
            "grade": "KERNEL",
            "observation_type": "component_relationship_inventory",
            "candidate_snapshot_id": snapshot.snapshot_id,
            "components": [item.to_data() for item in records],
            "limitations": [
                "native solid and connected-set identities are snapshot-local",
                "component records do not establish product-occurrence identity",
                "connected-set volume is the sum of native member-solid volumes",
                "isolated means a native solid is the only member of its connected set",
            ],
        }
        content = (
            json.dumps(artifact, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        )
        path = (
            self.controller.store.root
            / "evidence"
            / "components"
            / f"{snapshot.snapshot_id}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "existing component evidence is unreadable",
                    details={"evidence_id": evidence_id},
                ) from error
            if existing != artifact:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "existing component evidence differs from current geometry",
                    details={"evidence_id": evidence_id},
                )
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
        self._component_evidence[evidence_id] = json.loads(json.dumps(artifact))
        self._component_evidence_paths[evidence_id] = path
        self._component_evidence_hashes[evidence_id] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        return json.loads(json.dumps(artifact))

    def start_metadata_evidence(self) -> dict[str, object]:
        if self._start_metadata_evidence is not None:
            return self.read_evidence("xcaf-start")
        task = self.controller.store.task
        artifact = {
            "schema_version": 1,
            "evidence_id": "xcaf-start",
            "grade": "ARTIFACT",
            "observation_type": "source_xcaf_inventory",
            "source_role": "STARTING_FILE_ONLY",
            "source_step_sha256": hashlib.sha256(
                task.start_step.read_bytes()
            ).hexdigest(),
            "occurrences": [
                item.to_data() for item in load_start_xcaf_inventory(task)
            ],
            "limitations": [
                "occurrence records are not aliases for native solid indices",
                "metadata describes only the immutable starting STEP",
                "candidate STEP export and gray AIS rendering do not preserve XCAF metadata",
            ],
        }
        content = (
            json.dumps(artifact, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        )
        path = self.controller.store.root / "evidence" / "xcaf" / "start.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "existing starting XCAF evidence is unreadable",
                ) from error
            if existing != artifact:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "existing starting XCAF evidence differs from the source STEP",
                )
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
        self._start_metadata_evidence = json.loads(json.dumps(artifact))
        self._start_metadata_path = path
        self._start_metadata_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(json.dumps(artifact))

    def register_critic_evidence(
        self,
        evidence_id: str,
        artifact: dict[str, object],
        path: Path,
        content_sha256: str,
    ) -> None:
        sequence = _critic_sequence(evidence_id)
        if evidence_id in self._critic_evidence:
            raise WorkbenchFailure(
                "artifact_exists",
                "critic evidence ID is already registered",
                details={"evidence_id": evidence_id},
            )
        self._critic_evidence[evidence_id] = json.loads(json.dumps(artifact))
        self._critic_evidence_paths[evidence_id] = Path(path).resolve()
        self._critic_evidence_hashes[evidence_id] = content_sha256
        self._critic_sequence = max(self._critic_sequence, sequence + 1)

    def unregister_critic_evidence(self, evidence_id: str) -> None:
        """Roll back an unpublished critic registration after transaction failure."""

        self._critic_evidence.pop(evidence_id, None)
        self._critic_evidence_paths.pop(evidence_id, None)
        self._critic_evidence_hashes.pop(evidence_id, None)

    def allocate_critic_evidence_id(self) -> str:
        evidence_id = f"cr-{self._critic_sequence:06d}"
        self._critic_sequence += 1
        return evidence_id

    def register_scout_evidence(
        self,
        evidence_id: str,
        artifact: dict[str, object],
        path: Path,
        content_sha256: str,
    ) -> None:
        sequence = _scout_sequence(evidence_id)
        if evidence_id in self._scout_evidence:
            raise WorkbenchFailure(
                "artifact_exists",
                "scout evidence ID is already registered",
                details={"evidence_id": evidence_id},
            )
        self._scout_evidence[evidence_id] = json.loads(json.dumps(artifact))
        self._scout_evidence_paths[evidence_id] = Path(path).resolve()
        self._scout_evidence_hashes[evidence_id] = content_sha256
        self._scout_sequence = max(self._scout_sequence, sequence + 1)

    def allocate_scout_evidence_id(self) -> str:
        evidence_id = f"sc-{self._scout_sequence:06d}"
        self._scout_sequence += 1
        return evidence_id

    def allocate_critic_packet_id(self) -> str:
        evidence_id = f"cp-{self._packet_sequence:06d}"
        self._packet_sequence += 1
        return evidence_id

    def register_critic_packet(
        self,
        evidence_id: str,
        artifact: dict[str, object],
        path: Path,
        content_sha256: str,
    ) -> None:
        if evidence_id in self._packet_evidence:
            raise WorkbenchFailure(
                "artifact_exists",
                "critic packet evidence ID is already registered",
                details={"evidence_id": evidence_id},
            )
        self._packet_evidence[evidence_id] = json.loads(json.dumps(artifact))
        self._packet_evidence_paths[evidence_id] = Path(path).resolve()
        self._packet_evidence_hashes[evidence_id] = content_sha256

    def latest_scout_evidence(self) -> dict[str, object] | None:
        if not self._scout_evidence:
            return None
        evidence_id = max(self._scout_evidence, key=_scout_sequence)
        return self.read_evidence(evidence_id)

    def latest_critic_evidence(
        self, snapshot_id: str, linked_revision_id: str | None
    ) -> dict[str, object] | None:
        matches = [
            evidence_id
            for evidence_id, artifact in self._critic_evidence.items()
            if artifact.get("candidate_snapshot_id") == snapshot_id
            and artifact.get("linked_ledger_revision_id") == linked_revision_id
        ]
        if not matches:
            return None
        return self.read_evidence(max(matches, key=_critic_sequence))

    def latest_minimal_candidate_review(
        self, snapshot_id: str, decision_revision_id: str
    ) -> dict[str, object] | None:
        matches = [
            evidence_id
            for evidence_id, artifact in self._critic_evidence.items()
            if artifact.get("authority") == "minimal-candidate-critic-v1"
            and artifact.get("candidate_snapshot_id") == snapshot_id
            and artifact.get("decision_revision_id") == decision_revision_id
        ]
        if not matches:
            return None
        return self.read_evidence(max(matches, key=_critic_sequence))

    def critic_evidence_history(self) -> list[dict[str, object]]:
        return [
            self.read_evidence(evidence_id)
            for evidence_id in sorted(self._critic_evidence, key=_critic_sequence)
        ]

    def keep_trial(self, trial_id: str):
        if self.late_commitment_enabled:
            raise WorkbenchFailure(
                "promotion_parent_owned",
                "late-commitment trials can be promoted only after exact verification",
            )
        if not self.semantic_gates_enabled:
            return self.controller.keep(trial_id)
        if self.minimal_adaptive_enabled:
            decision = self._require_edit_decision()
            accepted_count = len(self.controller.snapshots) - 1
            if accepted_count >= 2:
                raise WorkbenchFailure(
                    "candidate_repair_limit",
                    "minimal-adaptive runs permit one accepted candidate and one repair",
                )
            transaction_path = self._write_promotion_transaction(
                trial_id, "PREPARING"
            )
            accepted = None
            try:
                accepted = self.controller.keep(trial_id)
                self._write_promotion_transaction(
                    trial_id,
                    "SNAPSHOT_ACCEPTED",
                    snapshot_id=accepted.snapshot_id,
                )
                self.operation_receipts.bind_candidate(
                    trial_id, accepted.snapshot_id
                )
                self._write_promotion_transaction(
                    trial_id,
                    "RECEIPT_BOUND",
                    snapshot_id=accepted.snapshot_id,
                )
                bound = replace(
                    decision,
                    candidate_snapshot_id=accepted.snapshot_id,
                    candidate_evidence_ids=(accepted.snapshot_id,),
                    candidate_review_id=None,
                )
                revision = self.edit_decisions.register(
                    bound, source=accepted.snapshot_id
                )
                self._write_promotion_transaction(
                    trial_id,
                    "COMMITTED",
                    snapshot_id=accepted.snapshot_id,
                    decision_revision_id=revision.revision_id,
                )
                return accepted
            except BaseException as error:
                partial_snapshot_id = (
                    None if accepted is None else accepted.snapshot_id
                )
                if partial_snapshot_id is None:
                    try:
                        current = self.controller.current
                    except BaseException:
                        current = None
                    if current is not None and current.producer_trial_id == trial_id:
                        partial_snapshot_id = current.snapshot_id
                self._write_promotion_transaction(
                    trial_id,
                    "FAILED",
                    snapshot_id=partial_snapshot_id,
                    error=f"{type(error).__name__}: {error}",
                )
                if partial_snapshot_id is not None:
                    self._promotion_transaction_failure = {
                        "trial_id": trial_id,
                        "snapshot_id": partial_snapshot_id,
                        "transaction_path": str(transaction_path),
                    }
                    raise WorkbenchFailure(
                        "promotion_transaction_failed",
                        "candidate promotion stopped after a partial authority update",
                        details=dict(self._promotion_transaction_failure),
                    ) from error
                raise
        self._require_committed_intent(require_working=True)
        link = self.controller.intent.require_promotable(
            expected_snapshot_id=self.controller.current.snapshot_id
        )
        accepted = self.controller.keep(trial_id, intent_link=link)
        self.controller.obligations.retarget(accepted.snapshot_id)
        return accepted

    def _checkout(self, snapshot_id: str):
        snapshot = self.controller.checkout(snapshot_id)
        if self.legacy_semantic_gates_enabled:
            self.controller.obligations.retarget(snapshot.snapshot_id)
        return snapshot

    def _write_promotion_transaction(
        self,
        trial_id: str,
        state: str,
        *,
        snapshot_id: str | None = None,
        decision_revision_id: str | None = None,
        error: str | None = None,
    ) -> Path:
        root = self.controller.store.root / "transactions"
        root.mkdir(exist_ok=True)
        path = root / f"promotion-{trial_id}.json"
        payload = {
            "schema_version": 1,
            "kind": "candidate_promotion",
            "trial_id": trial_id,
            "state": state,
            "snapshot_id": snapshot_id,
            "decision_revision_id": decision_revision_id,
            "error": error,
        }
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
        return path

    def _require_promotion_transaction_healthy(self) -> None:
        if self._promotion_transaction_failure is not None:
            raise WorkbenchFailure(
                "promotion_transaction_failed",
                "candidate promotion authority is quarantined after a partial update",
                details=dict(self._promotion_transaction_failure),
            )

    def require_finalizable(
        self,
        snapshot_id: str,
        critic_review: dict[str, object] | None = None,
    ) -> dict[str, object]:
        self._require_promotion_transaction_healthy()
        if not self.semantic_gates_enabled:
            return {
                "response_kind": "intent_optional",
                "override_id": None,
                "critic_evidence_id": None,
                "critic_recommendation": None,
            }
        if self.minimal_adaptive_enabled:
            return self._require_minimal_finalizable(snapshot_id, critic_review)
        self._require_committed_intent(require_working=False)
        snapshot = self.controller.store.snapshot(snapshot_id)
        if (
            snapshot.intent_revision_id is None
            or snapshot.intent_hypothesis_id is None
        ):
            raise WorkbenchFailure(
                "intent_snapshot_unlinked",
                "selected snapshot is not linked to an intent hypothesis",
                details={"snapshot_id": snapshot_id},
            )
        revision = self.controller.intent.revision(snapshot.intent_revision_id)
        hypothesis_ids = {
            item.get("id")
            for item in revision.data["hypotheses"]
            if isinstance(item, dict)
        }
        if snapshot.intent_hypothesis_id not in hypothesis_ids:
            raise WorkbenchFailure(
                "intent_snapshot_unlinked",
                "selected snapshot references an unknown intent hypothesis",
                details={"snapshot_id": snapshot_id},
            )
        self.controller.request_contracts.authority
        self._refresh_shadow_obligations(
            self.controller.request_contracts.current,
            snapshot=snapshot,
        )
        if critic_review is None:
            return {
                "response_kind": "no_critic",
                "override_id": None,
                "critic_evidence_id": None,
                "critic_recommendation": None,
            }
        evidence_id = critic_review.get("evidence_id")
        critic_candidate_id = critic_review.get("candidate_snapshot_id")
        linked_revision_id = critic_review.get("linked_ledger_revision_id")
        reviewed_revision_id = critic_review.get("reviewed_ledger_revision_id")
        review = critic_review.get("review")
        recommendation = review.get("recommendation") if isinstance(review, dict) else None
        if (
            not isinstance(evidence_id, str)
            or not evidence_id.startswith("cr-")
            or not isinstance(critic_candidate_id, str)
            or not isinstance(linked_revision_id, str)
            or not isinstance(reviewed_revision_id, str)
            or recommendation
            not in {"finalize", "revise", "investigate", "select_unverified"}
        ):
            raise WorkbenchFailure(
                "invalid_critic_record",
                "critic artifact does not match the registered response contract",
            )
        registered = self.read_evidence(evidence_id)
        if registered != critic_review:
            raise WorkbenchFailure(
                "invalid_critic_record",
                "critic artifact differs from its registered immutable evidence",
                details={"evidence_id": evidence_id},
            )
        try:
            validate_finding_state(critic_review.get("finding_state"))
        except WorkbenchFailure as error:
            raise WorkbenchFailure(
                "invalid_critic_record",
                "critic artifact requires a complete normalized finding state",
                details={"critic_evidence_id": evidence_id, "cause": error.to_data()},
            ) from error
        reviewed_candidate = self.controller.store.snapshot(critic_candidate_id)
        if reviewed_candidate.intent_revision_id != linked_revision_id:
            raise WorkbenchFailure(
                "invalid_critic_record",
                "critic artifact linkage does not match its reviewed candidate",
            )
        if snapshot_id != critic_candidate_id:
            raise WorkbenchFailure(
                "critic_snapshot_mismatch",
                "critic evidence belongs to another candidate snapshot",
                details={
                    "critic_candidate_snapshot_id": critic_candidate_id,
                    "selected_snapshot_id": snapshot_id,
                    "reviewed_ledger_revision_id": reviewed_revision_id,
                    "candidate_revision_id": snapshot.intent_revision_id,
                },
            )
        if snapshot.intent_revision_id != linked_revision_id:
            raise WorkbenchFailure(
                "invalid_critic_record",
                "selected snapshot intent linkage differs from the critic artifact",
            )
        clause_evidence = self._registered_clause_evidence(
            self.controller.obligations.current
        )
        checks = tuple(
            verify_clause(clause, snapshot, clause_evidence)
            for clause in self.controller.request_contracts.current.clauses
        )
        decision = evaluate_finalization(
            candidate_snapshot_id=snapshot_id,
            run_mode=self.run_mode,
            clauses=self.controller.request_contracts.current.clauses,
            checks=checks,
            obligations=self.controller.obligations.current,
            critic_evidence_id=evidence_id,
            critic_recommendation=recommendation,
            critic_limitations={
                str(item.get("obligation_id")): tuple(
                    limitation
                    for limitation in item.get("limitations", [])
                    if isinstance(limitation, str) and limitation
                )
                for item in (
                    review.get("obligation_dispositions", [])
                    if isinstance(review, dict)
                    else []
                )
                if isinstance(item, dict)
            },
        )
        report = self.write_shadow_clause_report(
            clause_evidence,
            candidate_snapshot_id=snapshot_id,
        )
        persisted_checks = tuple(
            ClauseCheck.from_data(item)
            for item in report["checks"]
            if isinstance(item, dict)
        )
        verified_report = read_clause_report(self.controller.store.root, snapshot_id)
        if verified_report != report or persisted_checks != checks:
            raise WorkbenchFailure(
                "clause_report_integrity_error",
                "persisted clause report differs from the finalization input",
            )
        return {
            "response_kind": (
                "critic_agreement"
                if decision.outcome == "VERIFIED"
                else "critic_unverified_selection"
            ),
            "override_id": None,
            "critic_evidence_id": evidence_id,
            "critic_recommendation": recommendation,
            "semantic_finalization": decision.to_data(),
        }

    def _require_minimal_finalizable(
        self,
        snapshot_id: str,
        critic_review: dict[str, object] | None,
    ) -> dict[str, object]:
        snapshot = self.controller.store.snapshot(snapshot_id)
        if (
            not self.controller.store.is_structurally_acceptable(
                snapshot.validation
            )
            or snapshot.summary.solid_count < 1
        ):
            raise WorkbenchFailure(
                "candidate_structural_failure",
                "selected candidate failed the hard structural gate",
            )
        revision_id = self.edit_decisions.current_revision_id()
        decision = self.edit_decisions.read(revision_id)
        if decision.candidate_snapshot_id is None:
            raise WorkbenchFailure(
                "no_valid_candidate",
                "no edited candidate was accepted for finalization",
                details={
                    "decision_revision_id": revision_id,
                    "selected_snapshot_id": snapshot_id,
                },
            )
        if decision.candidate_snapshot_id != snapshot_id:
            raise WorkbenchFailure(
                "edit_decision_candidate_mismatch",
                "current EditDecision is not bound to the selected candidate",
                details={
                    "decision_revision_id": revision_id,
                    "decision_candidate_snapshot_id": decision.candidate_snapshot_id,
                    "selected_snapshot_id": snapshot_id,
                },
            )
        if critic_review is None:
            critic_review = self.latest_minimal_candidate_review(
                snapshot_id, revision_id
            )
        if critic_review is None:
            return {
                "response_kind": "no_critic",
                "override_id": None,
                "critic_evidence_id": None,
                "critic_recommendation": None,
            }
        evidence_id = critic_review.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id.startswith("cr-"):
            raise WorkbenchFailure(
                "invalid_critic_record", "minimal Critic evidence identity is invalid"
            )
        if self.read_evidence(evidence_id) != critic_review:
            raise WorkbenchFailure(
                "invalid_critic_record",
                "minimal Critic artifact differs from registered evidence",
            )
        if (
            critic_review.get("authority") != "minimal-candidate-critic-v1"
            or critic_review.get("candidate_snapshot_id") != snapshot_id
            or critic_review.get("decision_revision_id") != revision_id
        ):
            raise WorkbenchFailure(
                "critic_snapshot_mismatch",
                "minimal Critic review is stale or bound to another candidate",
            )
        status = critic_review.get("status")
        model_review = critic_review.get("model_review")
        limitation = critic_review.get("limitation")
        if status == "REVISION_REQUIRED":
            repaired = len(self.controller.snapshots) - 1 >= 2
            raise WorkbenchFailure(
                (
                    "critic_confirmed_candidate_defect"
                    if repaired
                    else "critic_revision_required"
                ),
                (
                    "Critic confirmed a concrete defect after the allowed repair"
                    if repaired
                    else "Critic requires one candidate repair"
                ),
                details={"critic_evidence_id": evidence_id, "review": model_review},
            )
        if status == "UNAVAILABLE":
            raise WorkbenchFailure(
                "critic_review_unavailable",
                "finalization requires a usable exact-candidate Critic review",
                details={"critic_evidence_id": evidence_id, "limitation": limitation},
            )
        elif status == "ACCEPTED":
            if not isinstance(model_review, dict) or model_review.get("verdict") != "FINALIZE":
                raise WorkbenchFailure(
                    "invalid_critic_record", "accepted minimal review is malformed"
                )
            checks = model_review.get("checks")
            if not isinstance(checks, dict) or any(
                value == "FAIL" for value in checks.values()
            ):
                raise WorkbenchFailure(
                    "critic_hard_check_failed",
                    "accepted review contains a failed hard check",
                )
            required_checks = required_candidate_checks(decision)
            unresolved = sorted(
                name for name in required_checks if checks.get(name) != "PASS"
            )
            if unresolved:
                raise WorkbenchFailure(
                    "critic_hard_check_unresolved",
                    "accepted review did not pass every applicable hard check",
                    details={
                        "required_checks": sorted(required_checks),
                        "unresolved": unresolved,
                    },
                )
            outcome = "VERIFIED"
            limitations = [
                f"{name}: not mechanically verified"
                for name, value in checks.items()
                if value == "UNKNOWN"
            ]
            response_kind = "critic_agreement"
            recommendation = "finalize"
        else:
            raise WorkbenchFailure(
                "invalid_critic_record", "minimal Critic status is invalid"
            )
        semantic = {
            "outcome": outcome,
            "candidate_snapshot_id": snapshot_id,
            "decision_revision_id": revision_id,
            "critic_evidence_id": evidence_id,
            "unresolved_obligation_ids": [],
            "limitations": limitations,
        }
        return {
            "response_kind": response_kind,
            "override_id": None,
            "critic_evidence_id": evidence_id,
            "critic_recommendation": recommendation,
            "semantic_finalization": semantic,
        }

    def _require_committed_intent(self, *, require_working: bool) -> None:
        validation = self.controller.intent.validate_draft(
            evidence_exists=self.evidence_exists,
            validate_handle=self._validate_intent_handle,
        )
        if not validation.valid:
            assert validation.error is not None
            raise validation.error
        current = self.controller.intent.require_current()
        assert validation.data is not None
        draft_digest = hashlib.sha256(
            (json.dumps(
                validation.data,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            ) + "\n").encode("utf-8")
        ).hexdigest()
        if draft_digest != current.content_sha256:
            raise WorkbenchFailure(
                "intent_draft_uncommitted",
                "valid intent draft must be committed before promotion or review",
                details={
                    "current_revision_id": current.revision_id,
                    "guidance": "Call intent.commit_draft() and retry.",
                },
            )
        if require_working:
            self.controller.intent.require_promotable(
                expected_snapshot_id=self.controller.current.snapshot_id
            )

    def _validate_intent_handle(self, handle: SelectionHandle) -> object:
        snapshot = self.controller.store.snapshot(handle.snapshot_id)
        index = self._intent_geometry_indexes.get(handle.snapshot_id)
        if index is None:
            index = SnapshotGeometryIndex(snapshot)
            self._intent_geometry_indexes[handle.snapshot_id] = index
        return index.entity(handle)

    def _worker_finish(self, snapshot_id: str | None = None):
        if self.late_commitment_enabled:
            raise WorkbenchFailure(
                "finalization_parent_owned",
                "late-commitment finalization is automatic after exact verification",
            )
        if not self.allow_worker_finish:
            raise WorkbenchFailure(
                "finish_requires_api_tool",
                "autonomous runs must finalize through finish_snapshot",
            )
        return self.controller.finish(snapshot_id)

    def _try_action(self, name: str, **parameters: object):
        if self.minimal_adaptive_enabled:
            self._require_edit_decision()
        if name == "chamfer":
            edges = parameters.get("edges")
            if isinstance(edges, (tuple, list)):
                for edge in edges:
                    if isinstance(edge, SelectionHandle):
                        self.geometry.entity(edge)
        uses_physical_contract = (
            name == "noop_probe"
            or "vector_mm" in parameters
            or "distance_mm" in parameters
        )
        if (
            self.minimal_adaptive_enabled or self.late_commitment_enabled
        ) and uses_physical_contract:
            plan = prepare_physical_action(
                name,
                parameters,
                snapshot_id=self.controller.current.snapshot_id,
                unit_context=self.shared_start_context().units,
            )
            trial = self.controller.try_code(plan.source, label=f"action:{name}")
            self.operation_receipts.record_trial(plan, trial)
            return trial
        return self.controller.try_action(name, **parameters)

    def operation_receipt_for_candidate(
        self, snapshot_id: str
    ) -> dict[str, object] | None:
        return self.operation_receipts.for_candidate(snapshot_id)

    def _try_code(self, source: str, *, label: str | None = None):
        if self.minimal_adaptive_enabled:
            self._require_edit_decision()
        return self.controller.try_code(source, label=label)

    def _review_trial(self, trial_id: str, *, view: str = "toprightiso"):
        if self.budget_guard is not None:
            self.budget_guard.reserve_dispatch("workspace_review_trial")
        return self.controller.review_trial(trial_id, view=view)

    def _compare_trials(self, trial_ids: list[str], *, views: list[str]):
        if self.budget_guard is not None:
            for _ in range(len(trial_ids) * len(views)):
                self.budget_guard.reserve_dispatch("workspace_compare_trials")
        return self.controller.compare_trials(trial_ids, views=views)

    def _snapshot_atlas(
        self,
        snapshot_id: str | None = None,
        *,
        framing_snapshot_ids: list[str] | None = None,
    ):
        return _atlas_reference(self.controller.atlas_snapshot(
            snapshot_id or self.controller.current.snapshot_id,
            framing_snapshot_ids=framing_snapshot_ids,
            before_render=self._reserve_atlas_renders,
        ))

    def _review_trial_atlas(self, trial_id: str):
        return _atlas_reference(
            self.controller.atlas_trial(
                trial_id, before_render=self._reserve_atlas_renders
            )
        )

    def _compare_trial_atlases(self, trial_ids: list[str]):
        return tuple(
            _atlas_reference(record)
            for record in self.controller.compare_trial_atlases(
                trial_ids, before_render=self._reserve_atlas_renders
            )
        )

    def _reserve_atlas_renders(self, count: int) -> None:
        if self.budget_guard is not None:
            for _ in range(count):
                self.budget_guard.reserve_dispatch("view_atlas")

    def _workspace_help(self) -> dict[str, object]:
        root = self.controller.store.root
        record = {
            "signatures": {
                "try_code": "workspace.try_code(source, label=None)",
                "try_action": "workspace.try_action(name, **parameters)",
                "review_trial": (
                    "workspace.review_trial(trial_id, *, view='toprightiso')"
                ),
                "compare_trials": "workspace.compare_trials(trial_ids, *, views)",
                "review_trial_atlas": "workspace.review_trial_atlas(trial_id)",
                "compare_atlas": "workspace.compare_atlas(trial_ids)",
                "keep": "workspace.keep(trial_id)",
                "checkout": "workspace.checkout(snapshot_id)",
                "geometry": (
                    "geom.entities(kind); geom.measure(handle); "
                    "geom.adjacent(handle, kind); geom.components(); "
                    "geom.start_metadata()"
                ),
                "views": (
                    "view.standard(name); view.atlas(snapshot_id=None, "
                    "framing_snapshot_ids=None); "
                    "view.orbit(*, yaw_degrees, pitch_degrees); "
                    "view.zoom(factor)"
                ),
                "intent": (
                    "intent.current(); intent.draft(); intent.validate_draft(); "
                    "intent.commit_draft(); intent.reset_draft()"
                ),
                "questions": (
                    "questions.current(); questions.open(); "
                    "questions.propose(question_id, claim=..., "
                    "selected_alternative_id=..., rejected_alternative_ids=..., "
                    "evidence_ids=..., source_id=...)"
                ),
                "evidence": (
                    "evidence.note(claim, artifacts, subject_ids, limitations=()); "
                    "evidence.compare(subject_id, candidate_ids, artifacts, "
                    "preferred_candidate_id, rationale)"
                ),
            },
            "entity_kinds": ["body", "face", "edge"],
            "standard_views": list(VIEW_DIRECTIONS),
            "evidence_prefixes": {
                "request-text": "literal task request",
                "s-": "accepted snapshot",
                "t-": "detached trial",
                "r-": "interactive render",
                "rv-": "single-trial review",
                "cmp-": "trial comparison",
                "a-": "seven-view Autodesk atlas",
                "cp-": "universal critic input packet",
                "x-": "Python execution",
                "i-": "intent revision",
                "cr-": "critic review",
                "q-": "material intent question",
                "qrev-": "material-question state revision",
                "co-": "snapshot-bound solid and connected-set inventory",
                "xcaf-start": "starting STEP occurrence, name, and color inventory",
                "me-": "harness-owned model evidence note or comparison",
            },
            "intent_paths": {
                "current": str(root / "intent" / "current.json"),
                "draft": str(root / "intent" / "draft.json"),
                "schema": str(root / "intent" / "schema.json"),
            },
            "examples": {
                "compare": (
                    "workspace.compare_trials([a.trial_id, b.trial_id], "
                    "views=['toprightiso', 'front'])"
                ),
                "inspect_face": "geom.measure(case.faces[0])",
                "inspect_components": "geom.components()",
                "inspect_start_metadata": "geom.start_metadata()",
            },
        }
        if self.late_commitment_enabled:
            signatures = record["signatures"]
            assert isinstance(signatures, dict)
            for name in ("keep", "intent", "questions"):
                signatures.pop(name, None)
            record.pop("intent_paths", None)
        return record


class _GuardedViewport:
    """Reserve each render even when trusted parent code calls the viewport."""

    def __init__(
        self,
        viewport: PersistentViewport,
        budget_guard: BudgetGuard | None,
    ) -> None:
        self._viewport = viewport
        self._budget_guard = budget_guard

    def __getattr__(self, name: str):
        return getattr(self._viewport, name)

    def standard(self, name: str):
        self._reserve("view_standard")
        return self._viewport.standard(name)

    def orbit(self, *, yaw_degrees: float, pitch_degrees: float):
        self._reserve("view_orbit")
        return self._viewport.orbit(
            yaw_degrees=yaw_degrees, pitch_degrees=pitch_degrees
        )

    def zoom(self, factor: float):
        self._reserve("view_zoom")
        return self._viewport.zoom(factor)

    def render(self, *, marks=None):
        self._reserve("view_render")
        return self._viewport.render(marks=marks)

    def mark(self, handles):
        self._reserve("view_mark")
        return self._viewport.mark(handles)

    def _reserve(self, method: str) -> None:
        if self._budget_guard is not None:
            self._budget_guard.reserve_dispatch(method)


class _ProxyObject:
    def __init__(self, proxy: Any) -> None:
        self._proxy = proxy


class Case(_ProxyObject):
    @property
    def request(self) -> str:
        return self._proxy.request("case_request")

    @property
    def current(self):
        return self._proxy.request("case_current")

    def summary(self) -> dict[str, object]:
        return self._proxy.request("case_summary")

    @property
    def bodies(self):
        return self._proxy.request("geom_entities", "body")

    @property
    def faces(self):
        return self._proxy.request("geom_entities", "face")

    @property
    def edges(self):
        return self._proxy.request("geom_entities", "edge")


class Workspace(_ProxyObject):
    def help(self):
        """Return exact structured workbench signatures and value catalogs."""

        return self._proxy.request("workspace_help")

    @property
    def actions(self):
        """Machine-readable typed actions, parameters, and examples."""

        return self._proxy.request("workspace_actions")

    def try_code(self, source: str, label: str | None = None):
        """Run source defining my_cad_function(args) as a detached candidate."""

        return self._proxy.request("workspace_try_code", source, label=label)

    def try_action(self, name: str, **parameters: object):
        """Run a catalogued typed action as a detached candidate."""

        return self._proxy.request("workspace_try_action", name, **parameters)

    def review_trial(self, trial_id: str, *, view: str = "toprightiso"):
        """Render a validated trial without promoting it to a snapshot."""

        return self._proxy.request("workspace_review_trial", trial_id, view=view)

    def compare_trials(self, trial_ids: list[str], *, views: list[str]):
        """Render alternatives with identical cameras without ranking them."""

        return self._proxy.request(
            "workspace_compare_trials", trial_ids, views=views
        )

    def review_trial_atlas(self, trial_id: str):
        """Render all seven standard views for one detached trial."""

        return self._proxy.request("workspace_review_trial_atlas", trial_id)

    def compare_atlas(self, trial_ids: list[str]):
        """Render detached trials as seven-view atlases with matched framing."""

        return self._proxy.request("workspace_compare_atlas", trial_ids)

    def keep(self, trial_id: str):
        """Promote one validated detached trial to a new snapshot."""

        return self._proxy.request("workspace_keep", trial_id)

    def discard(self, trial_id: str):
        return self._proxy.request("workspace_discard", trial_id)

    def checkout(self, snapshot_id: str):
        return self._proxy.request("workspace_checkout", snapshot_id)

    def finish(self, snapshot_id: str | None = None):
        return self._proxy.request("workspace_finish", snapshot_id)

    @property
    def trials(self):
        return self._proxy.request("workspace_trials")

    @property
    def snapshots(self):
        return self._proxy.request("workspace_snapshots")


class LateCommitmentWorkspace(_ProxyObject):
    """Detached-trial workspace with no model-owned promotion or completion."""

    def help(self):
        return self._proxy.request("workspace_help")

    @property
    def actions(self):
        return self._proxy.request("workspace_actions")

    def try_code(self, source: str, label: str | None = None):
        return self._proxy.request("workspace_try_code", source, label=label)

    def try_action(self, name: str, **parameters: object):
        return self._proxy.request("workspace_try_action", name, **parameters)

    def review_trial(self, trial_id: str, *, view: str = "toprightiso"):
        return self._proxy.request("workspace_review_trial", trial_id, view=view)

    def compare_trials(self, trial_ids: list[str], *, views: list[str]):
        return self._proxy.request(
            "workspace_compare_trials", trial_ids, views=views
        )

    def review_trial_atlas(self, trial_id: str):
        return self._proxy.request("workspace_review_trial_atlas", trial_id)

    def compare_atlas(self, trial_ids: list[str]):
        return self._proxy.request("workspace_compare_atlas", trial_ids)

    def discard(self, trial_id: str):
        return self._proxy.request("workspace_discard", trial_id)

    def checkout(self, snapshot_id: str):
        return self._proxy.request("workspace_checkout", snapshot_id)

    @property
    def trials(self):
        return self._proxy.request("workspace_trials")

    @property
    def snapshots(self):
        return self._proxy.request("workspace_snapshots")


class View(_ProxyObject):
    def standard(self, name: str):
        return self._proxy.request("view_standard", name)

    def orbit(self, *, yaw_degrees: float, pitch_degrees: float):
        return self._proxy.request(
            "view_orbit", yaw_degrees=yaw_degrees, pitch_degrees=pitch_degrees
        )

    def zoom(self, factor: float):
        return self._proxy.request("view_zoom", factor)

    def render(self):
        return self._proxy.request("view_render")

    def mark(self, handles):
        return self._proxy.request("view_mark", tuple(handles))

    def atlas(
        self,
        snapshot_id: str | None = None,
        *,
        framing_snapshot_ids: list[str] | None = None,
    ):
        """Render a reusable seven-view Autodesk atlas for a snapshot."""

        return self._proxy.request(
            "view_atlas",
            snapshot_id,
            framing_snapshot_ids=framing_snapshot_ids,
        )


class Geometry(_ProxyObject):
    def entities(self, kind: str):
        return self._proxy.request("geom_entities", kind)

    def measure(self, handle):
        return self._proxy.request("geom_measure", handle)

    def geometry_type(self, handle):
        return self._proxy.request("geom_geometry_type", handle)

    def filter(self, handles, **predicates: object):
        return self._proxy.request("geom_filter", tuple(handles), **predicates)

    def adjacent(self, handle, *, kind: str):
        return self._proxy.request("geom_adjacent", handle, kind=kind)

    def boundary_edges(self, handle):
        return self._proxy.request("geom_boundary_edges", handle)

    def components(self):
        timeout = getattr(self._proxy, "operation_timeout_seconds", None)
        if timeout is None:
            return self._proxy.request("geom_components")
        return self._proxy.request(
            "geom_components", operation_timeout_seconds=timeout
        )

    def start_metadata(self):
        return self._proxy.request("geom_start_metadata")


class Pick(_ProxyObject):
    def __call__(self, render_id: str, *, x: float, y: float, mode: str):
        return self._proxy.request("pick", render_id, x=x, y=y, mode=mode)


class Selections(_ProxyObject):
    @property
    def current(self):
        return self._proxy.request("selections")

    def confirm(self, handle):
        return self._proxy.request("selection_confirm", handle)


class Grounding(_ProxyObject):
    def add(self, **fields: object):
        return self._proxy.request("grounding_add", **fields)

    def revise(self, clause_id: str, **changes: object):
        return self._proxy.request("grounding_revise", clause_id, **changes)

    @property
    def records(self):
        return self._proxy.request("grounding_records")


class Evidence(_ProxyObject):
    """Record semantic claims while the harness owns IDs and linkage."""

    def note(self, claim, artifacts, subject_ids, limitations=()):
        """Register a claim supported by existing artifact IDs."""

        return self._proxy.request(
            "evidence_note",
            claim,
            tuple(artifacts),
            tuple(subject_ids),
            tuple(limitations),
        )

    def compare(
        self,
        subject_id,
        candidate_ids,
        artifacts,
        preferred_candidate_id,
        rationale,
    ):
        """Register one evidence-backed comparison of material candidates."""

        return self._proxy.request(
            "evidence_compare",
            subject_id,
            tuple(candidate_ids),
            tuple(artifacts),
            preferred_candidate_id,
            rationale,
        )


class Intent(_ProxyObject):
    """Transactional access to the model-editable design-intent draft."""

    def current(self):
        return self._proxy.request("intent_current")

    def draft(self):
        return self._proxy.request("intent_draft")

    def validate_draft(self):
        return self._proxy.request("intent_validate_draft")

    def commit_draft(self):
        return self._proxy.request("intent_commit_draft")

    def reset_draft(self):
        return self._proxy.request("intent_reset_draft")


class Questions(_ProxyObject):
    """Read material questions and append solver resolution proposals."""

    def current(self):
        return self._proxy.request("questions_current")

    def open(self):
        return self._proxy.request("questions_open")

    def propose(
        self,
        question_id: str,
        *,
        claim: str,
        selected_alternative_id: str | None,
        rejected_alternative_ids,
        evidence_ids,
        source_id: str,
    ):
        return self._proxy.request(
            "questions_propose",
            question_id,
            claim=claim,
            selected_alternative_id=selected_alternative_id,
            rejected_alternative_ids=tuple(rejected_alternative_ids),
            evidence_ids=tuple(evidence_ids),
            source_id=source_id,
        )


def _atlas_reference(record: AtlasRecord) -> AtlasReference:
    return AtlasReference(
        evidence_id=record.evidence_id,
        source_kind=str(record.artifact["source_kind"]),
        source_id=str(record.artifact["source_id"]),
        atlas_path=record.atlas_path,
        views=tuple(str(item) for item in record.artifact["views"]),
        matched_framing=bool(record.artifact["matched_framing"]),
    )


def _nonempty_strings(
    values: tuple[str, ...], name: str, *, allow_empty: bool = True
) -> tuple[str, ...]:
    if not isinstance(values, tuple) or any(
        not isinstance(item, str) or not item for item in values
    ):
        raise WorkbenchFailure(
            "invalid_model_evidence", f"{name} must contain non-empty strings"
        )
    result = tuple(dict.fromkeys(values))
    if len(result) != len(values) or (not allow_empty and not result):
        raise WorkbenchFailure(
            "invalid_model_evidence", f"{name} is empty or contains duplicates"
        )
    return result


def _critic_sequence(evidence_id: str) -> int:
    if not evidence_id.startswith("cr-") or not evidence_id[3:].isdigit():
        raise WorkbenchFailure(
            "invalid_critic_record",
            "critic evidence ID does not use the registered sequence format",
            details={"evidence_id": evidence_id},
        )
    return int(evidence_id[3:])


def _scout_sequence(evidence_id: str) -> int:
    if not evidence_id.startswith("sc-") or not evidence_id[3:].isdigit():
        raise WorkbenchFailure(
            "invalid_scout_record",
            "scout evidence ID does not use the registered sequence format",
            details={"evidence_id": evidence_id},
        )
    return int(evidence_id[3:])
