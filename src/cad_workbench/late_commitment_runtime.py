"""Parent-owned late-commitment workflow, repair routing, and promotion."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Protocol

from .context import WorkbenchService
from .best_effort_submission import select_best_valid_candidate
from .contracts import WorkbenchFailure
from .edit_decision import DecisionClause, EditDecision
from .late_commitment_contracts import (
    PortfolioRecord,
    ProvisionalHypothesis,
    SelectedCandidateRecord,
    VerificationReview,
    WorkflowState,
    canonical_digest,
)
from .late_commitment_store import LateCommitmentArtifactStore
from .portfolio_selection_review import SelectionReviewResult
from .shape_backend import inspect_step
from .trial_verification_review import VerificationReviewResult


class SelectionRunner(Protocol):
    def run(self, portfolio_id: str) -> SelectionReviewResult: ...


class VerificationRunner(Protocol):
    def run(
        self,
        selection_id: str,
        *,
        repair_trial_id: str | None = None,
        inherited_selection_id: str | None = None,
    ) -> VerificationReviewResult: ...


@dataclass(frozen=True, slots=True)
class PromotionResult:
    verification_id: str
    selection_id: str
    trial_id: str
    snapshot_id: str
    decision_revision_id: str
    final_step_path: str
    final_stl_path: str
    final_settings_path: str
    final_workbench_path: str
    final_views: Mapping[str, str]
    transaction_id: str

    def to_data(self) -> dict[str, object]:
        return {
            "status": "SUCCEEDED",
            "verification_id": self.verification_id,
            "selection_id": self.selection_id,
            "trial_id": self.trial_id,
            "snapshot_id": self.snapshot_id,
            "decision_revision_id": self.decision_revision_id,
            "final_step_path": self.final_step_path,
            "final_stl_path": self.final_stl_path,
            "final_settings_path": self.final_settings_path,
            "final_workbench_path": self.final_workbench_path,
            "final_views": dict(self.final_views),
            "transaction_id": self.transaction_id,
        }


class _PromotionJournal:
    def __init__(self, root: Path) -> None:
        parent = root / "semantic/promotion/transactions"
        parent.mkdir(parents=True, exist_ok=True)
        existing = [
            int(path.name.split("-")[-1])
            for path in parent.glob("pt-[0-9][0-9][0-9][0-9][0-9][0-9]")
            if path.is_dir()
        ]
        self.transaction_id = f"pt-{(max(existing) + 1 if existing else 0):06d}"
        self.root = parent / self.transaction_id
        self.root.mkdir()
        self.sequence = 0

    def append(self, stage: str, **details: object) -> Path:
        event = {
            "transaction_id": self.transaction_id,
            "sequence": self.sequence,
            "stage": stage,
            "details": details,
        }
        payload = (
            json.dumps(event, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        path = self.root / f"pe-{self.sequence:06d}-{stage.lower()}.json"
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        self.sequence += 1
        return path


class LateCommitmentRuntime:
    def __init__(
        self,
        service: WorkbenchService,
        store: LateCommitmentArtifactStore,
        selection_runner: SelectionRunner,
        verification_runner: VerificationRunner,
        *,
        expansion_enabled: bool = False,
        failure_injector: Callable[[str], None] | None = None,
    ) -> None:
        if service.architecture_profile != "late_commitment_portfolio_v2":
            raise ValueError("late-commitment runtime requires its architecture profile")
        self.service = service
        self.store = store
        self.selection_runner = selection_runner
        self.verification_runner = verification_runner
        self.expansion_enabled = bool(expansion_enabled)
        self.failure_injector = failure_injector

    def submit_portfolio(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        self._ensure_constructing()
        state = self.store.load_current()
        is_expansion = state.state is WorkflowState.SELECTION_REVIEW
        expected_keys = {
            "request_facts_id",
            "entries",
            "preferred_trial_id",
            "expansion_of",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected_keys:
            raise ValueError("portfolio submission does not match the closed schema")
        entries_payload = payload["entries"]
        if not isinstance(entries_payload, list) or not entries_payload:
            raise ValueError("portfolio entries must be a non-empty array")
        facts_id = payload["request_facts_id"]
        if not isinstance(facts_id, str):
            raise ValueError("request_facts_id must be text")
        facts = self.store.read_request_facts(facts_id)
        facts_sha256 = canonical_digest(facts.to_data())
        entries = [
            self._authoritative_entry(item, facts_sha256)
            for item in entries_payload
        ]
        preferred = payload["preferred_trial_id"]
        if not isinstance(preferred, str):
            raise ValueError("preferred_trial_id must be text")
        expansion_of = payload["expansion_of"]
        if expansion_of is not None and not isinstance(expansion_of, str):
            raise ValueError("expansion_of must be text or null")

        if is_expansion:
            if not self.expansion_enabled:
                raise WorkbenchFailure(
                    "portfolio_expansion_disabled",
                    "the research profile does not permit portfolio expansion",
                )
            parent_id = self._latest_artifact_id("pf-")
            if expansion_of != parent_id:
                raise ValueError("expansion must cite the latest reviewed portfolio")
            parent = self.store.read_portfolio(parent_id)
            if parent.request_facts_id != facts_id:
                raise ValueError("expansion request facts differ from its parent")
            parent_entries = [
                item.to_data()
                for item in self.store.resolved_portfolio_entries(parent_id)
            ]
            parent_by_trial = {item["trial_id"]: item for item in parent_entries}
            for item in entries:
                inherited = parent_by_trial.get(item["trial_id"])
                if inherited is not None and any(
                    item[field] != inherited[field]
                    for field in (
                        "hypothesis_id",
                        "candidate_sha256",
                        "validation_sha256",
                    )
                ):
                    raise ValueError("expanded portfolio changes a parent entry")
            new_entries = [
                item for item in entries if item["trial_id"] not in parent_by_trial
            ]
            retained_parent_entries = parent_entries
            if len(parent_entries) == 2:
                retained_parent_entries = [
                    item
                    for item in parent_entries
                    if item["trial_id"] == parent.engineer_preferred_trial_id
                ]
                if len(retained_parent_entries) != 1:
                    raise ValueError("full parent portfolio has no unique preferred incumbent")
            combined = [*retained_parent_entries, *new_entries]
            if len(combined) > 2:
                raise WorkbenchFailure(
                    "portfolio_candidate_limit",
                    "expanded portfolio exceeds two semantic candidates",
                )
            if len(new_entries) != 1:
                raise ValueError("expansion must add exactly one new trial")
            if preferred not in {item["trial_id"] for item in new_entries}:
                raise ValueError("expanded preference must name the new trial")
            expansion_entries = (
                combined if len(parent_entries) == 2 else new_entries
            )
            portfolio = self.store.create_portfolio(
                expansion_entries,
                facts_id,
                base_snapshot_id=parent.base_snapshot_id,
                preferred_trial_id=preferred,
                expansion_of=parent_id,
            )
            self.store.transition(
                WorkflowState.SELECTION_REVIEW,
                WorkflowState.EXPANSION_SUBMITTED,
                (portfolio.portfolio_id, parent_id),
            )
            self.store.transition(
                WorkflowState.EXPANSION_SUBMITTED,
                WorkflowState.SELECTION_REVIEW,
                (portfolio.portfolio_id,),
            )
        else:
            if state.state is not WorkflowState.CONSTRUCTING:
                raise ValueError("initial portfolio requires CONSTRUCTING state")
            if expansion_of is not None:
                raise ValueError("initial portfolio cannot cite expansion_of")
            portfolio = self.store.create_portfolio(
                entries,
                facts_id,
                base_snapshot_id=self.service.controller.current.snapshot_id,
                preferred_trial_id=preferred,
            )
            self.store.transition(
                WorkflowState.CONSTRUCTING,
                WorkflowState.PORTFOLIO_SUBMITTED,
                (portfolio.portfolio_id,),
            )
            self.store.transition(
                WorkflowState.PORTFOLIO_SUBMITTED,
                WorkflowState.SELECTION_REVIEW,
                (portfolio.portfolio_id,),
            )
        return self._review_portfolio(portfolio)

    def submit_repair(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        if not isinstance(payload, Mapping) or set(payload) != {
            "trial_id",
            "hypothesis_id",
        }:
            raise ValueError("repair submission does not match the closed schema")
        state = self.store.load_current()
        if state.state is not WorkflowState.VERIFICATION_REVIEW:
            raise ValueError("repair requires VERIFICATION_REVIEW state")
        selection_id = self._latest_artifact_id("sc-")
        selection = self.store.read_selection(selection_id)
        if not self.store.open_issues_for_selection(selection_id):
            raise ValueError("repair requires open Reviewer issues")
        trial_id = payload["trial_id"]
        hypothesis_id = payload["hypothesis_id"]
        if not isinstance(trial_id, str) or not isinstance(hypothesis_id, str):
            raise ValueError("repair trial and hypothesis IDs must be text")
        trial = self.service.controller.trial_executor.trial(trial_id)
        hypothesis = self.store.read_hypothesis(hypothesis_id)
        portfolio = self.store.read_portfolio(selection.portfolio_id)
        if hypothesis.request_facts_id != portfolio.request_facts_id:
            raise ValueError("repair hypothesis uses different request facts")
        if (
            not trial.is_keepable
            or trial.candidate_sha256 is None
            or trial.validation is None
            or trial.base_snapshot_id != portfolio.base_snapshot_id
        ):
            raise ValueError("repair trial is not a valid branch of the selected base")
        previous_verifications = self.store.verifications_for_selection(selection_id)
        if (
            previous_verifications
            and trial.candidate_sha256
            == previous_verifications[-1].candidate_sha256
        ):
            raise ValueError("repair must change the candidate geometry hash")
        facts = self.store.read_request_facts(portfolio.request_facts_id)
        facts_sha256 = canonical_digest(facts.to_data())
        binding = self.service.operation_receipts.ensure_trial_context_binding(
            trial_id, facts_sha256, trial.candidate_sha256
        )
        self.store.transition(
            WorkflowState.VERIFICATION_REVIEW,
            WorkflowState.REPAIR_SUBMITTED,
            (trial_id, hypothesis_id),
        )
        if hypothesis.semantic_signature == selection.semantic_signature:
            self.store.transition(
                WorkflowState.REPAIR_SUBMITTED,
                WorkflowState.VERIFICATION_REVIEW,
                (trial_id, hypothesis_id),
            )
            verification = self.verification_runner.run(
                selection_id, repair_trial_id=trial_id
            )
            return self._process_verification(verification)

        self.store.transition(
            WorkflowState.REPAIR_SUBMITTED,
            WorkflowState.RESELECTION_REQUIRED,
            (trial_id, hypothesis_id),
        )
        self.store.transition(
            WorkflowState.RESELECTION_REQUIRED,
            WorkflowState.SELECTION_REVIEW,
            (trial_id, hypothesis_id),
        )
        new_portfolio = self.store.create_portfolio(
            [
                {
                    "hypothesis_id": hypothesis_id,
                    "trial_id": trial_id,
                    "candidate_sha256": trial.candidate_sha256,
                    "validation_sha256": canonical_digest(trial.validation.to_data()),
                    "receipt_binding_id": (
                        None if binding is None else binding["binding_id"]
                    ),
                    "evidence_ids": sorted(
                        {
                            *hypothesis.evidence_ids,
                            *next(
                                entry.evidence_ids
                                for entry in portfolio.entries
                                if entry.trial_id == selection.trial_id
                            ),
                        }
                    ),
                }
            ],
            facts.facts_id,
            base_snapshot_id=portfolio.base_snapshot_id,
            preferred_trial_id=trial_id,
        )
        result = self.selection_runner.run(new_portfolio.portfolio_id)
        if (
            result.protocol.status != "VALIDATED"
            or result.review is None
            or result.review.disposition != "SELECT"
            or result.selected is None
        ):
            return self._fail(
                "SEMANTIC_RESELECTION_FAILED",
                tuple(result.protocol.response_ids),
            )
        self.store.transition(
            WorkflowState.SELECTION_REVIEW,
            WorkflowState.SELECTED,
            (result.selected.selection_id, result.review.review_id),
        )
        self.store.transition(
            WorkflowState.SELECTED,
            WorkflowState.VERIFICATION_REVIEW,
            (result.selected.selection_id,),
        )
        verification = self.verification_runner.run(
            result.selected.selection_id,
            inherited_selection_id=selection_id,
        )
        return self._process_verification(verification)

    def promote_verified(self, verification_id: str) -> Mapping[str, object]:
        state = self.store.load_current()
        if state.state is not WorkflowState.VERIFIED:
            raise WorkbenchFailure(
                "verification_required", "promotion requires VERIFIED workflow state"
            )
        verification = self.store.read_verification(verification_id)
        if verification.disposition != "ACCEPT":
            raise WorkbenchFailure(
                "verification_required", "only an ACCEPT verification can promote"
            )
        selection = self.store.read_selection(verification.selection_id)
        trial = self.service.controller.trial_executor.trial(verification.trial_id)
        journal = _PromotionJournal(self.service.controller.store.root)
        final_result = None
        try:
            journal.append(
                "PREPARING",
                verification_id=verification_id,
                selection_id=selection.selection_id,
                trial_id=verification.trial_id,
            )
            self.store.transition(
                WorkflowState.VERIFIED,
                WorkflowState.PROMOTING,
                (verification_id, journal.transaction_id),
            )
            if trial.candidate_step is None or trial.candidate_sha256 is None:
                raise WorkbenchFailure(
                    "trial_integrity_error", "verified trial has no immutable STEP"
                )
            trial_sha256 = hashlib.sha256(trial.candidate_step.read_bytes()).hexdigest()
            if (
                trial_sha256 != trial.candidate_sha256
                or trial_sha256 != verification.candidate_sha256
            ):
                raise WorkbenchFailure(
                    "trial_integrity_error", "verified trial bytes changed before promotion"
                )
            journal.append("TRIAL_HASH_VERIFIED", candidate_sha256=trial_sha256)
            self._inject("after_trial_hash_verification")

            accepted = self.service.controller.keep(verification.trial_id)
            accepted_sha256 = hashlib.sha256(accepted.step_path.read_bytes()).hexdigest()
            if accepted_sha256 != trial_sha256:
                raise WorkbenchFailure(
                    "promotion_identity_mismatch",
                    "promoted snapshot bytes differ from the verified trial",
                )
            journal.append("SNAPSHOT_KEPT", snapshot_id=accepted.snapshot_id)
            self._inject("after_snapshot_keep")

            trial_binding = self.service.operation_receipts.binding_for_trial(
                verification.trial_id
            )
            self.service.operation_receipts.bind_candidate(
                verification.trial_id,
                accepted.snapshot_id,
                trial_binding_id=(
                    None if trial_binding is None else str(trial_binding["binding_id"])
                ),
            )
            journal.append(
                "RECEIPT_REBOUND",
                trial_binding_id=(
                    None if trial_binding is None else trial_binding["binding_id"]
                ),
            )
            self._inject("after_receipt_rebinding")

            decision = self._derive_decision(
                selection, verification, accepted.snapshot_id
            )
            revision = self.service.edit_decisions.register(
                decision, source=f"late_commitment:{verification_id}"
            )
            journal.append(
                "DECISION_DERIVED", decision_revision_id=revision.revision_id
            )
            self._inject("after_decision_derivation")

            _, reimport_validation = inspect_step(accepted.step_path)
            if not self.service.controller.store.is_structurally_acceptable(
                reimport_validation
            ):
                raise WorkbenchFailure(
                    "candidate_structural_failure",
                    "promoted snapshot failed structural re-import",
                )
            journal.append("STRUCTURE_REIMPORTED")
            self._inject("after_structural_reimport")

            semantic_resolution = {
                "outcome": "VERIFIED",
                "selection_id": selection.selection_id,
                "selection_sha256": canonical_digest(selection.to_data()),
                "verification_id": verification.verification_id,
                "verification_sha256": canonical_digest(verification.to_data()),
                "candidate_sha256": trial_sha256,
                "selected_operation": selection.semantic_signature.operation,
                "unresolved_obligation_ids": [],
            }
            final_result = self.service.controller.finalizer.finalize(
                accepted, semantic_resolution=semantic_resolution
            )
            journal.append(
                "FINAL_PACKET_MATERIALIZED",
                workbench_path=str(final_result.workbench_path),
            )
            self._inject("after_final_packet_materialization")
            self._inject("before_terminal_write")
            self.store.transition(
                WorkflowState.PROMOTING,
                WorkflowState.SUCCEEDED,
                (
                    verification_id,
                    revision.revision_id,
                    accepted.snapshot_id,
                    journal.transaction_id,
                ),
            )
            self.service.controller._finished_snapshot_id = accepted.snapshot_id
            journal.append("SUCCEEDED", snapshot_id=accepted.snapshot_id)
            return PromotionResult(
                verification_id,
                selection.selection_id,
                verification.trial_id,
                accepted.snapshot_id,
                revision.revision_id,
                str(final_result.step_path),
                str(final_result.stl_path),
                str(final_result.settings_path),
                str(final_result.workbench_path),
                {name: str(path) for name, path in final_result.views.items()},
                journal.transaction_id,
            ).to_data()
        except KeyboardInterrupt:
            raise
        except BaseException as error:
            if final_result is not None:
                try:
                    self.service.controller.finalizer.rollback(final_result)
                except BaseException as rollback_error:
                    journal.append(
                        "ROLLBACK_FAILED",
                        error=f"{type(rollback_error).__name__}: {rollback_error}",
                    )
            journal.append("FAILED", error=f"{type(error).__name__}: {error}")
            current = self.store.load_current().state
            if current is WorkflowState.PROMOTING:
                self.store.transition(
                    WorkflowState.PROMOTING,
                    WorkflowState.FAILED,
                    (journal.transaction_id,),
                )
            raise WorkbenchFailure(
                "late_commitment_promotion_failed",
                "verified promotion failed without reporting success",
                details={
                    "transaction_id": journal.transaction_id,
                    "cause": f"{type(error).__name__}: {error}",
                },
            ) from error

    def promote_best_effort(self, strict_reason: str) -> Mapping[str, object] | None:
        """Materialize the best eligible modification without claiming verification."""

        candidate = select_best_valid_candidate(self.service, self.store)
        if candidate is None:
            return None
        trial = self.service.controller.trial_executor.trial(candidate.trial_id)
        assert trial.candidate_step is not None
        accepted = self.service.controller.store.accept_step(
            trial.candidate_step,
            parent_snapshot_id=trial.base_snapshot_id,
            producer_trial_id=trial.trial_id,
        )
        resolution = {
            "outcome": "BEST_EFFORT",
            "strict_outcome": strict_reason,
            "submission_outcome": "BEST_EFFORT",
            "selection_source": candidate.source,
            "selection_id": candidate.selection_id,
            "trial_id": candidate.trial_id,
            "candidate_sha256": candidate.candidate_sha256,
            "unresolved_obligation_ids": [
                issue.issue_id
                for path in sorted((self.store.root / "issues").glob("iss-*.json"))
                for issue in (self.store.read_issue(path.stem),)
            ],
        }
        try:
            final_result = self.service.controller.finalizer.finalize(
                accepted,
                semantic_resolution=resolution,
                require_views=False,
            )
            record_path = self.store.root / "submission/best_effort.json"
            record_path.parent.mkdir(parents=True, exist_ok=True)
            with record_path.open("x", encoding="utf-8") as stream:
                json.dump(resolution, stream, indent=2, sort_keys=True)
                stream.write("\n")
        except BaseException:
            try:
                if "final_result" in locals():
                    self.service.controller.finalizer.rollback(final_result)
            finally:
                raise
        self.service.controller._finished_snapshot_id = accepted.snapshot_id
        return {
            "settings": str(final_result.settings_path),
            "workbench": str(final_result.workbench_path),
            "step": str(final_result.step_path),
            "stl": str(final_result.stl_path),
            "views": {name: str(path) for name, path in final_result.views.items()},
            "snapshot_id": accepted.snapshot_id,
            "trial_id": candidate.trial_id,
            "strict_outcome": strict_reason,
            "submission_outcome": "BEST_EFFORT",
        }

    def _review_portfolio(self, portfolio: PortfolioRecord) -> Mapping[str, object]:
        result = self.selection_runner.run(portfolio.portfolio_id)
        if result.protocol.status != "VALIDATED" or result.review is None:
            return self._fail(
                result.protocol.limitation_code or "REVIEW_PROTOCOL_UNAVAILABLE",
                tuple(result.protocol.response_ids),
            )
        if result.review.disposition == "PORTFOLIO_INCOMPLETE":
            if self.expansion_enabled:
                return {
                    "status": "EXPANSION_REQUIRED",
                    "portfolio_id": portfolio.portfolio_id,
                    "required_alternative": result.review.required_alternative,
                }
            return self._fail(
                "PORTFOLIO_INCOMPLETE",
                (result.review.review_id, portfolio.portfolio_id),
            )
        if result.review.disposition == "REJECT_ALL" or result.selected is None:
            return self._fail(
                "PORTFOLIO_REJECTED",
                (result.review.review_id, portfolio.portfolio_id),
            )
        self.store.transition(
            WorkflowState.SELECTION_REVIEW,
            WorkflowState.SELECTED,
            (result.selected.selection_id, result.review.review_id),
        )
        self.store.transition(
            WorkflowState.SELECTED,
            WorkflowState.VERIFICATION_REVIEW,
            (result.selected.selection_id,),
        )
        verification = self.verification_runner.run(result.selected.selection_id)
        return self._process_verification(verification)

    def _process_verification(
        self, result: VerificationReviewResult
    ) -> Mapping[str, object]:
        if result.protocol.status != "VALIDATED" or result.review is None:
            return self._fail(
                result.protocol.limitation_code or "REVIEW_PROTOCOL_UNAVAILABLE",
                tuple(result.protocol.response_ids),
            )
        if result.review.disposition == "REJECT":
            return self._fail(
                "VERIFICATION_REJECTED", (result.review.verification_id,)
            )
        if result.review.disposition == "REPAIR":
            state = self.store.load_current()
            if state.repair_count >= self.store.repair_limit:
                return self._fail(
                    "REPAIR_BUDGET_EXHAUSTED",
                    (
                        result.review.verification_id,
                        *result.review.blocking_issue_ids,
                    ),
                )
            issues = tuple(
                self.store.read_issue(issue_id)
                for issue_id in result.review.blocking_issue_ids
            )
            return {
                "status": "REPAIR_REQUIRED",
                "selection_id": result.review.selection_id,
                "verification_id": result.review.verification_id,
                "issue_ids": list(result.review.blocking_issue_ids),
                "issues": [issue.to_data() for issue in issues],
                "repair_remaining": self.store.repair_limit - state.repair_count,
            }
        self.store.transition(
            WorkflowState.VERIFICATION_REVIEW,
            WorkflowState.VERIFIED,
            (result.review.verification_id,),
        )
        return self.promote_verified(result.review.verification_id)

    def _authoritative_entry(
        self, payload: object, facts_sha256: str
    ) -> dict[str, object]:
        if not isinstance(payload, Mapping) or set(payload) != {
            "hypothesis_id",
            "trial_id",
            "evidence_ids",
        }:
            raise ValueError("portfolio entry exposes parent-owned fields")
        hypothesis_id = payload["hypothesis_id"]
        trial_id = payload["trial_id"]
        evidence_ids = payload["evidence_ids"]
        if (
            not isinstance(hypothesis_id, str)
            or not isinstance(trial_id, str)
            or not isinstance(evidence_ids, list)
            or any(not isinstance(item, str) for item in evidence_ids)
        ):
            raise ValueError("portfolio entry fields are invalid")
        hypothesis = self.store.read_hypothesis(hypothesis_id)
        if hypothesis.request_facts_sha256 != facts_sha256:
            raise ValueError("portfolio hypothesis has stale request facts")
        trial = self.service.controller.trial_executor.trial(trial_id)
        if (
            not trial.is_keepable
            or trial.candidate_sha256 is None
            or trial.validation is None
        ):
            raise ValueError("portfolio trial is not validated")
        binding = self.service.operation_receipts.ensure_trial_context_binding(
            trial_id, facts_sha256, trial.candidate_sha256
        )
        return {
            "hypothesis_id": hypothesis_id,
            "trial_id": trial_id,
            "candidate_sha256": trial.candidate_sha256,
            "validation_sha256": canonical_digest(trial.validation.to_data()),
            "receipt_binding_id": None if binding is None else binding["binding_id"],
            "evidence_ids": evidence_ids,
        }

    def _derive_decision(
        self,
        selection: SelectedCandidateRecord,
        verification: VerificationReview,
        snapshot_id: str,
    ) -> EditDecision:
        portfolio = self.store.read_portfolio(selection.portfolio_id)
        facts = self.store.read_request_facts(portfolio.request_facts_id)
        selection_review = self.store.read_selection_review(
            selection.selection_review_id
        )
        parameters = tuple(
            f"{item.name}={item.value:g} {item.unit}" for item in facts.dimensions
        )
        return EditDecision(
            task_id=self.service.controller.store.task.task_id,
            source_clauses=tuple(
                DecisionClause(
                    clause_id=f"clause-{index:03d}",
                    text=clause,
                    materiality="GEOMETRY_CHANGING",
                    explicit=True,
                )
                for index, clause in enumerate(facts.literal_clauses)
            ),
            target=selection.semantic_signature.target,
            operation=selection.semantic_signature.operation,
            parameters=parameters,
            placement=selection.semantic_signature.placement,
            orientation=selection.semantic_signature.orientation,
            extent=selection.semantic_signature.extent,
            feature_count=selection.semantic_signature.count,
            preservation=facts.preservation_clauses,
            material_choices=(),
            evidence_ids=(
                portfolio.base_snapshot_id,
                selection_review.review_id,
                verification.verification_id,
            ),
            limitations=facts.unresolved_wording,
            candidate_snapshot_id=snapshot_id,
            candidate_evidence_ids=(snapshot_id,),
            selection_review_id=selection_review.review_id,
            verification_review_id=verification.verification_id,
            selected_trial_sha256=verification.candidate_sha256,
        )

    def _ensure_constructing(self) -> None:
        state = self.store.load_current().state
        if state is WorkflowState.CREATED:
            self.store.transition(
                WorkflowState.CREATED,
                WorkflowState.CONTEXT_READY,
                (),
            )
            state = WorkflowState.CONTEXT_READY
        if state is WorkflowState.CONTEXT_READY:
            self.store.transition(
                WorkflowState.CONTEXT_READY,
                WorkflowState.CONSTRUCTING,
                (),
            )

    def _latest_artifact_id(self, prefix: str) -> str:
        matches = [
            value
            for value in self.store.load_current().artifact_ids
            if value.startswith(prefix)
        ]
        if not matches:
            raise ValueError(f"workflow has no {prefix} artifact")
        return matches[-1]

    def _fail(
        self, reason: str, artifact_ids: tuple[str, ...]
    ) -> Mapping[str, object]:
        current = self.store.load_current().state
        if current is not WorkflowState.FAILED:
            self.store.transition(current, WorkflowState.FAILED, artifact_ids)
        return {"status": "FAILED", "reason": reason}

    def _inject(self, stage: str) -> None:
        if self.failure_injector is not None:
            self.failure_injector(stage)
