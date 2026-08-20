from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cadquery as cq

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.late_commitment_contracts import WorkflowState, canonical_digest
from src.cad_workbench.late_commitment_runtime import LateCommitmentRuntime
from src.cad_workbench.late_commitment_store import LateCommitmentArtifactStore
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from src.cad_workbench.portfolio_selection_review import (
    PortfolioSelectionReviewSession,
)
from src.cad_workbench.run_ledger import RunLedger
from src.cad_workbench.trial_verification_review import (
    ALL_VERIFICATION_CHECKS,
    TrialVerificationReviewSession,
    compile_required_checks,
)
from tests.cad_workbench.render_fakes import install_fast_rendering


def _response(response_id: str, payload: dict[str, object]):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text=json.dumps(payload),
        output=[],
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=30,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )


class _Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create_response(self, **kwargs):
        self.requests.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected Reviewer request")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _selection_payload(
    disposition: str = "SELECT", *, slot: str = "A"
) -> dict[str, object]:
    selected = slot if disposition == "SELECT" else None
    missing = (
        "Build the same feature on the opposite side."
        if disposition == "PORTFOLIO_INCOMPLETE"
        else None
    )
    return {
        "disposition": disposition,
        "summary": "The disposition follows the literal request and model evidence.",
        "request_reading": "Translate the sole box 2 mm toward negative X.",
        "uncertainty_dimensions": [],
        "strongest_missing_interpretation": missing,
        "strongest_missing_interpretation_material": (
            disposition == "PORTFOLIO_INCOMPLETE"
        ),
        "selected_slot": selected,
        "required_alternative": missing,
        "blocking_issues": [] if disposition != "REJECT_ALL" else ["No usable trial."],
    }


class LateCommitmentRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        install_fast_rendering(self)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        self.task = TaskSpec(
            "runtime-task",
            "Move one box 2 mm left and preserve its volume.",
            "edit",
            "box.step",
            start,
        )
        self.controller = WorkbenchController.start(
            self.task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service = WorkbenchService(
            self.controller,
            viewport_size=(64, 64),
            run_mode="strict",
            architecture_profile="late_commitment_portfolio_v2",
        )
        self.addCleanup(self.service.close)
        self.store = LateCommitmentArtifactStore(
            self.controller.store.root, repair_limit=3
        )
        self.facts = self.store.create_request_facts(
            {
                "request_id": self.task.task_id,
                "request_sha256": hashlib.sha256(
                    self.task.request_text.encode()
                ).hexdigest(),
                "literal_clauses": [self.task.request_text],
                "dimensions": [
                    {
                        "name": "translation_distance",
                        "value": 2.0,
                        "unit": "mm",
                        "clause": self.task.request_text,
                    }
                ],
                "feature_counts": [1],
                "preservation_clauses": ["preserve its volume"],
                "named_operations": ["move"],
                "explicit_relationships": ["left"],
                "unresolved_wording": [],
            }
        )
        facts_sha = canonical_digest(self.facts.to_data())
        self.hypothesis = self.store.create_hypothesis(
            {
                "request_facts_id": self.facts.facts_id,
                "request_facts_sha256": facts_sha,
                "interpretation": "Translate the only body toward negative X.",
                "semantic_signature": {
                    "target": "only box body",
                    "operation": "TRANSFORM",
                    "placement": "2 mm toward negative X",
                    "orientation": "negative X",
                    "extent": "whole body",
                    "count": 1,
                },
                "confidence": "HIGH",
                "decision_materiality": "GEOMETRY_CHANGING",
                "evidence_ids": [],
                "contrasts": [],
            }
        )
        self.trial = self.service._try_action(
            "translate", vector_mm=(-2.0, 0.0, 0.0)
        )
        self.config = OpenAIOrchestratorConfig.live_one_case(
            model="gpt-5.6-sol",
            architecture_profile="late_commitment_portfolio_v2",
        )
        self.ledger = RunLedger.initialize(
            self.controller.store.root,
            task_id=self.task.task_id,
            config=self.config,
        )

    def _verification_payload(
        self,
        disposition: str = "ACCEPT",
        *,
        blocking_issues: list[dict[str, object]] | None = None,
        inherited: list[dict[str, str]] | None = None,
    ) -> dict[str, object]:
        required = compile_required_checks(
            self.facts, self.hypothesis.semantic_signature
        )
        checks = {
            name: "PASS" if name in required else "NOT_APPLICABLE"
            for name in sorted(ALL_VERIFICATION_CHECKS)
        }
        raw_issues = blocking_issues or (
            [{"check_name": "dimensions"}] if disposition != "ACCEPT" else []
        )
        if disposition != "ACCEPT":
            for issue in raw_issues:
                checks[issue["check_name"]] = "FAIL"
        normalized_issues = []
        for issue in raw_issues:
            normalized_issues.append(
                {
                    "check_name": issue["check_name"],
                    "summary": issue.get("summary", "The check failed."),
                    "evidence_ids": issue.get("evidence_ids", []),
                    "required_value": issue.get("required_value"),
                    "observed_value": issue.get("observed_value"),
                    "closure_criterion": issue.get(
                        "closure_criterion", "The check must pass."
                    ),
                }
            )
        return {
            "disposition": disposition,
            "summary": "The exact immutable trial was checked against every requirement.",
            "check_results": checks,
            "blocking_issues": normalized_issues,
            "inherited_issue_dispositions": inherited or [],
        }

    def _runtime(
        self,
        selection_responses,
        verification_responses,
        *,
        expansion_enabled: bool = False,
        failure_injector=None,
    ) -> LateCommitmentRuntime:
        selection_transport = _Transport(selection_responses)
        verification_transport = _Transport(verification_responses)
        selection = PortfolioSelectionReviewSession(
            self.service,
            self.store,
            self.config,
            self.ledger,
            selection_transport,
            shuffle=lambda _items: None,
        )
        verification = TrialVerificationReviewSession(
            self.service,
            self.store,
            self.config,
            self.ledger,
            verification_transport,
        )
        return LateCommitmentRuntime(
            self.service,
            self.store,
            selection,
            verification,
            expansion_enabled=expansion_enabled,
            failure_injector=failure_injector,
        )

    def test_repair_required_returns_actionable_issue_records(self) -> None:
        runtime = self._runtime(
            [_response("rs-accept", _selection_payload())],
            [
                _response(
                    "rv-repair",
                    self._verification_payload(
                        "REPAIR",
                        blocking_issues=[
                            {
                                "check_name": "dimensions",
                                "summary": "Observed 510 mm; required 520 mm.",
                                "evidence_ids": ["measurement-1"],
                                "required_value": "520 mm",
                                "observed_value": "510 mm",
                                "closure_criterion": "Opening height measures 520 mm.",
                            }
                        ],
                    ),
                )
            ],
        )

        result = runtime.submit_portfolio(self._portfolio_payload())

        self.assertEqual(result["status"], "REPAIR_REQUIRED")
        self.assertEqual(result["repair_remaining"], 3)
        self.assertEqual(
            result["issues"][0]["closure_criterion"],
            "Opening height measures 520 mm.",
        )
        self.assertEqual(result["issues"][0]["evidence_ids"], ["measurement-1"])

    def _portfolio_payload(self) -> dict[str, object]:
        return {
            "request_facts_id": self.facts.facts_id,
            "entries": [
                {
                    "hypothesis_id": self.hypothesis.hypothesis_id,
                    "trial_id": self.trial.trial_id,
                    "evidence_ids": [],
                }
            ],
            "preferred_trial_id": self.trial.trial_id,
            "expansion_of": None,
        }

    def _new_hypothesis_and_trial(
        self, *, vector_x: float, placement: str
    ):
        hypothesis = self.store.create_hypothesis(
            {
                "request_facts_id": self.facts.facts_id,
                "request_facts_sha256": canonical_digest(self.facts.to_data()),
                "interpretation": f"Translate the only body using {placement}.",
                "semantic_signature": {
                    "target": "only box body",
                    "operation": "TRANSFORM",
                    "placement": placement,
                    "orientation": "negative X" if vector_x < 0 else "positive X",
                    "extent": "whole body",
                    "count": 1,
                },
                "confidence": "HIGH",
                "decision_materiality": "GEOMETRY_CHANGING",
                "evidence_ids": [],
                "contrasts": [],
            }
        )
        trial = self.service._try_action(
            "translate", vector_mm=(vector_x, 0.0, 0.0)
        )
        return hypothesis, trial

    def test_clear_selection_and_accept_promotes_exact_trial_atomically(self) -> None:
        runtime = self._runtime(
            [_response("rs-accept", _selection_payload())],
            [_response("rv-accept", self._verification_payload())],
        )

        result = runtime.submit_portfolio(self._portfolio_payload())

        self.assertEqual(self.store.load_current().state, WorkflowState.SUCCEEDED)
        self.assertEqual(result["trial_id"], self.trial.trial_id)
        self.assertEqual(len(self.controller.snapshots), 2)
        snapshot = self.controller.snapshots[-1]
        self.assertEqual(
            hashlib.sha256(snapshot.step_path.read_bytes()).hexdigest(),
            self.trial.candidate_sha256,
        )
        self.assertTrue(Path(result["final_step_path"]).is_file())
        self.assertTrue(Path(result["final_workbench_path"]).is_file())
        decision = self.service.edit_decisions.read()
        self.assertEqual(decision.selected_trial_sha256, self.trial.candidate_sha256)
        self.assertIsNotNone(decision.selection_review_id)
        self.assertIsNotNone(decision.verification_review_id)
        self.assertIsNotNone(
            self.service.operation_receipt_for_candidate(snapshot.snapshot_id)
        )

    def test_worker_cannot_promote_or_finalize_late_commitment_trial(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "promotion_parent_owned"):
            self.service.keep_trial(self.trial.trial_id)
        with self.assertRaisesRegex(WorkbenchFailure, "finalization_parent_owned"):
            self.service._worker_finish()
        self.assertEqual(len(self.controller.snapshots), 1)

    def test_incomplete_portfolio_fails_closed_when_expansion_is_disabled(self) -> None:
        runtime = self._runtime(
            [_response("rs-incomplete", _selection_payload("PORTFOLIO_INCOMPLETE"))],
            [],
        )

        result = runtime.submit_portfolio(self._portfolio_payload())

        self.assertEqual(result, {"status": "FAILED", "reason": "PORTFOLIO_INCOMPLETE"})
        self.assertEqual(self.store.load_current().state, WorkflowState.FAILED)
        self.assertEqual(len(self.controller.snapshots), 1)

    def test_selection_reject_all_is_corrected_to_bounded_expansion(self) -> None:
        runtime = self._runtime(
            [
                _response("rs-reject", _selection_payload("REJECT_ALL")),
                _response(
                    "rs-incomplete",
                    _selection_payload("PORTFOLIO_INCOMPLETE"),
                ),
            ],
            [],
            expansion_enabled=True,
        )

        result = runtime.submit_portfolio(self._portfolio_payload())

        self.assertEqual(result["status"], "EXPANSION_REQUIRED")
        self.assertEqual(
            self.store.load_current().state, WorkflowState.SELECTION_REVIEW
        )
        self.assertEqual(len(self.controller.snapshots), 1)

    def test_verification_rejection_is_terminal_without_promotion(self) -> None:
        rejected = self._verification_payload(
            "REJECT",
            blocking_issues=[
                {
                    "check_name": "target",
                    "summary": "The immutable trial edits the wrong target.",
                }
            ],
        )
        runtime = self._runtime(
            [_response("rs-accept", _selection_payload())],
            [_response("rv-reject", rejected)],
        )

        result = runtime.submit_portfolio(self._portfolio_payload())

        self.assertEqual(result, {"status": "FAILED", "reason": "VERIFICATION_REJECTED"})
        self.assertEqual(self.store.load_current().state, WorkflowState.FAILED)
        self.assertEqual(len(self.controller.snapshots), 1)

    def test_reviewer_infrastructure_outage_is_a_typed_terminal_failure(self) -> None:
        runtime = self._runtime(
            [RuntimeError("temporary API outage"), RuntimeError("repeated API outage")],
            [],
        )

        result = runtime.submit_portfolio(self._portfolio_payload())

        self.assertEqual(
            result,
            {"status": "FAILED", "reason": "REVIEW_INFRASTRUCTURE_UNAVAILABLE"},
        )
        self.assertEqual(self.store.load_current().state, WorkflowState.FAILED)
        self.assertEqual(len(self.controller.snapshots), 1)

    def test_cumulative_reviewer_directed_expansion_selects_new_alternative(self) -> None:
        alternative, alternative_trial = self._new_hypothesis_and_trial(
            vector_x=2.0, placement="2 mm toward positive X"
        )
        runtime = self._runtime(
            [
                _response(
                    "rs-incomplete", _selection_payload("PORTFOLIO_INCOMPLETE")
                ),
                _response("rs-expanded", _selection_payload(slot="B")),
            ],
            [_response("rv-expanded", self._verification_payload())],
            expansion_enabled=True,
        )

        first = runtime.submit_portfolio(self._portfolio_payload())
        self.assertEqual(first["status"], "EXPANSION_REQUIRED")
        parent_id = first["portfolio_id"]
        result = runtime.submit_portfolio(
            {
                "request_facts_id": self.facts.facts_id,
                "entries": [
                    self._portfolio_payload()["entries"][0],
                    {
                        "hypothesis_id": alternative.hypothesis_id,
                        "trial_id": alternative_trial.trial_id,
                        "evidence_ids": [],
                    }
                ],
                "preferred_trial_id": alternative_trial.trial_id,
                "expansion_of": parent_id,
            }
        )

        self.assertEqual(result["trial_id"], alternative_trial.trial_id)
        self.assertEqual(self.store.load_current().state, WorkflowState.SUCCEEDED)
        portfolios = sorted((self.store.root / "portfolios").glob("pf-*.json"))
        expanded = self.store.read_portfolio(portfolios[-1].stem)
        self.assertEqual(expanded.expansion_of, parent_id)

    def test_full_portfolio_expansion_replaces_nonpreferred_slot(self) -> None:
        incumbent_hypothesis, incumbent_trial = self._new_hypothesis_and_trial(
            vector_x=2.0, placement="2 mm toward positive X"
        )
        alternative_hypothesis, alternative_trial = self._new_hypothesis_and_trial(
            vector_x=-3.0, placement="3 mm toward negative X"
        )
        runtime = self._runtime(
            [
                _response(
                    "rs-incomplete", _selection_payload("PORTFOLIO_INCOMPLETE")
                ),
                _response("rs-expanded", _selection_payload(slot="B")),
            ],
            [_response("rv-expanded", self._verification_payload())],
            expansion_enabled=True,
        )
        initial = self._portfolio_payload()
        initial["entries"].append(
            {
                "hypothesis_id": incumbent_hypothesis.hypothesis_id,
                "trial_id": incumbent_trial.trial_id,
                "evidence_ids": [],
            }
        )
        initial["preferred_trial_id"] = incumbent_trial.trial_id

        first = runtime.submit_portfolio(initial)
        self.assertEqual(first["status"], "EXPANSION_REQUIRED")
        parent_id = first["portfolio_id"]
        result = runtime.submit_portfolio(
            {
                "request_facts_id": self.facts.facts_id,
                "entries": [
                    {
                        "hypothesis_id": alternative_hypothesis.hypothesis_id,
                        "trial_id": alternative_trial.trial_id,
                        "evidence_ids": [],
                    }
                ],
                "preferred_trial_id": alternative_trial.trial_id,
                "expansion_of": parent_id,
            }
        )

        self.assertEqual(result["trial_id"], alternative_trial.trial_id)
        portfolios = sorted((self.store.root / "portfolios").glob("pf-*.json"))
        expanded = self.store.read_portfolio(portfolios[-1].stem)
        self.assertEqual(expanded.expansion_of, parent_id)
        self.assertEqual(
            [
                item.trial_id
                for item in self.store.resolved_portfolio_entries(
                    expanded.portfolio_id
                )
            ],
            [incumbent_trial.trial_id, alternative_trial.trial_id],
        )

    def test_same_signature_repair_gets_fresh_verification_before_promotion(self) -> None:
        repair_hypothesis, repair_trial = self._new_hypothesis_and_trial(
            vector_x=-2.1, placement="2 mm toward negative X"
        )
        first_repair = self._verification_payload(
            "REPAIR",
            blocking_issues=[
                {
                    "check_name": "dimensions",
                    "summary": "The exact displacement needs one corrected construction.",
                }
            ],
        )
        second_accept = self._verification_payload(
            inherited=[{"issue_id": "iss-000000", "disposition": "CLOSED"}]
        )
        runtime = self._runtime(
            [_response("rs-accept", _selection_payload())],
            [
                _response("rv-repair", first_repair),
                _response("rv-repair-accept", second_accept),
            ],
        )

        first = runtime.submit_portfolio(self._portfolio_payload())
        self.assertEqual(first["status"], "REPAIR_REQUIRED")
        self.assertEqual(len(self.controller.snapshots), 1)
        result = runtime.submit_repair(
            {
                "trial_id": repair_trial.trial_id,
                "hypothesis_id": repair_hypothesis.hypothesis_id,
            }
        )

        self.assertEqual(result["trial_id"], repair_trial.trial_id)
        self.assertEqual(self.store.load_current().repair_count, 1)
        self.assertEqual(self.store.load_current().state, WorkflowState.SUCCEEDED)
        self.assertEqual(
            self.store.open_issues_for_selection(result["selection_id"]), ()
        )

    def test_repair_rejects_unchanged_candidate_hash(self) -> None:
        first_repair = self._verification_payload(
            "REPAIR",
            blocking_issues=[
                {
                    "check_name": "dimensions",
                    "summary": "The selected geometry needs correction.",
                }
            ],
        )
        runtime = self._runtime(
            [_response("rs-accept", _selection_payload())],
            [_response("rv-repair", first_repair)],
        )
        self.assertEqual(
            runtime.submit_portfolio(self._portfolio_payload())["status"],
            "REPAIR_REQUIRED",
        )

        with self.assertRaisesRegex(ValueError, "change the candidate geometry hash"):
            runtime.submit_repair(
                {
                    "trial_id": self.trial.trial_id,
                    "hypothesis_id": self.hypothesis.hypothesis_id,
                }
            )

    def test_semantic_changing_repair_is_reselected_and_reverified(self) -> None:
        changed_hypothesis, changed_trial = self._new_hypothesis_and_trial(
            vector_x=2.0, placement="2 mm toward positive X"
        )
        first_repair = self._verification_payload(
            "REPAIR",
            blocking_issues=[
                {
                    "check_name": "placement",
                    "summary": "The semantic placement must be reconsidered.",
                }
            ],
        )
        second_accept = self._verification_payload(
            inherited=[{"issue_id": "iss-000000", "disposition": "CLOSED"}]
        )
        runtime = self._runtime(
            [
                _response("rs-initial", _selection_payload()),
                _response("rs-reselected", _selection_payload()),
            ],
            [
                _response("rv-repair", first_repair),
                _response("rv-reselected", second_accept),
            ],
        )

        first = runtime.submit_portfolio(self._portfolio_payload())
        self.assertEqual(first["status"], "REPAIR_REQUIRED")
        result = runtime.submit_repair(
            {
                "trial_id": changed_trial.trial_id,
                "hypothesis_id": changed_hypothesis.hypothesis_id,
            }
        )

        self.assertEqual(result["trial_id"], changed_trial.trial_id)
        self.assertEqual(self.store.load_current().state, WorkflowState.SUCCEEDED)
        self.assertEqual(len(list((self.store.root / "selections").glob("sc-*.json"))), 2)
        self.assertEqual(len(list((self.store.root / "reviews/verification").glob("vr-*.json"))), 2)

    def test_fourth_repair_verdict_fails_after_three_submissions(self) -> None:
        repairs = [
            self._new_hypothesis_and_trial(
                vector_x=value, placement="2 mm toward negative X"
            )
            for value in (-2.1, -2.05, -2.01)
        ]
        initial_repair = self._verification_payload(
            "REPAIR",
            blocking_issues=[
                {
                    "check_name": "dimensions",
                    "summary": "The first construction needs repair.",
                }
            ],
        )
        repeated_repairs = [
            self._verification_payload(
                "REPAIR",
                blocking_issues=[
                    {
                        "check_name": "dimensions",
                        "summary": f"Repair {index} remains incorrect.",
                    }
                ],
                inherited=[
                    {
                        "issue_id": f"iss-{index - 1:06d}",
                        "disposition": "CLOSED",
                    }
                ],
            )
            for index in range(1, 4)
        ]
        runtime = self._runtime(
            [_response("rs-accept", _selection_payload())],
            [
                _response("rv-first", initial_repair),
                *[
                    _response(f"rv-repair-{index}", payload)
                    for index, payload in enumerate(repeated_repairs, start=1)
                ],
            ],
        )
        self.assertEqual(
            runtime.submit_portfolio(self._portfolio_payload())["status"],
            "REPAIR_REQUIRED",
        )
        result = None
        for index, (hypothesis, trial) in enumerate(repairs, start=1):
            result = runtime.submit_repair(
                {
                    "trial_id": trial.trial_id,
                    "hypothesis_id": hypothesis.hypothesis_id,
                }
            )
            if index < 3:
                self.assertEqual(result["status"], "REPAIR_REQUIRED")

        self.assertEqual(
            result, {"status": "FAILED", "reason": "REPAIR_BUDGET_EXHAUSTED"}
        )
        self.assertEqual(self.store.load_current().repair_count, 3)
        self.assertEqual(self.store.load_current().state, WorkflowState.FAILED)
        self.assertEqual(len(self.controller.snapshots), 1)

    def test_failure_after_final_packet_materialization_rolls_back_and_fails(self) -> None:
        def fail(stage: str) -> None:
            if stage == "after_final_packet_materialization":
                raise RuntimeError("injected transaction interruption")

        runtime = self._runtime(
            [_response("rs-accept", _selection_payload())],
            [_response("rv-accept", self._verification_payload())],
            failure_injector=fail,
        )

        with self.assertRaisesRegex(
            WorkbenchFailure, "late_commitment_promotion_failed"
        ):
            runtime.submit_portfolio(self._portfolio_payload())

        self.assertEqual(self.store.load_current().state, WorkflowState.FAILED)
        self.assertFalse(any((self.controller.store.root / "final").rglob("tmp.step")))
        journal = sorted(
            (self.controller.store.root / "semantic/promotion/transactions").glob(
                "pt-*/pe-*-failed.json"
            )
        )
        self.assertEqual(len(journal), 1)

    def _assert_injected_promotion_failure(self, stage: str) -> None:
        def fail(current: str) -> None:
            if current == stage:
                raise RuntimeError(f"injected at {stage}")

        runtime = self._runtime(
            [_response("rs-accept", _selection_payload())],
            [_response("rv-accept", self._verification_payload())],
            failure_injector=fail,
        )
        with self.assertRaisesRegex(
            WorkbenchFailure, "late_commitment_promotion_failed"
        ):
            runtime.submit_portfolio(self._portfolio_payload())
        self.assertEqual(self.store.load_current().state, WorkflowState.FAILED)
        transitions = list(
            (self.store.root / "workflow/transitions").glob("tx-*.json")
        )
        self.assertTrue(transitions)
        self.assertNotIn(
            '"target": "SUCCEEDED"',
            "\n".join(path.read_text() for path in transitions),
        )

    def test_failure_after_trial_hash_verification_never_succeeds(self) -> None:
        self._assert_injected_promotion_failure("after_trial_hash_verification")

    def test_failure_after_snapshot_keep_never_succeeds(self) -> None:
        self._assert_injected_promotion_failure("after_snapshot_keep")

    def test_failure_after_receipt_rebinding_never_succeeds(self) -> None:
        self._assert_injected_promotion_failure("after_receipt_rebinding")

    def test_failure_after_decision_derivation_never_succeeds(self) -> None:
        self._assert_injected_promotion_failure("after_decision_derivation")

    def test_failure_after_structural_reimport_never_succeeds(self) -> None:
        self._assert_injected_promotion_failure("after_structural_reimport")

    def test_failure_before_terminal_write_never_succeeds(self) -> None:
        self._assert_injected_promotion_failure("before_terminal_write")
