from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench.best_effort_submission import select_best_valid_candidate
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.late_commitment_contracts import (
    SelectionReview,
    VerificationReview,
    canonical_digest,
)
from src.cad_workbench.late_commitment_store import LateCommitmentArtifactStore
from src.cad_workbench.late_commitment_runtime import LateCommitmentRuntime
from tests.cad_workbench.render_fakes import install_fast_rendering


class BestEffortSubmissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        install_fast_rendering(self)
        root = Path(self.tmp.name)
        start = root / "start.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 10, 10), str(start))
        task = TaskSpec("fallback-task", "Move the box.", "edit", "box.step", start)
        controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service = WorkbenchService(
            controller,
            viewport_size=(64, 64),
            run_mode="strict",
            architecture_profile="late_commitment_portfolio_v2",
        )
        self.addCleanup(self.service.close)
        self.store = LateCommitmentArtifactStore(controller.store.root)
        self.facts = self.store.create_request_facts(
            {
                "request_id": task.task_id,
                "request_sha256": hashlib.sha256(task.request_text.encode()).hexdigest(),
                "literal_clauses": [task.request_text],
                "dimensions": [],
                "feature_counts": [],
                "preservation_clauses": [],
                "named_operations": ["move"],
                "explicit_relationships": [],
                "unresolved_wording": [],
            }
        )

    def _trial(self, distance: float):
        return self.service._try_action("translate", vector_mm=(distance, 0.0, 0.0))

    def test_prefers_latest_reviewer_selected_trial_over_newer_unselected_trial(self) -> None:
        selected_trial = self._trial(1.0)
        newer_trial = self._trial(2.0)
        facts_sha = canonical_digest(self.facts.to_data())
        hypothesis = self.store.create_hypothesis(
            {
                "request_facts_id": self.facts.facts_id,
                "request_facts_sha256": facts_sha,
                "interpretation": "Move along positive X.",
                "semantic_signature": {
                    "target": "box",
                    "operation": "TRANSFORM",
                    "placement": "positive X",
                    "orientation": "positive X",
                    "extent": "whole box",
                    "count": 1,
                },
                "confidence": "HIGH",
                "decision_materiality": "GEOMETRY_CHANGING",
                "evidence_ids": [],
                "contrasts": [],
            }
        )
        portfolio = self.store.create_portfolio(
            [
                {
                    "hypothesis_id": hypothesis.hypothesis_id,
                    "trial_id": selected_trial.trial_id,
                    "candidate_sha256": selected_trial.candidate_sha256,
                    "validation_sha256": canonical_digest(selected_trial.validation.to_data()),
                    "receipt_binding_id": None,
                    "evidence_ids": [],
                }
            ],
            self.facts.facts_id,
            base_snapshot_id=selected_trial.base_snapshot_id,
            preferred_trial_id=selected_trial.trial_id,
        )
        review = SelectionReview.from_data(
            {
                "review_id": self.store.next_selection_review_id(),
                "portfolio_id": portfolio.portfolio_id,
                "portfolio_sha256": canonical_digest(portfolio.to_data()),
                "disposition": "SELECT",
                "request_reading": "Move the box along positive X.",
                "selected_slot": "slot_a",
                "summary": "This is the best interpretation.",
                "strongest_missing_interpretation": None,
                "strongest_missing_interpretation_material": False,
                "required_alternative": None,
                "uncertainty_dimensions": [],
                "blocking_issues": [],
            }
        )
        selected = self.store.record_selection(
            review,
            portfolio.portfolio_id,
            slot_mapping={"slot_a": selected_trial.trial_id},
        )
        self.assertIsNotNone(selected)

        chosen = select_best_valid_candidate(self.service, self.store)

        self.assertEqual(chosen.trial_id, selected_trial.trial_id)
        self.assertEqual(chosen.source, "reviewer_selected")
        self.assertNotEqual(chosen.trial_id, newer_trial.trial_id)

    def test_returns_none_when_only_trial_is_unchanged(self) -> None:
        unchanged = self.service._try_action("translate", vector_mm=(0.0, 0.0, 0.0))
        self.assertTrue(unchanged.is_keepable)

        self.assertIsNone(select_best_valid_candidate(self.service, self.store))

    def test_prefers_better_reviewed_repair_over_initial_selection(self) -> None:
        selected_trial = self._trial(1.0)
        repaired_trial = self._trial(2.0)
        facts_sha = canonical_digest(self.facts.to_data())
        hypothesis = self.store.create_hypothesis(
            {
                "request_facts_id": self.facts.facts_id,
                "request_facts_sha256": facts_sha,
                "interpretation": "Move along positive X.",
                "semantic_signature": {
                    "target": "box",
                    "operation": "TRANSFORM",
                    "placement": "positive X",
                    "orientation": "positive X",
                    "extent": "whole box",
                    "count": 1,
                },
                "confidence": "HIGH",
                "decision_materiality": "GEOMETRY_CHANGING",
                "evidence_ids": [],
                "contrasts": [],
            }
        )
        portfolio = self.store.create_portfolio(
            [
                {
                    "hypothesis_id": hypothesis.hypothesis_id,
                    "trial_id": selected_trial.trial_id,
                    "candidate_sha256": selected_trial.candidate_sha256,
                    "validation_sha256": canonical_digest(
                        selected_trial.validation.to_data()
                    ),
                    "receipt_binding_id": None,
                    "evidence_ids": [],
                }
            ],
            self.facts.facts_id,
            base_snapshot_id=selected_trial.base_snapshot_id,
            preferred_trial_id=selected_trial.trial_id,
        )
        selection_review = SelectionReview.from_data(
            {
                "review_id": self.store.next_selection_review_id(),
                "portfolio_id": portfolio.portfolio_id,
                "portfolio_sha256": canonical_digest(portfolio.to_data()),
                "disposition": "SELECT",
                "summary": "The interpretation is correct.",
                "request_reading": "Move the box along positive X.",
                "uncertainty_dimensions": [],
                "strongest_missing_interpretation": None,
                "strongest_missing_interpretation_material": False,
                "selected_slot": "A",
                "required_alternative": None,
                "blocking_issues": [],
            }
        )
        selection = self.store.record_selection(
            selection_review,
            portfolio.portfolio_id,
            slot_mapping={"A": selected_trial.trial_id},
        )
        for trial, checks, issue_ids in (
            (
                selected_trial,
                {"target": "PASS", "placement": "FAIL", "functionality": "FAIL"},
                ["iss-selected-placement", "iss-selected-function"],
            ),
            (
                repaired_trial,
                {"target": "PASS", "placement": "PASS", "functionality": "FAIL"},
                ["iss-repair-function"],
            ),
        ):
            self.store.record_verification(
                VerificationReview.from_data(
                    {
                        "verification_id": self.store.next_verification_id(),
                        "selection_id": selection.selection_id,
                        "trial_id": trial.trial_id,
                        "candidate_sha256": trial.candidate_sha256,
                        "disposition": "REPAIR",
                        "summary": "Candidate still needs correction.",
                        "check_results": checks,
                        "blocking_issue_ids": issue_ids,
                        "inherited_issue_dispositions": {},
                    }
                )
            )

        chosen = select_best_valid_candidate(self.service, self.store)

        self.assertEqual(chosen.trial_id, repaired_trial.trial_id)
        self.assertEqual(chosen.source, "verification_best_available")
        self.assertEqual(chosen.selection_id, selection.selection_id)

    def test_best_effort_materializes_step_and_stl_when_view_rendering_fails(self) -> None:
        trial = self._trial(3.0)
        runtime = LateCommitmentRuntime(
            self.service,
            self.store,
            SimpleNamespace(),
            SimpleNamespace(),
        )
        with patch.object(
            self.service.controller.finalizer,
            "_render_views",
            side_effect=WorkbenchFailure("render_failed", "display exited"),
        ):
            result = runtime.promote_best_effort("REPAIR_BUDGET_EXHAUSTED")

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["trial_id"], trial.trial_id)
        self.assertEqual(result["submission_outcome"], "BEST_EFFORT")
        self.assertTrue(Path(result["step"]).is_file())
        self.assertTrue(Path(result["stl"]).is_file())
        self.assertEqual(result["views"], {})
        workbench = __import__("json").loads(Path(result["workbench"]).read_text())
        self.assertEqual(
            workbench["semantic_finalization"]["strict_outcome"],
            "REPAIR_BUDGET_EXHAUSTED",
        )
        self.assertEqual(workbench["semantic_status"], "best_effort")
        self.assertEqual(workbench["render_limitation"]["code"], "render_failed")


if __name__ == "__main__":
    unittest.main()
