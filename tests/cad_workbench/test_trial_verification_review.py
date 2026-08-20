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
from src.cad_workbench.late_commitment_contracts import (
    ReviewIssue,
    SelectionReview,
    canonical_digest,
)
from src.cad_workbench.late_commitment_store import LateCommitmentArtifactStore
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from src.cad_workbench.run_ledger import RunLedger
from src.cad_workbench.trial_verification_review import (
    TRIAL_VERIFICATION_PROMPT,
    TrialVerificationReviewSession,
    compile_required_checks,
    validate_verification_payload,
)
from tests.cad_workbench.render_fakes import install_fast_rendering


ALL_CHECKS = {
    "target",
    "operation",
    "placement",
    "orientation",
    "extent",
    "dimensions",
    "units",
    "count",
    "preservation",
    "structural_validity",
    "inherited_warnings",
    "literal_facts",
    "relationships",
    "functionality",
}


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


def _tool_response(response_id: str, call_id: str):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text="",
        output=[
            SimpleNamespace(
                type="function_call",
                call_id=call_id,
                name="critic_python_eval",
                arguments=json.dumps(
                    {"expression": "models['CANDIDATE'].Volume()"}
                ),
            )
        ],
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
        return self.responses.pop(0)


class TrialVerificationReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        install_fast_rendering(self)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        task = TaskSpec(
            "verify-task",
            "Move one box 2 mm left and preserve its volume.",
            "edit",
            "box.step",
            start,
        )
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service = WorkbenchService(self.controller, viewport_size=(64, 64))
        self.addCleanup(self.service.close)
        self.trial = self.controller.try_action("translate", vector=(-2, 0, 0))
        self.repair = self.controller.try_action("translate", vector=(-2.1, 0, 0))
        self.store = LateCommitmentArtifactStore(self.controller.store.root)
        self.facts = self.store.create_request_facts(
            {
                "request_id": task.task_id,
                "request_sha256": hashlib.sha256(task.request_text.encode()).hexdigest(),
                "literal_clauses": [task.request_text],
                "dimensions": [
                    {
                        "name": "translation_distance",
                        "value": 2.0,
                        "unit": "mm",
                        "clause": task.request_text,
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
        self.portfolio = self.store.create_portfolio(
            [
                {
                    "hypothesis_id": self.hypothesis.hypothesis_id,
                    "trial_id": self.trial.trial_id,
                    "candidate_sha256": self.trial.candidate_sha256,
                    "validation_sha256": canonical_digest(
                        self.trial.validation.to_data()
                    ),
                    "receipt_binding_id": None,
                    "evidence_ids": [],
                }
            ],
            self.facts.facts_id,
            base_snapshot_id="s-000000",
            preferred_trial_id=self.trial.trial_id,
        )
        selection_review = SelectionReview.from_data(
            {
                "review_id": "sr-000000",
                "portfolio_id": self.portfolio.portfolio_id,
                "portfolio_sha256": canonical_digest(self.portfolio.to_data()),
                "disposition": "SELECT",
                "summary": "The sole trial matches the request.",
                "request_reading": "Translate the only body left.",
                "uncertainty_dimensions": [],
                "strongest_missing_interpretation": None,
                "strongest_missing_interpretation_material": False,
                "selected_slot": "A",
                "required_alternative": None,
                "blocking_issues": [],
            }
        )
        self.selection = self.store.record_selection(
            selection_review,
            self.portfolio.portfolio_id,
            slot_mapping={"A": self.trial.trial_id},
        )
        self.config = OpenAIOrchestratorConfig.live_one_case(
            model="gpt-5.6-sol",
            architecture_profile="late_commitment_portfolio_v2",
        )
        self.ledger = RunLedger.initialize(
            self.controller.store.root, task_id=task.task_id, config=self.config
        )
        self.required = compile_required_checks(
            self.facts, self.hypothesis.semantic_signature
        )

    def payload(
        self,
        disposition="ACCEPT",
        *,
        blocking_issues=None,
        inherited=None,
    ):
        normalized_issues = []
        for issue in blocking_issues or []:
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
            "summary": "The exact trial satisfies every applicable check.",
            "check_results": {
                name: "PASS" if name in self.required else "NOT_APPLICABLE"
                for name in sorted(ALL_CHECKS)
            },
            "blocking_issues": normalized_issues,
            "inherited_issue_dispositions": [] if inherited is None else inherited,
        }

    def session(self, responses):
        transport = _Transport(responses)
        return (
            TrialVerificationReviewSession(
                self.service,
                self.store,
                self.config,
                self.ledger,
                transport,
            ),
            transport,
        )

    def test_accept_is_exact_hash_bound_and_does_not_promote(self) -> None:
        session, transport = self.session([_response("r-accept", self.payload())])

        result = session.run(self.selection.selection_id)

        self.assertEqual(result.protocol.status, "VALIDATED")
        self.assertEqual(result.review.disposition, "ACCEPT")
        self.assertEqual(result.review.trial_id, self.trial.trial_id)
        self.assertEqual(result.review.candidate_sha256, self.trial.candidate_sha256)
        self.assertEqual(len(self.controller.snapshots), 1)
        serialized = json.dumps(transport.requests[0]["input"])
        self.assertIn(self.trial.candidate_sha256, serialized)
        self.assertNotIn(self.trial.trial_id, serialized)

    def test_changed_trial_bytes_are_rejected_before_review(self) -> None:
        original = self.trial.candidate_step.read_bytes()
        self.trial.candidate_step.write_bytes(original + b"\nchanged")
        self.addCleanup(self.trial.candidate_step.write_bytes, original)
        session, transport = self.session([])

        with self.assertRaisesRegex(WorkbenchFailure, "trial_artifact_integrity_error"):
            session.run(self.selection.selection_id)

        self.assertEqual(transport.requests, [])

    def test_required_checks_cannot_be_unknown_or_not_applicable(self) -> None:
        invalid = self.payload()
        invalid["check_results"]["dimensions"] = "NOT_APPLICABLE"
        with self.assertRaisesRegex(ValueError, "required check"):
            validate_verification_payload(
                invalid, required_checks=self.required, inherited_issue_ids=set()
            )

    def test_inherited_only_brep_warning_cannot_fail_structural_validity(self) -> None:
        inherited_failure = self.payload(
            "REPAIR",
            blocking_issues=[
                {
                    "check_name": "structural_validity",
                    "summary": "The candidate retains the inherited START warning.",
                }
            ],
        )
        inherited_failure["check_results"]["structural_validity"] = "FAIL"
        session, transport = self.session(
            [
                _response("r-inherited-failure", inherited_failure),
                _response("r-relative-pass", self.payload()),
            ]
        )

        result = session.run(self.selection.selection_id)

        self.assertEqual(result.review.disposition, "ACCEPT")
        self.assertEqual(len(transport.requests), 2)
        serialized = json.dumps(transport.requests[0]["input"])
        self.assertIn("structural_acceptance", serialized)
        self.assertIn("new_regressions", serialized)

    def test_verifier_distinguishes_literal_values_from_model_inferences(self) -> None:
        self.assertIn("Only values in literal request facts", TRIAL_VERIFICATION_PROMPT)
        self.assertIn("model-inferred numeric choice", TRIAL_VERIFICATION_PROMPT)
        invalid = self.payload()
        invalid["check_results"]["target"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "required check"):
            validate_verification_payload(
                invalid, required_checks=self.required, inherited_issue_ids=set()
            )

    def test_repair_review_must_close_every_parent_assigned_issue(self) -> None:
        repair_payload = self.payload(
            "REPAIR",
            blocking_issues=[
                {
                    "check_name": "dimensions",
                    "summary": "Measured displacement is 2.1 mm, not 2.0 mm.",
                }
            ],
        )
        repair_payload["check_results"]["dimensions"] = "FAIL"
        session, _ = self.session(
            [
                _tool_response("r-inspect-original", "call-inspect-original"),
                _response("r-repair", repair_payload),
            ]
        )
        first = session.run(self.selection.selection_id)
        issue = first.issues[0]
        self.assertTrue(issue.issue_id.startswith("iss-"))

        accept_payload = self.payload(
            inherited=[
                {"issue_id": issue.issue_id, "disposition": "CLOSED"}
            ]
        )
        session, _ = self.session(
            [
                _tool_response("r-inspect-repair", "call-inspect-repair"),
                _response("r-fixed", accept_payload),
            ]
        )
        fixed = session.run(
            self.selection.selection_id, repair_trial_id=self.repair.trial_id
        )

        self.assertEqual(fixed.review.disposition, "ACCEPT")
        self.assertEqual(fixed.review.trial_id, self.repair.trial_id)
        self.assertEqual(
            dict(fixed.review.inherited_issue_dispositions)[issue.issue_id], "CLOSED"
        )
        self.assertEqual(
            self.store.open_issues_for_selection(self.selection.selection_id), ()
        )
        python_cells = sorted(
            self.controller.store.root.glob(
                "critic/trial_verification/session-*/python/pcell-000000.json"
            )
        )
        self.assertEqual(len(python_cells), 2)

    def test_still_open_issue_cannot_be_duplicated_as_a_new_issue(self) -> None:
        inherited_issue = ReviewIssue.from_data(
            {
                "issue_id": "iss-000000",
                "review_id": "vr-000000",
                "check_name": "dimensions",
                "summary": "The height is 510 mm instead of 520 mm.",
                "evidence_ids": ["measurement-1"],
                "required_value": "520 mm",
                "observed_value": "510 mm",
                "closure_criterion": "Measure a 520 mm overall height.",
                "disposition": None,
            }
        )
        payload = self.payload(
            "REPAIR",
            blocking_issues=[
                {
                    "check_name": "dimensions",
                    "summary": "The height is still 510 mm.",
                }
            ],
            inherited=[
                {"issue_id": inherited_issue.issue_id, "disposition": "STILL_OPEN"}
            ],
        )
        payload["check_results"]["dimensions"] = "FAIL"

        with self.assertRaisesRegex(ValueError, "duplicate STILL_OPEN"):
            validate_verification_payload(
                payload,
                required_checks=self.required,
                inherited_issue_ids={inherited_issue.issue_id},
                inherited_issues=(inherited_issue,),
            )


if __name__ == "__main__":
    unittest.main()
