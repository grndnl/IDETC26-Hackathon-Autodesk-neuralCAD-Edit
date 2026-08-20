from __future__ import annotations

import math
import unittest

from src.cad_workbench.late_commitment_contracts import (
    ControlledContrast,
    PortfolioRecord,
    ProvisionalHypothesis,
    RequestFactsRecord,
    ReviewIssue,
    SelectedCandidateRecord,
    SemanticSignature,
    SelectionReview,
    VerificationReview,
    WorkflowState,
    canonical_digest,
)


def _signature() -> dict[str, object]:
    return {
        "target": "the front circular opening",
        "operation": "REPLACE",
        "placement": "front center",
        "orientation": "normal to the front face",
        "extent": "the existing edge treatment only",
        "count": 1,
    }


class LateCommitmentContractTests(unittest.TestCase):
    def test_canonical_digest_is_order_independent_and_rejects_nonfinite(self) -> None:
        self.assertEqual(
            canonical_digest({"b": 2, "a": [1]}),
            canonical_digest({"a": [1], "b": 2}),
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            canonical_digest({"value": math.inf})

    def test_request_facts_round_trip_and_reject_unknown_or_boolean_numbers(self) -> None:
        payload = {
            "facts_id": "rq-000000",
            "request_id": "request-1",
            "request_sha256": "a" * 64,
            "literal_clauses": ["add a 1 millimeter chamfer"],
            "dimensions": [
                {
                    "name": "chamfer_distance",
                    "value": 1.0,
                    "unit": "mm",
                    "clause": "add a 1 millimeter chamfer",
                }
            ],
            "feature_counts": [],
            "preservation_clauses": [],
            "named_operations": ["replace fillet with chamfer"],
            "explicit_relationships": ["front center"],
            "unresolved_wording": [],
        }
        record = RequestFactsRecord.from_data(payload)
        self.assertEqual(record.to_data(), payload)
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            RequestFactsRecord.from_data({**payload, "target": "invented"})
        invalid = dict(payload)
        invalid["dimensions"] = [
            {"name": "x", "value": True, "unit": "mm", "clause": "x"}
        ]
        with self.assertRaisesRegex(ValueError, "finite number"):
            RequestFactsRecord.from_data(invalid)

    def test_signature_rejects_invalid_operation_count_and_unknown_fields(self) -> None:
        signature = SemanticSignature.from_data(_signature())
        self.assertEqual(signature.to_data(), _signature())
        with self.assertRaisesRegex(ValueError, "operation"):
            SemanticSignature.from_data({**_signature(), "operation": "GUESS"})
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            SemanticSignature.from_data(
                {**_signature(), "operation_basis": "INFERRED"}
            )
        with self.assertRaisesRegex(ValueError, "count"):
            SemanticSignature.from_data({**_signature(), "count": True})
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            SemanticSignature.from_data({**_signature(), "confidence": "HIGH"})

    def test_controlled_contrast_varies_one_dimension_and_keeps_fixed_context(self) -> None:
        contrast = ControlledContrast.from_data(
            {
                "varied_dimension": "orientation",
                "fixed_context": {
                    "target": "the end face",
                    "operation": "ADD",
                    "placement": "at the attachment point",
                },
                "alternatives": ["axis Y", "axis Z"],
                "selected_alternative": "axis Z",
                "constructed_alternatives": ["axis Z"],
                "coverage_limitation": "axis Y was not constructed",
            }
        )
        self.assertEqual(contrast.varied_dimension, "orientation")
        invalid = contrast.to_data()
        invalid["fixed_context"] = {
            **invalid["fixed_context"],  # type: ignore[arg-type]
            "orientation": "axis Z",
        }
        with self.assertRaisesRegex(ValueError, "varied dimension"):
            ControlledContrast.from_data(invalid)

    def test_hypothesis_round_trip_preserves_materiality_and_contrast(self) -> None:
        payload = {
            "hypothesis_id": "h-000000",
            "request_facts_id": "rq-000000",
            "request_facts_sha256": "b" * 64,
            "interpretation": "replace the front fillet with a chamfer",
            "semantic_signature": _signature(),
            "confidence": "MEDIUM",
            "decision_materiality": "GEOMETRY_CHANGING",
            "evidence_ids": ["request", "s-000000"],
            "contrasts": [],
        }
        self.assertEqual(ProvisionalHypothesis.from_data(payload).to_data(), payload)
        with self.assertRaisesRegex(ValueError, "materiality"):
            ProvisionalHypothesis.from_data(
                {**payload, "decision_materiality": "ADVISORY"}
            )

    def test_initial_portfolio_has_one_or_two_unique_trials(self) -> None:
        base = {
            "portfolio_id": "pf-000000",
            "request_facts_id": "rq-000000",
            "request_facts_sha256": "b" * 64,
            "base_snapshot_id": "s-000000",
            "entries": [
                {
                    "hypothesis_id": "h-000000",
                    "trial_id": "t-000000",
                    "candidate_sha256": "c" * 64,
                    "validation_sha256": "d" * 64,
                    "receipt_binding_id": None,
                    "evidence_ids": [],
                }
            ],
            "engineer_preferred_trial_id": "t-000000",
            "expansion_of": None,
        }
        self.assertEqual(PortfolioRecord.from_data(base).to_data(), base)
        duplicate = dict(base)
        duplicate["entries"] = [base["entries"][0], base["entries"][0]]  # type: ignore[index]
        with self.assertRaisesRegex(ValueError, "trial IDs"):
            PortfolioRecord.from_data(duplicate)
        too_many = dict(base)
        too_many["entries"] = [
            {
                **base["entries"][0],  # type: ignore[index]
                "trial_id": f"t-00000{index}",
                "candidate_sha256": str(index) * 64,
            }
            for index in range(3)
        ]
        with self.assertRaisesRegex(ValueError, "at most two"):
            PortfolioRecord.from_data(too_many)

    def test_selection_and_verification_verdicts_are_closed(self) -> None:
        selection = {
            "review_id": "sr-000000",
            "portfolio_id": "pf-000000",
            "portfolio_sha256": "e" * 64,
            "disposition": "SELECT",
            "summary": "slot A best matches the request",
            "request_reading": "replace the front edge treatment",
            "uncertainty_dimensions": [],
            "strongest_missing_interpretation": None,
            "strongest_missing_interpretation_material": False,
            "selected_slot": "A",
            "required_alternative": None,
            "blocking_issues": [],
        }
        self.assertEqual(SelectionReview.from_data(selection).to_data(), selection)
        with self.assertRaisesRegex(ValueError, "selected_slot"):
            SelectionReview.from_data({**selection, "selected_slot": None})
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            SelectionReview.from_data(
                {**selection, "strongest_missing_interpretation_material": 1}
            )
        with self.assertRaisesRegex(ValueError, "requires a missing interpretation"):
            SelectionReview.from_data(
                {**selection, "strongest_missing_interpretation_material": True}
            )

        verification = {
            "verification_id": "vr-000000",
            "selection_id": "sc-000000",
            "trial_id": "t-000000",
            "candidate_sha256": "f" * 64,
            "disposition": "ACCEPT",
            "summary": "all applicable checks pass",
            "check_results": {"structure": "PASS", "count": "PASS"},
            "blocking_issue_ids": [],
            "inherited_issue_dispositions": {},
        }
        self.assertEqual(
            VerificationReview.from_data(verification).to_data(), verification
        )
        with self.assertRaisesRegex(ValueError, "blocking"):
            VerificationReview.from_data(
                {**verification, "disposition": "REPAIR"}
            )

    def test_selected_candidate_and_issue_round_trip(self) -> None:
        selected = {
            "selection_id": "sc-000000",
            "selection_review_id": "sr-000000",
            "portfolio_id": "pf-000000",
            "trial_id": "t-000000",
            "candidate_sha256": "a" * 64,
            "semantic_signature": _signature(),
        }
        self.assertEqual(
            SelectedCandidateRecord.from_data(selected).to_data(), selected
        )
        issue = {
            "issue_id": "iss-000000",
            "review_id": "vr-000000",
            "check_name": "placement",
            "summary": "candidate is on the wrong face",
            "evidence_ids": ["render-1"],
            "required_value": "front face",
            "observed_value": "rear face",
            "closure_criterion": "The feature must be located on the front face.",
            "disposition": None,
        }
        self.assertEqual(ReviewIssue.from_data(issue).to_data(), issue)
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            ReviewIssue.from_data({**issue, "severity": "high"})

    def test_workflow_state_is_closed(self) -> None:
        self.assertEqual(WorkflowState.CREATED.value, "CREATED")
        with self.assertRaises(ValueError):
            WorkflowState("APPROVED_BY_MODEL")


if __name__ == "__main__":
    unittest.main()
