from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.late_commitment_contracts import (
    WorkflowState,
    canonical_digest,
)
from src.cad_workbench.late_commitment_store import LateCommitmentArtifactStore


def _facts_payload() -> dict[str, object]:
    return {
        "request_id": "request-1",
        "request_sha256": "a" * 64,
        "literal_clauses": ["add a 1 mm chamfer"],
        "dimensions": [
            {
                "name": "chamfer_distance",
                "value": 1.0,
                "unit": "mm",
                "clause": "add a 1 mm chamfer",
            }
        ],
        "feature_counts": [],
        "preservation_clauses": [],
        "named_operations": ["add chamfer"],
        "explicit_relationships": [],
        "unresolved_wording": [],
    }


def _hypothesis_payload(facts_id: str, facts_sha256: str) -> dict[str, object]:
    return {
        "request_facts_id": facts_id,
        "request_facts_sha256": facts_sha256,
        "interpretation": "chamfer the front circular edge",
        "semantic_signature": {
            "target": "front circular edge",
            "operation": "MODIFY",
            "placement": "front face",
            "orientation": None,
            "extent": "one edge",
            "count": 1,
        },
        "confidence": "HIGH",
        "decision_materiality": "GEOMETRY_CHANGING",
        "evidence_ids": ["request"],
        "contrasts": [],
    }


def _entry(hypothesis_id: str, trial_id: str = "t-000000") -> dict[str, object]:
    return {
        "hypothesis_id": hypothesis_id,
        "trial_id": trial_id,
        "candidate_sha256": "c" * 64,
        "validation_sha256": "d" * 64,
        "receipt_binding_id": None,
        "evidence_ids": [],
    }


class LateCommitmentStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "case"
        self.store = LateCommitmentArtifactStore(self.root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _facts_and_hypothesis(self):
        facts = self.store.create_request_facts(_facts_payload())
        facts_sha = canonical_digest(facts.to_data())
        hypothesis = self.store.create_hypothesis(
            _hypothesis_payload(facts.facts_id, facts_sha)
        )
        return facts, hypothesis

    def test_records_are_create_only_monotonic_and_restart_readable(self) -> None:
        first = self.store.create_request_facts(_facts_payload())
        second = self.store.create_request_facts(
            {**_facts_payload(), "request_sha256": "b" * 64}
        )

        self.assertEqual(first.facts_id, "rq-000000")
        self.assertEqual(second.facts_id, "rq-000001")
        restarted = LateCommitmentArtifactStore(self.root)
        self.assertEqual(restarted.read_request_facts(first.facts_id), first)
        self.assertEqual(restarted.read_request_facts(second.facts_id), second)

    def test_tampered_record_is_rejected_after_restart(self) -> None:
        facts = self.store.create_request_facts(_facts_payload())
        path = self.root / "semantic/request_facts/rq-000000.json"
        envelope = json.loads(path.read_text(encoding="utf-8"))
        envelope["payload"]["request_id"] = "tampered"
        path.write_text(json.dumps(envelope), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "digest"):
            LateCommitmentArtifactStore(self.root).read_request_facts(facts.facts_id)

    def test_hypothesis_requires_exact_existing_facts_binding(self) -> None:
        facts = self.store.create_request_facts(_facts_payload())
        facts_sha = canonical_digest(facts.to_data())
        hypothesis = self.store.create_hypothesis(
            _hypothesis_payload(facts.facts_id, facts_sha)
        )
        self.assertEqual(hypothesis.hypothesis_id, "h-000000")

        with self.assertRaisesRegex(ValueError, "facts digest"):
            self.store.create_hypothesis(
                _hypothesis_payload(facts.facts_id, "e" * 64)
            )

    def test_portfolio_rejects_unknown_references_and_round_trips(self) -> None:
        facts, hypothesis = self._facts_and_hypothesis()
        portfolio = self.store.create_portfolio(
            [_entry(hypothesis.hypothesis_id)],
            facts.facts_id,
            base_snapshot_id="s-000000",
            preferred_trial_id="t-000000",
        )
        self.assertEqual(portfolio.portfolio_id, "pf-000000")
        self.assertEqual(self.store.read_portfolio(portfolio.portfolio_id), portfolio)

        with self.assertRaisesRegex(ValueError, "unknown hypothesis"):
            self.store.create_portfolio(
                [_entry("h-999999", "t-000001")],
                facts.facts_id,
                base_snapshot_id="s-000000",
                preferred_trial_id="t-000001",
            )

    def test_full_portfolio_expansion_replaces_one_slot_with_lineage(self) -> None:
        facts, first = self._facts_and_hypothesis()
        facts_sha = canonical_digest(facts.to_data())
        second = self.store.create_hypothesis(
            _hypothesis_payload(facts.facts_id, facts_sha)
        )
        third = self.store.create_hypothesis(
            _hypothesis_payload(facts.facts_id, facts_sha)
        )
        parent = self.store.create_portfolio(
            [
                _entry(first.hypothesis_id, "t-000000"),
                _entry(second.hypothesis_id, "t-000001"),
            ],
            facts.facts_id,
            base_snapshot_id="s-000000",
            preferred_trial_id="t-000001",
        )
        expanded = self.store.create_portfolio(
            [
                _entry(second.hypothesis_id, "t-000001"),
                _entry(third.hypothesis_id, "t-000002"),
            ],
            facts.facts_id,
            base_snapshot_id="s-000000",
            preferred_trial_id="t-000002",
            expansion_of=parent.portfolio_id,
        )

        self.assertEqual(
            [
                item.trial_id
                for item in self.store.resolved_portfolio_entries(
                    expanded.portfolio_id
                )
            ],
            ["t-000001", "t-000002"],
        )

        with self.assertRaisesRegex(ValueError, "preferred incumbent"):
            self.store.create_portfolio(
                [
                    _entry(first.hypothesis_id, "t-000000"),
                    _entry(third.hypothesis_id, "t-000003"),
                ],
                facts.facts_id,
                base_snapshot_id="s-000000",
                preferred_trial_id="t-000003",
                expansion_of=parent.portfolio_id,
            )

        with self.assertRaisesRegex(ValueError, "preference must name the new"):
            self.store.create_portfolio(
                [
                    _entry(second.hypothesis_id, "t-000001"),
                    _entry(third.hypothesis_id, "t-000004"),
                ],
                facts.facts_id,
                base_snapshot_id="s-000000",
                preferred_trial_id="t-000001",
                expansion_of=parent.portfolio_id,
            )

    def test_workflow_reconstructs_without_trusting_current_pointer(self) -> None:
        first = self.store.transition(
            WorkflowState.CREATED,
            WorkflowState.CONTEXT_READY,
            ("rq-000000",),
        )
        self.store.transition(
            WorkflowState.CONTEXT_READY,
            WorkflowState.CONSTRUCTING,
            (),
        )
        current = self.root / "semantic/workflow/current.json"
        current.write_text('{"state":"SUCCEEDED"}', encoding="utf-8")

        state = LateCommitmentArtifactStore(self.root).load_current()
        self.assertEqual(first.transition_id, "tx-000000")
        self.assertEqual(state.state, WorkflowState.CONSTRUCTING)
        self.assertEqual(state.transition_count, 2)

    def test_invalid_edges_and_configured_repair_limit_are_enforced(self) -> None:
        self.store = LateCommitmentArtifactStore(self.root, repair_limit=3)
        with self.assertRaisesRegex(ValueError, "invalid workflow transition"):
            self.store.transition(
                WorkflowState.CREATED,
                WorkflowState.VERIFIED,
                (),
            )
        path = [
            (WorkflowState.CREATED, WorkflowState.CONTEXT_READY),
            (WorkflowState.CONTEXT_READY, WorkflowState.CONSTRUCTING),
            (WorkflowState.CONSTRUCTING, WorkflowState.PORTFOLIO_SUBMITTED),
            (WorkflowState.PORTFOLIO_SUBMITTED, WorkflowState.SELECTION_REVIEW),
            (WorkflowState.SELECTION_REVIEW, WorkflowState.SELECTED),
            (WorkflowState.SELECTED, WorkflowState.VERIFICATION_REVIEW),
            (WorkflowState.VERIFICATION_REVIEW, WorkflowState.REPAIR_SUBMITTED),
            (WorkflowState.REPAIR_SUBMITTED, WorkflowState.VERIFICATION_REVIEW),
        ]
        for source, target in path:
            self.store.transition(source, target, ())
        for ordinal in range(2):
            self.store.transition(
                WorkflowState.VERIFICATION_REVIEW,
                WorkflowState.REPAIR_SUBMITTED,
                (f"repair-{ordinal}",),
            )
            self.store.transition(
                WorkflowState.REPAIR_SUBMITTED,
                WorkflowState.VERIFICATION_REVIEW,
                (),
            )
        self.assertEqual(self.store.load_current().repair_count, 3)
        with self.assertRaisesRegex(ValueError, "repair allowance"):
            self.store.transition(
                WorkflowState.VERIFICATION_REVIEW,
                WorkflowState.REPAIR_SUBMITTED,
                (),
            )

        restarted = LateCommitmentArtifactStore(self.root, repair_limit=3)
        self.assertEqual(restarted.load_current().repair_count, 3)


if __name__ == "__main__":
    unittest.main()
