from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.critic_obligations import prepare_critic_obligations
from src.cad_workbench.obligations import DecisionObligation, ObligationStore
from src.cad_workbench.request_contract import (
    RequestClause,
    RequestContract,
    RequestEnvelope,
)


class CriticObligationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ObligationStore.initialize(Path(self.temporary.name))
        envelope = RequestEnvelope.create(
            "Orient the hole.", allowed_input_manifest_sha256="a" * 64
        )
        self.clause = RequestClause(
            "c-orientation",
            "REQUEST",
            0,
            len(envelope.request_text),
            envelope.request_text,
            "ORIENTATION",
            envelope.request_text,
            "GEOMETRY_CHANGING",
        )
        self.contract = RequestContract.create(
            envelope,
            clauses=(self.clause, RequestClause.preservation_default()),
        )
        self.store.add(
            DecisionObligation.open(
                obligation_id="o-orientation",
                clause_ids=(self.clause.clause_id,),
                dimension="ORIENTATION",
                materiality="GEOMETRY_CHANGING",
                candidate_snapshot_id="s-000001",
                alternatives=("axis-x", "axis-y"),
                attempted_evidence_ids=("cmp-1",),
            )
        )

    def disposition(self, status: str) -> dict[str, object]:
        return {
            "obligation_id": "o-orientation",
            "status": status,
            "selected_alternative_id": "axis-x" if status != "OPEN" else None,
            "rejected_alternative_ids": ["axis-y"] if status != "OPEN" else [],
            "evidence_ids": ["cr-000000"] if status != "OPEN" else [],
            "attempted_evidence_ids": ["cmp-1"],
            "evidence_grade": "MODEL_JUDGMENT",
            "limitations": ["available views do not fully discriminate axes"],
        }

    def review(self, recommendation: str, dispositions: list[dict[str, object]]):
        return {
            "recommendation": recommendation,
            "new_obligations": [],
            "obligation_dispositions": dispositions,
        }

    def test_every_open_obligation_requires_exactly_one_disposition(self) -> None:
        with self.assertRaisesRegex(
            WorkbenchFailure, "critic_obligation_disposition_required"
        ):
            prepare_critic_obligations(
                self.store,
                review=self.review("finalize", []),
                contract=self.contract,
                candidate_snapshot_id="s-000001",
                critic_evidence_id="cr-000000",
                run_mode="strict",
            )

    def test_submission_can_prepare_guarded_unverified_but_strict_cannot(self) -> None:
        review = self.review(
            "select_unverified", [self.disposition("UNVERIFIED_SELECTION")]
        )
        with self.assertRaisesRegex(WorkbenchFailure, "unverified_selection_forbidden"):
            prepare_critic_obligations(
                self.store,
                review=review,
                contract=self.contract,
                candidate_snapshot_id="s-000001",
                critic_evidence_id="cr-000000",
                run_mode="strict",
            )

        prepared = prepare_critic_obligations(
            self.store,
            review=review,
            contract=self.contract,
            candidate_snapshot_id="s-000001",
            critic_evidence_id="cr-000000",
            run_mode="submission",
        )
        self.assertIsNotNone(prepared)
        committed = self.store.commit_prepared(prepared)
        self.assertEqual(committed[0].status, "UNVERIFIED_SELECTION")

    def test_critic_can_add_and_resolve_missing_obligation_atomically(self) -> None:
        added = {
            "obligation_id": "o-target",
            "clause_ids": [self.clause.clause_id],
            "dimension": "TARGET_ENTITY",
            "materiality": "GEOMETRY_CHANGING",
            "alternatives": [],
            "attempted_evidence_ids": ["r-2"],
        }
        added_resolution = {
            "obligation_id": "o-target",
            "status": "RESOLVED",
            "selected_alternative_id": None,
            "rejected_alternative_ids": [],
            "evidence_ids": ["cr-000000"],
            "attempted_evidence_ids": ["r-2"],
            "evidence_grade": "MODEL_JUDGMENT",
            "limitations": [],
        }
        review = self.review(
            "finalize", [self.disposition("RESOLVED"), added_resolution]
        )
        review["new_obligations"] = [added]

        prepared = prepare_critic_obligations(
            self.store,
            review=review,
            contract=self.contract,
            candidate_snapshot_id="s-000001",
            critic_evidence_id="cr-000000",
            run_mode="strict",
        )
        committed = self.store.commit_prepared(prepared)

        self.assertEqual(
            {item.obligation_id: item.status for item in committed},
            {"o-orientation": "RESOLVED", "o-target": "RESOLVED"},
        )

    def test_advisory_obligation_may_remain_open_without_a_disposition(self) -> None:
        advisory = {
            "obligation_id": "o-style",
            "clause_ids": [self.clause.clause_id],
            "dimension": "PLACEMENT",
            "materiality": "LOW_IMPACT",
            "alternatives": ["centered", "offset"],
            "attempted_evidence_ids": [],
        }
        review = self.review("finalize", [self.disposition("RESOLVED")])
        review["new_obligations"] = [advisory]

        prepared = prepare_critic_obligations(
            self.store,
            review=review,
            contract=self.contract,
            candidate_snapshot_id="s-000001",
            critic_evidence_id="cr-000000",
            run_mode="strict",
        )
        committed = self.store.commit_prepared(prepared)

        self.assertEqual(
            {item.obligation_id: item.status for item in committed},
            {"o-orientation": "RESOLVED", "o-style": "OPEN"},
        )


if __name__ == "__main__":
    unittest.main()
