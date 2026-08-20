from __future__ import annotations

import unittest
from types import SimpleNamespace

from src.cad_workbench.request_contract import (
    RequestClause,
    RequestContract,
    RequestEnvelope,
)
from src.cad_workbench.semantic_migration import (
    compare_authorities,
    project_legacy_obligations,
)


class SemanticMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.envelope = RequestEnvelope.create(
            "Add a hole to the bracket.",
            allowed_input_manifest_sha256="d" * 64,
        )
        self.contract = RequestContract.create(
            self.envelope,
            clauses=(
                RequestClause(
                    "request-target",
                    "REQUEST",
                    0,
                    len(self.envelope.request_text),
                    self.envelope.request_text,
                    "TARGET_ENTITY",
                    self.envelope.request_text,
                    "GEOMETRY_CHANGING",
                ),
                RequestClause.preservation_default(),
            ),
        )
        self.snapshot = SimpleNamespace(
            snapshot_id="s-000003", intent_revision_id="i-000002"
        )

    def test_maps_legacy_question_and_finding_fields(self) -> None:
        question_state = {
            "schema_version": 2,
            "revision_id": "qrev-2",
            "questions": [
                {
                    "question_id": "q-1",
                    "dimension": "TARGET_ENTITY",
                    "decision_materiality": "GEOMETRY_CHANGING",
                    "blocking": True,
                    "status": "CLOSED",
                    "alternatives": [
                        {"alternative_id": "a", "description": "left"},
                        {"alternative_id": "b", "description": "right"},
                    ],
                    "solver_proposals": [
                        {"evidence_ids": ["r-1"], "source_id": "x-1"}
                    ],
                    "critic_dispositions": [
                        {
                            "candidate_snapshot_id": "s-000003",
                            "selected_alternative_id": "a",
                            "rejected_alternative_ids": ["b"],
                            "evidence_ids": ["r-2"],
                            "critic_evidence_id": "cr-1",
                            "status": "CLOSED",
                        }
                    ],
                }
            ],
        }
        finding_state = {
            "findings": [
                {
                    "finding_id": "cr-0-f-000",
                    "category": "preservation",
                    "blocking": True,
                    "status": "OPEN",
                    "unresolved_alternatives": ["restore wall"],
                    "supporting_evidence": ["cmp-1"],
                    "latest_disposition": None,
                }
            ],
            "open_blocking_findings": [],
            "disposition_history": [],
        }

        projected = project_legacy_obligations(
            self.contract, question_state, finding_state, self.snapshot
        )

        question = next(x for x in projected if x.obligation_id == "legacy-q-1")
        self.assertEqual(question.status, "RESOLVED")
        self.assertEqual(question.candidate_snapshot_id, "s-000003")
        self.assertEqual(question.selected_alternative_id, "a")
        self.assertEqual(question.rejected_alternative_ids, ("b",))
        self.assertEqual(question.evidence_ids, ("r-2", "cr-1"))
        self.assertIn("r-1", question.attempted_evidence_ids)
        finding = next(x for x in projected if x.obligation_id == "legacy-cr-0-f-000")
        self.assertEqual(finding.dimension, "PRESERVATION")
        self.assertEqual(finding.status, "OPEN")
        self.assertEqual(finding.alternatives, ("restore wall",))

    def test_divergence_reports_omission_staleness_and_unknown(self) -> None:
        legacy = {
            "candidate_snapshot_id": "s-current",
            "candidate_intent_revision_id": "i-current",
            "intent_revision_id": "i-old",
            "questions": [
                {
                    "question_id": "q-missing",
                    "blocking": True,
                    "dimension": "UNKNOWN",
                    "critic_dispositions": [
                        {"candidate_snapshot_id": "s-old"}
                    ],
                }
            ],
            "findings": [
                {
                    "finding_id": "f-missing",
                    "blocking": True,
                    "status": "OPEN",
                }
            ],
            "final_recommendation": "finalize",
        }

        report = compare_authorities(legacy, ())

        self.assertFalse(report["authoritative"])
        self.assertEqual(
            report["missing_legacy_blocker_ids"], ["f-missing", "q-missing"]
        )
        self.assertEqual(report["stale_candidate_disposition_ids"], ["q-missing"])
        self.assertEqual(report["unknown_dimension_ids"], ["q-missing"])
        self.assertTrue(report["stale_intent_revision"])
        self.assertEqual(report["legacy_final_recommendation"], "finalize")

    def test_schema_v1_question_projects_like_upgraded_schema_v2(self) -> None:
        legacy = {
            "schema_version": 1,
            "revision_id": "qrev-old",
            "questions": [
                {
                    "question_id": "q-old",
                    "dimension": "TARGET_ENTITY",
                    "decision_materiality": "GEOMETRY_CHANGING",
                    "blocking": False,
                    "status": "ADVISORY",
                    "alternatives": [],
                    "solver_proposals": [],
                    "critic_dispositions": [],
                }
            ],
        }
        upgraded = {
            "schema_version": 2,
            "revision_id": "qrev-old",
            "questions": [
                {
                    "question_id": "q-old",
                    "dimension": "TARGET_ENTITY",
                    "decision_materiality": "GEOMETRY_CHANGING",
                    "blocking": True,
                    "status": "OPEN",
                    "alternatives": [],
                    "solver_proposals": [],
                    "critic_dispositions": [],
                }
            ],
        }

        old_projection = project_legacy_obligations(
            self.contract, legacy, {}, self.snapshot
        )
        new_projection = project_legacy_obligations(
            self.contract, upgraded, {}, self.snapshot
        )

        self.assertEqual(old_projection, new_projection)


if __name__ == "__main__":
    unittest.main()
