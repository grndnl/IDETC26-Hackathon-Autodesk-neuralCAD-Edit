from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.intent_questions import (
    MaterialQuestionStore,
    upgrade_question_state,
)


def orientation_question(*, strength: str = "STRONGLY_IMPLIED") -> dict[str, object]:
    return {
        "dimension": "ORIENTATION",
        "intent_strength": strength,
        "statement": "The requested feature has two plausible axis families.",
        "alternatives": [
            {
                "description": "Axis parallel to Y",
                "geometric_state": {"axis": [0.0, 1.0, 0.0]},
            },
            {
                "description": "Axis parallel to Z",
                "geometric_state": {"axis": [0.0, 0.0, 1.0]},
            },
        ],
    }


class MaterialQuestionStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "case"
        self.root.mkdir()
        self.store = MaterialQuestionStore.initialize(self.root)
        self.exists = lambda value: value in {
            "sc-000000",
            "a-000001",
            "x-000004",
            "cr-000000",
        }

    def test_registration_factorizes_questions_and_assigns_stable_ids(self) -> None:
        revision = self.store.register_questions(
            "sc-000000",
            [orientation_question(), {**orientation_question(), "dimension": "PLACEMENT"}],
            evidence_exists=self.exists,
        )

        state = self.store.current_state()
        self.assertEqual(revision.revision_id, "qrev-000000")
        self.assertEqual(
            [item["question_id"] for item in state["questions"]],
            ["q-000000", "q-000001"],
        )
        self.assertEqual(state["questions"][0]["dimension"], "ORIENTATION")
        self.assertEqual(state["questions"][1]["dimension"], "PLACEMENT")
        self.assertEqual(
            [item["alternative_id"] for item in state["questions"][0]["alternatives"]],
            ["q-000000-a", "q-000000-b"],
        )

    def test_speculative_low_impact_question_remains_open_but_nonblocking(self) -> None:
        question = orientation_question(strength="SPECULATIVE")
        question["dimension"] = "OTHER"
        question["decision_materiality"] = "LOW_IMPACT"
        question["blocking"] = True

        self.store.register_questions(
            "sc-000000", [question], evidence_exists=self.exists
        )

        record = self.store.current_state()["questions"][0]
        self.assertEqual(record["status"], "OPEN")
        self.assertFalse(record["blocking"])
        self.assertEqual(self.store.open_blocking_questions(), ())
        self.assertEqual(
            self.store.questions_requiring_disposition("s-000001"), ()
        )

    def test_speculative_geometry_changing_question_remains_blocking(self) -> None:
        question = orientation_question(strength="SPECULATIVE")
        question["decision_materiality"] = "GEOMETRY_CHANGING"
        question["blocking"] = False

        self.store.register_questions(
            "sc-000000", [question], evidence_exists=self.exists
        )

        record = self.store.current_state()["questions"][0]
        self.assertEqual(record["intent_strength"], "SPECULATIVE")
        self.assertEqual(record["decision_materiality"], "GEOMETRY_CHANGING")
        self.assertEqual(record["status"], "OPEN")
        self.assertTrue(record["blocking"])
        self.assertEqual(len(self.store.open_blocking_questions()), 1)

    def test_schema_v1_advisory_record_upgrades_without_mutating_input(self) -> None:
        legacy = {
            "schema_version": 1,
            "revision_id": "qrev-000004",
            "questions": [
                {
                    "question_id": "q-000003",
                    "dimension": "OTHER",
                    "intent_strength": "SPECULATIVE",
                    "decision_materiality": "LOW_IMPACT",
                    "blocking": False,
                    "status": "ADVISORY",
                },
                {
                    "question_id": "q-000004",
                    "dimension": "PLACEMENT",
                    "intent_strength": "SPECULATIVE",
                    "decision_materiality": "GEOMETRY_CHANGING",
                    "blocking": False,
                    "status": "ADVISORY",
                },
                {
                    "question_id": "q-000005",
                    "dimension": "ORIENTATION",
                    "intent_strength": "SPECULATIVE",
                    "blocking": False,
                    "status": "ADVISORY",
                },
            ],
        }

        upgraded = upgrade_question_state(legacy)

        self.assertEqual(upgraded["schema_version"], 2)
        self.assertEqual(
            [item["status"] for item in upgraded["questions"]],
            ["OPEN", "OPEN", "OPEN"],
        )
        self.assertEqual(
            [item["blocking"] for item in upgraded["questions"]],
            [False, True, True],
        )
        self.assertEqual(
            upgraded["questions"][2]["decision_materiality"],
            "GEOMETRY_CHANGING",
        )
        self.assertEqual(legacy["schema_version"], 1)
        self.assertEqual(legacy["questions"][0]["status"], "ADVISORY")

    def test_solver_proposal_preserves_open_status_and_hypothesis_independence(self) -> None:
        self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )

        revision = self.store.propose_resolution(
            "q-000000",
            claim="The Z-axis interpretation best matches the observed end view.",
            selected_alternative_id="q-000000-b",
            rejected_alternative_ids=["q-000000-a"],
            evidence_ids=["a-000001"],
            source_id="x-000004",
            evidence_exists=self.exists,
        )

        question = self.store.current_state()["questions"][0]
        self.assertEqual(revision.revision_id, "qrev-000001")
        self.assertEqual(question["status"], "OPEN")
        self.assertEqual(question["solver_proposals"][0]["evidence_ids"], ["a-000001"])
        self.assertEqual(len(self.store.open_blocking_questions()), 1)

    def test_unknown_proposal_evidence_is_rejected_without_state_change(self) -> None:
        self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )
        before = self.store.current_revision

        with self.assertRaisesRegex(WorkbenchFailure, "unknown_question_evidence"):
            self.store.propose_resolution(
                "q-000000",
                claim="Choose Z.",
                selected_alternative_id="q-000000-b",
                rejected_alternative_ids=["q-000000-a"],
                evidence_ids=["missing"],
                source_id="x-000004",
                evidence_exists=self.exists,
            )

        self.assertEqual(self.store.current_revision, before)

    def test_unknown_proposal_source_is_rejected_without_state_change(self) -> None:
        self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )
        before = self.store.current_revision

        with self.assertRaisesRegex(WorkbenchFailure, "unknown_question_evidence"):
            self.store.propose_resolution(
                "q-000000",
                claim="Choose Z.",
                selected_alternative_id="q-000000-b",
                rejected_alternative_ids=["q-000000-a"],
                evidence_ids=["a-000001"],
                source_id="missing",
                evidence_exists=self.exists,
            )

        self.assertEqual(self.store.current_revision, before)

    def test_failed_registration_does_not_consume_question_ids(self) -> None:
        invalid = orientation_question()
        invalid["alternatives"] = [{"description": "Only one", "geometric_state": {}}]

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_material_question"):
            self.store.register_questions(
                "sc-000000", [orientation_question(), invalid], evidence_exists=self.exists
            )

        revision = self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )
        self.assertEqual(revision.data["questions"][0]["question_id"], "q-000000")

    def test_only_critic_disposition_can_close_question(self) -> None:
        self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )

        revision = self.store.apply_critic_dispositions(
            critic_evidence_id="cr-000000",
            candidate_snapshot_id="s-000002",
            dispositions=[
                {
                    "question_id": "q-000000",
                    "status": "CLOSED",
                    "selected_alternative_id": "q-000000-b",
                    "rejected_alternative_ids": ["q-000000-a"],
                    "evidence_ids": ["a-000001"],
                    "rationale": "The matched views resolve the axis.",
                    "replacement_question_id": None,
                }
            ],
            evidence_exists=self.exists,
        )

        self.assertEqual(revision.revision_id, "qrev-000001")
        self.assertEqual(self.store.current_state()["questions"][0]["status"], "CLOSED")
        self.assertEqual(self.store.open_blocking_questions(), ())

    def test_critic_can_close_harness_unknown_without_invented_alternatives(self) -> None:
        self.store.register_questions(
            "sc-000000",
            [
                {
                    "dimension": "UNKNOWN",
                    "intent_strength": "SPECULATIVE",
                    "decision_materiality": "GEOMETRY_CHANGING",
                    "statement": "Scout report remained invalid.",
                    "blocking": True,
                    "related_hypothesis_ids": [],
                    "alternatives": [],
                }
            ],
            evidence_exists=self.exists,
        )

        revision = self.store.apply_critic_dispositions(
            critic_evidence_id="cr-000000",
            candidate_snapshot_id="s-000002",
            dispositions=[
                {
                    "question_id": "q-000000",
                    "status": "CLOSED",
                    "selected_alternative_id": None,
                    "rejected_alternative_ids": [],
                    "evidence_ids": ["a-000001"],
                    "rationale": "Fresh evidence supplied a complete interpretation.",
                    "replacement_question_id": None,
                }
            ],
            evidence_exists=self.exists,
        )

        self.assertEqual(revision.revision_id, "qrev-000001")
        self.assertEqual(self.store.open_blocking_questions(), ())

    def test_prepared_critic_disposition_is_inert_and_can_roll_back(self) -> None:
        initial = self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )
        disposition = {
            "question_id": "q-000000",
            "status": "CLOSED",
            "selected_alternative_id": "q-000000-b",
            "rejected_alternative_ids": ["q-000000-a"],
            "evidence_ids": ["a-000001"],
            "rationale": "The matched views resolve the axis.",
            "replacement_question_id": None,
        }

        prepared = self.store.prepare_critic_dispositions(
            critic_evidence_id="cr-000000",
            candidate_snapshot_id="s-000002",
            dispositions=[disposition],
            evidence_exists=self.exists,
        )

        self.assertIsNotNone(prepared)
        self.assertEqual(self.store.current_revision, initial)
        self.assertEqual(self.store.open_blocking_questions()[0]["status"], "OPEN")
        committed = self.store.commit_prepared(prepared)
        self.assertEqual(committed.revision_id, "qrev-000001")
        self.assertEqual(self.store.open_blocking_questions(), ())

        self.store.rollback_committed(prepared)
        self.assertEqual(self.store.current_revision, initial)
        self.assertEqual(self.store.open_blocking_questions()[0]["status"], "OPEN")

    def test_blocking_question_is_redispositioned_for_a_new_candidate(self) -> None:
        self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )

        def disposition(candidate_snapshot_id: str):
            return self.store.apply_critic_dispositions(
                critic_evidence_id="cr-000000",
                candidate_snapshot_id=candidate_snapshot_id,
                dispositions=[
                    {
                        "question_id": "q-000000",
                        "status": "CLOSED",
                        "selected_alternative_id": "q-000000-b",
                        "rejected_alternative_ids": ["q-000000-a"],
                        "evidence_ids": ["a-000001"],
                        "rationale": "Matched candidate evidence resolves the axis.",
                        "replacement_question_id": None,
                    }
                ],
                evidence_exists=self.exists,
            )

        disposition("s-000001")
        self.assertEqual(
            self.store.questions_requiring_disposition("s-000001"), ()
        )
        self.assertEqual(
            self.store.questions_requiring_disposition("s-000002")[0][
                "question_id"
            ],
            "q-000000",
        )

        disposition("s-000002")
        latest = self.store.current_state()["questions"][0]["critic_dispositions"][-1]
        self.assertEqual(latest["candidate_snapshot_id"], "s-000002")

    def test_critic_must_disposition_every_open_material_question(self) -> None:
        self.store.register_questions(
            "sc-000000",
            [orientation_question(), {**orientation_question(), "dimension": "PLACEMENT"}],
            evidence_exists=self.exists,
        )

        with self.assertRaisesRegex(WorkbenchFailure, "missing_question_dispositions"):
            self.store.apply_critic_dispositions(
                critic_evidence_id="cr-000000",
                candidate_snapshot_id="s-000002",
                dispositions=[],
                evidence_exists=self.exists,
            )

    def test_superseded_requires_an_existing_replacement(self) -> None:
        self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_question_disposition"):
            self.store.apply_critic_dispositions(
                critic_evidence_id="cr-000000",
                candidate_snapshot_id="s-000002",
                dispositions=[
                    {
                        "question_id": "q-000000",
                        "status": "SUPERSEDED",
                        "selected_alternative_id": None,
                        "rejected_alternative_ids": [],
                        "evidence_ids": ["a-000001"],
                        "rationale": "A better question replaces this one.",
                        "replacement_question_id": "q-999999",
                    }
                ],
                evidence_exists=self.exists,
            )

    def test_revision_tampering_is_detected(self) -> None:
        revision = self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )
        revision.path.write_text("{}\n", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.store.current_state()

    def test_events_and_current_projection_are_persisted(self) -> None:
        self.store.register_questions(
            "sc-000000", [orientation_question()], evidence_exists=self.exists
        )

        current = json.loads(self.store.current_path.read_text(encoding="utf-8"))
        events = [
            json.loads(line)
            for line in self.store.events_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(current["revision_id"], "qrev-000000")
        self.assertEqual(events[-1]["kind"], "questions_registered")


if __name__ == "__main__":
    unittest.main()
