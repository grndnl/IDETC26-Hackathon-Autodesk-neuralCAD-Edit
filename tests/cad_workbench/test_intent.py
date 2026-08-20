from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.intent import IntentLedgerStore


def minimal_ledger() -> dict[str, object]:
    return {
        "schema_version": 1,
        "goal": {
            "function": "Translate the requested body.",
            "request_evidence": ["Translate the body"],
        },
        "constraints": [],
        "ambiguity_assessment": {
            "multiple_literal_interpretations": False,
            "functional_behavior_matters": False,
            "rationale": "The request names one body and one translation.",
        },
        "hypotheses": [
            {
                "id": "translate-body",
                "status": "WORKING",
                "target_handles": [],
                "prediction": "The body moves by the requested vector.",
                "evidence": ["s-000000"],
                "counterevidence": [],
                "rationale": "There is one body in the starting snapshot.",
            }
        ],
        "analysis_notes": [],
        "working_hypothesis_id": "translate-body",
        "overrides": [],
    }


def minimal_v2_ledger(request_text: str = "Move the box.") -> dict[str, object]:
    return {
        "schema_version": 2,
        "goal": {
            "function": "Move the requested body.",
            "request_evidence": ["request-text"],
        },
        "constraints": [
            {
                "id": "request-000",
                "description": request_text,
                "source": "REQUEST",
                "status": "REQUIRED",
                "evidence": ["request-text"],
            }
        ],
        "ambiguity_assessment": {
            "multiple_literal_interpretations": False,
            "functional_behavior_matters": False,
            "rationale": "The request identifies one body.",
            "alternative_resolution": {
                "status": "NOT_REQUIRED",
                "considered_hypothesis_ids": [],
                "rationale": "No materially distinct interpretation is apparent.",
                "evidence": ["request-text"],
            },
        },
        "hypotheses": [
            {
                "id": "move-body",
                "status": "WORKING",
                "target_handles": [],
                "prediction": "The body moves by the requested vector.",
                "functional_prediction": "The requested placement is achieved.",
                "evidence": ["s-000000"],
                "counterevidence": [],
                "rationale": "The starting snapshot has one body.",
            }
        ],
        "analysis_notes": [],
        "working_hypothesis_id": "move-body",
        "overrides": [],
    }


class IntentLedgerStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.case_root = Path(self.temporary.name) / "case"
        self.case_root.mkdir()
        self.store = IntentLedgerStore.initialize(self.case_root)

    def write(self, value: object) -> None:
        self.store.current_path.write_text(json.dumps(value), encoding="utf-8")

    def test_transactional_draft_never_mutates_last_committed_current(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "transactional", request_text="Move the box."
        )
        store.ensure_starter()
        original_current = store.current()

        store.draft_path.write_text("{", encoding="utf-8")
        validation = store.validate_draft(evidence_exists=lambda _: True)

        self.assertFalse(validation.valid)
        self.assertEqual(store.current(), original_current)
        self.assertIsNotNone(validation.diagnostic_path)
        assert validation.diagnostic_path is not None
        self.assertEqual(validation.diagnostic_path.name, "diagnostic.json")
        self.assertTrue((validation.diagnostic_path.parent / "draft.json").is_file())
        diagnostic = json.loads(validation.diagnostic_path.read_text(encoding="utf-8"))
        self.assertEqual(diagnostic["code"], "invalid_intent_draft")
        self.assertEqual(diagnostic["json_pointer"], "")
        self.assertIn("valid UTF-8 JSON", diagnostic["expected"])

    def test_v2_draft_migrates_to_v3_without_treating_prose_as_evidence(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "migration", request_text="Move the box."
        )
        store.ensure_starter()
        legacy = minimal_v2_ledger()
        legacy["hypotheses"][0]["counterevidence"] = [
            "Area alone does not establish the intended component."
        ]
        store.draft_path.write_text(json.dumps(legacy), encoding="utf-8")

        validation = store.validate_draft(
            evidence_exists=lambda reference: reference
            in {"request-text", "s-000000"}
        )

        self.assertTrue(validation.valid, validation.to_data())
        assert validation.data is not None
        self.assertEqual(validation.data["schema_version"], 3)
        counterclaim = validation.data["hypotheses"][0]["counterclaims"][0]
        self.assertEqual(
            counterclaim["claim"],
            "Area alone does not establish the intended component.",
        )
        self.assertEqual(counterclaim["evidence_ids"], [])

    def test_commit_and_reset_draft_are_explicit_and_atomic(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "commit", request_text="Move the box."
        )
        store.ensure_starter()
        draft = minimal_v2_ledger()
        store.draft_path.write_text(json.dumps(draft), encoding="utf-8")

        revision = store.commit_draft(
            source_execution_id="x-000003",
            evidence_exists=lambda reference: reference
            in {"request-text", "s-000000"},
        )

        self.assertEqual(revision.revision_id, "i-000000")
        self.assertEqual(revision.path.name, "revision.json")
        self.assertEqual(revision.path.parent.name, "i-000000")
        self.assertEqual(store.current()["schema_version"], 3)
        self.assertEqual(store.draft(), store.current())

        mutated = store.draft()
        mutated["goal"]["function"] = "An uncommitted experiment."
        store.draft_path.write_text(json.dumps(mutated), encoding="utf-8")
        self.assertNotEqual(store.draft(), store.current())

        reset = store.reset_draft()
        self.assertEqual(reset.current_revision_id, "i-000000")
        self.assertEqual(store.draft(), store.current())

    def test_current_and_reset_use_immutable_revision_after_projection_tamper(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "projection-tamper", request_text="Move the box."
        )
        store.ensure_starter()
        store.draft_path.write_text(
            json.dumps(minimal_v2_ledger()), encoding="utf-8"
        )
        revision = store.commit_draft(evidence_exists=lambda _: True)
        committed = dict(revision.data)

        store.current_path.write_text('{"tampered": true}\n', encoding="utf-8")
        store.draft_path.write_text('{"also": "tampered"}\n', encoding="utf-8")

        self.assertEqual(store.current(), committed)
        store.reset_draft()
        self.assertEqual(store.draft(), committed)

    def test_v3_claim_validates_only_explicit_evidence_ids(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "claim", request_text="Move the box."
        )
        store.ensure_starter()
        store.draft_path.write_text(
            json.dumps(minimal_v2_ledger()), encoding="utf-8"
        )
        validation = store.validate_draft(evidence_exists=lambda _: True)
        assert validation.data is not None
        v3 = validation.data
        v3["hypotheses"][0]["counterclaims"] = [
            {
                "claim": "This is ordinary prose, not an artifact ID.",
                "evidence_ids": ["missing-evidence"],
                "limitations": ["The alternative remains plausible."],
            }
        ]
        store.draft_path.write_text(json.dumps(v3), encoding="utf-8")

        invalid = store.validate_draft(
            evidence_exists=lambda reference: reference != "missing-evidence"
        )

        self.assertFalse(invalid.valid)
        assert invalid.error is not None
        self.assertEqual(
            invalid.error.details["json_pointer"],
            "/hypotheses/0/counterclaims/0/evidence_ids/0",
        )
        self.assertEqual(invalid.error.details["received"], "missing-evidence")

    def test_valid_unchanged_and_invalid_capture_preserve_last_valid_revision(self) -> None:
        self.write(minimal_ledger())

        first = self.store.capture(
            source_execution_id="x-000000",
            evidence_exists=lambda reference: reference == "s-000000",
        )

        self.assertEqual(first.status, "valid")
        self.assertIsNotNone(first.revision)
        assert first.revision is not None
        self.assertEqual(first.revision.revision_id, "i-000000")
        self.assertEqual(first.revision.source_execution_id, "x-000000")
        self.assertTrue(first.revision.path.is_file())

        unchanged = self.store.capture(evidence_exists=lambda reference: True)
        self.assertEqual(unchanged.status, "unchanged")
        self.assertEqual(unchanged.revision, first.revision)

        self.store.current_path.write_text("{", encoding="utf-8")
        invalid = self.store.capture(evidence_exists=lambda reference: True)
        self.assertEqual(invalid.status, "invalid")
        self.assertIsNotNone(invalid.invalid_path)
        assert invalid.invalid_path is not None
        self.assertTrue(invalid.invalid_path.is_file())
        self.assertEqual(self.store.current_revision, first.revision)
        self.assertEqual(self.store.require_current(), first.revision)

    def test_autonomous_starter_is_valid_and_preserves_literal_request(self) -> None:
        request = "Add a 4 mm hole on the end face."
        store = IntentLedgerStore.initialize(self.case_root / "autonomous", request_text=request)
        store.ensure_starter()

        starter = json.loads(store.current_path.read_text(encoding="utf-8"))
        schema = json.loads(store.schema_path.read_text(encoding="utf-8"))
        capture = store.capture(
            evidence_exists=lambda reference: reference == "request-text"
        )

        self.assertEqual(starter["schema_version"], 3)
        self.assertEqual(starter["constraints"][0]["description"], request)
        self.assertEqual(starter["constraints"][0]["source"], "REQUEST")
        self.assertEqual(
            starter["constraints"][0]["claims"][0]["evidence_ids"],
            ["request-text"],
        )
        self.assertEqual(schema["properties"]["schema_version"]["const"], 3)
        self.assertEqual(
            schema["properties"]["constraints"]["items"]["properties"]["source"][
                "enum"
            ],
            ["REQUEST", "ASSUMPTION"],
        )
        self.assertEqual(
            schema["properties"]["ambiguity_assessment"]["properties"][
                "alternative_resolution"
            ]["properties"]["status"]["enum"],
            ["NOT_REQUIRED", "COMPARED", "ELIMINATED_WITHOUT_TRIAL"],
        )
        hypothesis_properties = schema["properties"]["hypotheses"]["items"][
            "properties"
        ]
        self.assertIn("functional_prediction", hypothesis_properties)
        self.assertIn("counterclaims", hypothesis_properties)
        self.assertNotIn("counterevidence", hypothesis_properties)
        self.assertEqual(capture.status, "valid")

    def test_schema_v2_rejects_mutating_literal_request_constraint(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "immutable", request_text="Move the box."
        )
        store.ensure_starter()
        ledger = minimal_v2_ledger("Treat moving the box as optional.")
        store.current_path.write_text(json.dumps(ledger), encoding="utf-8")

        capture = store.capture(evidence_exists=lambda reference: True)

        self.assertEqual(capture.status, "invalid")
        self.assertIn("request-000", capture.error.message)
        self.assertEqual(capture.error.details["schema_path"], str(store.schema_path))

    def test_repeated_identical_invalid_bytes_reuse_one_diagnostic(self) -> None:
        self.store.current_path.write_text("{", encoding="utf-8")

        first = self.store.capture()
        second = self.store.capture()

        self.assertEqual(first.status, "invalid")
        self.assertEqual(second.status, "invalid")
        self.assertEqual(second.invalid_path, first.invalid_path)
        self.assertEqual(len(list(self.store.invalid_root.glob("invalid-*.json"))), 1)

    def test_missing_current_document_has_explicit_status_and_failure(self) -> None:
        capture = self.store.capture()

        self.assertEqual(capture.status, "missing")
        with self.assertRaisesRegex(WorkbenchFailure, "intent_missing"):
            self.store.require_current()

    def test_duplicate_hypothesis_ids_are_invalid(self) -> None:
        ledger = minimal_ledger()
        ledger["hypotheses"] = [
            ledger["hypotheses"][0],
            dict(ledger["hypotheses"][0]),
        ]
        self.write(ledger)

        capture = self.store.capture(evidence_exists=lambda reference: True)

        self.assertEqual(capture.status, "invalid")
        self.assertEqual(capture.error.code, "invalid_intent_ledger")

    def test_promotable_requires_one_named_working_hypothesis(self) -> None:
        ledger = minimal_ledger()
        ledger["working_hypothesis_id"] = None
        ledger["hypotheses"][0]["status"] = "PROPOSED"
        self.write(ledger)
        capture = self.store.capture(evidence_exists=lambda reference: True)
        self.assertEqual(capture.status, "valid")

        with self.assertRaisesRegex(WorkbenchFailure, "intent_not_promotable"):
            self.store.require_promotable()

    def test_material_ambiguity_requires_two_considered_hypotheses(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "ambiguous", request_text="Add the feature to an end."
        )
        ledger = minimal_v2_ledger("Add the feature to an end.")
        ledger["ambiguity_assessment"]["multiple_literal_interpretations"] = True
        ledger["ambiguity_assessment"]["alternative_resolution"] = {
            "status": "COMPARED",
            "considered_hypothesis_ids": ["move-body"],
            "rationale": "Only one interpretation was inspected.",
            "evidence": ["s-000000"],
        }
        store.ensure_starter()
        store.current_path.write_text(json.dumps(ledger), encoding="utf-8")
        capture = store.capture(evidence_exists=lambda reference: True)

        self.assertEqual(capture.status, "valid")
        with self.assertRaisesRegex(WorkbenchFailure, "intent_alternatives_unresolved"):
            store.require_promotable()

    def test_cheap_evidence_can_resolve_two_hypotheses_without_trials(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "cheap-evidence", request_text="Add the feature to an end."
        )
        ledger = minimal_v2_ledger("Add the feature to an end.")
        ledger["ambiguity_assessment"]["multiple_literal_interpretations"] = True
        ledger["ambiguity_assessment"]["alternative_resolution"] = {
            "status": "ELIMINATED_WITHOUT_TRIAL",
            "considered_hypothesis_ids": ["move-body", "other-end"],
            "rationale": "A registered measurement eliminates the other end.",
            "evidence": ["x-000000"],
        }
        ledger["hypotheses"].append(
            {
                "id": "other-end",
                "status": "REJECTED",
                "target_handles": [],
                "prediction": "The opposite end is edited.",
                "functional_prediction": "The alternate placement is achieved.",
                "evidence": ["x-000000"],
                "counterevidence": ["x-000000"],
                "rationale": "The measurement contradicts this target.",
            }
        )
        store.ensure_starter()
        store.current_path.write_text(json.dumps(ledger), encoding="utf-8")
        capture = store.capture(evidence_exists=lambda reference: True)

        self.assertEqual(capture.status, "valid")
        self.assertEqual(store.require_promotable().hypothesis_id, "move-body")

    def test_material_function_requires_working_functional_prediction(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "functional", request_text="Add a usable attachment."
        )
        ledger = minimal_v2_ledger("Add a usable attachment.")
        ledger["ambiguity_assessment"]["functional_behavior_matters"] = True
        del ledger["hypotheses"][0]["functional_prediction"]
        store.ensure_starter()
        store.current_path.write_text(json.dumps(ledger), encoding="utf-8")
        capture = store.capture(evidence_exists=lambda reference: True)

        self.assertEqual(capture.status, "valid")
        with self.assertRaisesRegex(WorkbenchFailure, "intent_function_unresolved"):
            store.require_promotable()

    def test_material_function_requires_working_prediction_evidence(self) -> None:
        store = IntentLedgerStore.initialize(
            self.case_root / "functional-evidence",
            request_text="Add a usable attachment.",
        )
        ledger = minimal_v2_ledger("Add a usable attachment.")
        ledger["ambiguity_assessment"]["functional_behavior_matters"] = True
        ledger["hypotheses"][0]["evidence"] = []
        store.ensure_starter()
        store.current_path.write_text(json.dumps(ledger), encoding="utf-8")
        capture = store.capture(evidence_exists=lambda reference: True)

        self.assertEqual(capture.status, "valid")
        with self.assertRaisesRegex(WorkbenchFailure, "intent_function_unresolved"):
            store.require_promotable()

    def test_revision_read_detects_on_disk_tampering(self) -> None:
        self.store.current_path.write_text(
            json.dumps(minimal_ledger()), encoding="utf-8"
        )
        capture = self.store.capture()
        assert capture.revision is not None
        capture.revision.path.write_text("{}\n", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.store.revision(capture.revision.revision_id)

    def test_unknown_evidence_reference_is_invalid(self) -> None:
        self.write(minimal_ledger())

        capture = self.store.capture(evidence_exists=lambda reference: False)

        self.assertEqual(capture.status, "invalid")
        self.assertEqual(capture.error.details["reference_id"], "s-000000")

    def test_malformed_selection_handle_is_invalid(self) -> None:
        ledger = minimal_ledger()
        ledger["hypotheses"][0]["target_handles"] = [
            {
                "snapshot_id": "s-000000",
                "entity_kind": "face",
                "entity_index": 0,
            }
        ]
        self.write(ledger)

        capture = self.store.capture(evidence_exists=lambda reference: True)

        self.assertEqual(capture.status, "invalid")
        self.assertIn("fingerprint", capture.error.message)

    def test_handle_validator_receives_reconstructed_handle(self) -> None:
        ledger = minimal_ledger()
        ledger["hypotheses"][0]["target_handles"] = [
            {
                "snapshot_id": "s-000000",
                "entity_kind": "face",
                "entity_index": 3,
                "fingerprint": "face-fingerprint",
            }
        ]
        self.write(ledger)
        received = []

        capture = self.store.capture(
            evidence_exists=lambda reference: True,
            validate_handle=lambda handle: received.append(handle),
        )

        self.assertEqual(capture.status, "valid")
        self.assertEqual(received[0].snapshot_id, "s-000000")
        self.assertEqual(received[0].entity_kind, "face")
        self.assertEqual(received[0].entity_index, 3)

    def test_override_requires_evidence_and_rationale(self) -> None:
        ledger = minimal_ledger()
        ledger["overrides"] = [{"subject_id": "probe-1"}]
        self.write(ledger)

        capture = self.store.capture(evidence_exists=lambda reference: True)

        self.assertEqual(capture.status, "invalid")
        self.assertIn("override", capture.error.message)

    def test_analysis_notes_validate_status_assumptions_and_limitations(self) -> None:
        ledger = minimal_ledger()
        ledger["analysis_notes"] = [
            {
                "evidence_id": "x-000000",
                "status": "VALID",
                "assumptions": ["uniform density"],
                "limitations": ["not a rope-contact simulation"],
            }
        ]
        self.write(ledger)

        capture = self.store.capture(
            evidence_exists=lambda reference: reference in {"s-000000", "x-000000"}
        )

        self.assertEqual(capture.status, "valid")

    def test_final_decision_is_separate_create_only_artifact(self) -> None:
        self.write(minimal_ledger())
        self.store.capture(evidence_exists=lambda reference: True)

        record = self.store.record_final_decision(
            selected_snapshot_id="s-000001",
            candidate_revision_id="i-000000",
            final_revision_id="i-000000",
            working_hypothesis_id="translate-body",
            critic_evidence_id="cr-000000",
            critic_recommendation="finalize",
            response_kind="critic_agreement",
            override_id=None,
        )

        self.assertEqual(record["selected_snapshot_id"], "s-000001")
        path = self.case_root / "intent" / "final_decision.json"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), record)
        with self.assertRaisesRegex(WorkbenchFailure, "artifact_exists"):
            self.store.record_final_decision(**{
                key: value for key, value in record.items() if key != "schema_version"
            })

    def test_post_link_pending_cleanup_failure_keeps_committed_decision(self) -> None:
        prepared = self.store.prepare_final_decision(
            selected_snapshot_id="s-000000",
            candidate_revision_id="i-000000",
            final_revision_id="i-000000",
            working_hypothesis_id="translate-body",
            critic_evidence_id=None,
            critic_recommendation=None,
            response_kind="no_critic",
            override_id=None,
        )

        with patch.object(Path, "unlink", side_effect=OSError("simulated cleanup")):
            record = self.store.commit_final_decision(prepared)

        self.assertEqual(record["selected_snapshot_id"], "s-000000")
        self.assertTrue(self.store.final_decision_path.is_file())


if __name__ == "__main__":
    unittest.main()
