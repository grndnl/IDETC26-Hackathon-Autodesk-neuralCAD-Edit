from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import cadquery as cq

from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.controller import WorkbenchController
from tests.cad_workbench.test_intent import minimal_ledger, minimal_v2_ledger
from tests.cad_workbench.test_intent_questions import orientation_question


VALID_EDIT = '''
def my_cad_function(args):
    start = cq.importers.importStep(args["input_file"])
    return start.translate((5, 0, 0))
'''


class ControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        start_step = root / "start.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start_step))
        task = TaskSpec(
            task_id="task-1",
            request_text="Move the box.",
            request_type="edit",
            source_name="box",
            start_step=start_step,
        )
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _commit_intent(
        self, service: WorkbenchService, ledger: dict[str, object]
    ):
        self.controller.intent.draft_path.write_text(
            json.dumps(ledger), encoding="utf-8"
        )
        return self.controller.intent.commit_draft(
            evidence_exists=service.evidence_exists,
            validate_handle=service._validate_intent_handle,
        )

    def test_trial_does_not_advance_until_explicit_keep(self) -> None:
        trial = self.controller.try_code(VALID_EDIT, label="translation")

        self.assertEqual(self.controller.current.snapshot_id, "s-000000")

        accepted = self.controller.keep(trial.trial_id)

        self.assertEqual(accepted.snapshot_id, "s-000001")
        self.assertEqual(accepted.parent_snapshot_id, "s-000000")
        self.assertEqual(accepted.producer_trial_id, trial.trial_id)
        self.assertEqual(self.controller.current.snapshot_id, "s-000001")
        self.assertIsNone(accepted.intent_revision_id)
        self.assertIsNone(accepted.intent_hypothesis_id)

    def test_required_service_rejects_keep_without_intent(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        trial = self.controller.try_action("noop_probe")

        with self.assertRaisesRegex(WorkbenchFailure, "intent_missing"):
            service.keep_trial(trial.trial_id)

        self.assertEqual(self.controller.current.snapshot_id, "s-000000")

    def test_required_service_creates_valid_editable_intent_starter(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)

        starter = json.loads(self.controller.intent.draft_path.read_text(encoding="utf-8"))
        validation = self.controller.intent.validate_draft(
            evidence_exists=service.evidence_exists
        )

        self.assertTrue(validation.valid)
        self.assertIsNone(self.controller.intent.current_revision)
        self.assertEqual(starter["constraints"][0]["description"], "Move the box.")
        self.assertTrue(self.controller.intent.schema_path.is_file())

    def test_autonomous_service_rejects_schema_downgrade(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        self.controller.intent.draft_path.write_text(
            json.dumps(minimal_ledger()), encoding="utf-8"
        )
        trial = self.controller.try_action("noop_probe")

        with self.assertRaisesRegex(WorkbenchFailure, "schema_version must equal 3"):
            service.keep_trial(trial.trial_id)

    def test_required_service_links_valid_intent_when_keeping(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        self._commit_intent(service, minimal_v2_ledger())
        trial = self.controller.try_action("noop_probe")

        accepted = service.keep_trial(trial.trial_id)

        self.assertEqual(accepted.intent_revision_id, "i-000000")
        self.assertEqual(accepted.intent_hypothesis_id, "move-body")
        record = json.loads(
            (accepted.step_path.parent / "record.json").read_text(encoding="utf-8")
        )
        self.assertEqual(record["intent_revision_id"], "i-000000")
        self.assertEqual(record["intent_hypothesis_id"], "move-body")

    def test_accepted_snapshot_binds_material_question_revision(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        self._commit_intent(service, minimal_v2_ledger())
        question_revision = self.controller.questions.register_questions(
            "request-text",
            [orientation_question()],
            evidence_exists=service.evidence_exists,
        )
        trial = self.controller.try_action("noop_probe")

        accepted = service.keep_trial(trial.trial_id)

        self.assertEqual(
            accepted.question_revision_id, question_revision.revision_id
        )
        record = json.loads(
            (accepted.step_path.parent / "record.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            record["question_revision_id"], question_revision.revision_id
        )

    def test_required_service_rejects_wrong_handle_fingerprint(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        ledger = minimal_v2_ledger()
        ledger["hypotheses"][0]["target_handles"] = [
            {
                "snapshot_id": "s-000000",
                "entity_kind": "face",
                "entity_index": 0,
                "fingerprint": "wrong-fingerprint",
            }
        ]
        self.controller.intent.draft_path.write_text(
            json.dumps(ledger), encoding="utf-8"
        )
        trial = self.controller.try_action("noop_probe")

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_intent_draft"):
            service.keep_trial(trial.trial_id)

        self.assertEqual(self.controller.current.snapshot_id, "s-000000")

    def test_required_service_rejects_finalization_of_unlinked_snapshot(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        self._commit_intent(service, minimal_v2_ledger())

        with self.assertRaisesRegex(WorkbenchFailure, "intent_snapshot_unlinked"):
            service.require_finalizable("s-000000")

    def test_submission_mode_keeps_semantic_gate_enabled(self) -> None:
        service = WorkbenchService(self.controller, run_mode="submission")
        self.addCleanup(service.close)
        self._commit_intent(service, minimal_v2_ledger())

        with self.assertRaisesRegex(WorkbenchFailure, "intent_snapshot_unlinked"):
            service.require_finalizable("s-000000")

    def _linked_candidate(self):
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        self._commit_intent(service, minimal_v2_ledger())
        trial = self.controller.try_action("noop_probe")
        candidate = service.keep_trial(trial.trial_id)
        return service, candidate

    def _critic_record(
        self, recommendation: str, *, evidence_id: str = "cr-000000"
    ) -> dict[str, object]:
        return {
            "evidence_id": evidence_id,
            "candidate_snapshot_id": "s-000001",
            "reviewed_ledger_revision_id": "i-000000",
            "linked_ledger_revision_id": "i-000000",
            "review": {"recommendation": recommendation},
            "finding_state": {
                "findings": [],
                "open_blocking_findings": [],
                "disposition_history": [],
            },
        }

    def _register_critic(
        self, service: WorkbenchService, critic: dict[str, object]
    ) -> None:
        evidence_id = critic["evidence_id"]
        path = self.controller.store.root / "critic" / evidence_id / "review.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(critic, indent=2, sort_keys=True) + "\n"
        path.write_text(content, encoding="utf-8")
        service.register_critic_evidence(
            evidence_id,
            critic,
            path,
            hashlib.sha256(content.encode("utf-8")).hexdigest(),
        )

    def _resolve_current_obligations(
        self, service: WorkbenchService, critic: dict[str, object]
    ) -> None:
        service.shadow_contract_projection()
        evidence_id = str(critic["evidence_id"])
        candidate_id = str(critic["candidate_snapshot_id"])
        resolutions = []
        for item in self.controller.obligations.open():
            selected = item.alternatives[0] if item.alternatives else None
            resolutions.append(
                {
                    "obligation_id": item.obligation_id,
                    "candidate_snapshot_id": candidate_id,
                    "selected_alternative_id": selected,
                    "rejected_alternative_ids": (
                        item.alternatives[1:] if selected is not None else item.alternatives
                    ),
                    "evidence_ids": (evidence_id,),
                    "attempted_evidence_ids": (candidate_id,),
                    "evidence_grade": "MODEL_JUDGMENT",
                }
            )
        self.controller.obligations.apply_transaction(
            additions=(),
            resolutions=tuple(resolutions),
            evidence_catalog={
                evidence_id: {
                    "grade": "MODEL_JUDGMENT",
                    "candidate_snapshot_id": candidate_id,
                }
            },
            authority="critic-test-fixture",
        )

    def test_finalize_critic_recommendation_allows_linked_snapshot(self) -> None:
        service, candidate = self._linked_candidate()
        critic = self._critic_record("finalize")
        self._register_critic(service, critic)
        self._resolve_current_obligations(service, critic)

        resolution = service.require_finalizable(
            candidate.snapshot_id, critic_review=critic
        )

        self.assertEqual(resolution["response_kind"], "critic_agreement")

    def test_missing_critic_finding_state_fails_closed(self) -> None:
        service, candidate = self._linked_candidate()
        critic = self._critic_record("finalize")
        del critic["finding_state"]
        self._register_critic(service, critic)

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_critic_record"):
            service.require_finalizable(candidate.snapshot_id, critic_review=critic)

    def test_partial_critic_finding_state_fails_closed(self) -> None:
        service, candidate = self._linked_candidate()
        critic = self._critic_record("finalize")
        critic["finding_state"] = {"open_blocking_findings": []}
        self._register_critic(service, critic)

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_critic_record"):
            service.require_finalizable(candidate.snapshot_id, critic_review=critic)

    def test_open_material_question_blocks_finalization(self) -> None:
        service, candidate = self._linked_candidate()
        self.controller.questions.register_questions(
            "request-text",
            [orientation_question()],
            evidence_exists=service.evidence_exists,
        )
        critic = self._critic_record("finalize")
        self._register_critic(service, critic)

        with self.assertRaisesRegex(
            WorkbenchFailure, "unresolved_decision_obligations"
        ):
            service.require_finalizable(candidate.snapshot_id, critic_review=critic)

    def test_material_question_disposition_is_candidate_specific(self) -> None:
        service, candidate = self._linked_candidate()
        self.controller.questions.register_questions(
            "request-text",
            [orientation_question()],
            evidence_exists=service.evidence_exists,
        )
        self.controller.questions.apply_critic_dispositions(
            critic_evidence_id="cr-000000",
            candidate_snapshot_id="s-999999",
            dispositions=[
                {
                    "question_id": "q-000000",
                    "status": "CLOSED",
                    "selected_alternative_id": "q-000000-b",
                    "rejected_alternative_ids": ["q-000000-a"],
                    "evidence_ids": [candidate.snapshot_id],
                    "rationale": "Evidence for a different candidate resolved it.",
                    "replacement_question_id": None,
                }
            ],
            evidence_exists=service.evidence_exists,
        )
        critic = self._critic_record("finalize")
        self._register_critic(service, critic)

        with self.assertRaisesRegex(WorkbenchFailure, "unresolved_decision_obligations"):
            service.require_finalizable(candidate.snapshot_id, critic_review=critic)

    def test_v4_open_blocker_cannot_be_overridden_or_finalized(self) -> None:
        service, candidate = self._linked_candidate()
        critic = self._critic_record("finalize")
        blocker = {
            "finding_id": "cr-000000-f-000",
            "introduced_by": "cr-000000",
            "status": "OPEN",
            "latest_disposition": None,
            "severity": "high",
            "category": "target",
            "description": "The requested component referent remains unresolved.",
            "suggested_check": "Compare the two component hypotheses.",
            "blocking": True,
            "intent_strength": "STRONGLY_IMPLIED",
            "claim_requiring_resolution": "The edit targets the requested component.",
            "unresolved_alternatives": ["component A", "component B"],
            "required_resolution": "Provide discriminating evidence.",
            "supporting_evidence": ["sc-000000"],
        }
        critic["critic_prompt_version"] = "cad-candidate-critic-v4"
        critic["finding_state"] = {
            "findings": [blocker],
            "open_blocking_findings": [blocker],
            "disposition_history": [],
        }
        self._register_critic(service, critic)
        ledger = minimal_v2_ledger()
        ledger["overrides"] = [
            {
                "subject_id": "cr-000000",
                "evidence_id": "cr-000000",
                "rationale": "The solver wants to proceed anyway.",
            }
        ]
        self._commit_intent(service, ledger)

        with self.assertRaisesRegex(WorkbenchFailure, "unresolved_decision_obligations"):
            service.require_finalizable(candidate.snapshot_id, critic_review=critic)

    def test_adverse_critic_requires_revision(self) -> None:
        service, candidate = self._linked_candidate()

        for index, recommendation in enumerate(("revise", "investigate")):
            with self.subTest(recommendation=recommendation):
                critic = self._critic_record(
                    recommendation, evidence_id=f"cr-{index:06d}"
                )
                self._register_critic(service, critic)
                with self.assertRaisesRegex(WorkbenchFailure, "critic_revision_required"):
                    service.require_finalizable(
                        candidate.snapshot_id,
                        critic_review=critic,
                    )

    def test_adverse_critic_rejects_evidence_linked_solver_override(self) -> None:
        service, candidate = self._linked_candidate()
        critic = self._critic_record("revise")
        self._register_critic(service, critic)
        ledger = minimal_v2_ledger()
        ledger["overrides"] = [
            {
                "subject_id": "cr-000000",
                "evidence_id": "cr-000000",
                "rationale": "The critic assumes an unsupported free suspension.",
            }
        ]
        self._commit_intent(service, ledger)

        with self.assertRaisesRegex(WorkbenchFailure, "critic_revision_required"):
            service.require_finalizable(candidate.snapshot_id, critic_review=critic)

    def test_new_candidate_requires_its_own_critic_despite_later_revision(self) -> None:
        service, _ = self._linked_candidate()
        critic = self._critic_record("revise")
        self._register_critic(service, critic)
        ledger = minimal_v2_ledger()
        ledger["hypotheses"][0]["rationale"] = (
            "Revised after critic evidence cr-000000."
        )
        ledger["hypotheses"][0]["evidence"].append("cr-000000")
        self._commit_intent(service, ledger)
        trial = self.controller.try_action("translate", vector=(0.1, 0, 0))
        revised = service.keep_trial(trial.trial_id)

        self.assertEqual(revised.intent_revision_id, "i-000001")
        with self.assertRaisesRegex(WorkbenchFailure, "critic_snapshot_mismatch"):
            service.require_finalizable(revised.snapshot_id, critic_review=critic)

    def test_critic_approval_cannot_be_reused_for_unrevised_snapshot(self) -> None:
        service, _ = self._linked_candidate()
        critic = self._critic_record("finalize")
        self._register_critic(service, critic)
        second_trial = self.controller.try_action("noop_probe")
        second = service.keep_trial(second_trial.trial_id)

        with self.assertRaisesRegex(WorkbenchFailure, "critic_snapshot_mismatch"):
            service.require_finalizable(second.snapshot_id, critic_review=critic)

    def test_finalization_preserves_valid_historical_target_handles(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        ledger = minimal_v2_ledger()
        ledger["hypotheses"][0]["target_handles"] = [
            asdict(service.geometry.entities("face")[0])
        ]
        self._commit_intent(service, ledger)
        trial = self.controller.try_action("noop_probe")
        candidate = service.keep_trial(trial.trial_id)

        resolution = service.require_finalizable(candidate.snapshot_id)

        self.assertEqual(resolution["response_kind"], "no_critic")

    def test_promotion_rejects_working_handle_from_prior_snapshot(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)
        start_face = asdict(service.geometry.entities("face")[0])
        self._commit_intent(service, minimal_v2_ledger())
        first_trial = self.controller.try_action("noop_probe")
        service.keep_trial(first_trial.trial_id)
        ledger = minimal_v2_ledger()
        ledger["hypotheses"][0]["target_handles"] = [start_face]
        ledger["hypotheses"][0]["rationale"] = "Stale target retained deliberately."
        self._commit_intent(service, ledger)
        second_trial = self.controller.try_action("noop_probe")

        with self.assertRaisesRegex(WorkbenchFailure, "stale_selection"):
            service.keep_trial(second_trial.trial_id)

    def test_valid_starter_allows_review_before_working_hypothesis(self) -> None:
        service = WorkbenchService(self.controller, run_mode="strict")
        self.addCleanup(service.close)

        with self.assertRaisesRegex(WorkbenchFailure, "unknown_trial"):
            service._review_trial("t-999999")

    def test_checkout_is_explicit_and_preserves_branch_history(self) -> None:
        trial = self.controller.try_code(VALID_EDIT)
        self.controller.keep(trial.trial_id)

        restored = self.controller.checkout("s-000000")

        self.assertEqual(restored.snapshot_id, "s-000000")
        self.assertEqual(len(self.controller.snapshots), 2)

    def test_discard_preserves_trial_but_prevents_keep(self) -> None:
        trial = self.controller.try_code(VALID_EDIT)

        discarded = self.controller.discard(trial.trial_id)

        self.assertEqual(discarded.trial_id, trial.trial_id)
        self.assertEqual(self.controller.current.snapshot_id, "s-000000")
        self.assertTrue(trial.candidate_step.is_file())
        with self.assertRaisesRegex(WorkbenchFailure, "trial_decided"):
            self.controller.keep(trial.trial_id)

    def test_keep_requires_trial_parent_to_be_current(self) -> None:
        first = self.controller.try_code(VALID_EDIT)
        second = self.controller.try_action("translate", vector=(0, 5, 0))
        self.controller.keep(first.trial_id)

        with self.assertRaisesRegex(WorkbenchFailure, "trial_parent_mismatch"):
            self.controller.keep(second.trial_id)

        self.controller.checkout("s-000000")
        accepted = self.controller.keep(second.trial_id)
        self.assertEqual(accepted.parent_snapshot_id, "s-000000")

    def test_invalid_trial_cannot_be_kept(self) -> None:
        trial = self.controller.try_code("raise RuntimeError('boom')")

        with self.assertRaisesRegex(WorkbenchFailure, "trial_not_keepable"):
            self.controller.keep(trial.trial_id)

    def test_noop_probe_uses_same_trial_boundary(self) -> None:
        trial = self.controller.try_action("noop_probe")

        self.assertEqual(trial.status, "validated")
        self.assertEqual(trial.summary.to_data(), self.controller.current.summary.to_data())
        self.assertEqual(self.controller.current.snapshot_id, "s-000000")

    def test_chamfer_action_matches_model_facing_handle_contract(self) -> None:
        # Pick the first edge of a box; the action contract itself, not this
        # fixture's aesthetic result, is what this regression protects.
        from src.cad_workbench.geometry import GeometryService

        edge = GeometryService(self.controller).entities("edge")[0]

        trial = self.controller.try_action("chamfer", edges=[edge], distance=0.2)

        self.assertEqual(trial.status, "validated")
        self.assertEqual(trial.label, "action:chamfer")


if __name__ == "__main__":
    unittest.main()
