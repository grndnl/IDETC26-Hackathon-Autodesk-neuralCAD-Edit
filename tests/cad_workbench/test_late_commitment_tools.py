from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.late_commitment_runtime import LateCommitmentRuntime
from src.cad_workbench.late_commitment_store import LateCommitmentArtifactStore
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from src.cad_workbench.openai_prompt import build_initial_input, prompt_for_profile
from src.cad_workbench.openai_tools import OpenAIToolRouter, openai_workbench_tools
from src.cad_workbench.run_ledger import RunLedger
from src.cad_workbench.runtime import WorkbenchRuntime
from src.cad_workbench.worker import PersistentWorker
from tests.cad_workbench.render_fakes import install_fast_rendering


class _NeverReview:
    def run(self, *_args, **_kwargs):
        raise AssertionError("Reviewer must not run in a semantic-record tool test")


class LateCommitmentToolTests(unittest.TestCase):
    def setUp(self) -> None:
        install_fast_rendering(self)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        self.task = TaskSpec(
            "late-tools-task",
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
        self.worker = PersistentWorker(self.controller.store.root, self.service).start()
        self.addCleanup(self.worker.shutdown)
        self.addCleanup(self.service.close)
        self.runtime = WorkbenchRuntime(self.controller, self.service, self.worker)
        self.store = LateCommitmentArtifactStore(self.controller.store.root)
        self.late_runtime = LateCommitmentRuntime(
            self.service, self.store, _NeverReview(), _NeverReview()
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
        self.router = OpenAIToolRouter(
            self.runtime,
            self.ledger,
            max_output_chars=2048,
            architecture_profile="late_commitment_portfolio_v2",
            late_commitment_runtime=self.late_runtime,
        )

    def facts_arguments(self) -> dict[str, object]:
        return {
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

    def hypothesis_arguments(self, facts_id="rq-000000") -> dict[str, object]:
        return {
            "request_facts_id": facts_id,
            "interpretation": "Translate the sole body toward negative X.",
            "semantic_signature": {
                "target": "sole body",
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

    def test_new_profile_has_four_closed_semantic_tools_and_no_finish(self) -> None:
        tools = openai_workbench_tools("late_commitment_portfolio_v2")
        names = [tool["name"] for tool in tools]

        self.assertEqual(
            names,
            [
                "python_exec",
                "python_eval",
                "workbench_status",
                "record_request_facts",
                "record_provisional_hypothesis",
                "submit_candidate_portfolio",
                "submit_candidate_repair",
            ],
        )
        for tool in tools:
            self.assertTrue(tool["strict"])
            self.assertFalse(tool["parameters"]["additionalProperties"])
        serialized = json.dumps(tools, sort_keys=True).lower()
        for forbidden in (
            "finish_snapshot",
            "record_edit_decision",
            "human reference",
            "metric",
            "score",
        ):
            self.assertNotIn(forbidden, serialized)

    def test_raw_trial_is_allowed_before_semantic_records(self) -> None:
        result = self.router.execute(
            "call-trial",
            "python_exec",
            json.dumps(
                {
                    "source": (
                        "trial = workspace.try_action(" 
                        "'translate', vector_mm=(-2.0, 0.0, 0.0))"
                    )
                }
            ),
        )

        self.assertTrue(result.output["ok"])
        self.assertEqual(result.created_snapshot_ids, ())
        self.assertEqual(len(self.controller.trials), 1)
        self.assertEqual(len(self.controller.snapshots), 1)

    def test_status_omits_legacy_semantic_authority(self) -> None:
        execution = self.router.execute(
            "call-status", "workbench_status", "{}"
        )

        status = execution.output["result"]
        self.assertNotIn("intent_capture_status", status)
        self.assertNotIn("intent_revision_id", status)
        for snapshot in status["snapshots"]:
            self.assertNotIn("intent_revision_id", snapshot)
            self.assertNotIn("intent_hypothesis_id", snapshot)
            self.assertNotIn("question_revision_id", snapshot)

    def test_parent_assigns_facts_and_hypothesis_identity_and_hashes(self) -> None:
        facts = self.router.execute(
            "call-facts",
            "record_request_facts",
            json.dumps(self.facts_arguments()),
        )
        hypothesis = self.router.execute(
            "call-hypothesis",
            "record_provisional_hypothesis",
            json.dumps(self.hypothesis_arguments()),
        )

        self.assertEqual(facts.output["result"]["facts_id"], "rq-000000")
        stored_facts = self.store.read_request_facts("rq-000000")
        self.assertEqual(stored_facts.request_id, self.task.task_id)
        self.assertEqual(
            stored_facts.request_sha256,
            hashlib.sha256(self.task.request_text.encode()).hexdigest(),
        )
        self.assertEqual(hypothesis.output["result"]["hypothesis_id"], "h-000000")
        stored_hypothesis = self.store.read_hypothesis("h-000000")
        self.assertEqual(stored_hypothesis.request_facts_id, "rq-000000")

    def test_model_authored_authority_and_unknown_references_are_rejected(self) -> None:
        invalid = {**self.facts_arguments(), "facts_id": "rq-model"}
        with self.assertRaisesRegex(WorkbenchFailure, "strict schema"):
            self.router.execute(
                "call-invalid-facts", "record_request_facts", json.dumps(invalid)
            )
        with self.assertRaisesRegex(WorkbenchFailure, "hypothesis"):
            self.router.execute(
                "call-unknown-hypothesis",
                "record_provisional_hypothesis",
                json.dumps(self.hypothesis_arguments("rq-999999")),
            )

    def test_python_namespace_omits_promotion_completion_and_legacy_authority(self) -> None:
        names = self.worker.client().eval(
            "sorted(name for name in globals() if not name.startswith('_'))"
        ).value
        capabilities = self.worker.client().eval(
            "(hasattr(workspace, 'keep'), hasattr(workspace, 'finish'))"
        ).value

        self.assertEqual(capabilities, [False, False])
        for forbidden in (
            "grounding",
            "intent",
            "questions",
            "intent_path",
            "intent_draft_path",
            "intent_current_path",
        ):
            self.assertNotIn(forbidden, names)
        help_record = self.worker.client().eval("workspace.help()").value
        self.assertNotIn("keep", help_record["signatures"])
        self.assertNotIn("intent", help_record["signatures"])
        self.assertNotIn("intent_paths", help_record)

    def test_initial_packet_and_prompt_describe_parent_owned_late_commitment(self) -> None:
        version, prompt = prompt_for_profile("late_commitment_portfolio_v2")
        render = self.service.viewport.standard("toprightiso")
        packet = build_initial_input(
            self.task,
            self.controller.current,
            render,
            [],
            None,
            shared_start_context=self.service.shared_start_context().to_agent_data(),
            architecture_profile="late_commitment_portfolio_v2",
        )
        observation = json.loads(packet[0]["content"][0]["text"])

        self.assertIn("late-commitment", version)
        self.assertIn("v2.6-score-first-compact", version)
        self.assertIn("factor", prompt.lower())
        self.assertIn("one or two", prompt.lower())
        self.assertIn("least-assumptive construction", prompt)
        self.assertIn("functional relationships", prompt)
        self.assertIn("requested outcome", prompt)
        self.assertNotIn("whole available envelope", prompt)
        self.assertNotIn("raised relief", prompt)
        self.assertNotIn("recessed or cut", prompt)
        self.assertNotIn("fasteners", prompt)
        self.assertNotIn("retainers", prompt)
        self.assertNotIn("hidden passages", prompt)
        self.assertIn("named rendered view", prompt)
        self.assertNotIn("operation_basis", prompt)
        self.assertNotIn("operation class", prompt)
        self.assertIn("same Reviewer role", prompt)
        self.assertNotIn("different fresh Reviewer", prompt)
        self.assertNotIn("finish_snapshot", prompt)
        self.assertEqual(
            observation["transaction"]["acceptance"],
            "parent selection and exact-trial verification",
        )
        self.assertEqual(
            observation["transaction"]["completion"],
            "automatic after accepted exact-trial verification",
        )
        self.assertNotIn("workspace.keep", json.dumps(observation))


if __name__ == "__main__":
    unittest.main()
