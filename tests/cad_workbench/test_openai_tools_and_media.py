from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.cad_workbench.budget import BudgetGuard
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from src.cad_workbench.openai_media import RenderAttachmentBuilder
from src.cad_workbench.openai_tools import (
    OPENAI_WORKBENCH_TOOLS,
    OpenAIToolRouter,
    openai_workbench_tools,
)
from src.cad_workbench.run_ledger import RunLedger
from src.cad_workbench.runtime import WorkbenchRuntime
from src.cad_workbench.worker import PersistentWorker
from tests.cad_workbench.render_fakes import install_fast_rendering
from tests.cad_workbench.test_intent import minimal_v2_ledger


class OpenAIToolSchemaTests(unittest.TestCase):
    def test_tools_are_strict_closed_and_exactly_scoped(self) -> None:
        names = [tool["name"] for tool in OPENAI_WORKBENCH_TOOLS]

        self.assertEqual(
            names,
            ["python_exec", "python_eval", "workbench_status", "finish_snapshot"],
        )
        expected_required = {
            "python_exec": ["source"],
            "python_eval": ["expression"],
            "workbench_status": [],
            "finish_snapshot": ["snapshot_id"],
        }
        for tool in OPENAI_WORKBENCH_TOOLS:
            self.assertTrue(tool["strict"])
            self.assertFalse(tool["parameters"]["additionalProperties"])
            self.assertEqual(
                tool["parameters"]["required"], expected_required[tool["name"]]
            )

    def test_minimal_profile_adds_one_legacy_free_decision_tool(self) -> None:
        tools = openai_workbench_tools("minimal_adaptive")
        names = [tool["name"] for tool in tools]

        self.assertEqual(names.count("record_edit_decision"), 1)
        schema_text = json.dumps(
            next(tool for tool in tools if tool["name"] == "record_edit_decision"),
            sort_keys=True,
        )
        for legacy_term in ("question", "finding", "obligation", "intent"):
            with self.subTest(legacy_term=legacy_term):
                self.assertNotIn(legacy_term, schema_text.lower())
        legacy_finish = next(
            tool for tool in openai_workbench_tools("legacy")
            if tool["name"] == "finish_snapshot"
        )
        minimal_finish = next(
            tool for tool in tools if tool["name"] == "finish_snapshot"
        )
        self.assertIn("call again", legacy_finish["description"])
        self.assertIn("immediately materializes", minimal_finish["description"])


class OpenAIToolRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        install_fast_rendering(self)
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        task = TaskSpec("tool-task", "Move the box.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.guard = BudgetGuard(
            max_trials=8, max_renders=24, max_wall_time_seconds=300
        )
        self.service = WorkbenchService(
            self.controller,
            viewport_size=(64, 64),
            budget_guard=self.guard,
            allow_worker_finish=False,
        )
        self.worker = PersistentWorker(
            self.controller.store.root, self.service
        ).start()
        self.runtime = WorkbenchRuntime(self.controller, self.service, self.worker)
        self.config = OpenAIOrchestratorConfig.live_one_case()
        self.ledger = RunLedger.initialize(
            self.controller.store.root,
            task_id=task.task_id,
            config=self.config,
        )
        self.router = OpenAIToolRouter(
            self.runtime,
            self.ledger,
            max_output_chars=256,
        )

    def tearDown(self) -> None:
        self.runtime.worker.shutdown()
        self.service.close()
        self.temp_dir.cleanup()

    def enable_required_intent(self) -> None:
        self.worker.shutdown()
        self.service.close()
        self.service = WorkbenchService(
            self.controller,
            viewport_size=(64, 64),
            budget_guard=self.guard,
            allow_worker_finish=False,
            run_mode="strict",
        )
        self.worker = PersistentWorker(
            self.controller.store.root, self.service
        ).start()
        self.runtime = WorkbenchRuntime(self.controller, self.service, self.worker)
        self.router = OpenAIToolRouter(
            self.runtime,
            self.ledger,
            max_output_chars=256,
        )

    def register_authoritative_critic(self, snapshot_id: str = "s-000001") -> None:
        self.service.shadow_contract_projection()
        snapshot = self.controller.store.snapshot(snapshot_id)
        artifact = {
            "evidence_id": "cr-000000",
            "candidate_snapshot_id": snapshot_id,
            "linked_ledger_revision_id": snapshot.intent_revision_id,
            "reviewed_ledger_revision_id": snapshot.intent_revision_id,
            "review": {"recommendation": "finalize"},
            "finding_state": {
                "findings": [],
                "open_blocking_findings": [],
                "disposition_history": [],
            },
        }
        path = self.controller.store.root / "critic/cr-000000/review.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(artifact, indent=2, sort_keys=True) + "\n"
        path.write_text(content, encoding="utf-8")
        self.service.register_critic_evidence(
            "cr-000000",
            artifact,
            path,
            hashlib.sha256(content.encode("utf-8")).hexdigest(),
        )
        resolutions = []
        for item in self.controller.obligations.open():
            selected = item.alternatives[0] if item.alternatives else None
            resolutions.append(
                {
                    "obligation_id": item.obligation_id,
                    "candidate_snapshot_id": snapshot_id,
                    "selected_alternative_id": selected,
                    "rejected_alternative_ids": (
                        item.alternatives[1:] if selected else item.alternatives
                    ),
                    "evidence_ids": ("cr-000000",),
                    "attempted_evidence_ids": (snapshot_id,),
                    "evidence_grade": "MODEL_JUDGMENT",
                }
            )
        self.controller.obligations.apply_transaction(
            additions=(),
            resolutions=tuple(resolutions),
            evidence_catalog={
                "cr-000000": {
                    "grade": "MODEL_JUDGMENT",
                    "candidate_snapshot_id": snapshot_id,
                }
            },
            authority="critic-test-fixture",
        )

    def test_duplicate_call_id_replays_without_repeating_trial(self) -> None:
        source = "trial = workspace.try_action('noop_probe')"

        first = self.router.execute(
            "call-1", "python_exec", json.dumps({"source": source})
        )
        second = self.router.execute(
            "call-1", "python_exec", json.dumps({"source": source})
        )

        self.assertEqual(first, second)
        self.assertEqual(len(self.controller.trials), 1)
        self.assertEqual(first.output["ok"], True)

    def test_minimal_router_registers_harness_scoped_edit_decision(self) -> None:
        router = OpenAIToolRouter(
            self.runtime,
            self.ledger,
            max_output_chars=256,
            architecture_profile="minimal_adaptive",
        )
        arguments = {
            "target": "the box's vertical edges",
            "operation": "chamfer",
            "parameters": ["distance=0.2 mm"],
            "placement": None,
            "orientation": None,
            "extent": "all selected edges",
            "feature_count": 4,
            "preservation": ["preserve unrelated geometry"],
            "material_choices": [],
            "evidence_ids": ["s-000000"],
            "limitations": [],
        }

        execution = router.execute(
            "call-decision", "record_edit_decision", json.dumps(arguments)
        )

        self.assertTrue(execution.output["ok"])
        self.assertEqual(execution.output["result"]["revision_id"], "d-000000")
        self.assertFalse(
            execution.output["result"]["interpretation_challenge_required"]
        )
        decision = self.service.edit_decisions.read("d-000000")
        self.assertEqual(decision.task_id, "tool-task")
        self.assertEqual(decision.source_clauses[0].text, "Move the box.")
        self.assertEqual(decision.operation, "chamfer")

    def test_legacy_router_rejects_decision_tool(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "tool_protocol_error"):
            self.router.execute(
                "call-decision",
                "record_edit_decision",
                json.dumps(
                    {
                        "target": "box",
                        "operation": "move",
                        "parameters": [],
                        "placement": None,
                        "orientation": None,
                        "extent": None,
                        "feature_count": None,
                        "preservation": [],
                        "material_choices": [],
                        "evidence_ids": [],
                        "limitations": [],
                    }
                ),
            )

    def test_timeout_restarts_worker_and_preserves_parent_state(self) -> None:
        self.worker.shutdown()
        self.worker = PersistentWorker(
            self.controller.store.root,
            self.service,
            response_timeout_seconds=0.2,
        ).start()
        self.runtime.worker = self.worker
        self.router = OpenAIToolRouter(
            self.runtime,
            self.ledger,
            max_output_chars=256,
        )
        old_worker = self.worker
        old_pid = old_worker.pid
        old_kernel_id = old_worker.kernel_id
        snapshots_before = tuple(
            snapshot.snapshot_id for snapshot in self.controller.snapshots
        )

        with self.assertRaises(WorkbenchFailure) as caught:
            self.router.execute(
                "call-timeout",
                "python_exec",
                json.dumps({"source": "while True:\n    pass"}),
            )

        self.assertEqual(caught.exception.code, "worker_timeout_recovered")
        self.assertTrue(old_worker.stopped_and_joined)
        self.assertNotEqual(self.runtime.worker.pid, old_pid)
        self.assertNotEqual(self.runtime.worker.kernel_id, old_kernel_id)
        self.assertEqual(
            tuple(snapshot.snapshot_id for snapshot in self.controller.snapshots),
            snapshots_before,
        )
        duplicate = self.router.execute(
            "call-timeout-duplicate",
            "python_exec",
            json.dumps({"source": "while True:\n    pass"}),
        )
        self.assertFalse(duplicate.output["ok"])
        self.assertEqual(
            duplicate.output["error"]["code"],
            "python_query_previously_timed_out",
        )
        recovered = self.router.execute(
            "call-after-timeout",
            "python_eval",
            json.dumps({"expression": "6 * 7"}),
        )
        self.assertEqual(recovered.output["result"]["value"], 42)
        events = [
            json.loads(line)
            for line in self.ledger.events_path.read_text(encoding="utf-8").splitlines()
        ]
        restart = [event for event in events if event["kind"] == "worker_restarted"]
        self.assertEqual(len(restart), 1)
        self.assertEqual(restart[0]["old_kernel_id"], old_kernel_id)
        self.assertEqual(restart[0]["new_kernel_id"], self.runtime.worker.kernel_id)
        self.assertTrue(restart[0]["namespace_lost"])

    def test_worker_exposes_machine_readable_action_catalog(self) -> None:
        execution = self.router.execute(
            "call-actions",
            "python_eval",
            json.dumps({"expression": "workspace.actions"}),
        )

        catalog = execution.output["result"]["value"]
        chamfer = next(item for item in catalog if item["name"] == "chamfer")
        self.assertEqual(chamfer["required_parameters"], ["edges", "distance"])

    def test_duplicate_call_id_with_changed_arguments_is_rejected(self) -> None:
        self.router.execute(
            "call-1", "python_eval", json.dumps({"expression": "1 + 1"})
        )

        with self.assertRaisesRegex(WorkbenchFailure, "tool_protocol_error"):
            self.router.execute(
                "call-1", "python_eval", json.dumps({"expression": "2 + 2"})
            )

    def test_tool_arguments_are_validated_even_when_schema_is_strict(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "tool_protocol_error"):
            self.router.execute(
                "call-1",
                "python_eval",
                json.dumps({"expression": "1 + 1", "extra": True}),
            )

    def test_python_render_result_reports_new_render_id(self) -> None:
        execution = self.router.execute(
            "call-r",
            "python_eval",
            json.dumps({"expression": "view.standard('front')"}),
        )

        self.assertEqual(execution.created_render_ids, ("r-000000",))
        self.assertEqual(execution.output["result"]["value"]["render_id"], "r-000000")

    def test_python_trial_review_reports_and_attaches_new_review_id(self) -> None:
        execution = self.router.execute(
            "call-review",
            "python_exec",
            json.dumps(
                {
                    "source": (
                        "trial = workspace.try_action('translate', vector=(1, 0, 0))\n"
                        "review = workspace.review_trial(trial.trial_id, view='front')\n"
                        "print(review.review_id)"
                    )
                }
            ),
        )

        self.assertEqual(execution.created_review_ids, ("rv-000000",))
        parts = RenderAttachmentBuilder(self.service).for_review_ids(
            execution.created_review_ids
        )
        self.assertEqual(parts[0]["type"], "input_text")
        self.assertIn('"trial_id":"t-000000"', parts[0]["text"])
        self.assertEqual(parts[1]["type"], "input_image")
        self.assertEqual(self.guard.status()["interactive_renders"]["used"], 1)

    def test_python_trial_comparison_attaches_every_same_camera_image(self) -> None:
        execution = self.router.execute(
            "call-compare",
            "python_exec",
            json.dumps(
                {
                    "source": (
                        "left = workspace.try_action('translate', vector=(-1, 0, 0))\n"
                        "right = workspace.try_action('translate', vector=(1, 0, 0))\n"
                        "comparison = workspace.compare_trials("
                        "[left.trial_id, right.trial_id], views=['front'])"
                    )
                }
            ),
        )

        self.assertEqual(execution.created_comparison_ids, ("cmp-000000",))
        parts = RenderAttachmentBuilder(self.service).for_comparison_ids(
            execution.created_comparison_ids
        )
        self.assertEqual([part["type"] for part in parts], [
            "input_text", "input_image", "input_text", "input_image"
        ])
        self.assertIn('"camera":', parts[0]["text"])
        self.assertEqual(self.guard.status()["interactive_renders"]["used"], 2)

    @patch("src.cad_workbench.atlases.render_step_cameras")
    def test_python_atlas_attaches_one_composed_image(self, render) -> None:
        def fake(step_path, outputs, **kwargs):
            paths = {}
            for name, (output_path, camera) in outputs.items():
                output_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (camera.width, camera.height), "white").save(output_path)
                paths[name] = output_path
            return paths

        render.side_effect = fake

        execution = self.router.execute(
            "call-atlas",
            "python_eval",
            json.dumps({"expression": "view.atlas()"}),
        )

        self.assertEqual(execution.created_atlas_ids, ("a-000000",))
        self.assertNotIn("renders", json.dumps(execution.output))
        self.assertNotIn("camera", json.dumps(execution.output))
        parts = RenderAttachmentBuilder(self.service).for_atlas_ids(
            execution.created_atlas_ids
        )
        self.assertEqual([part["type"] for part in parts], ["input_text", "input_image"])
        self.assertIn('"views":["toprightiso"', parts[0]["text"])
        self.assertTrue(parts[1]["image_url"].startswith("data:image/png;base64,"))
        self.assertEqual(self.guard.status()["interactive_renders"]["used"], 7)

        replay = self.router.execute(
            "call-atlas-replay",
            "python_eval",
            json.dumps({"expression": "view.atlas()"}),
        )
        self.assertEqual(replay.created_atlas_ids, ("a-000000",))
        self.assertEqual(render.call_count, 1)
        self.assertEqual(self.guard.status()["interactive_renders"]["used"], 7)

    def test_api_facing_cell_streams_are_bounded(self) -> None:
        execution = self.router.execute(
            "call-print",
            "python_exec",
            json.dumps({"source": "print('x' * 1000)"}),
        )

        self.assertLessEqual(len(execution.output["result"]["stdout"]), 256)
        self.assertTrue(execution.output["result"]["stdout"].endswith("[truncated]"))

    def test_finish_tool_finalizes_an_accepted_snapshot(self) -> None:
        self.router.execute(
            "call-trial",
            "python_exec",
            json.dumps(
                {
                    "source": (
                        "trial = workspace.try_action('noop_probe')\n"
                        "accepted = workspace.keep(trial.trial_id)"
                    )
                }
            ),
        )

        execution = self.router.execute(
            "call-f", "finish_snapshot", '{"snapshot_id":"s-000001"}'
        )

        self.assertTrue(execution.output["ok"])
        self.assertEqual(execution.finalized_snapshot_id, "s-000001")
        self.assertTrue(Path(execution.final_paths["step"]).is_file())
        self.assertTrue(Path(execution.final_paths["workbench"]).is_file())

    def test_finish_tool_enforces_required_intent_before_finalizer(self) -> None:
        self.enable_required_intent()

        with self.assertRaisesRegex(WorkbenchFailure, "intent_missing"):
            self.router.execute(
                "call-f", "finish_snapshot", '{"snapshot_id":"s-000000"}'
            )

        self.assertFalse(
            any(
                path.is_file()
                for path in (self.controller.store.root / "final").rglob("*")
            )
        )

    def test_final_decision_preflight_blocks_final_packet_materialization(self) -> None:
        self.enable_required_intent()
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        self.router.execute("call-edit", "python_exec", json.dumps({"source": source}))
        self.register_authoritative_critic()
        self.controller.intent.final_decision_path.write_text("occupied\n")

        with self.assertRaisesRegex(WorkbenchFailure, "artifact_exists"):
            self.router.execute(
                "call-f", "finish_snapshot", '{"snapshot_id":"s-000001"}'
            )

        self.assertFalse(
            any(
                path.is_file()
                for path in (self.controller.store.root / "final").rglob("*")
            )
        )

    def test_final_decision_commit_failure_rolls_back_final_packet(self) -> None:
        self.enable_required_intent()
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        self.router.execute("call-edit", "python_exec", json.dumps({"source": source}))
        self.register_authoritative_critic()

        with patch.object(
            self.controller.intent,
            "commit_final_decision",
            side_effect=WorkbenchFailure("decision_commit_failed", "simulated"),
        ):
            with self.assertRaisesRegex(WorkbenchFailure, "decision_commit_failed"):
                self.router.execute(
                    "call-f", "finish_snapshot", '{"snapshot_id":"s-000001"}'
                )

        self.assertFalse(
            any(
                path.is_file()
                for path in (self.controller.store.root / "final").rglob("*")
            )
        )
        self.assertFalse(self.controller.intent.final_decision_path.exists())

    def test_finish_event_failure_rolls_back_packet_and_decision(self) -> None:
        self.enable_required_intent()
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        self.router.execute("call-edit", "python_exec", json.dumps({"source": source}))
        self.register_authoritative_critic()

        with patch.object(
            self.controller.store,
            "append_event",
            side_effect=WorkbenchFailure("event_write_failed", "simulated"),
        ):
            with self.assertRaisesRegex(WorkbenchFailure, "event_write_failed"):
                self.router.execute(
                    "call-f", "finish_snapshot", '{"snapshot_id":"s-000001"}'
                )

        self.assertFalse(
            any(
                path.is_file()
                for path in (self.controller.store.root / "final").rglob("*")
            )
        )
        self.assertFalse(self.controller.intent.final_decision_path.exists())
        retry_trial = self.controller.try_action("noop_probe")
        self.assertEqual(retry_trial.status, "validated")

    def test_deferred_finish_replay_does_not_rerun_critic_or_finalize(self) -> None:
        calls: list[str] = []

        def critic(snapshot_id: str) -> dict[str, object]:
            calls.append(snapshot_id)
            review = {
                "recommendation": "finalize", "summary": "ok", "findings": []
            }
            artifact = {
                "evidence_id": "cr-000000",
                "candidate_snapshot_id": snapshot_id,
                "review": review,
                "finding_state": {
                    "findings": [],
                    "open_blocking_findings": [],
                    "disposition_history": [],
                },
            }
            path = self.controller.store.root / "critic/cr-000000/review.json"
            path.parent.mkdir(parents=True)
            content = json.dumps(artifact, sort_keys=True) + "\n"
            path.write_text(content, encoding="utf-8")
            self.service.register_critic_evidence(
                "cr-000000",
                artifact,
                path,
                hashlib.sha256(content.encode()).hexdigest(),
            )
            return {"evidence_id": "cr-000000", "review": review}

        first = self.router.defer_finish(
            "call-review", '{"snapshot_id":"s-000000"}', critic
        )
        replay = self.router.defer_finish(
            "call-review", '{"snapshot_id":"s-000000"}', critic
        )

        self.assertEqual(first, replay)
        self.assertEqual(calls, ["s-000000"])
        self.assertTrue(first.output["result"]["finalization_deferred"])
        self.assertFalse(first.output["ok"])
        self.assertTrue(first.output["executed"])
        self.assertFalse(first.output["finalized"])
        self.assertEqual(first.output["state"], "REVIEW_REQUIRED")
        self.assertEqual(first.output["next_action"], "call_finish_snapshot_again")
        self.assertIsNotNone(first.output["error"])
        self.assertIsNone(first.finalized_snapshot_id)
        self.assertEqual(list((self.controller.store.root / "final").iterdir()), [])

    def test_finish_requires_fresh_critic_when_registered_state_is_missing(self) -> None:
        artifact = {
            "evidence_id": "cr-000000",
            "candidate_snapshot_id": "s-000000",
            "linked_ledger_revision_id": None,
            "review": {"recommendation": "finalize"},
        }
        path = self.controller.store.root / "critic/cr-000000/review.json"
        path.parent.mkdir(parents=True)
        content = json.dumps(artifact, sort_keys=True) + "\n"
        path.write_text(content, encoding="utf-8")
        self.service.register_critic_evidence(
            "cr-000000",
            artifact,
            path,
            hashlib.sha256(content.encode()).hexdigest(),
        )

        self.assertTrue(
            self.router.finish_requires_critic('{"snapshot_id":"s-000000"}')
        )

    def test_deferred_finish_rejects_critic_without_normalized_state(self) -> None:
        def critic(snapshot_id: str) -> dict[str, object]:
            review = {"recommendation": "finalize"}
            artifact = {
                "evidence_id": "cr-000000",
                "candidate_snapshot_id": snapshot_id,
                "review": review,
            }
            path = self.controller.store.root / "critic/cr-000000/review.json"
            path.parent.mkdir(parents=True)
            content = json.dumps(artifact, sort_keys=True) + "\n"
            path.write_text(content, encoding="utf-8")
            self.service.register_critic_evidence(
                "cr-000000",
                artifact,
                path,
                hashlib.sha256(content.encode()).hexdigest(),
            )
            return {"evidence_id": "cr-000000", "review": review}

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_critic_record"):
            self.router.defer_finish(
                "call-review", '{"snapshot_id":"s-000000"}', critic
            )

    def test_deferred_finish_enforces_snapshot_intent_linkage(self) -> None:
        self.enable_required_intent()
        self.controller.intent.draft_path.write_text(
            json.dumps(minimal_v2_ledger()), encoding="utf-8"
        )
        self.controller.intent.commit_draft(evidence_exists=lambda _: True)

        with self.assertRaisesRegex(WorkbenchFailure, "intent_snapshot_unlinked"):
            self.router.defer_finish(
                "call-review",
                '{"snapshot_id":"s-000000"}',
                lambda snapshot_id: {
                    "recommendation": "finalize",
                    "summary": snapshot_id,
                    "findings": [],
                },
            )

    def test_status_is_structured_and_includes_parent_budget(self) -> None:
        execution = self.router.execute("call-s", "workbench_status", "{}")

        self.assertEqual(execution.output["result"]["current_snapshot_id"], "s-000000")
        self.assertEqual(execution.output["result"]["budget"]["trials"]["limit"], 8)

    def test_status_reports_intent_capture_and_snapshot_linkage(self) -> None:
        self.enable_required_intent()
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        self.router.execute("call-edit", "python_exec", json.dumps({"source": source}))

        execution = self.router.execute("call-s", "workbench_status", "{}")
        status = execution.output["result"]

        self.assertIn(status["intent_capture_status"], {"valid", "unchanged"})
        self.assertEqual(status["intent_revision_id"], "i-000000")
        self.assertEqual(status["snapshots"][-1]["intent_revision_id"], "i-000000")
        self.assertEqual(
            status["snapshots"][-1]["intent_hypothesis_id"], "move-body"
        )

    def test_new_render_becomes_exact_base64_input(self) -> None:
        record = self.service.viewport.standard("front")
        parts = RenderAttachmentBuilder(self.service).for_render_ids(
            (record.render_id,)
        )

        self.assertEqual(parts[0]["type"], "input_text")
        self.assertIn(record.render_id, parts[0]["text"])
        self.assertIn('"width":64', parts[0]["text"])
        self.assertEqual(parts[1]["type"], "input_image")
        self.assertTrue(parts[1]["image_url"].startswith("data:image/png;base64,"))

    def test_unknown_render_is_rejected(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "unknown_render"):
            RenderAttachmentBuilder(self.service).for_render_ids(("r-999999",))

    def test_registered_render_symlink_cannot_escape_case_directory(self) -> None:
        record = self.service.viewport.standard("front")
        outside = Path(self.temp_dir.name) / "outside.png"
        outside.write_bytes(record.image_path.read_bytes())
        record.image_path.unlink()
        record.image_path.symlink_to(outside)

        with self.assertRaisesRegex(WorkbenchFailure, "unauthorized_render_path"):
            RenderAttachmentBuilder(self.service).for_render_ids(
                (record.render_id,)
            )


if __name__ == "__main__":
    unittest.main()
