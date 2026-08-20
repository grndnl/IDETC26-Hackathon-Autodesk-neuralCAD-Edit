from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.critic_tools import OPENAI_CRITIC_TOOLS, CriticToolRouter
from tests.cad_workbench.test_intent import minimal_ledger


class CriticToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        step = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(step))
        task = TaskSpec("critic-task", "Translate the box.", "edit", "box", step)
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service = WorkbenchService(self.controller, viewport_size=(64, 64))
        self.addCleanup(self.service.close)
        self.controller.intent.current_path.write_text(
            json.dumps(minimal_ledger()), encoding="utf-8"
        )
        self.controller.intent.capture(evidence_exists=self.service.evidence_exists)
        trial = self.controller.try_action("translate", vector=(1, 0, 0))
        self.controller.keep(trial.trial_id)
        self.router = CriticToolRouter(
            self.service,
            start_snapshot_id="s-000000",
            candidate_snapshot_id="s-000001",
            max_output_chars=4096,
        )
        self.addCleanup(self.router.close)

    def execute(self, call_id: str, name: str, arguments: dict[str, object]):
        return self.router.execute(call_id, name, json.dumps(arguments))

    def test_catalog_is_strict_and_read_only(self) -> None:
        names = {tool["name"] for tool in OPENAI_CRITIC_TOOLS}
        self.assertEqual(
            names,
            {
                "critic_render",
                "critic_render_atlas",
                "critic_list_entities",
                "critic_measure_entities",
                "critic_adjacent",
                "critic_read_evidence",
                "critic_python_exec",
                "critic_python_eval",
            },
        )
        self.assertTrue(
            names.isdisjoint(
                {"try_code", "keep", "checkout", "finish_snapshot"}
            )
        )
        for tool in OPENAI_CRITIC_TOOLS:
            self.assertTrue(tool["strict"])
            self.assertFalse(tool["parameters"]["additionalProperties"])

    def test_python_tools_persist_analysis_without_solver_authority(self) -> None:
        current_id = self.controller.current.snapshot_id
        snapshot_count = len(self.controller.snapshots)
        trial_count = len(self.controller.trials)

        created = self.execute(
            "python-1",
            "critic_python_exec",
            {"source": "derived = candidate.translate((2, 0, 0))"},
        )
        measured = self.execute(
            "python-2",
            "critic_python_eval",
            {"expression": "(derived.val().Volume(), 'workspace' in globals())"},
        )

        self.assertTrue(created.output["ok"])
        self.assertEqual(measured.output["result"]["value"], [6000.0, False])
        self.assertTrue(measured.output["result"]["cell_id"].startswith("pcell-"))
        self.assertEqual(self.controller.current.snapshot_id, current_id)
        self.assertEqual(len(self.controller.snapshots), snapshot_count)
        self.assertEqual(len(self.controller.trials), trial_count)

    @patch("src.cad_workbench.atlases.render_step_cameras")
    def test_atlas_tool_returns_one_matched_seven_view_image(self, render) -> None:
        def fake(step_path, outputs, **kwargs):
            paths = {}
            for name, (output_path, camera) in outputs.items():
                output_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (camera.width, camera.height), "white").save(output_path)
                paths[name] = output_path
            return paths

        render.side_effect = fake

        execution = self.execute(
            "atlas", "critic_render_atlas", {"role": "CANDIDATE"}
        )

        self.assertTrue(execution.output["ok"])
        self.assertEqual(execution.output["result"]["atlas_id"], "a-000000")
        self.assertTrue(execution.output["result"]["matched_framing"])
        self.assertEqual(len(execution.output["result"]["views"]), 7)
        self.assertEqual(len(execution.image_paths), 1)
        self.assertEqual(render.call_count, 1)

    def test_all_tools_preserve_solver_state_and_intent_ledger(self) -> None:
        current_id = self.controller.current.snapshot_id
        snapshot_count = len(self.controller.snapshots)
        trial_count = len(self.controller.trials)
        digest = hashlib.sha256(
            self.controller.intent.current_path.read_bytes()
        ).hexdigest()

        listed = self.execute(
            "list", "critic_list_entities",
            {"role": "START", "kind": "face", "offset": 0, "limit": 2},
        )
        handle = listed.output["result"]["entities"][0]["handle"]
        measured = self.execute(
            "measure", "critic_measure_entities",
            {"role": "START", "handles": [handle]},
        )
        adjacent = self.execute(
            "adjacent", "critic_adjacent",
            {"role": "START", "handle": handle, "kind": "edge"},
        )
        evidence = self.execute(
            "evidence", "critic_read_evidence", {"evidence_id": "s-000000"}
        )
        rendered = self.execute(
            "render", "critic_render", {"role": "CANDIDATE", "view": "front"}
        )

        self.assertEqual(len(measured.output["result"]["measurements"]), 1)
        self.assertEqual(len(adjacent.output["result"]["handles"]), 4)
        self.assertEqual(evidence.output["result"]["evidence_id"], "s-000000")
        self.assertEqual(len(rendered.image_paths), 1)
        self.assertTrue(rendered.image_paths[0].is_file())
        self.assertEqual(self.controller.current.snapshot_id, current_id)
        self.assertEqual(len(self.controller.snapshots), snapshot_count)
        self.assertEqual(len(self.controller.trials), trial_count)
        self.assertEqual(
            hashlib.sha256(self.controller.intent.current_path.read_bytes()).hexdigest(),
            digest,
        )

    def test_role_mismatch_is_returned_as_recoverable_tool_error(self) -> None:
        listed = self.execute(
            "list", "critic_list_entities",
            {"role": "START", "kind": "body", "offset": 0, "limit": 1},
        )
        handle = listed.output["result"]["entities"][0]["handle"]

        measurement = self.execute(
            "measure", "critic_measure_entities",
            {"role": "CANDIDATE", "handles": [handle]},
        )

        self.assertFalse(measurement.output["ok"])
        self.assertEqual(measurement.output["error"]["code"], "stale_selection")

    def test_duplicate_calls_are_idempotent_and_argument_changes_fail(self) -> None:
        arguments = {"role": "START", "kind": "body", "offset": 0, "limit": 1}
        first = self.execute("same", "critic_list_entities", arguments)
        replay = self.execute("same", "critic_list_entities", arguments)

        self.assertIs(first, replay)
        with self.assertRaisesRegex(WorkbenchFailure, "critic_tool_protocol_error"):
            self.execute(
                "same", "critic_list_entities",
                {"role": "START", "kind": "face", "offset": 0, "limit": 1},
            )

    def test_python_timeout_is_recoverable_and_restarts_with_bound_models(self) -> None:
        workers = []

        class Worker:
            def __init__(self, **kwargs):
                self.model_paths = kwargs["model_paths"]
                self.kernel_id = f"kernel-{len(workers)}"
                self.stopped_and_joined = False
                workers.append(self)

            def start(self):
                return self

            def execute(self, _command, _source):
                if len(workers) == 1:
                    raise WorkbenchFailure(
                        "analysis_worker_timeout", "cell exceeded deadline"
                    )
                return {
                    "status": "ok",
                    "value": 6000.0,
                    "stdout": "",
                    "stderr": "",
                    "exception": None,
                }

            def shutdown(self):
                self.stopped_and_joined = True

        with patch("src.cad_workbench.critic_tools.PersistentAnalysisWorker", Worker):
            timed_out = self.execute(
                "python-timeout", "critic_python_eval", {"expression": "1 / 0"}
            )
            duplicate = self.execute(
                "python-timeout-duplicate",
                "critic_python_eval",
                {"expression": "1 / 0"},
            )
            recovered = self.execute(
                "python-retry",
                "critic_python_eval",
                {"expression": "candidate.val().Volume()"},
            )

        self.assertFalse(timed_out.output["ok"])
        self.assertEqual(
            timed_out.output["error"]["code"], "analysis_worker_timeout"
        )
        self.assertFalse(duplicate.output["ok"])
        self.assertEqual(
            duplicate.output["error"]["code"],
            "analysis_query_previously_timed_out",
        )
        self.assertFalse(duplicate.output["result"]["analysis_tools_disabled"])
        self.assertFalse(duplicate.output["result"]["worker_restarted"])
        self.assertEqual(duplicate.output["result"]["analysis_timeout_count"], 1)
        self.assertTrue(workers[0].stopped_and_joined)
        self.assertEqual(len(workers), 2)
        self.assertEqual(set(workers[1].model_paths), {"START", "CANDIDATE"})
        self.assertTrue(recovered.output["ok"])
        self.assertEqual(recovered.output["result"]["value"], 6000.0)

    def test_second_python_timeout_disables_further_python_tools(self) -> None:
        class Worker:
            def __init__(self, **_kwargs):
                self.kernel_id = "timeout-kernel"

            def start(self):
                return self

            def execute(self, _command, _source):
                raise WorkbenchFailure(
                    "analysis_worker_timeout", "cell exceeded deadline"
                )

            def shutdown(self):
                return None

        with patch("src.cad_workbench.critic_tools.PersistentAnalysisWorker", Worker):
            first = self.execute(
                "python-timeout-1", "critic_python_eval", {"expression": "1"}
            )
            second = self.execute(
                "python-timeout-2", "critic_python_eval", {"expression": "2"}
            )
            blocked = self.execute(
                "python-timeout-3", "critic_python_eval", {"expression": "3"}
            )

        self.assertFalse(first.output["result"]["analysis_tools_disabled"])
        self.assertTrue(second.output["result"]["analysis_tools_disabled"])
        self.assertEqual(blocked.output["error"]["code"], "critic_analysis_disabled")
        self.assertFalse(self.router.analysis_tools_available)


if __name__ == "__main__":
    unittest.main()
