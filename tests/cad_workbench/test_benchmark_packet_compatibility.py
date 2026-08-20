from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.contracts import TaskSpec
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.finalizer import STANDARD_VIEWS
from src.scripts.build_instructions_db import read_settings
from src.scripts_benchmark_inference.run_harness import has_valid_output_files


class BenchmarkPacketCompatibilityTests(unittest.TestCase):
    def test_success_packet_is_consumed_by_original_helpers_without_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            start_step = root / "start.step"
            cq.exporters.export(cq.Workplane("XY").box(4, 6, 8), str(start_step))
            task = TaskSpec(
                task_id="request-1",
                request_text="Keep the box.",
                request_type="edit",
                source_name="box",
                start_step=start_step,
            )
            controller = WorkbenchController.start(
                task,
                root / "case",
                python_executable=Path(__import__("sys").executable),
                render_size=(128, 128),
                packet_output_root=root / "outputs",
                packet_user_id="gpt-5.6-sol",
                packet_edit_id="sol-run-1",
                packet_start_time=1000.25,
            )

            result = controller.finish()

            self.assertTrue(
                has_valid_output_files(
                    result.settings_path.parent,
                    required_extensions=("step", "stl", "png"),
                )
            )
            settings = read_settings(result.settings_path)
            self.assertEqual(settings["edit_request_id"], "request-1")
            self.assertEqual(settings["edit_id"], "sol-run-1")
            self.assertEqual(settings["start_time"], 1000.25)
            self.assertIsInstance(settings["end_time"], float)
            self.assertFalse(settings["isHuman"])
            self.assertEqual(settings["userId"], "gpt-5.6-sol")
            self.assertEqual(settings["filename"], str(result.step_path))
            self.assertEqual(
                {path.name for path in result.views.values()},
                {f"tmp_{view}.png" for view in STANDARD_VIEWS},
            )

    def test_failed_packet_is_readable_without_fabricated_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            start_step = root / "start.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 2, 2), str(start_step))
            controller = WorkbenchController.start(
                TaskSpec(
                    "request-failed",
                    "Change the box.",
                    "edit",
                    "box",
                    start_step,
                ),
                root / "case",
                python_executable=Path(__import__("sys").executable),
                render_size=(64, 64),
                packet_output_root=root / "outputs",
                packet_user_id="gpt-5.6-sol",
                packet_edit_id="failed-run-1",
                packet_start_time=2000.5,
                packet_run_mode="strict",
            )

            paths = controller.finalizer.materialize_failed_packet(
                "api_refusal",
                None,
                audit={
                    "last_accepted_snapshot_id": "s-000000",
                    "stage_usage": {},
                },
            )

            settings = read_settings(Path(paths["settings"]))
            self.assertTrue(settings["failed_run"])
            self.assertIsNone(settings["filename"])
            self.assertNotIn("step", paths)
            self.assertNotIn("stl", paths)
            self.assertFalse(
                has_valid_output_files(
                    Path(paths["settings"]).parent,
                    required_extensions=("step", "stl", "png"),
                )
            )
            workbench = json.loads(Path(paths["workbench"]).read_text())
            self.assertEqual(workbench["task_id"], "request-failed")
            self.assertEqual(workbench["request_text"], "Change the box.")


if __name__ == "__main__":
    unittest.main()
