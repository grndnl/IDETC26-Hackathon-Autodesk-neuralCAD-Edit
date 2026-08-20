from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.finalizer import STANDARD_VIEWS, export_canonical_stl
from src.utils.cad_export import export_stl


class FinalizerTests(unittest.TestCase):
    def test_original_exporter_and_view_names_are_pinned(self) -> None:
        self.assertIs(export_canonical_stl, export_stl)
        self.assertEqual(
            STANDARD_VIEWS,
            (
                "toprightiso",
                "front",
                "back",
                "left",
                "right",
                "top",
                "bottom",
            ),
        )

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        start_step = root / "start.step"
        cq.exporters.export(cq.Workplane("XY").box(4, 6, 8), str(start_step))
        task = TaskSpec(
            task_id="task-1",
            request_text="Keep the box.",
            request_type="edit",
            source_name="box",
            start_step=start_step,
        )
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(128, 128),
            packet_output_root=root / "output",
            packet_user_id="test-model",
            packet_edit_id="edit-1",
            packet_start_time=1234.5,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_finish_independently_materializes_required_packet(self) -> None:
        result = self.controller.finish()

        self.assertEqual(result.snapshot_id, "s-000000")
        self.assertTrue(result.step_path.is_file())
        self.assertTrue(result.stl_path.is_file())
        self.assertTrue(result.settings_path.is_file())
        self.assertTrue(result.workbench_path.is_file())
        self.assertEqual(
            result.settings_path.parent,
            Path(self.temp_dir.name) / "output/edit-1/brep_end/1234.5",
        )
        self.assertEqual(set(result.views), set(STANDARD_VIEWS))
        self.assertTrue(all(path.is_file() for path in result.views.values()))
        settings = json.loads(result.settings_path.read_text())
        self.assertEqual(settings["edit_request_id"], "task-1")
        self.assertEqual(settings["edit_id"], "edit-1")
        self.assertEqual(settings["start_time"], 1234.5)
        self.assertGreaterEqual(settings["end_time"], 1234.5)
        self.assertFalse(settings["isHuman"])
        self.assertEqual(settings["userId"], "test-model")
        self.assertEqual(settings["filename"], str(result.step_path))
        self.assertFalse(settings["failed_run"])

        workbench = json.loads(result.workbench_path.read_text())
        self.assertEqual(workbench["selected_snapshot_id"], "s-000000")
        self.assertEqual(workbench["task_id"], "task-1")
        self.assertTrue(workbench["validation"]["is_valid"])
        self.assertTrue(workbench["fallback_noop"])
        self.assertEqual(workbench["semantic_status"], "no_op_failure")
        self.assertEqual(
            set(workbench["artifact_sha256"]),
            {"settings", "step", "stl", *STANDARD_VIEWS},
        )

    def test_finish_rejects_trial_id(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "unknown_snapshot"):
            self.controller.finish("t-000000")

    def test_edited_snapshot_is_not_labeled_as_fallback(self) -> None:
        trial = self.controller.try_action("translate", vector=(1, 0, 0))
        self.controller.keep(trial.trial_id)

        result = self.controller.finish()

        workbench = json.loads(result.workbench_path.read_text())
        self.assertFalse(workbench["fallback_noop"])
        self.assertEqual(
            workbench["semantic_status"], "candidate_not_ground_truth_verified"
        )

    def test_verified_pure_addition_uses_canonical_export(self) -> None:
        trial = self.controller.try_code(
            """
def my_cad_function(args):
    start = cq.importers.importStep(args["input_file"])
    solids = list(start.val().Solids())
    added = cq.Workplane("XY").box(1, 1, 1).translate((4, 0, 0)).val()
    return cq.Compound.makeCompound(solids + [added])
"""
        )
        snapshot = self.controller.keep(trial.trial_id)

        result = self.controller.finalizer.finalize(
            snapshot,
            semantic_resolution={
                "outcome": "VERIFIED",
                "selected_operation": "ADD",
                "unresolved_obligation_ids": [],
            },
            require_views=False,
        )

        self.assertTrue(result.stl_path.is_file())
        workbench = json.loads(result.workbench_path.read_text())
        self.assertNotIn("mesh_export", workbench)

    def test_rollback_removes_only_recorded_packet_files(self) -> None:
        result = self.controller.finish()
        unrelated = result.settings_path.parent / "keep-me.txt"
        unrelated.write_text("owned by caller\n", encoding="utf-8")

        self.controller.finalizer.rollback(result)

        self.assertTrue(unrelated.is_file())
        self.assertFalse(result.step_path.exists())
        self.assertFalse(result.stl_path.exists())
        self.assertFalse(result.settings_path.exists())
        self.assertFalse(result.workbench_path.exists())
        self.assertTrue(all(not path.exists() for path in result.views.values()))

    def test_successful_finish_blocks_new_trials(self) -> None:
        self.controller.finish()

        with self.assertRaisesRegex(WorkbenchFailure, "workbench_finished"):
            self.controller.try_action("noop_probe")


if __name__ == "__main__":
    unittest.main()
