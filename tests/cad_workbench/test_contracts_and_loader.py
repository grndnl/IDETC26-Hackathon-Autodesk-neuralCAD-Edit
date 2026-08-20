from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.contracts import SelectionHandle, WorkbenchFailure
from src.cad_workbench.task_loader import load_text_task


class TaskLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_root = Path(self.temp_dir.name)
        (self.dataset_root / "breps").mkdir()
        (self.dataset_root / "breps" / "source.step").write_text(
            "ISO-10303-21;", encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _row(self) -> dict[str, object]:
        return {
            "request": "req-1",
            "request_text": "Chamfer the hole.",
            "request_type": "edit",
            "file_name": "part",
            "brep_start_path": [
                ["breps/source.f3d"],
                ["breps/source.step"],
            ],
            "views": [],
        }

    def test_load_text_task_resolves_nested_step_path(self) -> None:
        task = load_text_task(self._row(), self.dataset_root)

        self.assertEqual(task.task_id, "req-1")
        self.assertEqual(task.request_text, "Chamfer the hole.")
        self.assertEqual(task.start_step, self.dataset_root / "breps/source.step")
        self.assertEqual(task.permitted_views, ())

    def test_request_text_preserves_literal_whitespace(self) -> None:
        row = self._row()
        row["request_text"] = "  Chamfer the hole.\n"

        task = load_text_task(row, self.dataset_root)

        self.assertEqual(task.request_text, "  Chamfer the hole.\n")

    def test_load_text_task_rejects_missing_request_text(self) -> None:
        row = self._row()
        row["request_text"] = None

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_task"):
            load_text_task(row, self.dataset_root)

    def test_load_text_task_rejects_step_path_outside_dataset(self) -> None:
        outside = self.dataset_root.parent / "outside.step"
        outside.write_text("ISO-10303-21;", encoding="utf-8")
        self.addCleanup(outside.unlink, missing_ok=True)
        row = self._row()
        row["brep_start_path"] = [[str(outside)]]

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_task"):
            load_text_task(row, self.dataset_root)

    def test_load_text_task_rejects_missing_step_file(self) -> None:
        row = self._row()
        row["brep_start_path"] = [["breps/missing.step"]]

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_task"):
            load_text_task(row, self.dataset_root)


class SelectionHandleTests(unittest.TestCase):
    def test_selection_handle_accepts_its_snapshot(self) -> None:
        handle = SelectionHandle("s-000000", "face", 3, "fingerprint")

        handle.require_snapshot("s-000000")

    def test_selection_handle_rejects_cross_snapshot_use(self) -> None:
        handle = SelectionHandle("s-000000", "face", 3, "fingerprint")

        with self.assertRaisesRegex(WorkbenchFailure, "stale_selection") as caught:
            handle.require_snapshot("s-000001")

        self.assertEqual(caught.exception.code, "stale_selection")
        self.assertEqual(caught.exception.details["handle_snapshot_id"], "s-000000")

    def test_selection_handle_rejects_negative_entity_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "entity_index"):
            SelectionHandle("s-000000", "edge", -1, "fingerprint")


if __name__ == "__main__":
    unittest.main()
