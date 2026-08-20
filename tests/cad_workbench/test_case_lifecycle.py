from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.case_lifecycle import CaseLifecycle
from src.cad_workbench.contracts import WorkbenchFailure


class CaseLifecycleTests(unittest.TestCase):
    def test_case_has_one_way_atomic_terminal_transition(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "case"
            root.mkdir()
            lifecycle = CaseLifecycle.start(root, task_id="task-1")

            running = json.loads(lifecycle.path.read_text(encoding="utf-8"))
            self.assertEqual(running["state"], "RUNNING")
            self.assertIsNone(running["ended_at"])

            lifecycle.finish("SUCCEEDED", stop_reason="finalized")
            terminal = json.loads(lifecycle.path.read_text(encoding="utf-8"))
            self.assertEqual(terminal["state"], "SUCCEEDED")
            self.assertEqual(terminal["stop_reason"], "finalized")
            self.assertIsInstance(terminal["ended_at"], float)

            with self.assertRaisesRegex(WorkbenchFailure, "case_already_terminal"):
                lifecycle.finish("FAILED", stop_reason="late failure")

    def test_invalid_terminal_state_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "case"
            root.mkdir()
            lifecycle = CaseLifecycle.start(root, task_id="task-1")

            with self.assertRaisesRegex(ValueError, "terminal state"):
                lifecycle.finish("RUNNING", stop_reason="not terminal")


if __name__ == "__main__":
    unittest.main()
