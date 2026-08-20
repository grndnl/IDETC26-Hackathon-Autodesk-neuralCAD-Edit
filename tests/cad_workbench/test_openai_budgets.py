from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.budget import BudgetGuard
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.worker import PersistentWorker


class OpenAIBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        task = TaskSpec("budget-task", "Inspect the box.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service: WorkbenchService | None = None
        self.worker: PersistentWorker | None = None

    def tearDown(self) -> None:
        if self.worker is not None:
            self.worker.shutdown()
        if self.service is not None:
            self.service.close()
        self.temp_dir.cleanup()

    def test_one_cell_cannot_exceed_trial_budget(self) -> None:
        guard = BudgetGuard(max_trials=1, max_renders=2, max_wall_time_seconds=60)
        self.service = WorkbenchService(self.controller, budget_guard=guard)
        self.worker = PersistentWorker(
            self.controller.store.root, self.service
        ).start()

        result = self.worker.client().exec(
            "a = workspace.try_action('noop_probe')\n"
            "b = workspace.try_action('noop_probe')"
        )

        self.assertIn("trial_budget_exhausted", result.exception)
        self.assertEqual(len(self.controller.trials), 1)
        self.assertEqual(guard.status()["trials"]["used"], 1)

    def test_unlimited_guard_counts_without_stopping(self) -> None:
        now = [100.0]
        guard = BudgetGuard(
            max_trials=None,
            max_renders=None,
            max_wall_time_seconds=None,
            clock=lambda: now[0],
        )

        guard.reserve_dispatch("workspace_try_action")
        guard.reserve_dispatch("workspace_try_code")
        guard.reserve_dispatch("view_standard")
        guard.reserve_dispatch("view_render")
        now[0] = 100100.0
        guard.require_time_remaining()

        self.assertEqual(
            guard.status(),
            {
                "trials": {"used": 2, "limit": None, "remaining": None},
                "interactive_renders": {
                    "used": 2,
                    "limit": None,
                    "remaining": None,
                },
                "wall_time_seconds": {
                    "elapsed": 100000.0,
                    "limit": None,
                    "remaining": None,
                },
            },
        )

    def test_failed_attempt_still_consumes_its_reservation(self) -> None:
        guard = BudgetGuard(max_trials=1, max_renders=1, max_wall_time_seconds=60)
        self.service = WorkbenchService(self.controller, budget_guard=guard)

        with self.assertRaisesRegex(WorkbenchFailure, "unknown_action"):
            self.service.dispatch(
                "workspace_try_action", ("does-not-exist",), {}
            )
        with self.assertRaisesRegex(WorkbenchFailure, "trial_budget_exhausted"):
            self.service.dispatch("workspace_try_action", ("noop_probe",), {})

    def test_interactive_renders_consume_budget_but_final_views_do_not(self) -> None:
        guard = BudgetGuard(max_trials=1, max_renders=1, max_wall_time_seconds=60)
        self.service = WorkbenchService(
            self.controller,
            budget_guard=guard,
            viewport_size=(64, 64),
        )

        self.service.viewport.standard("toprightiso")
        with self.assertRaisesRegex(WorkbenchFailure, "render_budget_exhausted"):
            self.service.viewport.standard("front")

        self.controller.finish("s-000000")

        final_root = self.controller.store.root / "final"
        self.assertEqual(len(list(final_root.rglob("tmp_*.png"))), 7)
        self.assertEqual(guard.status()["interactive_renders"]["used"], 1)

    def test_wall_time_is_checked_before_a_dispatch(self) -> None:
        now = [100.0]
        guard = BudgetGuard(
            max_trials=1,
            max_renders=1,
            max_wall_time_seconds=10,
            clock=lambda: now[0],
        )
        self.service = WorkbenchService(self.controller, budget_guard=guard)
        now[0] = 110.0

        with self.assertRaisesRegex(WorkbenchFailure, "wall_time_budget_exhausted"):
            self.service.dispatch("case_summary", (), {})


if __name__ == "__main__":
    unittest.main()
