from __future__ import annotations

import json
import inspect
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.actions import action_catalog, action_source
from src.cad_workbench.contracts import (
    SelectionHandle,
    TaskSpec,
    WorkbenchFailure,
)
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.openai_prompt import (
    LATE_COMMITMENT_SYSTEM_PROMPT,
    LATE_COMMITMENT_SYSTEM_PROMPT_VERSION,
    build_initial_input,
)


class TypedActionContractTests(unittest.TestCase):
    def test_catalog_documents_exact_chamfer_contract(self) -> None:
        catalog = action_catalog()

        chamfer = next(item for item in catalog if item["name"] == "chamfer")
        self.assertEqual(chamfer["required_parameters"], ["edges", "distance"])
        self.assertIn("SelectionHandle", chamfer["parameters"]["edges"])
        self.assertIn("workspace.try_action('chamfer'", chamfer["example"])

    def test_chamfer_source_uses_snapshot_bound_edge_indices(self) -> None:
        edges = [
            SelectionHandle("s-000004", "edge", 3, "abc"),
            SelectionHandle("s-000004", "edge", 7, "def"),
        ]

        source = action_source(
            "chamfer",
            {"edges": edges, "distance": 0.2},
            snapshot_id="s-000004",
        )

        self.assertIn("def my_cad_function(args):", source)
        self.assertIn("args['input_file']", source)
        self.assertIn("indices = (3, 7)", source)
        self.assertIn(".chamfer(0.2)", source)

    def test_chamfer_rejects_stale_non_edge_and_invalid_distance(self) -> None:
        valid = SelectionHandle("s-000004", "edge", 3, "abc")
        stale = SelectionHandle("s-000003", "edge", 3, "abc")
        face = SelectionHandle("s-000004", "face", 3, "abc")

        for parameters in (
            {"edges": [stale], "distance": 0.2},
            {"edges": [face], "distance": 0.2},
            {"edges": [valid], "distance": 0.0},
            {"edges": [], "distance": 0.2},
        ):
            with self.subTest(parameters=parameters):
                with self.assertRaisesRegex(WorkbenchFailure, "invalid_action"):
                    action_source(
                        "chamfer", parameters, snapshot_id="s-000004"
                    )


class PromptDiscoverabilityTests(unittest.TestCase):
    def test_initial_observation_accepts_the_shared_start_context(self) -> None:
        self.assertIn(
            "shared_start_context",
            inspect.signature(build_initial_input).parameters,
        )

    def test_workspace_help_is_structured_and_exact(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
            task = TaskSpec("task", "Chamfer edges.", "edit", "box", step)
            controller = WorkbenchController.start(
                task, root / "case", python_executable=Path(__import__("sys").executable)
            )
            service = WorkbenchService(controller, run_mode="strict")
            self.addCleanup(service.close)

            help_data = service.dispatch("workspace_help", (), {})

        self.assertEqual(
            help_data["signatures"]["compare_trials"],
            "workspace.compare_trials(trial_ids, *, views)",
        )
        self.assertEqual(help_data["entity_kinds"], ["body", "face", "edge"])
        self.assertIn("toprightiso", help_data["standard_views"])
        self.assertEqual(help_data["evidence_prefixes"]["cmp-"], "trial comparison")
        self.assertEqual(
            help_data["evidence_prefixes"]["a-"], "seven-view Autodesk atlas"
        )
        self.assertIn("view.atlas", help_data["signatures"]["views"])
        self.assertNotIn("intent_paths", help_data)
    def test_prompt_contains_score_first_candidate_contract(self) -> None:
        self.assertIn("late-commitment", LATE_COMMITMENT_SYSTEM_PROMPT_VERSION)
        self.assertIn("my_cad_function(args)", LATE_COMMITMENT_SYSTEM_PROMPT)
        self.assertIn('args["input_file"]', LATE_COMMITMENT_SYSTEM_PROMPT)
        self.assertIn("workspace.review_trial", LATE_COMMITMENT_SYSTEM_PROMPT)
        self.assertIn("workspace.compare_trials", LATE_COMMITMENT_SYSTEM_PROMPT)
        self.assertIn("submit_candidate_portfolio", LATE_COMMITMENT_SYSTEM_PROMPT)
        self.assertNotIn("finish_snapshot", LATE_COMMITMENT_SYSTEM_PROMPT)

    def test_initial_observation_contains_machine_readable_action_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
            task = TaskSpec("task", "Chamfer edges.", "edit", "box", step)
            controller = WorkbenchController.start(
                task, root / "case", python_executable=Path(__import__("sys").executable)
            )
            # Initial input only needs the record metadata; rendering is tested
            # independently by the viewport suite.
            from src.cad_workbench.contracts import CameraState, RenderRecord

            render = RenderRecord(
                "r-0",
                controller.current.snapshot_id,
                root / "unused.png",
                CameraState(
                    "orthographic",
                    (1.0, 1.0, 1.0),
                    (-1.0, -1.0, -1.0),
                    (0.0, 0.0, 1.0),
                    (0.0, 0.0, 0.0),
                    1.0,
                    64,
                    64,
                ),
            )

            items = build_initial_input(
                task,
                controller.current,
                render,
                [],
                budget_status=None,
            )
            observation = json.loads(items[0]["content"][0]["text"])

        self.assertEqual(observation["typed_actions"], action_catalog(physical_units=True))
        self.assertIn("candidate_code_contract", observation["transaction"])
        self.assertIn("start_context", observation["available_python_objects"])
        self.assertNotIn("problem", observation["available_python_objects"])
        self.assertNotIn("intent_path", observation["available_python_objects"])
        self.assertEqual(
            observation["decision_authority"]["portfolio_tool"],
            "submit_candidate_portfolio",
        )
        self.assertEqual(
            observation["transaction"]["candidate_comparison"],
            "workspace.compare_trials",
        )


if __name__ == "__main__":
    unittest.main()
