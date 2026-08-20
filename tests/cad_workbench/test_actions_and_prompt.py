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
    MINIMAL_ADAPTIVE_SYSTEM_PROMPT,
    MINIMAL_ADAPTIVE_SYSTEM_PROMPT_VERSION,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_VERSION,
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
        self.assertTrue(help_data["intent_paths"]["current"].endswith("intent/current.json"))
        self.assertTrue(help_data["intent_paths"]["draft"].endswith("intent/draft.json"))
        self.assertTrue(help_data["intent_paths"]["schema"].endswith("intent/schema.json"))
    def test_prompt_contains_executable_candidate_contract(self) -> None:
        self.assertEqual(SYSTEM_PROMPT_VERSION, "openai-cad-workbench-v9")
        self.assertIn("def my_cad_function(args):", SYSTEM_PROMPT)
        self.assertIn('args["input_file"]', SYSTEM_PROMPT)
        self.assertIn("workspace.actions", SYSTEM_PROMPT)
        self.assertIn("workspace.review_trial", SYSTEM_PROMPT)
        self.assertIn("workspace.compare_trials", SYSTEM_PROMPT)
        self.assertIn("workspace.compare_atlas", SYSTEM_PROMPT)
        self.assertIn("view.atlas()", SYSTEM_PROMPT)
        self.assertIn("workspace.help()", SYSTEM_PROMPT)
        self.assertIn("intent_path", SYSTEM_PROMPT)
        self.assertNotIn("grounding, problem, intent", SYSTEM_PROMPT)
        self.assertIn("intent.commit_draft()", SYSTEM_PROMPT)
        self.assertIn("natural-language prose in claim", SYSTEM_PROMPT)
        self.assertIn("interpretation_scout", SYSTEM_PROMPT)
        self.assertIn("advisory evidence", SYSTEM_PROMPT)
        self.assertIn("revisable hypotheses", SYSTEM_PROMPT)
        self.assertIn("explicit request constraints", SYSTEM_PROMPT)
        self.assertIn("failure modes", SYSTEM_PROMPT)
        self.assertIn("cheap evidence", SYSTEM_PROMPT)
        self.assertNotIn("always use the top view", SYSTEM_PROMPT.lower())

    def test_minimal_prompt_has_one_decision_authority_and_no_legacy_protocol(self) -> None:
        self.assertEqual(
            MINIMAL_ADAPTIVE_SYSTEM_PROMPT_VERSION,
            "openai-cad-workbench-minimal-adaptive-v3",
        )
        self.assertIn("record_edit_decision", MINIMAL_ADAPTIVE_SYSTEM_PROMPT)
        self.assertIn("canonical EditDecision", MINIMAL_ADAPTIVE_SYSTEM_PROMPT)
        self.assertIn("implementation retries", MINIMAL_ADAPTIVE_SYSTEM_PROMPT)
        self.assertIn("two validated competing candidates", MINIMAL_ADAPTIVE_SYSTEM_PROMPT)
        for legacy_term in (
            "intent.commit_draft",
            "interpretation_scout",
            "questions.open",
            "obligations",
            "grounding.add",
        ):
            with self.subTest(legacy_term=legacy_term):
                self.assertNotIn(legacy_term, MINIMAL_ADAPTIVE_SYSTEM_PROMPT)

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
                request_contract_shadow={
                    "authoritative": True,
                    "authority": "decision-obligations-v1",
                    "legacy_authority": False,
                    "active_clauses": [],
                    "unknown_dimensions": [],
                    "evidence_ids": [],
                },
            )
            observation = json.loads(items[0]["content"][0]["text"])

        self.assertEqual(observation["typed_actions"], action_catalog())
        self.assertTrue(observation["request_contract_shadow"]["authoritative"])
        self.assertEqual(
            observation["request_contract_shadow"]["authority"],
            "decision-obligations-v1",
        )
        self.assertIn("candidate_code_contract", observation["transaction"])
        self.assertIn("intent_path", observation["available_python_objects"])
        self.assertNotIn("problem", observation["available_python_objects"])
        self.assertEqual(observation["intent_ledger"]["schema_version"], 3)
        self.assertEqual(
            observation["intent_ledger"]["write_target"], "intent_path"
        )
        self.assertEqual(
            observation["intent_ledger"]["commit_api"], "intent.commit_draft"
        )
        self.assertEqual(
            observation["intent_ledger"]["schema_path"], "intent/schema.json"
        )
        self.assertTrue(observation["intent_ledger"]["valid_starter_exists"])
        self.assertEqual(
            observation["transaction"]["candidate_comparison"],
            "workspace.compare_trials",
        )

    def test_minimal_initial_observation_exposes_only_canonical_decision_authority(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
            task = TaskSpec("task", "Chamfer edges.", "edit", "box", step)
            controller = WorkbenchController.start(
                task, root / "case", python_executable=Path(__import__("sys").executable)
            )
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
                architecture_profile="minimal_adaptive",
                interpretation_scout={"must_not": "leak"},
                request_contract_shadow={"must_not": "leak"},
            )
            observation = json.loads(items[0]["content"][0]["text"])

        self.assertEqual(observation["architecture_profile"], "minimal_adaptive")
        self.assertTrue(observation["start_validation"]["is_valid"])
        self.assertEqual(
            observation["structural_policy"],
            {
                "strict_brep_validity_is_reported": True,
                "inherited_start_warnings_are_allowed": True,
                "candidate_warning_regressions_are_rejected": True,
            },
        )
        self.assertEqual(
            observation["decision_authority"]["register_tool"],
            "record_edit_decision",
        )
        self.assertNotIn("intent_ledger", observation)
        self.assertNotIn("interpretation_scout", observation)
        self.assertNotIn("request_contract_shadow", observation)
        self.assertNotIn("intent", observation["available_python_objects"])
        self.assertNotIn("questions", observation["available_python_objects"])


if __name__ == "__main__":
    unittest.main()
