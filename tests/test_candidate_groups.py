"""Candidate-group tests for the vision-to-topology generalization seam."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad import (
    CandidateTargetGroup,
    EditTask,
    Harness,
    HarnessStatus,
    Operation,
    PlanDraft,
    PlannerMetadata,
    TargetSelector,
)
from src.harnesses.neuralcad.compiler import compile_semantic_plan
from src.harnesses.neuralcad.executor import execute_plan
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import build_source_inventory
from src.harnesses.neuralcad.selection import (
    SelectorResolutionError,
    resolve_selector,
)
from src.harnesses.neuralcad.target_group_discovery import discover_target_groups


class RedundantGroupCountPlanner:
    name = "redundant-group-count-planner"
    metadata = PlannerMetadata(model="deterministic-group-count-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": "Round the exact source-frozen edge group.",
            "steps": [
                {
                    "step_id": "round-group",
                    "operation": "fillet_edges",
                    "target_description": "Every edge in TG01.",
                    "target_selector": {
                        "kind": "edge",
                        "scope": "multiple",
                        "count": snapshot.summary.edges,
                        "candidate_group_ids": ["TG01"],
                    },
                    "parameters": {},
                    "rationale": "The count restates the frozen group cardinality.",
                }
            ],
            "constraints": ["Keep one valid solid."],
            "success_criteria": ["Every TG01 edge receives the bound round."],
        }


class CandidateTargetGroupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.step_path = self.root / "box.step"
        shape = cast(cq.Shape, cq.Workplane("XY").box(20, 12, 8).val())
        cq.exporters.export(shape, str(self.step_path))
        self.base_task = EditTask(
            request_id="candidate-group-box",
            instruction="Add 0.5 mm rounds to all edges.",
            step_path=self.step_path,
        )
        self.snapshot = inspect_step(self.base_task)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _task_with_group(self, *, stale: bool = False) -> EditTask:
        edges = tuple(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge"
        )
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=("0" * 64 if stale else self.snapshot.source_sha256),
            member_kind="edge",
            member_handles=edges,
            marker_handles=edges[:2],
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="Every source edge.",
            bound_parameters_by_operation={
                Operation.FILLET_EDGES.value: {
                    "radius_mm": 0.5,
                    "execution_policy": "exact",
                }
            },
            bound_parameter_sources_by_operation={
                Operation.FILLET_EDGES.value: {
                    "radius_mm": "explicit",
                    "execution_policy": "design_policy",
                }
            },
        )
        return self.base_task.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [group.model_dump(mode="json")],
                    "planner_markers": [{"marker_id": "C01", "handle": edges[0]}],
                }
            }
        )

    def test_selector_resolves_exact_hidden_group_members(self) -> None:
        task = self._task_with_group()
        selector = TargetSelector(
            kind="edge",
            candidate_group_ids=("TG01",),
        )
        resolution = resolve_selector(task, self.snapshot, selector)
        expected = tuple(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge"
        )
        self.assertEqual(resolution.handles, expected)
        self.assertIn("source_frozen_candidate_groups=TG01", resolution.rule)

        inventory = build_source_inventory(task, self.snapshot, mode="compact")
        exposed = inventory["candidate_target_groups"]
        self.assertIsInstance(exposed, list)
        self.assertNotIn(expected[0], str(exposed))
        assert isinstance(exposed, list)
        self.assertEqual(exposed[0]["compatible_operations"], ["fillet_edges"])

    def test_exact_group_selector_discards_redundant_model_geometry_guesses(
        self,
    ) -> None:
        selector = TargetSelector.model_validate(
            {
                "kind": "edge",
                "scope": "multiple",
                "count": 12,
                "candidate_group_ids": ["TG01"],
                "view_markers": ["C01"],
                "owner_source_refs": ["S001"],
                "geometry_type": "CIRCLE",
                "rank_by": "largest_area",
            }
        )

        self.assertEqual(selector.candidate_group_ids, ("TG01",))
        self.assertEqual(selector.view_markers, ("C01",))
        self.assertEqual(selector.owner_source_refs, ())
        self.assertIsNone(selector.geometry_type)
        self.assertIsNone(selector.rank_by)

    def test_non_edge_selector_discards_edge_only_filters(self) -> None:
        selector = TargetSelector.model_validate(
            {
                "kind": "face",
                "geometry_type": "PLANE",
                "rank_by": "max_z",
                "corner_kind": "convex",
                "exterior_only": True,
                "shared_support_rank_by": "largest_area",
            }
        )

        self.assertIsNone(selector.corner_kind)
        self.assertFalse(selector.exterior_only)
        self.assertIsNone(selector.shared_support_rank_by)

    def test_solid_selector_accepts_owner_source_ref_dialect(self) -> None:
        selector = TargetSelector(
            kind="solid",
            owner_source_refs=("S001",),
        )

        resolution = resolve_selector(self.base_task, self.snapshot, selector)

        expected = next(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "solid"
        )
        self.assertEqual(resolution.handles, (expected,))

    def test_group_selector_accepts_redundant_matching_view_marker(self) -> None:
        task = self._task_with_group()
        selector = TargetSelector(
            kind="edge",
            candidate_group_ids=("TG01",),
            view_markers=("C01",),
        )
        resolution = resolve_selector(task, self.snapshot, selector)
        self.assertEqual(len(resolution.handles), self.snapshot.summary.edges)

    def test_group_selector_accepts_declared_context_marker(self) -> None:
        face = next(
            feature for feature in self.snapshot.features if feature.kind == "face"
        )
        owner = face.owner_solid_handles[0]
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=self.snapshot.source_sha256,
            member_kind="face",
            member_handles=(face.handle,),
            marker_handles=(face.handle,),
            context_handles=(owner,),
            context_marker_handles=(owner,),
            compatible_operations=(Operation.COPY,),
            operation_target_handles={Operation.COPY.value: (owner,)},
            semantic_summary="A visible face representing its complete owner.",
        )
        task = self.base_task.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [group.model_dump(mode="json")],
                    "planner_markers": [
                        {"marker_id": "C01", "handle": face.handle},
                        {"marker_id": "C02", "handle": owner},
                    ],
                }
            }
        )
        selector = TargetSelector(
            kind="face",
            candidate_group_ids=("TG01",),
            view_markers=("C02",),
        )

        resolution = resolve_selector(task, self.snapshot, selector)

        self.assertEqual(resolution.handles, (face.handle,))

    def test_harness_accepts_matching_group_count_as_redundant_evidence(self) -> None:
        result = Harness(
            planner=RedundantGroupCountPlanner(),
            execute=True,
        ).run(
            self._task_with_group(),
            self.root / "redundant-group-count",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertIsNotNone(result.execution)
        assert result.execution is not None
        self.assertTrue(result.execution.complete)
        self.assertEqual(
            result.execution.steps[0].applied_parameters["applied_edge_count"],
            self.snapshot.summary.edges,
        )

    def test_candidate_group_rejects_a_contradictory_declared_count(self) -> None:
        selector = TargetSelector(
            kind="edge",
            scope="multiple",
            count=self.snapshot.summary.edges - 1,
            candidate_group_ids=("TG01",),
        )

        with self.assertRaisesRegex(
            SelectorResolutionError,
            "declared .* targets.*frozen groups contain",
        ):
            resolve_selector(self._task_with_group(), self.snapshot, selector)

    def test_candidate_group_rejects_single_scope_for_a_group(self) -> None:
        selector = TargetSelector(
            kind="edge",
            scope="single",
            candidate_group_ids=("TG01",),
        )

        with self.assertRaisesRegex(
            SelectorResolutionError,
            "single candidate-group selector",
        ):
            resolve_selector(self._task_with_group(), self.snapshot, selector)

    def test_stale_candidate_group_fails_closed(self) -> None:
        selector = TargetSelector(
            kind="edge",
            candidate_group_ids=("TG01",),
        )
        with self.assertRaisesRegex(SelectorResolutionError, "stale source"):
            resolve_selector(self._task_with_group(stale=True), self.snapshot, selector)

    def test_compiler_binds_group_parameters_without_model_retyping(self) -> None:
        task = self._task_with_group()
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Round every edge.",
                "steps": [
                    {
                        "step_id": "round-all",
                        "operation": "fillet_edges",
                        "target_description": "The exact all-edge candidate group.",
                        "target_selector": {
                            "kind": "edge",
                            "candidate_group_ids": ["TG01"],
                        },
                        "parameters": {},
                        "rationale": "Use the source-frozen complete group.",
                    }
                ],
                "constraints": ["Keep one valid solid."],
                "success_criteria": ["Every source edge receives R0.5."],
            }
        )
        compilation, _ = compile_semantic_plan(task, self.snapshot, draft)
        step = compilation.plan.steps[0]
        self.assertEqual(step.parameters["radius_mm"], 0.5)
        self.assertEqual(step.parameters["execution_policy"], "exact")
        selector = draft.steps[0].target_selector
        assert selector is not None
        self.assertEqual(
            step.target_handles,
            resolve_selector(
                task,
                self.snapshot,
                selector,
            ).handles,
        )

    def test_face_group_projects_to_its_owner_for_component_copy(self) -> None:
        face = next(
            feature for feature in self.snapshot.features if feature.kind == "face"
        )
        owner = face.owner_solid_handles[0]
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=self.snapshot.source_sha256,
            member_kind="face",
            member_handles=(face.handle,),
            marker_handles=(face.handle,),
            context_handles=(owner,),
            compatible_operations=(Operation.COPY,),
            operation_target_handles={Operation.COPY.value: (owner,)},
            semantic_summary="Visible terminal face representing one component.",
        )
        task = self.base_task.model_copy(
            update={
                "metadata": {"candidate_target_groups": [group.model_dump(mode="json")]}
            }
        )
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Copy the represented component once.",
                "steps": [
                    {
                        "step_id": "copy-owner",
                        "operation": "copy",
                        "target_description": "The component represented by TG01.",
                        "target_selector": {
                            "kind": "solid",
                            "candidate_group_ids": ["TG01"],
                        },
                        "parameters": {"translations_xyz_mm": [[25.0, 0.0, 0.0]]},
                        "rationale": "Copy the owner, not one boundary face.",
                    }
                ],
                "constraints": ["Preserve the source component."],
                "success_criteria": ["One translated owner copy exists."],
            }
        )

        compilation, _ = compile_semantic_plan(task, self.snapshot, draft)

        self.assertEqual(compilation.plan.steps[0].target_handles, (owner,))
        self.assertIn(
            "candidate_group_operation_target_projection",
            compilation.steps[0].compiler_rule,
        )

        execution = execute_plan(
            task,
            self.snapshot,
            compilation.plan,
            self.root / "projected-copy",
        )

        self.assertTrue(execution.complete)
        self.assertEqual(execution.output_solids, 2)

    def test_modified_planar_group_rebinds_between_profile_cuts(self) -> None:
        face = max(
            (
                feature
                for feature in self.snapshot.features
                if feature.kind == "face" and feature.geometry_type == "PLANE"
            ),
            key=lambda feature: feature.center_xyz_mm[2],
        )
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=self.snapshot.source_sha256,
            member_kind="face",
            member_handles=(face.handle,),
            marker_handles=(face.handle,),
            compatible_operations=(Operation.EXTRUDE_PROFILE,),
            semantic_summary="The top planar construction host.",
        )
        task = self.base_task.model_copy(
            update={
                "metadata": {"candidate_target_groups": [group.model_dump(mode="json")]}
            }
        )
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Cut two openings on one modified planar host.",
                "steps": [
                    {
                        "step_id": "cut-left",
                        "operation": "extrude_profile",
                        "target_description": "The top construction host.",
                        "target_selector": {
                            "kind": "face",
                            "candidate_group_ids": ["TG01"],
                        },
                        "parameters": {
                            "profile_kind": "circle",
                            "mode": "cut",
                            "depth_mm": 2.0,
                            "radius_mm": 1.0,
                            "profile_center_xyz_mm": [-3.0, 0.0, 4.0],
                            "profile_axes_global": ["x", "y"],
                        },
                        "rationale": "Cut the left opening first.",
                    },
                    {
                        "step_id": "cut-right",
                        "operation": "extrude_profile",
                        "target_description": "The same source-grounded host region.",
                        "target_selector": {
                            "kind": "face",
                            "candidate_group_ids": ["TG01"],
                        },
                        "parameters": {
                            "profile_kind": "circle",
                            "mode": "cut",
                            "depth_mm": 2.0,
                            "radius_mm": 1.0,
                            "profile_center_xyz_mm": [3.0, 0.0, 4.0],
                            "profile_axes_global": ["x", "y"],
                        },
                        "rationale": "Cut the right opening second.",
                    },
                ],
                "constraints": ["Keep one valid solid."],
                "success_criteria": ["Both openings exist."],
            }
        )
        compilation, _ = compile_semantic_plan(task, self.snapshot, draft)

        execution = execute_plan(
            task,
            self.snapshot,
            compilation.plan,
            self.root / "profile-rebind",
        )

        self.assertTrue(execution.complete)
        self.assertEqual(len(execution.steps), 2)

    def test_add_then_cut_targets_fresh_runtime_surface(self) -> None:
        face = max(
            (
                feature
                for feature in self.snapshot.features
                if feature.kind == "face" and feature.geometry_type == "PLANE"
            ),
            key=lambda feature: feature.center_xyz_mm[2],
        )
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=self.snapshot.source_sha256,
            member_kind="face",
            member_handles=(face.handle,),
            marker_handles=(face.handle,),
            compatible_operations=(Operation.EXTRUDE_PROFILE,),
            semantic_summary="The source host for a new boss.",
        )
        task = self.base_task.model_copy(
            update={
                "metadata": {"candidate_target_groups": [group.model_dump(mode="json")]}
            }
        )
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Add a boss, then cut its new top surface.",
                "steps": [
                    {
                        "step_id": "add-boss",
                        "operation": "extrude_profile",
                        "target_description": "The source top host.",
                        "target_selector": {
                            "kind": "face",
                            "candidate_group_ids": ["TG01"],
                        },
                        "parameters": {
                            "profile_kind": "circle",
                            "mode": "add",
                            "depth_mm": 1.0,
                            "radius_mm": 1.0,
                        },
                        "rationale": "Create the boss.",
                    },
                    {
                        "step_id": "cut-bore",
                        "operation": "extrude_profile",
                        "target_description": "The newly created highest planar face.",
                        "target_selector": {
                            "kind": "face",
                            "geometry_type": "PLANE",
                            "rank_by": "max_z",
                            "defer_to_runtime": True,
                        },
                        "parameters": {
                            "profile_kind": "circle",
                            "mode": "cut",
                            "depth_mm": 2.0,
                            "radius_mm": 0.4,
                        },
                        "rationale": "Resolve the boss top only after it exists.",
                    },
                ],
                "constraints": ["Keep one valid solid."],
                "success_criteria": ["The boss contains a bore."],
            }
        )
        compilation, _ = compile_semantic_plan(task, self.snapshot, draft)

        execution = execute_plan(
            task,
            self.snapshot,
            compilation.plan,
            self.root / "deferred-boss-bore",
        )

        self.assertTrue(execution.complete)
        self.assertEqual(len(execution.steps), 2)
        self.assertEqual(compilation.plan.steps[1].target_handles, ())

    def test_all_edge_discovery_is_source_complete(self) -> None:
        groups = discover_target_groups(self.base_task, self.snapshot)
        self.assertEqual(len(groups), 1)
        group = groups[0]
        self.assertEqual(group.member_kind, "edge")
        self.assertEqual(len(group.member_handles), self.snapshot.summary.edges)
        self.assertEqual(
            group.bound_parameters_by_operation[Operation.FILLET_EDGES.value][
                "radius_mm"
            ],
            0.5,
        )

    def test_circular_sweep_discovery_exposes_typed_curved_paths(self) -> None:
        cylinder_path = self.root / "cylinder.step"
        cq.exporters.export(
            cq.Workplane("XY").circle(10).extrude(20), str(cylinder_path)
        )
        task = EditTask(
            request_id="candidate-group-sweep",
            instruction="Sweep a circular 1 mm radius rib along the curved edge.",
            step_path=cylinder_path,
        )
        snapshot = inspect_step(task)

        groups = discover_target_groups(task, snapshot)

        self.assertGreaterEqual(len(groups), 1)
        for group in groups:
            self.assertEqual(group.member_kind, "edge")
            self.assertEqual(group.compatible_operations, (Operation.SWEEP_PROFILE,))
            parameters = group.bound_parameters_by_operation[
                Operation.SWEEP_PROFILE.value
            ]
            self.assertEqual(parameters["profile_kind"], "circle")
            self.assertEqual(parameters["radius_mm"], 1.0)


if __name__ == "__main__":
    unittest.main()
