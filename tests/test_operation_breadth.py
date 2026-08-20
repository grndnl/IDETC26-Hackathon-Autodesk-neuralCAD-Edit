"""Breadth tests through the public Harness.run interface."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad import (
    CAPABILITY_REGISTRY,
    EditTask,
    Harness,
    HarnessStatus,
    Operation,
    PlannerMetadata,
    capability_prompt,
)
from src.harnesses.neuralcad.observer import _shape_records
from src.harnesses.neuralcad.certification import verify_execution_contract


class DraftPlanner:
    name = "operation-breadth-test-planner"
    metadata = PlannerMetadata(model="deterministic-operation-breadth-planner")

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self.steps = steps

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": task.instruction,
            "steps": self.steps,
            "constraints": ["Keep every unrelated source solid unchanged."],
            "success_criteria": ["Every typed operation produces valid geometry."],
            "assumptions": [],
            "uncertainties": [],
        }


def _selector(
    kind: str,
    rank_by: str,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "scope": "single",
        "rank_by": rank_by,
        **extra,
    }


def _step(
    step_id: str,
    operation: str,
    parameters: dict[str, Any],
    selector: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "step_id": step_id,
        "operation": operation,
        "target_description": "Deterministic synthetic target.",
        "parameters": parameters,
        "rationale": "Exercise one reusable catalog operation.",
    }
    if selector is not None:
        payload["target_selector"] = selector
    return payload


class OperationBreadthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="neuralcad-operation-breadth-")
        self.root = Path(self.temp.name)
        self.source = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(self.source))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_steps(
        self,
        label: str,
        steps: list[dict[str, Any]],
        *,
        source: Path | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        task = EditTask(
            request_id=label,
            instruction=f"Synthetic operation breadth test: {label}",
            step_path=source or self.source,
            metadata=metadata or {},
        )
        return Harness(planner=DraftPlanner(steps), execute=True).run(
            task,
            self.root / label,
        )

    def test_registry_covers_every_planner_operation(self) -> None:
        self.assertEqual(set(CAPABILITY_REGISTRY), set(Operation))
        rendered = capability_prompt()
        for operation in Operation:
            self.assertIn(operation.value, rendered)

    def test_conditional_replacement_parameter_stops_at_compiler(self) -> None:
        result = self.run_steps(
            "replacement-missing-distance",
            [
                _step(
                    "replace",
                    "replace_edge_finish",
                    {
                        "source_finish_kind": "fillet",
                        "replacement_kind": "chamfer",
                    },
                    _selector("face", "largest_area", geometry_type="CYLINDER"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "parameter_binding")
        self.assertTrue(
            all(
                attempt.issues[0].code == "missing_operation_parameter"
                for attempt in result.attempts
            )
        )

    def test_conditional_sweep_parameter_stops_at_compiler(self) -> None:
        result = self.run_steps(
            "sweep-missing-radius",
            [
                _step(
                    "sweep",
                    "sweep_profile",
                    {
                        "profile_kind": "circle",
                        "mode": "add",
                        "path_policy": "single_edge",
                    },
                    _selector("edge", "longest", geometry_type="LINE"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "parameter_binding")
        self.assertTrue(
            all(
                attempt.issues[0].code == "missing_operation_parameter"
                for attempt in result.attempts
            )
        )

    def test_multistep_rebinds_selector_after_handle_changes(self) -> None:
        result = self.run_steps(
            "multistep-transform",
            [
                _step(
                    "move",
                    "translate",
                    {"translation_xyz_mm": [5.0, 0.0, 0.0]},
                    _selector("solid", "largest_volume"),
                ),
                _step(
                    "scale",
                    "scale",
                    {"factor": 1.1},
                    _selector("solid", "largest_volume"),
                ),
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(len(result.execution.steps), 2)
        self.assertTrue(
            (self.root / "multistep-transform/checkpoints/step_01.step").is_file()
        )
        shape = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(shape, cq.Shape)
        self.assertAlmostEqual(shape.BoundingBox().xlen, 11.0, places=5)
        self.assertAlmostEqual(shape.BoundingBox().center.x, 5.0, places=5)

    def test_deferred_edge_semantics_resolve_after_topology_creation(self) -> None:
        source = self.root / "deferred-l-step.step"
        cq.exporters.export(cq.Solid.makeBox(20.0, 10.0, 10.0), str(source))
        result = self.run_steps(
            "deferred-edge-semantics",
            [
                _step(
                    "create-shoulder",
                    "boolean_add",
                    {
                        "tool": {
                            "kind": "box",
                            "min_xyz_mm": [0.0, 0.0, 0.0],
                            "size_xyz_mm": [10.0, 20.0, 10.0],
                        }
                    },
                    _selector("solid", "largest_volume"),
                ),
                _step(
                    "round-created-shoulder",
                    "fillet_edges",
                    {"radius_mm": 1.0},
                    {
                        "kind": "edge",
                        "scope": "all",
                        "geometry_type": "LINE",
                        "axis_dimension": "z",
                        "corner_kind": "concave",
                        "exterior_only": True,
                        "defer_to_runtime": True,
                    },
                ),
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.plan is not None
        assert result.execution is not None
        self.assertEqual(result.plan.steps[1].target_handles, ())
        self.assertEqual(
            result.execution.steps[1].applied_parameters["applied_edge_count"],
            1,
        )
        self.assertEqual(len(result.execution.steps[1].target_handles), 1)

    def test_chamfer_executes_from_generic_edge_selector(self) -> None:
        result = self.run_steps(
            "chamfer",
            [
                _step(
                    "chamfer",
                    "chamfer_edges",
                    {"distance_mm": 0.5},
                    _selector("edge", "longest", geometry_type="LINE"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertLess(result.execution.volume_delta_mm3, 0.0)

    def test_boolean_cut_uses_declared_cylinder_tool(self) -> None:
        result = self.run_steps(
            "boolean-cut",
            [
                _step(
                    "cut",
                    "boolean_cut",
                    {
                        "tool": {
                            "kind": "cylinder",
                            "radius_mm": 2.0,
                            "height_mm": 40.0,
                            "start_xyz_mm": [0.0, 0.0, -20.0],
                            "axis_xyz": [0.0, 0.0, 1.0],
                        }
                    },
                    _selector("solid", "largest_volume"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertLess(result.execution.volume_delta_mm3, 0.0)

    def test_boolean_add_embeds_tangent_box_into_one_connected_solid(self) -> None:
        result = self.run_steps(
            "tangent-box-add",
            [
                _step(
                    "add-tangent-box",
                    "boolean_add",
                    {
                        "tool": {
                            "kind": "box",
                            "min_xyz_mm": [5.0, 10.0, -2.0],
                            "size_xyz_mm": [2.0, 2.0, 4.0],
                        }
                    },
                    _selector("solid", "largest_volume"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 1)
        self.assertGreater(
            result.execution.steps[0].applied_parameters["tangent_embed_mm"],
            0.0,
        )

    def test_boolean_cut_preserves_tangent_flange_connection(self) -> None:
        source = self.root / "flange-host.step"
        cq.exporters.export(
            cq.Solid.makeBox(
                2.0,
                6.0,
                1.5,
                cq.Vector(-1.0, -3.0, -0.75),
            ),
            str(source),
        )
        result = self.run_steps(
            "flange-connection-lip",
            [
                _step(
                    "outer-flange",
                    "boolean_add",
                    {
                        "tool": {
                            "kind": "box",
                            "min_xyz_mm": [-3.0, 3.0, -2.75],
                            "size_xyz_mm": [6.0, 0.5, 5.5],
                        }
                    },
                    _selector("solid", "largest_volume"),
                ),
                _step(
                    "inner-opening",
                    "boolean_cut",
                    {
                        "tool": {
                            "kind": "box",
                            "min_xyz_mm": [-1.0, 3.0, -0.75],
                            "size_xyz_mm": [2.0, 0.5, 1.5],
                        }
                    },
                    {
                        "kind": "solid",
                        "rank_by": "largest_volume",
                        "defer_to_runtime": True,
                    },
                ),
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 1)
        self.assertEqual(
            result.execution.steps[1].applied_parameters["connectivity_lip_mm"],
            0.001,
        )

    def test_generic_boolean_add_and_intersect_execute(self) -> None:
        added = self.run_steps(
            "boolean-add",
            [
                _step(
                    "add",
                    "boolean_add",
                    {
                        "tool": {
                            "kind": "box",
                            "min_xyz_mm": [4.0, -2.0, -2.0],
                            "size_xyz_mm": [4.0, 4.0, 4.0],
                        }
                    },
                    _selector("solid", "largest_volume"),
                )
            ],
        )
        intersected = self.run_steps(
            "boolean-intersect",
            [
                _step(
                    "intersect",
                    "boolean_intersect",
                    {
                        "tool": {
                            "kind": "box",
                            "min_xyz_mm": [-2.0, -2.0, -2.0],
                            "size_xyz_mm": [4.0, 4.0, 4.0],
                        }
                    },
                    _selector("solid", "largest_volume"),
                )
            ],
        )

        self.assertEqual(added.status, HarnessStatus.EXECUTED)
        self.assertEqual(intersected.status, HarnessStatus.EXECUTED)
        assert added.execution is not None
        assert intersected.execution is not None
        self.assertGreater(added.execution.volume_delta_mm3, 0.0)
        self.assertLess(intersected.execution.output_volume_mm3, 100.0)

    def test_create_primitive_adds_a_separate_solid(self) -> None:
        result = self.run_steps(
            "create-primitive",
            [
                _step(
                    "create",
                    "create_primitive",
                    {
                        "primitive": {
                            "kind": "box",
                            "min_xyz_mm": [20.0, 0.0, 0.0],
                            "size_xyz_mm": [2.0, 3.0, 4.0],
                        }
                    },
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 2)

    def test_profile_extrusion_adds_a_face_relative_boss(self) -> None:
        result = self.run_steps(
            "profile-extrude",
            [
                _step(
                    "boss",
                    "extrude_profile",
                    {
                        "profile_kind": "circle",
                        "mode": "add",
                        "depth_mm": 3.0,
                        "radius_mm": 2.0,
                    },
                    _selector("face", "max_z", geometry_type="PLANE"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertGreater(result.execution.volume_delta_mm3, 0.0)

    def test_profile_cut_uses_nonplanar_host_frame_and_uv_anchor(self) -> None:
        source = self.root / "cylindrical-host.step"
        cylinder = cq.Workplane("XY").circle(10.0).extrude(20.0).val()
        assert isinstance(cylinder, cq.Shape)
        cq.exporters.export(cylinder, str(source))
        result = self.run_steps(
            "nonplanar-profile-cut",
            [
                _step(
                    "cut-opening",
                    "extrude_profile",
                    {
                        "profile_kind": "rounded_rectangle",
                        "mode": "cut",
                        "depth_mm": 4.0,
                        "width_mm": 5.0,
                        "height_mm": 7.0,
                        "corner_radius_mm": 1.0,
                        "anchor_uv_fraction": [0.25, 0.5],
                    },
                    _selector("face", "largest_area", geometry_type="CYLINDER"),
                )
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        self.assertLess(result.execution.volume_delta_mm3, 0.0)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["host_surface_type"], "CYLINDER")
        self.assertEqual(applied["anchor_kind"], "uv_fraction")
        self.assertGreater(applied["tool_intersection_volume_mm3"], 0.0)
        self.assertEqual(applied["width_mm"], 5.0)
        self.assertEqual(applied["height_mm"], 7.0)
        self.assertEqual(applied["corner_radius_mm"], 1.0)
        assert result.plan is not None
        checks = verify_execution_contract(result.plan, result.execution)
        self.assertTrue(all(check.passed for check in checks), checks)

    def test_profile_sweep_adds_material_along_a_curved_source_edge(self) -> None:
        source = self.root / "curved-sweep-host.step"
        cylinder = cq.Workplane("XY").circle(10.0).extrude(20.0).val()
        assert isinstance(cylinder, cq.Shape)
        cq.exporters.export(cylinder, str(source))
        result = self.run_steps(
            "curved-profile-sweep",
            [
                _step(
                    "sweep-ring",
                    "sweep_profile",
                    {
                        "profile_kind": "circle",
                        "mode": "add",
                        "path_policy": "single_edge",
                        "radius_mm": 0.75,
                    },
                    _selector("edge", "max_z", geometry_type="CIRCLE"),
                )
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        self.assertGreater(result.execution.volume_delta_mm3, 0.0)
        applied = result.execution.steps[0].applied_parameters
        self.assertTrue(applied["path_closed"])
        self.assertEqual(applied["path_edge_count"], 1)
        self.assertGreater(applied["source_intersection_volume_mm3"], 0.0)
        assert result.plan is not None
        checks = verify_execution_contract(result.plan, result.execution)
        self.assertTrue(all(check.passed for check in checks), checks)

    def test_atomic_finish_replacement_executes_through_harness(self) -> None:
        source = self.root / "single-fillet-box.step"
        box = cq.Workplane("XY").box(20.0, 20.0, 20.0).val()
        assert isinstance(box, cq.Solid)
        finished = box.fillet(2.0, [box.Edges()[0]])
        cq.exporters.export(finished, str(source))
        result = self.run_steps(
            "atomic-finish-replacement",
            [
                _step(
                    "replace-finish",
                    "replace_edge_finish",
                    {
                        "source_finish_kind": "fillet",
                        "replacement_kind": "chamfer",
                        "distance_mm": 1.0,
                    },
                    _selector("face", "largest_area", geometry_type="CYLINDER"),
                )
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["support_case"], "plane_plane")
        self.assertEqual(applied["replacement_surface_type"], "PLANE")
        self.assertTrue(applied["replacement_surface_verified"])
        assert result.plan is not None
        checks = verify_execution_contract(result.plan, result.execution)
        self.assertTrue(all(check.passed for check in checks), checks)

    def test_construct_and_attach_places_ring_from_host_face_frame(self) -> None:
        result = self.run_steps(
            "construct-attached-ring",
            [
                _step(
                    "attach-ring",
                    "construct_and_attach",
                    {
                        "feature": {
                            "kind": "ring",
                            "outer_diameter_mm": 8.0,
                            "inner_diameter_mm": 4.0,
                            "thickness_mm": 6.0,
                        },
                        "placement": {
                            "anchor": "face_center",
                            "axis": "face_u",
                            "side": "outward",
                            "contact": "embedded",
                            "embed_depth_mm": 0.5,
                            "offset_uv_mm": [0.0, 0.0],
                        },
                    },
                    _selector("face", "max_x", geometry_type="PLANE"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 1)
        shape = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(shape, cq.Shape)
        self.assertAlmostEqual(shape.BoundingBox().xmax, 12.5, places=5)
        applied = result.execution.steps[0].applied_parameters
        self.assertGreater(applied["attachment_overlap_volume_mm3"], 0.0)
        self.assertTrue(applied["connected_host_solid"])
        self.assertEqual(applied["resolved_axis_xyz"], [0.0, 0.0, 1.0])

    def test_remove_fillet_expands_one_seed_to_same_radius_chain(self) -> None:
        source = self.root / "fully-filleted-box.step"
        base = cq.Workplane("XY").box(20, 30, 40).val()
        assert isinstance(base, cq.Solid)
        finished = base.fillet(2.0, base.Edges())
        cq.exporters.export(finished, str(source))
        result = self.run_steps(
            "remove-fillet-chain",
            [
                _step(
                    "remove-fillet",
                    "remove_edge_finish",
                    {
                        "finish_kind": "fillet",
                        "group_policy": "same_radius_chain",
                        "radius_tolerance_mm": 0.01,
                    },
                    _selector("face", "largest_area", geometry_type="CYLINDER"),
                )
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        output = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(output, cq.Shape)
        self.assertEqual(len(output.Faces()), 6)
        self.assertAlmostEqual(output.Volume(), base.Volume(), places=5)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["seed_face_count"], 1)
        self.assertEqual(applied["removed_face_count"], 20)
        self.assertTrue(applied["support_planes_preserved"])
        self.assertEqual(
            applied["transition_class_counts"],
            {
                "corner_sharpen": 12,
                "planar_bridge": 0,
                "chain_member": 8,
                "ambiguous": 0,
            },
        )
        assert result.plan is not None
        self.assertEqual(len(result.plan.steps[0].target_handles), 20)

    def test_remove_chamfer_heals_an_exact_selected_face_group(self) -> None:
        source = self.root / "fully-chamfered-box.step"
        base = cq.Workplane("XY").box(20, 30, 40).val()
        assert isinstance(base, cq.Solid)
        finished = base.chamfer(2.0, None, base.Edges())
        cq.exporters.export(finished, str(source))
        selector = {
            "kind": "face",
            "scope": "multiple",
            "count": 20,
            "rank_by": "smallest_area",
            "geometry_type": "PLANE",
        }
        result = self.run_steps(
            "remove-chamfer-group",
            [
                _step(
                    "remove-chamfer",
                    "remove_edge_finish",
                    {
                        "finish_kind": "chamfer",
                        "group_policy": "exact",
                    },
                    selector,
                )
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        output = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(output, cq.Shape)
        self.assertEqual(len(output.Faces()), 6)
        self.assertAlmostEqual(output.Volume(), base.Volume(), places=5)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["removed_face_count"], 20)
        self.assertTrue(applied["healed_valid"])

    def test_remove_finish_bridges_parallel_offset_support_planes(self) -> None:
        source = self.root / "parallel-support-transition.step"
        bridged_step = (
            cq.Workplane("XY")
            .moveTo(-20.0, 0.0)
            .lineTo(0.0, 0.0)
            .threePointArc((5.0, 5.0), (0.0, 10.0))
            .lineTo(20.0, 10.0)
            .lineTo(20.0, -10.0)
            .lineTo(-20.0, -10.0)
            .close()
            .extrude(20.0)
        )
        expected = (
            cq.Workplane("XY")
            .moveTo(-20.0, 0.0)
            .lineTo(0.0, 0.0)
            .lineTo(0.0, 10.0)
            .lineTo(20.0, 10.0)
            .lineTo(20.0, -10.0)
            .lineTo(-20.0, -10.0)
            .close()
            .extrude(20.0)
            .val()
        )
        assert isinstance(expected, cq.Shape)
        cq.exporters.export(bridged_step, str(source))
        result = self.run_steps(
            "remove-parallel-support-transition",
            [
                _step(
                    "remove-transition",
                    "remove_edge_finish",
                    {
                        "finish_kind": "fillet",
                        "group_policy": "exact",
                        "opposite_support_policy": "chord",
                    },
                    _selector("face", "largest_area", geometry_type="CYLINDER"),
                )
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        output = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(output, cq.Shape)
        self.assertAlmostEqual(output.cut(expected).Volume(), 0.0, places=5)
        self.assertAlmostEqual(expected.cut(output).Volume(), 0.0, places=5)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["transition_class_counts"]["planar_bridge"], 1)
        self.assertEqual(applied["planar_bridge_actions"], ["fuse"])
        self.assertTrue(applied["support_planes_preserved"])

    def test_remove_finish_preserves_declared_reference_rail_plane(self) -> None:
        source = self.root / "reference-rail-transition.step"
        finished = (
            cq.Workplane("XY")
            .moveTo(-20.0, 0.0)
            .lineTo(0.0, 0.0)
            .threePointArc((3.0, 4.0), (4.0, 10.0))
            .lineTo(20.0, 10.0)
            .lineTo(20.0, -10.0)
            .lineTo(-20.0, -10.0)
            .close()
            .extrude(20.0)
            .val()
        )
        expected = (
            cq.Workplane("XY")
            .moveTo(-20.0, 0.0)
            .lineTo(0.0, 0.0)
            .lineTo(0.0, 10.0)
            .lineTo(20.0, 10.0)
            .lineTo(20.0, -10.0)
            .lineTo(-20.0, -10.0)
            .close()
            .extrude(20.0)
            .val()
        )
        assert isinstance(finished, cq.Shape)
        assert isinstance(expected, cq.Shape)
        cq.exporters.export(finished, str(source))
        imported = cq.importers.importStep(str(source)).val()
        assert isinstance(imported, cq.Shape)
        records = _shape_records("face", list(imported.Faces()))
        target_handle, _, raw_target = next(
            record for record in records if record[1]["geometry_type"] == "CYLINDER"
        )
        target = raw_target
        assert isinstance(target, cq.Face)
        supports = [
            (handle, raw_face)
            for handle, metadata, raw_face in records
            if metadata["geometry_type"] == "PLANE"
            and any(
                edge.geomType() == "LINE"
                and any(
                    edge.wrapped.IsSame(support_edge.wrapped)
                    for support_edge in raw_face.Edges()
                )
                for edge in target.Edges()
            )
        ]
        reference_handle, _ = min(
            supports,
            key=lambda item: item[1].Center().y,
        )
        metadata = {
            "planner_markers": [
                {"marker_id": "F01", "handle": target_handle},
                {"marker_id": "S01", "handle": reference_handle},
            ]
        }
        marker_selector = {
            "kind": "face",
            "scope": "single",
            "view_markers": ["F01"],
        }
        result = self.run_steps(
            "remove-reference-rail-transition",
            [
                _step(
                    "remove-transition",
                    "remove_edge_finish",
                    {
                        "finish_kind": "fillet",
                        "group_policy": "exact",
                        "reference_rail_relations": [
                            {
                                "target_face_selector": marker_selector,
                                "reference_support_selector": {
                                    "kind": "face",
                                    "scope": "single",
                                    "view_markers": ["S01"],
                                },
                            }
                        ],
                    },
                    marker_selector,
                )
            ],
            source=source,
            metadata=metadata,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        output = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(output, cq.Shape)
        self.assertAlmostEqual(output.cut(expected).Volume(), 0.0, places=5)
        self.assertAlmostEqual(expected.cut(output).Volume(), 0.0, places=5)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(
            applied["planar_bridge_relations"],
            ["reference_rail_plane"],
        )
        self.assertEqual(applied["declared_reference_rail_relation_count"], 1)

    def test_copy_edge_finish_mirrors_reference_side_inside_target_region(
        self,
    ) -> None:
        source = self.root / "one-sided-fillet.step"
        base = cq.Workplane("XY").box(20, 30, 40).val()
        assert isinstance(base, cq.Solid)
        bottom_edges = [
            edge
            for edge in base.Edges()
            if all(vertex.Center().z < -19.999 for vertex in edge.Vertices())
        ]
        top_edges = [
            edge
            for edge in base.Edges()
            if all(vertex.Center().z > 19.999 for vertex in edge.Vertices())
        ]
        one_sided = base.fillet(2.0, bottom_edges)
        expected = base.fillet(2.0, [*bottom_edges, *top_edges])
        cq.exporters.export(one_sided, str(source))
        result = self.run_steps(
            "copy-edge-finish",
            [
                _step(
                    "copy-bottom-fillet-to-top",
                    "copy_edge_finish",
                    {
                        "plane": "XY",
                        "base_point_xyz_mm": [0.0, 0.0, 0.0],
                        "reference_side": "negative",
                        "target_region": {
                            "min_xyz_mm": [-10.1, -15.1, 0.0],
                            "max_xyz_mm": [10.1, 15.1, 20.1],
                        },
                    },
                    _selector("solid", "largest_volume"),
                )
            ],
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        output = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(output, cq.Shape)
        self.assertAlmostEqual(output.Volume(), expected.Volume(), places=5)
        self.assertAlmostEqual(output.cut(expected).Volume(), 0.0, places=5)
        self.assertAlmostEqual(expected.cut(output).Volume(), 0.0, places=5)
        applied = result.execution.steps[0].applied_parameters
        self.assertTrue(applied["reference_side_preserved"])
        self.assertTrue(applied["target_matches_mirrored_reference"])

    def test_face_offset_pushes_one_planar_face(self) -> None:
        result = self.run_steps(
            "offset-face",
            [
                _step(
                    "offset",
                    "offset_face",
                    {"distance_mm": 2.0},
                    _selector("face", "max_z", geometry_type="PLANE"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        shape = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(shape, cq.Shape)
        self.assertAlmostEqual(shape.BoundingBox().zlen, 32.0, places=5)

    def test_negative_face_offset_removes_exact_extent(self) -> None:
        result = self.run_steps(
            "negative-offset-face",
            [
                _step(
                    "offset",
                    "offset_face",
                    {"distance_mm": -2.0},
                    _selector("face", "max_z", geometry_type="PLANE"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        shape = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(shape, cq.Shape)
        self.assertAlmostEqual(shape.BoundingBox().zlen, 28.0, places=5)
        self.assertLess(result.execution.volume_delta_mm3, 0.0)

    def test_mirror_can_preserve_original_as_a_second_solid(self) -> None:
        shifted = self.root / "shifted.step"
        cq.exporters.export(
            cq.Workplane("XY").box(2, 4, 6).translate((5, 0, 0)),
            str(shifted),
        )
        result = self.run_steps(
            "mirror",
            [
                _step(
                    "mirror",
                    "mirror",
                    {"plane": "YZ", "keep_original": True},
                    _selector("solid", "largest_volume"),
                )
            ],
            source=shifted,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 2)

    def test_generic_copy_and_linear_pattern_add_instances(self) -> None:
        copied = self.run_steps(
            "copy",
            [
                _step(
                    "copy",
                    "copy",
                    {"translations_xyz_mm": [[20.0, 0.0, 0.0]]},
                    _selector("solid", "largest_volume"),
                )
            ],
        )
        patterned = self.run_steps(
            "linear-pattern",
            [
                _step(
                    "pattern",
                    "pattern",
                    {
                        "pattern_kind": "linear",
                        "copy_count": 2,
                        "step_xyz_mm": [20.0, 0.0, 0.0],
                    },
                    _selector("solid", "largest_volume"),
                )
            ],
        )

        self.assertEqual(copied.status, HarnessStatus.EXECUTED)
        self.assertEqual(patterned.status, HarnessStatus.EXECUTED)
        assert copied.execution is not None
        assert patterned.execution is not None
        self.assertEqual(copied.execution.output_solids, 2)
        self.assertEqual(patterned.execution.output_solids, 3)

    def test_rotate_and_circular_pattern_use_declared_world_axis(self) -> None:
        shifted = self.root / "pattern-source.step"
        cq.exporters.export(
            cq.Workplane("XY").box(2, 4, 6).translate((10, 0, 0)),
            str(shifted),
        )
        rotated = self.run_steps(
            "rotate",
            [
                _step(
                    "rotate",
                    "rotate",
                    {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "angle_deg": 90.0,
                    },
                    _selector("solid", "largest_volume"),
                )
            ],
            source=shifted,
        )
        patterned = self.run_steps(
            "circular-pattern",
            [
                _step(
                    "pattern",
                    "pattern",
                    {
                        "pattern_kind": "circular",
                        "copy_count": 3,
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "total_angle_deg": 360.0,
                    },
                    _selector("solid", "largest_volume"),
                )
            ],
            source=shifted,
        )

        self.assertEqual(rotated.status, HarnessStatus.EXECUTED)
        self.assertEqual(patterned.status, HarnessStatus.EXECUTED)
        assert rotated.execution is not None
        assert patterned.execution is not None
        rotated_shape = cq.importers.importStep(
            rotated.execution.output_step_path
        ).val()
        assert isinstance(rotated_shape, cq.Shape)
        self.assertAlmostEqual(rotated_shape.BoundingBox().center.y, 10.0, places=5)
        self.assertEqual(patterned.execution.output_solids, 4)

    def test_rounded_rectangle_profile_cut_executes(self) -> None:
        result = self.run_steps(
            "rounded-rectangle-cut",
            [
                _step(
                    "cut-opening",
                    "extrude_profile",
                    {
                        "profile_kind": "rounded_rectangle",
                        "mode": "cut",
                        "depth_mm": 5.0,
                        "width_mm": 4.0,
                        "height_mm": 8.0,
                        "corner_radius_mm": 1.0,
                    },
                    _selector("face", "max_z", geometry_type="PLANE"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertLess(result.execution.volume_delta_mm3, 0.0)

    def test_profile_cut_honors_declared_face_center_and_global_axes(self) -> None:
        result = self.run_steps(
            "located-rectangle-cut",
            [
                _step(
                    "cut-opening",
                    "extrude_profile",
                    {
                        "profile_kind": "rectangle",
                        "mode": "cut",
                        "depth_mm": 5.0,
                        "width_mm": 4.0,
                        "height_mm": 6.0,
                        "profile_center_xyz_mm": [2.0, 3.0, 15.0],
                        "profile_axes_global": ["x", "y"],
                    },
                    _selector("face", "max_z", geometry_type="PLANE"),
                )
            ],
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["origin_xyz_mm"], [2.0, 3.0, 15.0])
        self.assertEqual(applied["x_direction_xyz"], [1.0, 0.0, 0.0])
        self.assertEqual(applied["y_direction_xyz"], [0.0, 1.0, 0.0])

    def test_delete_removes_only_the_selected_solid(self) -> None:
        assembly = self.root / "two-boxes.step"
        left = cq.Workplane("XY").box(2, 2, 2).translate((-5, 0, 0)).val()
        right = cq.Workplane("XY").box(3, 3, 3).translate((5, 0, 0)).val()
        assert isinstance(left, cq.Shape)
        assert isinstance(right, cq.Shape)
        cq.exporters.export(cq.Compound.makeCompound([left, right]), str(assembly))
        result = self.run_steps(
            "delete",
            [
                _step(
                    "delete",
                    "delete",
                    {},
                    _selector("solid", "smallest_volume"),
                )
            ],
            source=assembly,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 1)

    def test_python_fallback_is_explicitly_opt_in(self) -> None:
        step = _step(
            "fallback",
            "python_fallback",
            {
                "code": (
                    "result = cq.importers.importStep(source_path)"
                    ".translate((1.0, 0.0, 0.0)).val()"
                )
            },
        )
        disabled = self.run_steps("fallback-disabled", [step])
        enabled = self.run_steps(
            "fallback-enabled",
            [step],
            metadata={"allow_python_fallback": True},
        )

        self.assertEqual(disabled.status, HarnessStatus.FAILED)
        self.assertEqual(disabled.failure_stage, "execution")
        self.assertEqual(enabled.status, HarnessStatus.EXECUTED)


if __name__ == "__main__":
    unittest.main()
