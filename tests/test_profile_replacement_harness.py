"""Public-harness regression for bounded exposed-profile replacement."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad.models import EditTask, HarnessStatus, PlannerMetadata
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.runner import Harness


class _HexProfilePlanner:
    name = "hex-profile-regression-planner"
    metadata = PlannerMetadata(model="deterministic-hex-profile-regression")

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("No repair expected")
        return {
            "task_summary": "Replace the exposed flower profile with a hexagon.",
            "steps": [
                {
                    "step_id": "replace-exposed-profile",
                    "operation": "replace_profile",
                    "target_description": "The selected exposed insert face.",
                    "target_selector": {
                        "kind": "face",
                        "candidate_group_ids": ["TG01"],
                    },
                    "parameters": {
                        "profile_kind": "polygon",
                        "sides": 6,
                        "fit_policy": "inscribed_source_envelope",
                        "orientation": "flat_horizontal",
                        "extent_policy": "nearest_parallel_interface",
                        "preserve_inner_profiles": True,
                    },
                    "rationale": (
                        "The source envelope and nearest mating plane supply every "
                        "missing geometric value."
                    ),
                }
            ],
            "constraints": [
                "Preserve the central bore and the rear engagement profile."
            ],
            "success_criteria": [
                "Only the exposed axial segment has six wrench flats."
            ],
        }


def _flower_insert() -> cq.Shape:
    plane = cq.Plane(
        origin=(0.0, 0.0, 0.0),
        xDir=(1.0, 0.0, 0.0),
        normal=(0.0, 1.0, 0.0),
    )
    points = [
        (
            (12.0 if index % 2 == 0 else 10.0) * math.cos(math.radians(index * 30.0)),
            (12.0 if index % 2 == 0 else 10.0) * math.sin(math.radians(index * 30.0)),
        )
        for index in range(12)
    ]
    return cast(
        cq.Shape,
        cq.Workplane(plane)
        .polyline(points)
        .close()
        .circle(4.0)
        .extrude(8.0, combine=False)
        .val(),
    )


def _mating_ring() -> cq.Shape:
    plane = cq.Plane(
        origin=(0.0, 4.0, 0.0),
        xDir=(1.0, 0.0, 0.0),
        normal=(0.0, 1.0, 0.0),
    )
    return cast(
        cq.Shape,
        cq.Workplane(plane).circle(20.0).circle(14.0).extrude(4.0, combine=False).val(),
    )


class ProfileReplacementHarnessTests(unittest.TestCase):
    def test_real_flower_insert_replaces_only_exposed_profile(self) -> None:
        source_path = (
            Path(__file__).resolve().parents[1] / "data/edit_192_external/breps/"
            "SUJ2G2UMJQR7PMBX_1759210102.574659.step"
        )
        base_task = EditTask(
            request_id="real-flower-profile-replacement",
            instruction=(
                "Change the center flower type profile into a hexagonal profile "
                "for better torque transfer."
            ),
            step_path=source_path,
        )
        snapshot = inspect_step(base_task)
        task = base_task.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [
                        {
                            "group_id": "TG01",
                            "source_sha256": snapshot.source_sha256,
                            "member_kind": "face",
                            "member_handles": ["face:0534:73f364cf65"],
                            "marker_handles": ["face:0534:73f364cf65"],
                            "compatible_operations": ["replace_profile"],
                            "semantic_summary": (
                                "Exposed center flower insert face carrying the "
                                "preserved spline bore."
                            ),
                        }
                    ]
                }
            }
        )
        with tempfile.TemporaryDirectory(prefix="neuralcad-real-profile-") as raw:
            result = Harness(
                planner=_HexProfilePlanner(),
                max_attempts=1,
                execute=True,
            ).run(task, Path(raw) / "run")

            self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
            self.assertIsNotNone(result.execution)
            assert result.execution is not None
            applied = result.execution.steps[0].applied_parameters
            self.assertEqual(applied["sides"], 6)
            self.assertTrue(applied["preserve_inner_profiles"])
            self.assertEqual(applied["polygon_side_count"], 6)
            self.assertEqual(applied["preserved_inner_profile_count"], 1)
            self.assertTrue(applied["matching_socket_replaced"])
            self.assertTrue(applied["mating_clearance_positive"])
            self.assertTrue(applied["rear_profile_preserved"])
            self.assertEqual(result.execution.output_solids, 2)

    def test_hex_replacement_preserves_bore_and_rear_profile(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-profile-replace-") as raw:
            root = Path(raw)
            source_path = root / "source.step"
            source = cq.Compound.makeCompound([_flower_insert(), _mating_ring()])
            cq.exporters.export(source, str(source_path))
            base_task = EditTask(
                request_id="replace-flower-with-hex",
                instruction=(
                    "Change the exposed center flower profile into a hexagonal "
                    "profile for better torque transfer."
                ),
                step_path=source_path,
            )
            snapshot = inspect_step(base_task)
            target = min(
                (
                    feature
                    for feature in snapshot.features
                    if feature.kind == "face"
                    and feature.geometry_type == "PLANE"
                    and feature.area_mm2 is not None
                    and 250.0 < feature.area_mm2 < 400.0
                ),
                key=lambda feature: abs(feature.center_xyz_mm[1]),
            )
            task = base_task.model_copy(
                update={
                    "metadata": {
                        "candidate_target_groups": [
                            {
                                "group_id": "TG01",
                                "source_sha256": snapshot.source_sha256,
                                "member_kind": "face",
                                "member_handles": [target.handle],
                                "marker_handles": [target.handle],
                                "compatible_operations": ["replace_profile"],
                                "semantic_summary": (
                                    "Exposed flower insert face with a central bore."
                                ),
                            }
                        ]
                    }
                }
            )

            result = Harness(
                planner=_HexProfilePlanner(),
                max_attempts=1,
                execute=True,
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
            self.assertIsNotNone(result.execution)
            assert result.execution is not None
            self.assertTrue(result.execution.valid)
            self.assertEqual(result.execution.output_solids, 2)
            applied = result.execution.steps[0].applied_parameters
            self.assertEqual(applied["sides"], 6)
            self.assertTrue(applied["preserve_inner_profiles"])
            self.assertEqual(applied["polygon_side_count"], 6)
            self.assertEqual(applied["preserved_inner_profile_count"], 1)
            self.assertTrue(applied["matching_socket_replaced"])
            self.assertTrue(applied["mating_clearance_positive"])
            self.assertTrue(applied["rear_profile_preserved"])
            self.assertAlmostEqual(
                float(cast(float, applied["extent_depth_mm"])),
                4.0,
                places=4,
            )
            self.assertNotAlmostEqual(result.execution.volume_delta_mm3, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
