"""Public-harness regression for a source-footprint perimeter flange."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad.models import EditTask, HarnessStatus, PlannerMetadata
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.runner import Harness


class _FlangePlanner:
    name = "perimeter-flange-regression"
    metadata = PlannerMetadata(model="deterministic-perimeter-flange")

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("No repair expected")
        return {
            "task_summary": "Add an open-center perimeter flange with four holes.",
            "steps": [
                {
                    "step_id": "construct-perimeter-flange",
                    "operation": "construct_perimeter_flange",
                    "target_description": "The selected open support footprint.",
                    "target_selector": {
                        "kind": "face",
                        "candidate_group_ids": ["TG01"],
                    },
                    "parameters": {
                        "width_mm": 3.0,
                        "thickness_mm": 2.0,
                        "hole_count": 4,
                        "hole_diameter_mm": 1.0,
                        "hole_edge_offset_mm": 1.5,
                        "preserve_inner_openings": True,
                    },
                    "rationale": (
                        "The complete bounded face supplies the outer and inner "
                        "profiles; no point anchor is required."
                    ),
                }
            ],
            "constraints": ["Keep the central source opening empty."],
            "success_criteria": ["One connected flange contains four holes."],
        }


class PerimeterFlangeHarnessTests(unittest.TestCase):
    def test_open_support_face_builds_connected_four_hole_flange(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-perimeter-flange-") as raw:
            root = Path(raw)
            source_path = root / "source.step"
            source = cast(
                cq.Shape,
                cq.Workplane("XY").rect(20.0, 10.0).rect(8.0, 4.0).extrude(5.0).val(),
            )
            cq.exporters.export(source, str(source_path))
            base_task = EditTask(
                request_id="perimeter-flange-control",
                instruction=(
                    "Add a 2 mm thick, 3 mm wide flange on the flat bottom, keep "
                    "the center open, and add four diameter 1 mm mounting holes."
                ),
                step_path=source_path,
            )
            snapshot = inspect_step(base_task)
            target = next(
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and feature.geometry_type == "PLANE"
                and abs(feature.center_xyz_mm[2]) < 1e-6
                and feature.bbox_size_xyz_mm == (20.0, 10.0, 0.0)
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
                                "compatible_operations": ["construct_perimeter_flange"],
                                "semantic_summary": (
                                    "Flat support footprint with one central opening."
                                ),
                            }
                        ]
                    }
                }
            )

            result = Harness(
                planner=_FlangePlanner(),
                max_attempts=1,
                execute=True,
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
            self.assertIsNotNone(result.execution)
            assert result.execution is not None
            self.assertTrue(result.execution.valid)
            self.assertEqual(result.execution.output_solids, 1)
            applied = result.execution.steps[0].applied_parameters
            self.assertEqual(applied["hole_count"], 4)
            self.assertEqual(applied["output_mounting_hole_count"], 4)
            self.assertEqual(applied["preserved_inner_opening_count"], 1)
            self.assertTrue(applied["connected_host_solid"])
            self.assertTrue(applied["support_bbox_preserved"])
            self.assertEqual(applied["thickness_direction"], "into_host_support_depth")
            self.assertEqual(applied["outer_size_uv_mm"], [26.0, 16.0])


if __name__ == "__main__":
    unittest.main()
