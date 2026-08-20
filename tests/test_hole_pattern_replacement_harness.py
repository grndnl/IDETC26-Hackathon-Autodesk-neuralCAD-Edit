"""Public-harness regression for source-related mounting-pattern replacement."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.harnesses.neuralcad.models import EditTask, HarnessStatus, PlannerMetadata
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.runner import Harness


class _PatternPlanner:
    name = "hole-pattern-replacement-regression"
    metadata = PlannerMetadata(model="deterministic-hole-pattern-replacement")

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("No repair expected")
        return {
            "task_summary": "Replace the triangular mount with a 2 by 2 layout.",
            "steps": [
                {
                    "step_id": "replace-mounting-pattern",
                    "operation": "replace_hole_pattern",
                    "target_description": "The selected three-point mounting face.",
                    "target_selector": {
                        "kind": "face",
                        "candidate_group_ids": ["TG01"],
                    },
                    "parameters": {},
                    "rationale": (
                        "The candidate relation supplies the four-point reference "
                        "and preserves the target's own hole profile."
                    ),
                }
            ],
            "constraints": ["Preserve every non-mounting feature and source solid."],
            "success_criteria": ["The target face contains exactly four mount holes."],
        }


def _block_with_holes(
    x_min: float,
    centers_xz: tuple[tuple[float, float], ...],
) -> cq.Shape:
    block = cq.Solid.makeBox(20.0, 5.0, 20.0, cq.Vector(x_min, 0.0, 0.0))
    for x, z in centers_xz:
        cutter = cq.Solid.makeCylinder(
            1.5,
            5.2,
            cq.Vector(x, -0.1, z),
            cq.Vector(0.0, 1.0, 0.0),
        )
        block = block.cut(cutter)
    return block


class HolePatternReplacementHarnessTests(unittest.TestCase):
    def test_three_point_target_inherits_rectangular_reference_layout(self) -> None:
        target = _block_with_holes(
            -30.0,
            ((-24.0, 14.0), (-16.0, 14.0), (-20.0, 6.0)),
        )
        reference = _block_with_holes(
            10.0,
            ((16.0, 14.0), (24.0, 14.0), (16.0, 6.0), (24.0, 6.0)),
        )
        with tempfile.TemporaryDirectory(prefix="neuralcad-hole-pattern-") as raw:
            root = Path(raw)
            source_path = root / "source.step"
            cq.exporters.export(
                cq.Compound.makeCompound([target, reference]),
                str(source_path),
            )
            base_task = EditTask(
                request_id="replace-three-point-mount",
                instruction=(
                    "Change the three-point mounting system to four points, "
                    "similar to the reference block."
                ),
                step_path=source_path,
            )
            snapshot = inspect_step(base_task)
            target_face = next(
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and feature.geometry_type == "PLANE"
                and feature.center_xyz_mm[0] < 0.0
                and abs(feature.center_xyz_mm[1]) < 1e-6
                and feature.bbox_size_xyz_mm == (20.0, 0.0, 20.0)
            )
            reference_face = next(
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and feature.geometry_type == "PLANE"
                and feature.center_xyz_mm[0] > 0.0
                and abs(feature.center_xyz_mm[1]) < 1e-6
                and feature.bbox_size_xyz_mm == (20.0, 0.0, 20.0)
            )
            task = base_task.model_copy(
                update={
                    "metadata": {
                        "candidate_target_groups": [
                            {
                                "group_id": "TG01",
                                "source_sha256": snapshot.source_sha256,
                                "member_kind": "face",
                                "member_handles": [target_face.handle],
                                "marker_handles": [target_face.handle],
                                "reference_handles": [reference_face.handle],
                                "reference_marker_handles": [reference_face.handle],
                                "compatible_operations": ["replace_hole_pattern"],
                                "semantic_summary": (
                                    "Three-hole triangular target paired with a "
                                    "four-hole rectangular reference."
                                ),
                                "bound_parameters_by_operation": {
                                    "replace_hole_pattern": {
                                        "reference_face_handle": reference_face.handle,
                                        "layout_policy": "rectangular_from_target_pitch",
                                        "hole_profile_policy": "preserve_target",
                                    }
                                },
                                "bound_parameter_sources_by_operation": {
                                    "replace_hole_pattern": {
                                        "reference_face_handle": "geometry_derived",
                                        "layout_policy": "geometry_derived",
                                        "hole_profile_policy": "design_policy",
                                    }
                                },
                            }
                        ]
                    }
                }
            )

            result = Harness(
                planner=_PatternPlanner(),
                max_attempts=1,
                execute=True,
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
            self.assertIsNotNone(result.execution)
            assert result.execution is not None
            self.assertTrue(result.execution.valid)
            self.assertEqual(result.execution.output_solids, 2)
            applied = result.execution.steps[0].applied_parameters
            self.assertEqual(
                applied["reference_face_handle"],
                reference_face.handle,
            )
            self.assertEqual(applied["source_target_hole_count"], 3)
            self.assertEqual(applied["source_reference_hole_count"], 4)
            self.assertEqual(applied["output_target_hole_count"], 4)
            self.assertEqual(applied["filled_hole_count"], 1)
            self.assertEqual(applied["created_hole_count"], 2)
            self.assertTrue(applied["copied_hole_profile"])
            self.assertTrue(applied["unrelated_solids_preserved"])


if __name__ == "__main__":
    unittest.main()
