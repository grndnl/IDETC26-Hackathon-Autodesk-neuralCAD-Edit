"""Focused tests for source-only relation grounding in Milestone 12D."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from experiments.finish_obligation_pipeline.run_experiment import (
    FrozenPlanner,
    build_level_relation_metadata,
)
from src.harnesses.neuralcad import EditTask, Harness, HarnessStatus


class FinishObligationExperimentTest(unittest.TestCase):
    def test_level_reference_rejects_nearer_remote_distractor(self) -> None:
        with tempfile.TemporaryDirectory(prefix="level-relation-test-") as raw_root:
            path = Path(raw_root) / "stepped-bottom.step"
            bridge = cq.Solid.makeBox(60.0, 10.0, 5.0, cq.Vector(0.0, 0.0, 10.0))
            target_leg = cq.Solid.makeBox(
                20.0,
                10.0,
                10.0,
                cq.Vector(0.0, 0.0, 0.0),
            )
            adjacent_leg = cq.Solid.makeBox(
                20.0,
                10.0,
                5.0,
                cq.Vector(20.0, 0.0, 5.0),
            )
            remote_leg = cq.Solid.makeBox(
                10.0,
                10.0,
                8.0,
                cq.Vector(50.0, 0.0, 2.0),
            )
            shape = bridge.fuse(target_leg).fuse(adjacent_leg).fuse(remote_leg)
            cq.exporters.export(shape, str(path))

            metadata, evidence = build_level_relation_metadata(path)
            payload = {
                "task_summary": "Level the lowest face to its adjacent support.",
                "steps": [
                    {
                        "step_id": "level-adjacent-face",
                        "operation": "level_region_to_reference",
                        "target_description": "The lowest large horizontal face.",
                        "target_selector": {
                            "kind": "face",
                            "scope": "single",
                            "view_markers": ["L01"],
                        },
                        "parameters": {
                            "reference_face_selector": {
                                "kind": "face",
                                "scope": "single",
                                "view_markers": ["L02"],
                            }
                        },
                        "rationale": "Use the projection-adjacent same-owner face.",
                    }
                ],
                "constraints": ["Keep one connected solid."],
                "success_criteria": ["The target reaches the reference plane."],
                "assumptions": [],
                "uncertainties": [],
            }
            result = Harness(
                planner=FrozenPlanner(payload),
                execute=True,
            ).run(
                EditTask(
                    request_id="level-relation-distractor",
                    instruction="Level the bottom step with the adjacent surface.",
                    step_path=path,
                    metadata=metadata,
                ),
                Path(raw_root) / "run",
            )

        self.assertTrue(shape.isValid())
        self.assertEqual(len(shape.Solids()), 1)
        self.assertEqual(evidence.get("target_center_xyz_mm"), [10.0, 5.0, 0.0])
        self.assertEqual(
            evidence.get("reference_center_xyz_mm"),
            [30.0, 5.0, 5.0],
        )
        self.assertEqual(evidence.get("distance_mm"), 5.0)
        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertTrue(applied["source_relation_verified"])
        self.assertTrue(applied["target_footprint_reaches_reference"])


if __name__ == "__main__":
    unittest.main()
