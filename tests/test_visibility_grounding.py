from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.observer import inspect_step


class VisibilityGroundingTests(unittest.TestCase):
    def test_opposite_box_face_is_in_frame_but_occluded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            step_path = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(10, 10, 10), str(step_path))
            task = EditTask(
                request_id="visibility-box",
                instruction="Select the front face.",
                step_path=step_path,
            )
            snapshot = inspect_step(task)
            planar = [
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and feature.geometry_type == "PLANE"
                and abs(feature.center_xyz_mm[2]) > 4.9
            ]
            front = max(planar, key=lambda feature: feature.center_xyz_mm[2])
            back = min(planar, key=lambda feature: feature.center_xyz_mm[2])
            packet = build_grounded_view_packet(
                task,
                canonical_camera_set(),
                root / "views",
                marker_mode="handles",
                candidate_handles=[front.handle, back.handle],
                width=512,
                height=512,
            )
            by_camera = {view.camera.spec.name: view for view in packet.views}
            front_markers = {
                marker.handle: marker for marker in by_camera["front"].projected_markers
            }
            back_markers = {
                marker.handle: marker for marker in by_camera["back"].projected_markers
            }
            self.assertTrue(front_markers[front.handle].visible)
            self.assertTrue(front_markers[back.handle].in_frame)
            self.assertFalse(front_markers[back.handle].visible)
            self.assertEqual(
                front_markers[back.handle].visibility_status,
                "occluded",
            )
            self.assertTrue(back_markers[back.handle].visible)
            self.assertFalse(back_markers[front.handle].visible)


if __name__ == "__main__":
    unittest.main()
