from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.contracts import CameraState, TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.geometry import GeometryService, SnapshotGeometryIndex


class GeometryServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        start = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        task = TaskSpec("task-1", "Inspect the box.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            self.root / "case",
            python_executable=Path(__import__("sys").executable),
        )
        self.geometry = GeometryService(self.controller)
        self.camera = CameraState(
            projection="orthographic",
            position=(0.0, 0.0, 100.0),
            direction=(0.0, 0.0, -1.0),
            up=(0.0, 1.0, 0.0),
            target=(0.0, 0.0, 0.0),
            scale=13.0,
            width=256,
            height=256,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_entities_return_snapshot_bound_exact_handles(self) -> None:
        faces = self.geometry.entities("face")
        edges = self.geometry.entities("edge")
        bodies = self.geometry.entities("body")

        self.assertEqual(len(faces), 6)
        self.assertEqual(len(edges), 12)
        self.assertEqual(len(bodies), 1)
        self.assertTrue(all(handle.snapshot_id == "s-000000" for handle in faces))
        self.assertEqual(len({handle.fingerprint for handle in faces}), 6)

    def test_filter_and_measure_use_numeric_geometry_not_language(self) -> None:
        planar = self.geometry.filter(
            self.geometry.entities("face"), geometry_type="PLANE"
        )

        self.assertEqual(len(planar), 6)
        areas = sorted(self.geometry.measure(handle)["measure"] for handle in planar)
        self.assertEqual(areas, [200.0, 200.0, 300.0, 300.0, 600.0, 600.0])
        self.assertEqual(self.geometry.geometry_type(planar[0]), "PLANE")

    def test_boundary_and_adjacency_expand_an_exact_face(self) -> None:
        face = self.geometry.entities("face")[0]

        boundary = self.geometry.boundary_edges(face)
        adjacent = self.geometry.adjacent(face, kind="face")

        self.assertEqual(len(boundary), 4)
        self.assertEqual(len(adjacent), 4)
        self.assertTrue(all(handle.entity_kind == "edge" for handle in boundary))

    def test_edge_face_adjacency_uses_index_on_many_face_shape(self) -> None:
        solids = [
            cq.Workplane("XY").box(1, 1, 1).translate((index * 2, 0, 0)).val()
            for index in range(20)
        ]
        start = self.root / "many-boxes.step"
        cq.exporters.export(cq.Compound.makeCompound(solids), str(start))
        controller = WorkbenchController.start(
            TaskSpec("many", "Inspect.", "edit", "many", start),
            self.root / "many-case",
            python_executable=Path(__import__("sys").executable),
        )
        geometry = GeometryService(controller)
        edge = geometry.entities("edge")[0]

        started = time.monotonic()
        adjacent = geometry.adjacent(edge, kind="face")
        elapsed = time.monotonic() - started

        self.assertEqual(len(adjacent), 2)
        face = adjacent[0]
        self.assertEqual(
            geometry.adjacent(face, kind="edge"), geometry.boundary_edges(face)
        )
        boundary_indices = tuple(
            handle.entity_index for handle in geometry.boundary_edges(face)
        )
        self.assertEqual(boundary_indices, tuple(sorted(boundary_indices)))
        self.assertEqual(
            len(set(geometry.adjacent(edge, kind="face"))), len(adjacent)
        )
        self.assertLess(elapsed, 1.0)

    def test_old_handle_is_rejected_after_snapshot_change(self) -> None:
        old_face = self.geometry.entities("face")[0]
        trial = self.controller.try_action("translate", vector=(1, 0, 0))
        self.controller.keep(trial.trial_id)

        with self.assertRaisesRegex(WorkbenchFailure, "stale_selection"):
            self.geometry.measure(old_face)

    def test_component_records_are_cached_per_current_snapshot(self) -> None:
        first = self.geometry.components()
        second = self.geometry.components()

        self.assertIs(first, second)
        self.assertEqual(first[0].snapshot_id, "s-000000")

        trial = self.controller.try_action("translate", vector=(1, 0, 0))
        self.controller.keep(trial.trial_id)
        changed = self.geometry.components()

        self.assertIsNot(first, changed)
        self.assertTrue(all(item.snapshot_id == "s-000001" for item in changed))

    def test_immutable_indexes_inspect_historical_snapshots_without_checkout(self) -> None:
        trial = self.controller.try_action("translate", vector=(1, 0, 0))
        self.controller.keep(trial.trial_id)
        start_index = SnapshotGeometryIndex(self.controller.snapshots[0])
        candidate_index = SnapshotGeometryIndex(self.controller.snapshots[1])

        start_body = start_index.entities("body")[0]
        candidate_body = candidate_index.entities("body")[0]

        self.assertNotEqual(
            start_index.measure(start_body)["center"],
            candidate_index.measure(candidate_body)["center"],
        )
        self.assertEqual(self.controller.current.snapshot_id, "s-000001")
        with self.assertRaisesRegex(WorkbenchFailure, "stale_selection"):
            candidate_index.entity(start_body)

    def test_pick_maps_center_ray_to_exact_face_and_body_handles(self) -> None:
        face = self.geometry.pick(self.camera, x=0.5, y=0.5, kind="face")
        body = self.geometry.pick(self.camera, x=0.5, y=0.5, kind="body")

        self.assertIsNotNone(face)
        self.assertIsNotNone(body)
        self.assertEqual(face.entity_kind, "face")
        self.assertEqual(body.entity_kind, "body")
        self.assertEqual(face.snapshot_id, "s-000000")
        self.assertEqual(body.snapshot_id, "s-000000")

    def test_pick_maps_near_boundary_point_to_hit_face_edge(self) -> None:
        edge = self.geometry.pick(
            self.camera,
            x=0.5 + 4.9 / 26.0,
            y=0.5,
            kind="edge",
        )

        self.assertIsNotNone(edge)
        self.assertEqual(edge.entity_kind, "edge")
        self.assertIn(edge, self.geometry.entities("edge"))

    def test_pick_returns_none_when_camera_ray_misses_shape(self) -> None:
        self.assertIsNone(
            self.geometry.pick(self.camera, x=0.0, y=0.0, kind="face")
        )


if __name__ == "__main__":
    unittest.main()
