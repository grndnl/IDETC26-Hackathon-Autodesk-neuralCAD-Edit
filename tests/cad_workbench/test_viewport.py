from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.geometry import GeometryService
from src.cad_workbench.viewport import PersistentViewport


class ViewportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        task = TaskSpec("task-1", "Pick the front face.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task, root / "case", python_executable=Path(__import__("sys").executable)
        )
        self.geometry = GeometryService(self.controller)
        self.viewport = PersistentViewport(
            self.controller, self.geometry, size=(256, 256)
        )

    def tearDown(self) -> None:
        self.viewport.close()
        self.temp_dir.cleanup()

    def test_standard_view_records_exact_camera_and_image_identity(self) -> None:
        render = self.viewport.standard("front")

        self.assertEqual(render.render_id, "r-000000")
        self.assertEqual(render.snapshot_id, "s-000000")
        self.assertEqual(render.camera.projection, "orthographic")
        self.assertEqual((render.camera.width, render.camera.height), (256, 256))
        self.assertTrue(render.image_path.is_file())
        with Image.open(render.image_path) as image:
            self.assertEqual(image.size, (256, 256))

    def test_render_event_names_autodesk_ais_backend(self) -> None:
        self.viewport.standard("front")

        events = [
            json.loads(line)
            for line in (self.controller.store.root / "events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        render_event = [event for event in events if event["kind"] == "render_created"][-1]

        self.assertEqual(render_event["backend"], "autodesk_ais_subprocess")

    def test_normalized_center_pick_returns_exact_face_handle(self) -> None:
        render = self.viewport.standard("front")

        result = self.viewport.pick(
            render.render_id,
            x=0.5,
            y=0.5,
            mode="face",
            expected_render_id=render.render_id,
        )

        self.assertEqual(result.render_id, render.render_id)
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.candidates[0].entity_kind, "face")
        self.assertEqual(result.candidates[0].snapshot_id, "s-000000")

    def test_render_bound_coordinate_rejects_mismatched_render(self) -> None:
        first = self.viewport.standard("front")
        second = self.viewport.standard("right")

        with self.assertRaisesRegex(WorkbenchFailure, "render_mismatch"):
            self.viewport.pick(
                second.render_id,
                x=0.5,
                y=0.5,
                mode="face",
                expected_render_id=first.render_id,
            )

    def test_confirmed_selection_persists_across_camera_change(self) -> None:
        first = self.viewport.standard("front")
        picked = self.viewport.pick(first.render_id, x=0.5, y=0.5, mode="face")
        confirmed = self.viewport.confirm(picked.candidates[0])

        second = self.viewport.orbit(yaw_degrees=20, pitch_degrees=-10)

        self.assertNotEqual(second.render_id, first.render_id)
        self.assertEqual(self.viewport.selections, (confirmed,))
        self.assertEqual(confirmed.snapshot_id, second.snapshot_id)

    def test_sparse_marks_are_render_local_handle_mappings(self) -> None:
        handles = self.geometry.entities("face")[:3]

        marked = self.viewport.mark(handles)

        self.assertEqual(set(marked.marks), {"A", "B", "C"})
        self.assertEqual(tuple(marked.marks.values()), handles)
        self.assertTrue(marked.image_path.is_file())

    def test_orbit_and_zoom_update_plain_camera_state(self) -> None:
        front = self.viewport.standard("front")
        orbited = self.viewport.orbit(yaw_degrees=20, pitch_degrees=-10)
        zoomed = self.viewport.zoom(2.0)

        self.assertNotEqual(orbited.camera.position, front.camera.position)
        self.assertAlmostEqual(zoomed.camera.scale, orbited.camera.scale / 2.0)

    def test_renderer_failure_is_structured_and_does_not_kill_parent(self) -> None:
        broken = PersistentViewport(
            self.controller,
            self.geometry,
            size=(64, 64),
            python_executable=Path("/bin/false"),
        )
        try:
            with self.assertRaisesRegex(WorkbenchFailure, "render_failure"):
                broken.standard("front")
            self.assertEqual(self.controller.current.snapshot_id, "s-000000")
        finally:
            broken.close()

    def test_viewport_uses_shared_fresh_display_recovery(self) -> None:
        calls: list[list[str]] = []

        def fake_run(arguments, **_kwargs):
            calls.append(list(arguments))
            if len(calls) == 1:
                return SimpleNamespace(returncode=-11, stdout="", stderr="")
            request = json.loads(Path(arguments[-1]).read_text(encoding="utf-8"))
            image = Image.new("RGB", (64, 64), "white")
            image.putpixel((0, 0), (0, 0, 0))
            image.save(request["output_path"])
            return SimpleNamespace(returncode=0, stdout="recovered", stderr="")

        recovered = PersistentViewport(
            self.controller,
            self.geometry,
            size=(64, 64),
        )
        try:
            with (
                patch(
                    "src.cad_workbench.rendering.shutil.which",
                    return_value="/usr/bin/xvfb-run",
                ),
                patch(
                    "src.cad_workbench.rendering._run_process_group",
                    side_effect=fake_run,
                ),
            ):
                render = recovered.standard("front")
            self.assertTrue(render.image_path.is_file())
            self.assertEqual(calls[1][:2], ["/usr/bin/xvfb-run", "-a"])
        finally:
            recovered.close()

    def test_uniform_renderer_image_is_rejected(self) -> None:
        root = Path(self.temp_dir.name)
        fake_renderer = root / "black-renderer"
        fake_renderer.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            "from PIL import Image\n"
            "request = json.loads(Path(sys.argv[-1]).read_text())\n"
            "Image.new('RGB', (64, 64), (0, 0, 0)).save(request['output_path'])\n",
            encoding="utf-8",
        )
        fake_renderer.chmod(0o755)
        viewport = PersistentViewport(
            self.controller,
            self.geometry,
            size=(64, 64),
            python_executable=fake_renderer,
        )
        try:
            with self.assertRaisesRegex(WorkbenchFailure, "uniform image"):
                viewport.standard("front")
        finally:
            viewport.close()


if __name__ == "__main__":
    unittest.main()
