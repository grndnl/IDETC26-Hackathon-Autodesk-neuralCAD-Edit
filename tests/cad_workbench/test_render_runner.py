from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.cad_workbench import rendering
from src.cad_workbench.contracts import CameraState, WorkbenchFailure
from src.cad_workbench.render_runner import run
from src.utils.cadquery_rendering import VIEW_PROJECTIONS, render_to_png


class RenderRunnerTests(unittest.TestCase):
    def test_retry_classifier_distinguishes_display_crashes_from_cad_errors(self) -> None:
        self.assertTrue(
            rendering._should_retry_with_fresh_display(
                1, "Aspect_DisplayConnectionDefinitionError"
            )
        )
        self.assertTrue(rendering._should_retry_with_fresh_display(-11, "segfault"))
        self.assertTrue(rendering._should_retry_with_fresh_display(1, "  \n"))
        self.assertFalse(
            rendering._should_retry_with_fresh_display(1, "STEP import failed")
        )
        self.assertFalse(rendering._should_retry_with_fresh_display(0, ""))

    def test_explicit_camera_batch_loads_one_step_and_renders_every_scene(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step_path = root / "asymmetric.step"
            front_path = root / "front.png"
            right_path = root / "right.png"
            request_path = root / "request.json"
            asymmetric = (
                cq.Workplane("XY")
                .box(20, 10, 4)
                .faces(">Z")
                .workplane()
                .transformed(offset=(6, 2, 0))
                .box(4, 3, 8)
            )
            cq.exporters.export(asymmetric, str(step_path))
            request_path.write_text(
                json.dumps(
                    {
                        "step_path": str(step_path),
                        "scenes": [
                            {
                                "name": "front",
                                "camera": {
                                    "direction": [0.0, 0.0, -1.0],
                                    "height": 64,
                                    "position": [0.0, 0.0, 100.0],
                                    "projection": "orthographic",
                                    "scale": 13.0,
                                    "target": [0.0, 0.0, 0.0],
                                    "up": [0.0, 1.0, 0.0],
                                    "width": 96,
                                },
                                "highlights": [],
                                "marks": {},
                                "output_path": str(front_path),
                            },
                            {
                                "name": "right",
                                "camera": {
                                    "direction": [-1.0, 0.0, 0.0],
                                    "height": 64,
                                    "position": [100.0, 0.0, 0.0],
                                    "projection": "orthographic",
                                    "scale": 13.0,
                                    "target": [0.0, 0.0, 0.0],
                                    "up": [0.0, 0.0, 1.0],
                                    "width": 96,
                                },
                                "highlights": [],
                                "marks": {},
                                "output_path": str(right_path),
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(run(request_path), 0)
            for output_path in (front_path, right_path):
                self.assertTrue(output_path.is_file())
                with Image.open(output_path) as image:
                    self.assertEqual(image.size, (96, 64))

    def test_parent_explicit_camera_batch_uses_one_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step_path = root / "box.step"
            step_path.write_bytes(b"STEP")
            camera = CameraState(
                projection="orthographic",
                position=(0.0, 0.0, 100.0),
                direction=(0.0, 0.0, -1.0),
                up=(0.0, 1.0, 0.0),
                target=(0.0, 0.0, 0.0),
                scale=13.0,
                width=96,
                height=64,
            )
            outputs = {
                "front": (root / "front.png", camera),
                "back": (root / "back.png", camera),
            }
            requests: list[dict[str, object]] = []

            def fake_run(arguments, **_kwargs):
                request = json.loads(Path(arguments[-1]).read_text(encoding="utf-8"))
                requests.append(request)
                for scene in request["scenes"]:
                    image = Image.new("RGB", (96, 64), "white")
                    image.putpixel((0, 0), (0, 0, 0))
                    image.save(scene["output_path"])
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("src.cad_workbench.rendering._run_process_group", side_effect=fake_run) as process:
                paths = rendering.render_step_cameras(
                    step_path,
                    outputs,
                    python_executable=Path(__import__("sys").executable),
                    timeout_seconds=30.0,
                    failure_code="render_failure",
                )

            self.assertEqual(process.call_count, 1)
            self.assertEqual(requests[0]["step_path"], str(step_path))
            self.assertEqual([item["name"] for item in requests[0]["scenes"]], ["front", "back"])
            self.assertEqual(paths, {name: value[0] for name, value in outputs.items()})

    def test_parent_retries_dead_display_once_with_fresh_xvfb(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step_path = root / "box.step"
            step_path.write_bytes(b"STEP")
            output_path = root / "front.png"
            camera = CameraState(
                projection="orthographic",
                position=(0.0, 0.0, 100.0),
                direction=(0.0, 0.0, -1.0),
                up=(0.0, 1.0, 0.0),
                target=(0.0, 0.0, 0.0),
                scale=13.0,
                width=96,
                height=64,
            )

            def fake_run(arguments, **_kwargs):
                if arguments[0] != "/usr/bin/xvfb-run":
                    return SimpleNamespace(
                        returncode=1,
                        stdout="",
                        stderr=(
                            "Aspect_DisplayConnectionDefinitionError: "
                            'Can not connect to server ":102"'
                        ),
                    )
                request = json.loads(Path(arguments[-1]).read_text(encoding="utf-8"))
                image = Image.new("RGB", (96, 64), "white")
                image.putpixel((0, 0), (0, 0, 0))
                image.save(request["scenes"][0]["output_path"])
                return SimpleNamespace(returncode=0, stdout="recovered", stderr="")

            with (
                patch.dict(
                    "src.cad_workbench.rendering.os.environ",
                    {"DISPLAY": ":102", "XAUTHORITY": "/tmp/stale", "PATH": "/usr/bin"},
                    clear=True,
                ),
                patch(
                    "src.cad_workbench.rendering.shutil.which",
                    return_value="/usr/bin/xvfb-run",
                ),
                patch(
                    "src.cad_workbench.rendering._run_process_group",
                    side_effect=fake_run,
                ) as process,
            ):
                paths = rendering.render_step_cameras(
                    step_path,
                    {"front": (output_path, camera)},
                    python_executable=Path(__import__("sys").executable),
                    timeout_seconds=30.0,
                    failure_code="render_failure",
                )

            self.assertEqual(paths, {"front": output_path})
            self.assertEqual(process.call_count, 2)
            retry_arguments = process.call_args_list[1].args[0]
            retry_environment = process.call_args_list[1].kwargs["env"]
            self.assertEqual(retry_arguments[:2], ["/usr/bin/xvfb-run", "-a"])
            self.assertNotIn("DISPLAY", retry_environment)
            self.assertNotIn("XAUTHORITY", retry_environment)
            self.assertIn("fresh Xvfb retry", output_path.with_suffix(".stderr.txt").read_text())

    def test_parent_does_not_retry_non_display_renderer_failure(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step_path = root / "box.step"
            step_path.write_bytes(b"STEP")
            camera = CameraState(
                projection="orthographic",
                position=(0.0, 0.0, 100.0),
                direction=(0.0, 0.0, -1.0),
                up=(0.0, 1.0, 0.0),
                target=(0.0, 0.0, 0.0),
                scale=13.0,
                width=96,
                height=64,
            )
            failure = SimpleNamespace(
                returncode=1, stdout="", stderr="STEP import failed"
            )

            with patch(
                "src.cad_workbench.rendering._run_process_group", return_value=failure
            ) as process:
                with self.assertRaises(WorkbenchFailure):
                    rendering.render_step_cameras(
                        step_path,
                        {"front": (root / "front.png", camera)},
                        python_executable=Path(__import__("sys").executable),
                        timeout_seconds=30.0,
                        failure_code="render_failure",
                    )

            self.assertEqual(process.call_count, 1)

    def test_parent_caps_persisted_renderer_output_and_records_retry_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            stdout_path = root / "render_stdout.txt"
            stderr_path = root / "render_stderr.txt"
            failure = SimpleNamespace(
                returncode=1,
                stdout="x" * (rendering._MAX_CAPTURED_OUTPUT_CHARS + 500),
                stderr="STEP import failed",
            )

            with patch(
                "src.cad_workbench.rendering._run_process_group", return_value=failure
            ):
                completed = rendering._run_render_request(
                    ["renderer"],
                    repository_root=root,
                    environment={"DISPLAY": ":91", "PATH": "/usr/bin"},
                    timeout_seconds=30.0,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                    failure_code="render_failure",
                )

            self.assertEqual(completed.returncode, 1)
            self.assertLessEqual(
                len(stdout_path.read_text(encoding="utf-8")),
                rendering._MAX_CAPTURED_OUTPUT_CHARS,
            )
            attempts = json.loads(
                stdout_path.with_suffix(".attempts.json").read_text(encoding="utf-8")
            )
            self.assertEqual(attempts["attempts"][0]["display"], ":91")
            self.assertEqual(attempts["attempts"][0]["returncode"], 1)
            self.assertFalse(attempts["attempts"][0]["retry_eligible"])

    def test_timeout_kills_process_group_and_persists_attempt_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            stdout_path = root / "render_stdout.txt"
            stderr_path = root / "render_stderr.txt"

            with self.assertRaisesRegex(
                WorkbenchFailure, "rendering exceeded its time limit"
            ):
                rendering._run_render_request(
                    [
                        str(Path(__import__("sys").executable)),
                        "-c",
                        "import time; print('started', flush=True); time.sleep(60)",
                    ],
                    repository_root=root,
                    environment={"PATH": "/usr/bin"},
                    timeout_seconds=0.1,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                    failure_code="render_timeout",
                )

            attempts = json.loads(
                stdout_path.with_suffix(".attempts.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(attempts["attempts"][0]["timed_out"])
            self.assertEqual(attempts["attempts"][0]["timeout_seconds"], 0.1)
            self.assertFalse(attempts["attempts"][0]["cleanup_failed"])
            self.assertIn("started", stdout_path.read_text(encoding="utf-8"))

    def test_parent_rejects_uniform_or_corrupt_renderer_output(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step_path = root / "box.step"
            step_path.write_bytes(b"STEP")
            camera = CameraState(
                projection="orthographic",
                position=(0.0, 0.0, 100.0),
                direction=(0.0, 0.0, -1.0),
                up=(0.0, 1.0, 0.0),
                target=(0.0, 0.0, 0.0),
                scale=13.0,
                width=96,
                height=64,
            )

            def fake_run(arguments, **_kwargs):
                request = json.loads(Path(arguments[-1]).read_text(encoding="utf-8"))
                Image.new("RGB", (96, 64), "white").save(
                    request["scenes"][0]["output_path"]
                )
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("src.cad_workbench.rendering._run_process_group", side_effect=fake_run):
                with self.assertRaisesRegex(Exception, "uniform image"):
                    rendering.render_step_cameras(
                        step_path,
                        {"front": (root / "front.png", camera)},
                        python_executable=Path(__import__("sys").executable),
                        timeout_seconds=30.0,
                        failure_code="render_failure",
                    )

    def test_standard_view_matches_public_autodesk_renderer(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step_path = root / "asymmetric.step"
            reference_path = root / "autodesk.png"
            runner_path = root / "tmp_toprightiso.png"
            request_path = root / "request.json"
            asymmetric = (
                cq.Workplane("XY")
                .box(20, 10, 4)
                .faces(">Z")
                .workplane()
                .transformed(offset=(6, 2, 0))
                .box(4, 3, 8)
            )
            cq.exporters.export(asymmetric, str(step_path))
            shape = cq.importers.importStep(str(step_path)).val()
            render_to_png(
                shape,
                reference_path,
                proj=VIEW_PROJECTIONS["toprightiso"],
                width=192,
                height=160,
            )
            request_path.write_text(
                json.dumps(
                    {
                        "output_dir": str(root),
                        "size": [192, 160],
                        "step_path": str(step_path),
                        "views": ["toprightiso"],
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(run(request_path), 0)
            with Image.open(reference_path).convert("RGB") as reference:
                with Image.open(runner_path).convert("RGB") as actual:
                    self.assertEqual(actual.size, reference.size)
                    self.assertEqual(actual.tobytes(), reference.tobytes())

    def test_explicit_autodesk_camera_aligns_sparse_face_highlight(self) -> None:
        from src.utils.cadquery_rendering import render_scene_to_png

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            output_path = root / "highlighted.png"
            shape = cq.Workplane("XY").box(10, 20, 30).val()
            front_face = max(shape.Faces(), key=lambda face: face.Center().z)

            render_scene_to_png(
                shape,
                output_path,
                width=128,
                height=96,
                camera={
                    "position": [0.0, 0.0, 100.0],
                    "projection": "orthographic",
                    "scale": 13.0,
                    "target": [0.0, 0.0, 0.0],
                    "up": [0.0, 1.0, 0.0],
                },
                highlight_shapes=[front_face],
            )

            with Image.open(output_path).convert("RGB") as image:
                center_neighborhood = [
                    image.getpixel((x, y))
                    for x in range(59, 70)
                    for y in range(43, 54)
                ]
                self.assertTrue(
                    any(
                        red > 180
                        and red - green > 60
                        and red - blue > 60
                        for red, green, blue in center_neighborhood
                    ),
                    "the highlighted front face must cover the camera's center ray",
                )

    def test_explicit_camera_request_renders_one_whole_shape(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step_path = root / "box.step"
            output_path = root / "front.png"
            request_path = root / "request.json"
            cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(step_path))
            request_path.write_text(
                json.dumps(
                    {
                        "camera": {
                            "direction": [0.0, 0.0, -1.0],
                            "height": 96,
                            "position": [0.0, 0.0, 100.0],
                            "projection": "orthographic",
                            "scale": 13.0,
                            "target": [0.0, 0.0, 0.0],
                            "up": [0.0, 1.0, 0.0],
                            "width": 128,
                        },
                        "output_dir": str(root),
                        "output_path": str(output_path),
                        "size": [128, 96],
                        "step_path": str(step_path),
                        "views": [],
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(run(request_path), 0)
            self.assertTrue(output_path.is_file())
            with Image.open(output_path).convert("RGB") as image:
                self.assertEqual(image.size, (128, 96))
                self.assertTrue(
                    any(low < high for low, high in image.getextrema()),
                    "whole-shape render must contain visible geometry and background",
                )
                center = image.getpixel((64, 48))
                self.assertLessEqual(
                    max(center) - min(center),
                    5,
                    "unmarked Autodesk-style body material must be neutral gray",
                )

    def test_sparse_mark_adds_visible_red_highlight_without_changing_size(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step_path = root / "box.step"
            output_path = root / "marked.png"
            request_path = root / "request.json"
            cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(step_path))
            request_path.write_text(
                json.dumps(
                    {
                        "camera": {
                            "direction": [0.0, 0.0, -1.0],
                            "height": 96,
                            "position": [0.0, 0.0, 100.0],
                            "projection": "orthographic",
                            "scale": 13.0,
                            "target": [0.0, 0.0, 0.0],
                            "up": [0.0, 1.0, 0.0],
                            "width": 128,
                        },
                        "highlights": [],
                        "marks": {
                            "A": {"entity_index": 0, "entity_kind": "face"}
                        },
                        "output_path": str(output_path),
                        "step_path": str(step_path),
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(run(request_path), 0)
            with Image.open(output_path).convert("RGB") as image:
                self.assertEqual(image.size, (128, 96))
                self.assertTrue(
                    any(
                        red > 180 and green < 100 and blue < 100
                        for red, green, blue in image.get_flattened_data()
                    )
                )


if __name__ == "__main__":
    unittest.main()
