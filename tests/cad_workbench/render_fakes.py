"""Deterministic test-only PNG renderers for non-visual behavior tests."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image


def _camera_size(camera) -> tuple[int, int]:
    if isinstance(camera, dict):
        return int(camera["width"]), int(camera["height"])
    return int(camera.width), int(camera.height)


def _write_image(path: Path, size: tuple[int, int]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (210, 210, 210)).save(output)
    return output


def fake_render_step_camera(_step_path, output_path, *, camera, **_kwargs):
    return _write_image(output_path, _camera_size(camera))


def fake_render_step_cameras(_step_path, outputs, **_kwargs):
    return {
        name: _write_image(output_path, _camera_size(camera))
        for name, (output_path, camera) in outputs.items()
    }


def fake_render_step_views(_step_path, output_dir, *, views, size, **_kwargs):
    root = Path(output_dir)
    return {
        name: _write_image(root / f"tmp_{name}.png", tuple(size))
        for name in views
    }


def fake_viewport_renderer(_render_id, output_path, camera, _marks) -> None:
    output = _write_image(output_path, _camera_size(camera))
    with Image.open(output).convert("RGB") as image:
        image.putpixel((0, 0), (0, 0, 0))
        image.save(output)


def install_fast_rendering(test_case: unittest.TestCase) -> None:
    """Patch imported render boundaries without bypassing CAD or agent state."""

    boundaries = (
        ("src.cad_workbench.atlases.render_step_cameras", fake_render_step_cameras),
        ("src.cad_workbench.finalizer.render_step_views", fake_render_step_views),
        ("src.cad_workbench.reviews.render_step_views", fake_render_step_views),
        ("src.cad_workbench.critic_tools.render_step_views", fake_render_step_views),
        (
            "src.cad_workbench.interpretation_session.render_step_views",
            fake_render_step_views,
        ),
        ("src.cad_workbench.comparisons.render_step_camera", fake_render_step_camera),
        (
            "src.cad_workbench.viewport.PersistentViewport._run_renderer",
            fake_viewport_renderer,
        ),
    )
    for target, implementation in boundaries:
        renderer_patch = patch(target, side_effect=implementation)
        renderer_patch.start()
        test_case.addCleanup(renderer_patch.stop)
