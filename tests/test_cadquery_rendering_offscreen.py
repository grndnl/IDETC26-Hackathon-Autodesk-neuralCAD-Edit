"""Pin: Linux rendering must never map a real, visible X11 window.

Both src/utils/cadquery_rendering.py and src/harnesses/neuralcad/grounded_views.py
create an ``Xw_Window`` named "offscreen" / "grounded-views" for GL rendering.
Before this fix, both explicitly called ``window.Map()``, which puts a real,
visible window on the user's screen for the lifetime of the render -- with
hundreds of renders per test run, that means repeated on-screen popups.

The fix calls ``Xw_Window.SetVirtual(True)`` right after creating the window
and before the shared ``if not window.IsMapped(): window.Map()`` guard runs.
A virtual window still exists as an X11 resource (OCCT needs one as a GL
render target, so it is visible to window-tree tools like ``xwininfo``), but
it never reaches X11 Map State ``IsViewable`` -- nothing appears on screen --
and ``view.Dump()`` output is unaffected (see the byte-identical checks
below and the manual probes recorded for this change).

These tests pin that behaviour two ways:
  * A cheap, X-independent spy on ``Xw_Window.SetVirtual`` so a regression
    (e.g. someone deletes the call while refactoring) fails immediately,
    without depending on X server timing.
  * A real end-to-end check of X11 Map State via ``xwininfo``, which is the
    ground-truth signal a human "did a window pop up?" complaint maps to.
    IsMapped() is NOT used for this -- OCCT reports IsMapped() == True for
    virtual windows too (bookkeeping only), so it cannot distinguish a real
    popup from a virtual one.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cadquery as cq

from src.utils.cadquery_rendering import render_to_png

LINUX_ONLY = unittest.skipUnless(
    sys.platform == "linux", "Xw_Window virtual-window mode is exercised on Linux only"
)
HAS_XWININFO = shutil.which("xwininfo") is not None


def _map_state(window_id_hex: str) -> str | None:
    """Return the X11 Map State line for a window, or None if the query races/fails."""
    try:
        result = subprocess.run(
            ["xwininfo", "-id", window_id_hex],
            env={"DISPLAY": ":0"},
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in result.stdout.splitlines():
        if "Map State:" in line:
            return line.strip()
    return None


@LINUX_ONLY
class SetVirtualIsCalledTest(unittest.TestCase):
    """Cheap regression pin: SetVirtual(True) must fire on every Linux render."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="offscreen-pin-")
        self.root = Path(self.temporary.name)
        self.shape = cq.Workplane("XY").box(5, 5, 5).val()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _spy_setvirtual():
        """A real bound-method replacement (not a MagicMock) that still calls
        through to the original C++ binding -- MagicMock does not implement
        the descriptor protocol, so `window.SetVirtual(True)` would otherwise
        be delivered without `self`."""
        from OCP.Xw import Xw_Window  # ty: ignore[unresolved-import]

        calls: list[bool] = []
        original = Xw_Window.SetVirtual

        def spy(self, value):  # noqa: ANN001
            calls.append(value)
            return original(self, value)

        return Xw_Window, spy, calls

    def test_render_to_png_marks_window_virtual(self) -> None:
        window_cls, spy, calls = self._spy_setvirtual()
        png_path = self.root / "tmp.png"
        with mock.patch.object(window_cls, "SetVirtual", spy):
            render_to_png(self.shape, str(png_path), width=128, height=128)
        self.assertEqual(calls, [True])
        self.assertTrue(png_path.is_file())

    def test_create_scene_marks_window_virtual(self) -> None:
        from src.harnesses.neuralcad.grounded_views import (
            _create_scene,
            _step_display_shapes,
        )

        step_path = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(5, 5, 5), str(step_path))
        scene = _step_display_shapes(step_path)

        window_cls, spy, calls = self._spy_setvirtual()
        with mock.patch.object(window_cls, "SetVirtual", spy):
            view, context, retained = _create_scene(scene.shapes, 128, 128)
        try:
            self.assertEqual(calls, [True])
            # IsVirtual() is real OCCT state (unlike IsMapped(), which is
            # bookkeeping-only for virtual windows) -- check it directly too.
            self.assertTrue(retained[3].IsVirtual())  # ty: ignore[unresolved-attribute]
        finally:
            context.RemoveAll(False)
            retained.clear()


@LINUX_ONLY
@unittest.skipUnless(HAS_XWININFO, "xwininfo is required to verify real X11 Map State")
class NeverBecomesViewableTest(unittest.TestCase):
    """Ground-truth pin: the window this process creates must never be
    reported IsViewable by the X server, i.e. it never actually pops up."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="offscreen-mapstate-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_create_scene_window_is_never_viewable(self) -> None:
        from src.harnesses.neuralcad.grounded_views import (
            _create_scene,
            _step_display_shapes,
        )

        step_path = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(5, 5, 5), str(step_path))
        scene = _step_display_shapes(step_path)

        view, context, retained = _create_scene(scene.shapes, 128, 128)
        try:
            window = retained[3]
            xid = hex(window.XWindow())  # ty: ignore[unresolved-attribute]
            state = _map_state(xid)
            if state is None:
                self.skipTest("xwininfo query raced or failed; not evidence either way")
            self.assertIn("IsUnMapped", state, f"window {xid} reported: {state}")
            self.assertNotIn("IsViewable", state)
        finally:
            context.RemoveAll(False)
            retained.clear()


class OutputIsByteIdenticalTest(unittest.TestCase):
    """The virtual-window change must be purely a visibility change."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="offscreen-hash-")
        self.root = Path(self.temporary.name)
        self.shape = cq.Workplane("XY").box(5, 5, 5).val()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @unittest.skipUnless(
        sys.platform == "linux", "compares against the Linux Xw_Window path"
    )
    def test_virtual_and_real_mapping_render_identical_bytes(self) -> None:
        import hashlib

        from OCP.Xw import Xw_Window  # ty: ignore[unresolved-import]

        fixed_path = self.root / "fixed.png"
        render_to_png(self.shape, str(fixed_path), width=128, height=128)

        # Neutralise SetVirtual to reconstruct the pre-fix code path (a real
        # Map() call) from the exact same source, and confirm pixels match.
        control_path = self.root / "control.png"
        with mock.patch.object(Xw_Window, "SetVirtual", lambda self, *_: None):
            render_to_png(self.shape, str(control_path), width=128, height=128)

        fixed_hash = hashlib.sha256(fixed_path.read_bytes()).hexdigest()
        control_hash = hashlib.sha256(control_path.read_bytes()).hexdigest()
        self.assertEqual(fixed_hash, control_hash)


if __name__ == "__main__":
    unittest.main()
