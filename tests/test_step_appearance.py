"""Colour recovered from a STEP file's own presentation entities."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad.active_perception import FocusRequest
from src.harnesses.neuralcad.active_perception_models import (
    NO_COLOR_RENDER_NOTE,
    SOURCE_COLOR_RENDER_NOTE,
    _focus_prompt,
)
from src.harnesses.neuralcad.grounded_views import (
    _boundary_rgb,
    _shaded_rgb,
    _step_display_shapes,
)
from src.harnesses.neuralcad.models import EditTask
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import build_source_inventory
from src.harnesses.neuralcad.step_appearance import (
    FALLBACK_DISPLAY_RGB,
    PLANNER_APPEARANCE_LIMIT,
    color_name,
    color_names_agree,
    display_rgb,
    distinct_color_names,
    group_color_names,
    requested_color_names,
    source_color_source,
    source_solid_appearance,
    srgb_0_255,
)

PUBLIC_BREPS = Path(__file__).resolve().parents[1] / "data/edit_192_external/breps"
COFFEE_MACHINE = PUBLIC_BREPS / "B7A2N74ZJBF9MZHU_1770174182.8249135.step"
"""Request 22's source: 56 solids, all coloured, 38 of them sRGB (25, 25, 25)."""

LINKAGE = PUBLIC_BREPS / "3YH2WFSRM22W7DKT_1769773186.6917107.step"
"""Request 1's source: a real assembly whose colour lives on instances, not bodies."""


def _task(path: Path, instruction: str) -> EditTask:
    return EditTask(request_id="appearance", instruction=instruction, step_path=path)


class ColorNamingTests(unittest.TestCase):
    def test_named_by_a_rule_a_reader_can_predict(self) -> None:
        self.assertEqual(color_name((0.098, 0.098, 0.098)), "black")
        self.assertEqual(color_name((0.961, 0.961, 0.965)), "white")
        self.assertEqual(color_name((0.796, 0.796, 0.796)), "grey")
        self.assertEqual(color_name((0.769, 0.208, 0.208)), "red")
        self.assertEqual(color_name((0.188, 0.231, 0.616)), "blue")
        self.assertEqual(color_name((0.10, 0.12, 0.30)), "dark blue")
        self.assertEqual(color_name((0.45, 0.28, 0.10)), "brown")

    def test_black_is_named_before_hue_is_consulted(self) -> None:
        # A very dark blue is black to a reader, and naming it "dark blue" would
        # make the published evidence disagree with the render.
        self.assertEqual(color_name((0.02, 0.02, 0.12)), "black")

    def test_dark_qualifier_still_satisfies_the_base_word(self) -> None:
        self.assertTrue(color_names_agree("dark blue", "blue"))
        self.assertTrue(color_names_agree("blue", "blue"))
        self.assertFalse(color_names_agree("black", "grey"))
        self.assertFalse(color_names_agree("white", "grey"))

    def test_request_colour_words_are_extracted_once_and_in_order(self) -> None:
        self.assertEqual(
            requested_color_names("Prolong black lever, then paint the grey one."),
            ("black", "grey"),
        )
        self.assertEqual(requested_color_names("Add a rib to the bracket."), ())

    def test_colour_words_need_a_word_boundary(self) -> None:
        self.assertEqual(requested_color_names("Extend the blackboard mount."), ())

    def test_linear_channels_are_converted_before_naming(self) -> None:
        # OpenCascade returns linear RGB; the STEP file wrote sRGB 25/255.
        self.assertAlmostEqual(display_rgb((0.009721, 0.009721, 0.009721))[0], 0.098, 3)
        self.assertEqual(srgb_0_255((0.098038, 0.098038, 0.098038)), (25, 25, 25))


class ColorlessSourceTests(unittest.TestCase):
    """A file that carries no colour must say so, not fail into a grey."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-appearance-")
        self.root = Path(self.temporary.name)
        self.step = self.root / "box.step"
        cq.exporters.export(
            cast(cq.Shape, cq.Workplane("XY").box(10, 10, 10).val()),
            str(self.step),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_colourlessness_is_a_value_not_a_swallowed_exception(self) -> None:
        scene = _step_display_shapes(self.step)
        self.assertEqual(scene.color_source, "none")
        self.assertFalse(scene.carries_color)
        self.assertEqual([rgb for _shape, rgb in scene.shapes], [FALLBACK_DISPLAY_RGB])

    def test_source_appearance_reports_no_colour(self) -> None:
        task = _task(self.step, "Round the top edges.")
        snapshot = inspect_step(task)
        appearance = source_solid_appearance(
            snapshot.source_path, snapshot.source_sha256
        )
        self.assertFalse(appearance.carries_color)
        self.assertEqual(appearance.solids, ())
        self.assertIn("carries a STEP colour", appearance.reason)

    def test_colourless_source_keeps_the_inventory_byte_identical(self) -> None:
        task = _task(self.step, "Round the top edges.")
        snapshot = inspect_step(task)
        inventory = build_source_inventory(task, snapshot, mode="compact")
        self.assertNotIn("solid_appearance_srgb", inventory)

    def test_source_colour_source_agrees_with_the_scene(self) -> None:
        task = _task(self.step, "Round the top edges.")
        snapshot = inspect_step(task)
        self.assertEqual(
            source_color_source(snapshot.source_path, snapshot.source_sha256),
            "none",
        )


class AuthoredColourRoundTripTests(unittest.TestCase):
    """A hermetic proof that a written STEP colour comes back as itself."""

    def test_a_solid_style_survives_write_and_read(self) -> None:
        from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB  # ty: ignore[unresolved-import]
        from OCP.STEPCAFControl import STEPCAFControl_Writer  # ty: ignore[unresolved-import]
        from OCP.STEPControl import STEPControl_StepModelType  # ty: ignore[unresolved-import]
        from OCP.TCollection import TCollection_ExtendedString  # ty: ignore[unresolved-import]
        from OCP.TDocStd import TDocStd_Document  # ty: ignore[unresolved-import]
        from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool  # ty: ignore[unresolved-import]

        with tempfile.TemporaryDirectory(prefix="neuralcad-authored-") as raw:
            step = Path(raw) / "red.step"
            box = cast(cq.Shape, cq.Workplane("XY").box(10, 10, 10).val())
            document = TDocStd_Document(TCollection_ExtendedString("authored"))
            shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
            color_tool = XCAFDoc_DocumentTool.ColorTool_s(document.Main())
            label = shape_tool.AddShape(box.wrapped, False, True)
            color_tool.SetColor(
                label,
                Quantity_Color(0.8, 0.1, 0.1, Quantity_TOC_sRGB),
                XCAFDoc_ColorType.XCAFDoc_ColorSurf,
            )
            writer = STEPCAFControl_Writer()
            writer.SetColorMode(True)
            writer.Transfer(document, STEPControl_StepModelType.STEPControl_AsIs)
            writer.Write(str(step))

            task = _task(step, "Shorten the red block.")
            snapshot = inspect_step(task)
            appearance = source_solid_appearance(
                snapshot.source_path, snapshot.source_sha256
            )
            self.assertTrue(appearance.carries_color)
            self.assertEqual(len(appearance.solids), 1)
            measured = appearance.solids[0]
            self.assertEqual(measured.evidence, "solid_style")
            self.assertEqual(measured.color_name, "red")
            # 0.1 sRGB round-trips through linear as 0.10023, which is 26/255.
            self.assertEqual(srgb_0_255(measured.rgb), (204, 26, 26))
            self.assertEqual(
                _step_display_shapes(step).color_source, "step_presentation"
            )


@unittest.skipUnless(COFFEE_MACHINE.is_file(), "public benchmark source required")
class ColouredSourceTests(unittest.TestCase):
    """Request 22's coffee machine, the case that motivated reading colour at all."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.task = _task(
            COFFEE_MACHINE,
            "Prolong black lever sticking out to the front by 5cm for better manipulation.",
        )
        cls.snapshot = inspect_step(cls.task)
        cls.appearance = source_solid_appearance(
            cls.snapshot.source_path,
            cls.snapshot.source_sha256,
        )

    def test_every_solid_is_coloured_and_keyed_by_its_existing_handle(self) -> None:
        handles = {
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "solid"
        }
        self.assertEqual(len(handles), 56)
        self.assertTrue(self.appearance.carries_color)
        self.assertEqual(len(self.appearance.solids), 56)
        self.assertTrue({item.handle for item in self.appearance.solids} <= handles)

    def test_the_file_declares_thirty_eight_black_solids(self) -> None:
        self.assertEqual(len(self.appearance.handles_named("black")), 38)
        self.assertEqual(len(self.appearance.handles_named("white")), 18)
        self.assertEqual(distinct_color_names(self.appearance), ("black", "white"))

    def test_the_solid_the_reference_edit_moves_is_not_black(self) -> None:
        """The measured refutation of "black lever", pinned.

        The 29.24 x 29.24 x 140 mm portafilter handle is the solid the human
        reference edit extends by 50 mm.  It is near-white.  A candidate filter
        built on the request's word "black" would drop it, which is why this
        module publishes colour as checkable evidence and never as a filter.
        """

        handle_solid = next(
            feature
            for feature in self.snapshot.features
            if feature.kind == "solid"
            and feature.bbox_size_xyz_mm == (29.24, 29.24, 140.0)
        )
        measured = self.appearance.by_handle[handle_solid.handle]
        self.assertEqual(measured.color_name, "white")
        self.assertEqual(srgb_0_255(measured.rgb), (245, 245, 246))
        self.assertNotIn(handle_solid.handle, self.appearance.handles_named("black"))

    def test_a_face_inherits_the_colour_of_the_solid_that_owns_it(self) -> None:
        black_handles = set(self.appearance.handles_named("black"))
        face = next(
            feature
            for feature in self.snapshot.features
            if feature.kind == "face"
            and feature.owner_solid_handles
            and set(feature.owner_solid_handles) <= black_handles
        )
        features = {item.handle: item for item in self.snapshot.features}
        self.assertEqual(
            group_color_names((face.handle,), features, self.appearance),
            ("black",),
        )

    def test_the_render_now_carries_the_file_s_own_colours(self) -> None:
        scene = _step_display_shapes(COFFEE_MACHINE)
        self.assertEqual(scene.color_source, "step_presentation")
        self.assertEqual(len(scene.shapes), 56)
        self.assertGreater(len({rgb for _shape, rgb in scene.shapes}), 1)

    def test_solid_by_solid_shading_still_shows_every_face(self) -> None:
        """Per-solid shading must not drop free geometry the old render showed."""

        scene = _step_display_shapes(COFFEE_MACHINE)
        root = cast(cq.Shape, cq.importers.importStep(str(COFFEE_MACHINE)).val())
        self.assertEqual(
            sum(len(shape.Faces()) for shape, _rgb in scene.shapes),
            len(root.Faces()),
        )

    def test_the_inventory_publishes_measured_srgb(self) -> None:
        inventory = build_source_inventory(self.task, self.snapshot, mode="compact")
        groups = inventory["solid_appearance_srgb"]
        self.assertIsInstance(groups, list)
        assert isinstance(groups, list)
        self.assertLessEqual(len(groups), PLANNER_APPEARANCE_LIMIT)
        black = next(group for group in groups if group["color_name"] == "black")
        self.assertEqual(black["srgb_0_255"], [25, 25, 25])
        self.assertEqual(black["solid_count"], 38)
        note = inventory["solid_appearance_srgb_note"]
        assert isinstance(note, str)
        self.assertIn("refute", note)
        self.assertIn("Do not use it to choose a target", note)

    def test_the_block_never_leaks_a_source_handle(self) -> None:
        rendered = repr(
            build_source_inventory(self.task, self.snapshot, mode="compact")
        )
        for feature in self.snapshot.features:
            self.assertNotIn(feature.handle, rendered)


@unittest.skipUnless(LINKAGE.is_file(), "public benchmark source required")
class AssemblyInstanceColourTests(unittest.TestCase):
    """Request 1's linkage styles its instances, not its bodies."""

    def test_instance_styles_are_recovered(self) -> None:
        task = _task(LINKAGE, "Add cylindrical holes into the red platforms.")
        snapshot = inspect_step(task)
        appearance = source_solid_appearance(
            snapshot.source_path, snapshot.source_sha256
        )
        self.assertTrue(appearance.carries_color)
        self.assertEqual(len(appearance.solids), 12)
        self.assertEqual(len(appearance.handles_named("red")), 2)
        self.assertEqual(
            distinct_color_names(appearance),
            ("grey", "blue", "red"),
        )


class RenderContrastTests(unittest.TestCase):
    def test_a_near_black_body_is_lifted_off_the_floor(self) -> None:
        lifted = _shaded_rgb((0.0097, 0.0097, 0.0097))
        self.assertGreater(min(lifted), 0.09)
        self.assertLess(max(lifted), 0.11)

    def test_a_light_body_is_shaded_exactly_as_the_file_declares(self) -> None:
        self.assertEqual(_shaded_rgb((0.72, 0.75, 0.78)), (0.72, 0.75, 0.78))

    def test_face_boundaries_invert_so_topology_survives_a_black_body(self) -> None:
        self.assertEqual(_boundary_rgb((0.0097, 0.0097, 0.0097)), (0.93, 0.93, 0.93))
        self.assertEqual(_boundary_rgb((0.72, 0.75, 0.78)), (0.0, 0.0, 0.0))


class MatchedPairColourParityTests(unittest.TestCase):
    """A coloured source and a colourless candidate must not differ by colour."""

    def test_mismatched_scenes_are_both_shaded_neutral(self) -> None:
        from src.harnesses.neuralcad.grounded_views import _color_matched_pair
        from src.harnesses.neuralcad.step_appearance import DisplayScene

        shape = cast(cq.Shape, cq.Workplane("XY").box(1, 1, 1).val())
        coloured = DisplayScene(
            shapes=((shape, (0.0097, 0.0097, 0.0097)),),
            color_source="step_presentation",
        )
        plain = DisplayScene(
            shapes=((shape, FALLBACK_DISPLAY_RGB),),
            color_source="none",
        )
        source, candidate = _color_matched_pair(coloured, plain)
        self.assertEqual([rgb for _s, rgb in source], [FALLBACK_DISPLAY_RGB])
        self.assertEqual([rgb for _s, rgb in candidate], [FALLBACK_DISPLAY_RGB])

    def test_two_coloured_scenes_keep_their_colours(self) -> None:
        from src.harnesses.neuralcad.grounded_views import _color_matched_pair
        from src.harnesses.neuralcad.step_appearance import DisplayScene

        shape = cast(cq.Shape, cq.Workplane("XY").box(1, 1, 1).val())
        left = DisplayScene(
            shapes=((shape, (0.5, 0.1, 0.1)),), color_source="step_presentation"
        )
        right = DisplayScene(
            shapes=((shape, (0.5, 0.1, 0.1)),), color_source="step_assembly"
        )
        source, candidate = _color_matched_pair(left, right)
        self.assertEqual([rgb for _s, rgb in source], [(0.5, 0.1, 0.1)])
        self.assertEqual([rgb for _s, rgb in candidate], [(0.5, 0.1, 0.1)])


class FocusPromptAppearanceTests(unittest.TestCase):
    """A colourless render must say so instead of inviting a colour claim."""

    def _request(self, color_source: str) -> FocusRequest:
        return FocusRequest(
            request_id="focus-appearance",
            instruction="Prolong the black lever by 5cm.",
            source_sha256="a" * 64,
            render_color_source=color_source,  # ty: ignore[invalid-argument-type]
        )

    def test_colourless_render_states_that_colour_cannot_be_grounded(self) -> None:
        prompt = _focus_prompt(self._request("none"), "scout")
        self.assertIn(NO_COLOR_RENDER_NOTE, prompt)
        self.assertIn("cannot be grounded visually", prompt)

    def test_coloured_render_warns_that_a_request_word_is_weak_evidence(self) -> None:
        prompt = _focus_prompt(self._request("step_presentation"), "confirmation")
        self.assertIn(SOURCE_COLOR_RENDER_NOTE, prompt)
        self.assertNotIn(NO_COLOR_RENDER_NOTE, prompt)

    def test_the_system_prompt_no_longer_hands_appearance_the_decision(self) -> None:
        from src.harnesses.neuralcad.active_perception_models import (
            FOCUS_SYSTEM_PROMPT,
        )

        self.assertNotIn("image appearance decides their", FOCUS_SYSTEM_PROMPT)
        self.assertIn("never assert a colour", FOCUS_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
