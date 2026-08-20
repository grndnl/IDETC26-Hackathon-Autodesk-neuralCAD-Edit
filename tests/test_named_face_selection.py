"""Selector tests for ordering faces by an object-relative face word."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest import mock

import cadquery as cq
from pydantic import ValidationError

from src.harnesses.neuralcad import EditTask, TargetSelector
from src.harnesses.neuralcad import selection
from src.harnesses.neuralcad.models import SelectorRank, SelectorScope
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.selection import (
    NAMED_FACE_TIE_MARGIN,
    SelectorResolutionError,
    resolve_selector,
)

WHISTLE_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "edit_192_external"
    / "breps"
    / "F332D3FXML85WLR2_1770208378.8323517.step"
)
WHISTLE_REQUEST = (
    "Add circular feature that will act as a attachment for hanging rope. "
    "Outer D=4cm and feature has a concentric hole D=2cm. Thickness is 3cm. "
    "Feature is touching tangentially vertical surface of the bigger feature of "
    "the whistle with its hole and axis is parallel to this surface. Try to "
    "centre the feature to the aforementioned surface"
)
WHISTLE_BACK_FACE = "face:0029:53c430a1be"
WHISTLE_RUNNER_UP_FACE = "face:0027:f71e4a6507"


class NamedFaceSelectorSchemaTests(unittest.TestCase):
    """The face word is its own field, and only coheres on a face selector."""

    def test_face_selector_accepts_a_named_face_term(self) -> None:
        selector = TargetSelector(kind="face", named_face_term="back")

        self.assertEqual(selector.named_face_term, "back")
        self.assertIsNone(selector.rank_by)

    def test_solid_selector_rejects_a_named_face_term(self) -> None:
        with self.assertRaisesRegex(ValidationError, "requires a face selector"):
            TargetSelector(kind="solid", named_face_term="back")

    def test_edge_selector_rejects_a_named_face_term(self) -> None:
        with self.assertRaisesRegex(ValidationError, "requires a face selector"):
            TargetSelector(kind="edge", named_face_term="back")

    def test_named_face_term_and_rank_by_are_two_orders(self) -> None:
        with self.assertRaisesRegex(ValidationError, "two different orders"):
            TargetSelector(
                kind="face",
                named_face_term="back",
                rank_by=SelectorRank.LARGEST_AREA,
            )

    def test_blank_named_face_term_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TargetSelector(kind="face", named_face_term="")

    def test_exact_candidate_groups_drop_the_named_face_term(self) -> None:
        selector = TargetSelector(
            kind="face",
            candidate_group_ids=("TG01",),
            named_face_term="back",
        )

        self.assertIsNone(selector.named_face_term)
        self.assertEqual(selector.candidate_group_ids, ("TG01",))


class NamedFaceSelectorBoxTests(unittest.TestCase):
    """A synthetic box pins ordering, composition, and tie behaviour."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.step_path = Path(self.temporary.name) / "bar.step"
        shape = cast(cq.Shape, cq.Workplane("XY").box(40, 20, 20).val())
        cq.exporters.export(shape, str(self.step_path))
        self.task = EditTask(
            request_id="named-face-bar",
            instruction="Attach a ring to the back of the bar.",
            step_path=self.step_path,
        )
        self.snapshot = inspect_step(self.task)
        self.faces = tuple(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "face"
        )
        self.back_face = "face:0001:cbe6843ed0"
        self.front_face = "face:0002:a78c84c274"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_named_face_term_disambiguates_a_single_selector(self) -> None:
        selector = TargetSelector(kind="face", named_face_term="back")

        resolution = resolve_selector(self.task, self.snapshot, selector)

        self.assertEqual(resolution.handles, (self.back_face,))
        self.assertEqual(resolution.candidate_count, len(self.faces))

    def test_opposite_terms_pick_opposite_faces(self) -> None:
        back = resolve_selector(
            self.task,
            self.snapshot,
            TargetSelector(kind="face", named_face_term="back"),
        )
        front = resolve_selector(
            self.task,
            self.snapshot,
            TargetSelector(kind="face", named_face_term="front"),
        )

        self.assertEqual(back.handles, (self.back_face,))
        self.assertEqual(front.handles, (self.front_face,))

    def test_the_term_orders_rather_than_filters(self) -> None:
        selector = TargetSelector(
            kind="face",
            scope=SelectorScope.ALL,
            named_face_term="back",
        )

        resolution = resolve_selector(self.task, self.snapshot, selector)

        self.assertEqual(set(resolution.handles), set(self.faces))
        self.assertEqual(len(resolution.handles), len(self.faces))
        self.assertEqual(resolution.handles[0], self.back_face)
        self.assertEqual(resolution.handles[-1], self.front_face)

    def test_multiple_scope_takes_the_top_of_the_named_order(self) -> None:
        selector = TargetSelector(
            kind="face",
            scope=SelectorScope.MULTIPLE,
            count=2,
            named_face_term="back",
        )

        resolution = resolve_selector(self.task, self.snapshot, selector)

        self.assertEqual(len(resolution.handles), 2)
        self.assertEqual(resolution.handles[0], self.back_face)
        self.assertEqual(resolution.candidate_count, len(self.faces))

    def test_geometric_filters_still_narrow_the_candidate_set(self) -> None:
        selector = TargetSelector(
            kind="face",
            scope=SelectorScope.ALL,
            named_face_term="back",
            bbox_size_near_xyz_mm=(0.0, 20.0, 20.0),
        )

        resolution = resolve_selector(self.task, self.snapshot, selector)

        self.assertEqual(resolution.candidate_count, 2)
        self.assertEqual(
            set(resolution.handles),
            {self.back_face, self.front_face},
        )
        self.assertEqual(resolution.handles[0], self.back_face)

    def test_the_ranking_scores_exactly_the_surviving_candidates(self) -> None:
        selector = TargetSelector(
            kind="face",
            named_face_term="back",
            bbox_size_near_xyz_mm=(0.0, 20.0, 20.0),
        )

        resolution = resolve_selector(self.task, self.snapshot, selector)

        evidence = resolution.named_face_ranking
        assert evidence is not None
        ranked = cast(list, evidence["ranked"])
        self.assertEqual(len(ranked), resolution.candidate_count)
        self.assertEqual(
            {cast(dict, row)["handle"] for row in ranked},
            {self.back_face, self.front_face},
        )

    def test_resolution_carries_the_full_ranking_evidence(self) -> None:
        selector = TargetSelector(kind="face", named_face_term="back")

        resolution = resolve_selector(self.task, self.snapshot, selector)

        evidence = resolution.named_face_ranking
        assert evidence is not None
        self.assertEqual(evidence["term"], "back")
        self.assertEqual(evidence["selected_face_handle"], self.back_face)
        self.assertEqual(evidence["primary_word"], "back")
        self.assertIn("component_weights", evidence)
        self.assertIn("frame", evidence)
        self.assertIn("rationale", evidence)
        self.assertIn("named_face_term=back", resolution.rule)
        self.assertIn("named_face_margin=", resolution.rule)

    def test_a_selector_without_the_term_records_no_ranking(self) -> None:
        selector = TargetSelector(
            kind="face",
            rank_by=SelectorRank.LARGEST_AREA,
        )

        resolution = resolve_selector(self.task, self.snapshot, selector)

        self.assertIsNone(resolution.named_face_ranking)
        self.assertNotIn("named_face", resolution.rule)

    def test_unrecognized_term_raises_the_refusal_message_and_code(self) -> None:
        selector = TargetSelector(kind="face", named_face_term="the shiny bit")

        with self.assertRaises(SelectorResolutionError) as caught:
            resolve_selector(self.task, self.snapshot, selector)

        message = str(caught.exception)
        self.assertIn("face_term_not_recognized", message)
        self.assertIn("names no object-relative direction", message)
        self.assertIn("the shiny bit", message)

    def test_a_symmetric_pair_raises_instead_of_picking_arbitrarily(self) -> None:
        selector = TargetSelector(
            kind="face",
            named_face_term="back",
            bbox_size_near_xyz_mm=(40.0, 0.0, 20.0),
        )

        with self.assertRaises(SelectorResolutionError) as caught:
            resolve_selector(self.task, self.snapshot, selector)

        message = str(caught.exception)
        self.assertIn("face:0003:2f5791e875", message)
        self.assertIn("face:0004:f7c2019f9f", message)
        self.assertIn("0.500000000", message)
        self.assertIn("tied", message)

    def test_a_tie_below_the_cut_still_resolves(self) -> None:
        """Symmetric faces are only fatal when the term must choose between them."""

        selector = TargetSelector(
            kind="face",
            scope=SelectorScope.ALL,
            named_face_term="back",
        )

        resolution = resolve_selector(self.task, self.snapshot, selector)

        self.assertEqual(len(resolution.handles), len(self.faces))
        self.assertEqual(resolution.handles[0], self.back_face)


class NamedFaceSelectorLoadingTests(unittest.TestCase):
    """No selector pays for a B-rep read it did not ask for."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.step_path = Path(self.temporary.name) / "bar.step"
        shape = cast(cq.Shape, cq.Workplane("XY").box(40, 20, 20).val())
        cq.exporters.export(shape, str(self.step_path))
        self.task = EditTask(
            request_id="named-face-loading",
            instruction="Attach a ring to the back of the bar.",
            step_path=self.step_path,
        )
        self.snapshot = inspect_step(self.task)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _patched_loader(self) -> mock._patch[mock.MagicMock]:
        return mock.patch.object(
            selection,
            "_import_root_shape",
            side_effect=selection._import_root_shape,
        )

    def test_a_selector_without_the_term_never_loads_the_brep(self) -> None:
        selectors = (
            TargetSelector(kind="face", rank_by=SelectorRank.LARGEST_AREA),
            TargetSelector(kind="solid"),
            TargetSelector(
                kind="edge",
                scope=SelectorScope.ALL,
                rank_by=SelectorRank.LONGEST,
            ),
            TargetSelector(
                kind="face",
                scope=SelectorScope.ALL,
                geometry_type="PLANE",
            ),
        )
        with self._patched_loader() as loader:
            for selector in selectors:
                with self.subTest(kind=selector.kind, rank=selector.rank_by):
                    resolve_selector(self.task, self.snapshot, selector)

        loader.assert_not_called()

    def test_the_named_face_term_loads_the_brep_exactly_once(self) -> None:
        selector = TargetSelector(kind="face", named_face_term="back")

        with self._patched_loader() as loader:
            resolution = resolve_selector(self.task, self.snapshot, selector)

        self.assertEqual(loader.call_count, 1)
        self.assertEqual(loader.call_args.args, (self.snapshot,))
        self.assertEqual(loader.call_args.kwargs, {"purpose": "named-face ranking"})
        self.assertIsNotNone(resolution.named_face_ranking)

    def test_the_ranking_refuses_when_the_brep_was_not_threaded(self) -> None:
        selector = TargetSelector(kind="face", named_face_term="back")
        features = [
            feature for feature in self.snapshot.features if feature.kind == "face"
        ]

        with self.assertRaisesRegex(SelectorResolutionError, "requires the current"):
            selection._rank(features, selector, root=None)


class NamedFaceSelectorWhistleTests(unittest.TestCase):
    """The real public request this unblocks: a rope ring on the whistle back."""

    def test_back_resolves_to_the_measured_host_face(self) -> None:
        task = EditTask(
            request_id="F332D3FXML85WLR2_1770208371.265217",
            instruction=WHISTLE_REQUEST,
            step_path=WHISTLE_SOURCE,
        )
        snapshot = inspect_step(task)
        selector = TargetSelector(kind="face", named_face_term="back")

        resolution = resolve_selector(task, snapshot, selector)

        self.assertEqual(resolution.handles, (WHISTLE_BACK_FACE,))
        evidence = resolution.named_face_ranking
        assert evidence is not None
        ranked = cast(list, evidence["ranked"])
        winner = cast(dict, ranked[0])
        runner_up = cast(dict, ranked[1])
        self.assertEqual(winner["handle"], WHISTLE_BACK_FACE)
        self.assertEqual(runner_up["handle"], WHISTLE_RUNNER_UP_FACE)
        self.assertAlmostEqual(cast(float, winner["score"]), 0.8426, places=4)
        self.assertAlmostEqual(cast(float, runner_up["score"]), 0.6860, places=4)
        self.assertGreater(
            cast(float, evidence["winning_margin"]),
            NAMED_FACE_TIE_MARGIN,
        )
        self.assertEqual(
            resolution.candidate_count,
            sum(1 for feature in snapshot.features if feature.kind == "face"),
        )

    def test_the_term_did_not_filter_the_whistle_candidates(self) -> None:
        task = EditTask(
            request_id="F332D3FXML85WLR2_1770208371.265217",
            instruction=WHISTLE_REQUEST,
            step_path=WHISTLE_SOURCE,
        )
        snapshot = inspect_step(task)
        faces = {
            feature.handle for feature in snapshot.features if feature.kind == "face"
        }
        selector = TargetSelector(
            kind="face",
            scope=SelectorScope.ALL,
            named_face_term="back",
        )

        resolution = resolve_selector(task, snapshot, selector)

        self.assertEqual(set(resolution.handles), faces)
        self.assertEqual(resolution.handles[0], WHISTLE_BACK_FACE)


if __name__ == "__main__":
    unittest.main()
