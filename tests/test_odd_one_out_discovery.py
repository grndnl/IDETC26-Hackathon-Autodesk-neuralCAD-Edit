"""The symmetry odd-one-out detector as an additive discovery source.

Some requests never name their target.  They name a family and say which member
is wrong: "One of the long edges of the blade does not have a radius", "Left
side of the whistle is missing radii ... Radii must be same as the ones on the
other side".  ``find_symmetry_odd_ones_out`` can answer that question from the
solid alone; these tests cover the wiring that decides *when* to ask it, what
the answer becomes, and that asking can never cost the pipeline anything it
already had.
"""

from __future__ import annotations

import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from unittest import mock

import cadquery as cq
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet  # ty: ignore[unresolved-import]

from src.harnesses.neuralcad import semantic_discovery
from src.harnesses.neuralcad.models import EditTask, Operation, SceneSnapshot
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.semantic_discovery import (
    ODD_ONE_OUT_FINDER,
    ODD_ONE_OUT_LEVEL,
    CascadeExpansion,
    GenericSemanticCandidateExpander,
    describes_absent_family_member,
)
from src.harnesses.neuralcad.semantic_interpretation import (
    SemanticGeometryQuery,
    SemanticHypothesis,
)

DATA = Path("data/edit_192_external/breps")
BLADE_SOURCE = DATA / "F332D3FXML85WLR2_1770204569.6643417.step"
WHISTLE_SOURCE = DATA / "F332D3FXML85WLR2_1770208308.4968238.step"

#: The five Public-48 request texts the classifier is expected to fire on, and
#: three it must not.  Verbatim, because the cue design was measured on them.
BLADE_REQUEST = (
    "One of the long edges of the blade does not have a radius. "
    "Add radius to that long edge R=0,635cm"
)
WHISTLE_REQUEST = (
    "Left side of the whistle is missing radii. Add radii to the edges of the "
    "bigger part of the whistle. Radii must be same as the ones on the other side"
)
MIRROR_REQUEST = (
    "Mirror the part according to the plane lying on the not rounded end of the "
    "part. Merge the mirrored part together with the existing one so they create "
    "one body."
)
BEARING_REQUEST = (
    "Design cylindrical bearing on the flat end of the part (the one without "
    "fillet). Create another 7 instances of this design and rotate them around "
    "the bearing axis."
)
LARGEST_RADIUS_REQUEST = (
    "Remove the largest radius that is all around the part and replace it by the "
    "same size radius as others. That means in cross section all radiuses will "
    "be the same for the profile."
)
COVER_REQUEST = (
    "Create two cover parts, that have matching outer shape to the outer contour "
    "of the central part, sit flush on its outer surface and its counterpart on "
    "the other side and have thickness of 0,254cm"
)
HANDLE_REQUEST = (
    "Imagine the black handle is a stand. Add another one on the other side of "
    "device in approximately same distane from side wall as the existing one."
)
ALL_EDGES_REQUEST = "Add rounds to all edges of the part. R=0,2mm"


@lru_cache(maxsize=4)
def _snapshot(path: str, instruction: str) -> tuple[EditTask, SceneSnapshot]:
    task = EditTask(
        request_id=f"odd-one-out-{Path(path).stem}",
        instruction=instruction,
        step_path=Path(path),
    )
    return task, inspect_step(task)


def _hypothesis(
    query: SemanticGeometryQuery = SemanticGeometryQuery.ALL_EDGES,
) -> SemanticHypothesis:
    return SemanticHypothesis(
        hypothesis_id="SH01",
        target_kind="edge_family",
        target_role="the member of the family whose finish differs",
        geometry_query=query,
        visual_cues=("compare the members of the repeated family",),
        relation_cues=(),
        focus_instruction="Inspect each member of the repeated family in turn.",
        confidence=0.9,
    )


class TriggerClassifierTest(unittest.TestCase):
    """Which requests are worth several seconds of symmetry search."""

    def test_it_fires_on_a_stated_absence(self) -> None:
        self.assertTrue(describes_absent_family_member(BLADE_REQUEST))
        self.assertTrue(describes_absent_family_member(WHISTLE_REQUEST))
        self.assertTrue(describes_absent_family_member(MIRROR_REQUEST))
        self.assertTrue(describes_absent_family_member(BEARING_REQUEST))

    def test_it_fires_on_a_stated_correspondence(self) -> None:
        self.assertTrue(describes_absent_family_member(LARGEST_RADIUS_REQUEST))
        self.assertTrue(
            describes_absent_family_member(
                "The part is not symmetrical; fix the side that differs."
            )
        )

    def test_a_placement_use_of_other_side_is_not_a_cue(self) -> None:
        """ "Other side" alone means position far more often than correspondence."""

        self.assertFalse(describes_absent_family_member(COVER_REQUEST))
        self.assertFalse(describes_absent_family_member(HANDLE_REQUEST))

    def test_an_ordinary_finish_request_does_not_fire(self) -> None:
        self.assertFalse(describes_absent_family_member(ALL_EDGES_REQUEST))
        self.assertFalse(
            describes_absent_family_member(
                "Add flange with thickness of 0,5mm. Do not fill the central part."
            )
        )
        self.assertFalse(describes_absent_family_member("Add a 2 millimetre fillet."))

    def test_it_is_case_insensitive(self) -> None:
        self.assertTrue(describes_absent_family_member(BLADE_REQUEST.upper()))
        self.assertTrue(describes_absent_family_member(WHISTLE_REQUEST.lower()))


class SyntheticWiringTest(unittest.TestCase):
    """The additive contract, on a shape small enough to build in a test."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.step_path = Path(cls._tmp.name) / "one-sharp-corner.step"
        cq.exporters.export(_rounded_box(3), str(cls.step_path))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _expand(
        self,
        instruction: str,
        expander: GenericSemanticCandidateExpander | None = None,
    ) -> CascadeExpansion:
        task, snapshot = _snapshot(str(self.step_path), instruction)
        return (expander or GenericSemanticCandidateExpander()).expand_with_cascade(
            task, snapshot, _hypothesis()
        )

    def test_a_triggered_request_publishes_the_odd_member(self) -> None:
        expansion = self._expand(
            "One of the corners does not have a radius. Add the missing radius."
        )

        odd = [
            group
            for group in expansion.groups
            if group.source_evidence.get("cascade_level") == ODD_ONE_OUT_LEVEL
        ]
        self.assertEqual(len(odd), 1, expansion.groups)
        # Appended, never inserted: the cascade's own groups keep their order.
        self.assertIs(odd[0], expansion.groups[-1])
        group = odd[0]
        self.assertEqual(group.member_kind, "edge")
        self.assertEqual(len(group.member_handles), 1)
        self.assertEqual(group.marker_handles, group.member_handles)
        self.assertTrue(group.reference_handles)
        self.assertNotIn(group.member_handles[0], group.reference_handles)
        self.assertIn(Operation.FILLET_EDGES, group.compatible_operations)
        self.assertEqual(group.source_evidence["cascade_finder"], ODD_ONE_OUT_FINDER)
        self.assertEqual(group.source_evidence["sibling_radius_mm"], 4.0)
        self.assertIn("sibling seam", group.semantic_summary)
        self.assertIn("R4 mm", group.semantic_summary)

    def test_the_member_and_reference_handles_name_snapshot_features(self) -> None:
        """Detector handles must cross-reference ``SceneSnapshot.features``."""

        instruction = "One of the corners is missing its radius."
        _, snapshot = _snapshot(str(self.step_path), instruction)
        expansion = self._expand(instruction)

        known = {feature.handle for feature in snapshot.features}
        for group in expansion.groups:
            with self.subTest(group=group.group_id):
                for handle in (*group.member_handles, *group.reference_handles):
                    self.assertIn(handle, known)

    def test_an_untriggered_request_never_pays_for_the_detector(self) -> None:
        with mock.patch.object(
            semantic_discovery,
            "find_symmetry_odd_ones_out",
            wraps=semantic_discovery.find_symmetry_odd_ones_out,
        ) as detector:
            plain = self._expand(ALL_EDGES_REQUEST)

        self.assertEqual(detector.call_count, 0)
        self.assertTrue(plain.groups)
        self.assertNotIn(
            ODD_ONE_OUT_LEVEL,
            {group.source_evidence.get("cascade_level") for group in plain.groups},
        )
        self.assertNotEqual(plain.cascade_level, ODD_ONE_OUT_LEVEL)

    def test_the_detector_only_ever_adds_to_the_existing_cascade(self) -> None:
        """Same request, detector silenced versus detector consulted."""

        instruction = "One of the corners is missing its radius."
        with mock.patch.object(
            semantic_discovery,
            "find_symmetry_odd_ones_out",
            return_value=(),
        ):
            without = self._expand(instruction)
        with_detector = self._expand(instruction)

        self.assertEqual(
            [group.member_handles for group in with_detector.groups[:-1]],
            [group.member_handles for group in without.groups],
        )
        self.assertEqual(len(with_detector.groups), len(without.groups) + 1)
        self.assertEqual(
            with_detector.groups[-1].source_evidence["cascade_level"],
            ODD_ONE_OUT_LEVEL,
        )

    def test_the_detector_runs_once_per_source(self) -> None:
        expander = GenericSemanticCandidateExpander()
        instruction = "One of the corners is missing its radius."
        with mock.patch.object(
            semantic_discovery,
            "find_symmetry_odd_ones_out",
            wraps=semantic_discovery.find_symmetry_odd_ones_out,
        ) as detector:
            first = self._expand(instruction, expander)
            second = self._expand(instruction, expander)

        self.assertEqual(detector.call_count, 1)
        self.assertEqual(
            [group.member_handles for group in first.groups],
            [group.member_handles for group in second.groups],
        )

    def test_a_failing_detector_is_never_fatal(self) -> None:
        instruction = "One of the corners is missing its radius."
        with mock.patch.object(
            semantic_discovery,
            "find_symmetry_odd_ones_out",
            return_value=(),
        ):
            silent = self._expand(instruction)
        with mock.patch.object(
            semantic_discovery,
            "find_symmetry_odd_ones_out",
            side_effect=RuntimeError("kernel exploded"),
        ):
            broken = self._expand(instruction)

        self.assertEqual(
            [group.member_handles for group in broken.groups],
            [group.member_handles for group in silent.groups],
        )
        self.assertNotEqual(broken.cascade_level, ODD_ONE_OUT_LEVEL)


class WhistleDiscoveryTest(unittest.TestCase):
    """Request 16: six findings, each carrying the radius its mirror already has."""

    def setUp(self) -> None:
        if not WHISTLE_SOURCE.is_file():
            self.skipTest(f"missing source {WHISTLE_SOURCE}")

    def test_the_unradiused_side_becomes_candidate_groups(self) -> None:
        task, snapshot = _snapshot(str(WHISTLE_SOURCE), WHISTLE_REQUEST)
        expansion = GenericSemanticCandidateExpander().expand_with_cascade(
            task, snapshot, _hypothesis()
        )

        odd = [
            group
            for group in expansion.groups
            if group.source_evidence.get("cascade_level") == ODD_ONE_OUT_LEVEL
        ]
        self.assertEqual(len(odd), 6, [group.group_id for group in expansion.groups])
        known = {feature.handle for feature in snapshot.features}
        for group in odd:
            with self.subTest(group=group.group_id):
                self.assertIn(group.member_handles[0], known)
                self.assertTrue(group.reference_handles)
                self.assertIn(group.source_evidence["sibling_radius_mm"], (5.0, 30.0))
        # The request states no radius at all; the measured one is the only
        # source a downstream planner has.
        self.assertEqual(
            sorted(
                {
                    group.source_evidence["sibling_radius_mm"]  # type: ignore[misc]
                    for group in odd
                }
            ),
            [5.0, 30.0],
        )


class BladeDiscoveryTest(unittest.TestCase):
    """Request 10: the detector agrees with the specialised finder, once."""

    def setUp(self) -> None:
        if not BLADE_SOURCE.is_file():
            self.skipTest(f"missing source {BLADE_SOURCE}")

    def test_a_handle_the_cascade_already_offered_is_not_duplicated(self) -> None:
        task, snapshot = _snapshot(str(BLADE_SOURCE), BLADE_REQUEST)
        expander = GenericSemanticCandidateExpander()

        expansion = expander.expand_with_cascade(
            task, snapshot, _hypothesis(SemanticGeometryQuery.LONG_EDGE)
        )

        members = [group.member_handles for group in expansion.groups]
        self.assertEqual(len(members), len(set(members)))
        self.assertEqual(expansion.cascade_level, "specialised")
        self.assertEqual(expansion.specialised_finder, "long_edges")
        # The detector names the same 381 mm edge the long-edge finder already
        # ranked first, so it contributes nothing here rather than a duplicate.
        self.assertNotIn(
            ODD_ONE_OUT_LEVEL,
            {group.source_evidence.get("cascade_level") for group in expansion.groups},
        )
        self.assertEqual(expansion.groups[0].member_handles, ("edge:0157:533a85c80d",))


def _rounded_box(skipped_corner: int) -> cq.Shape:
    """A 40x40x10 box with every vertical corner rounded R=4 except one."""

    box = cq.Solid.makeBox(40.0, 40.0, 10.0, cq.Vector(-20.0, -20.0, -5.0))
    verticals = sorted(
        (
            edge
            for edge in box.Edges()
            if edge.geomType() == "LINE" and abs(edge.tangentAt(0.5).z) > 0.99
        ),
        key=lambda edge: (round(edge.Center().x, 6), round(edge.Center().y, 6)),
    )
    maker = BRepFilletAPI_MakeFillet(box.wrapped)
    for index, edge in enumerate(verticals):
        if index == skipped_corner:
            continue
        maker.Add(4.0, edge.wrapped)
    maker.Build()
    if not maker.IsDone():
        raise AssertionError("Synthetic corner rounds must build")
    return cq.Shape.cast(maker.Shape())


if __name__ == "__main__":
    unittest.main()
