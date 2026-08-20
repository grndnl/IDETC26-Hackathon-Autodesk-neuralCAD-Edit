"""Regressions for naming a target by what its siblings have and it lacks.

Two measured Public-48 requests describe their target only as the member of a
repeated family that differs.  Request
``F332D3FXML85WLR2_1770204558.429523`` ("one of the long edges of the blade
does not have a radius") names neither the edge nor which of the propeller's
legs it belongs to, and request ``F332D3FXML85WLR2_1770208282.204381`` ("left
side of the whistle is missing radii ... radii must be same as the ones on the
other side") names neither the edges nor the radius.  Both are recoverable
from the solid alone, and these tests measure that recovery on the synthetic
case first and on both shipped sources afterwards.
"""

from __future__ import annotations

import unittest
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import cadquery as cq
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet  # ty: ignore[unresolved-import]

from src.harnesses.neuralcad.observer import _shape_records
from src.harnesses.neuralcad.symmetry_relations import (
    MIN_SYMMETRY_OVERLAP_FRACTION,
    OddOneOut,
    find_symmetry_odd_ones_out,
    resolve_symmetry_plane,
)

DATA = Path("data/edit_192_external/breps")

#: Request 10, "One of the long edges of the blade does not have a radius. Add
#: radius to that long edge R=0,635cm".
BLADE_SOURCE = DATA / "F332D3FXML85WLR2_1770204569.6643417.step"
BLADE_GROUND_TRUTH = DATA / "F332D3FXML85WLR2_1770204605.599328.step"

#: Request 16, "Left side of the whistle is missing radii. Add radii to the
#: edges of the bigger part of the whistle. Radii must be same as the ones on
#: the other side".
WHISTLE_SOURCE = DATA / "F332D3FXML85WLR2_1770208308.4968238.step"


@lru_cache(maxsize=4)
def _imported(path: str) -> cq.Shape:
    shape = cq.importers.importStep(path).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError(f"Expected a CadQuery Shape from {path}")
    return shape


def _edges_by_handle(shape: cq.Shape) -> dict[str, cq.Edge]:
    return {
        handle: edge for handle, _, edge in _shape_records("edge", list(shape.Edges()))
    }


def _rounded_box(skipped_corner: int | None) -> cq.Shape:
    """A 40x40x10 box with every vertical corner rounded R=4 except one.

    ``skipped_corner`` indexes the four vertical edges ordered by (x, y), so
    each corner can be left sharp in turn.  ``None`` rounds all four, which is
    the exactly symmetric control.
    """

    box = cq.Solid.makeBox(40.0, 40.0, 10.0, cq.Vector(-20.0, -20.0, -5.0))
    verticals = sorted(
        (
            edge
            for edge in box.Edges()
            if edge.geomType() == "LINE" and abs(edge.tangentAt(0.5).z) > 0.99
        ),
        key=lambda edge: (round(edge.Center().x, 6), round(edge.Center().y, 6)),
    )
    if len(verticals) != 4:
        raise AssertionError("A box must expose exactly four vertical edges")
    maker = BRepFilletAPI_MakeFillet(box.wrapped)
    for index, edge in enumerate(verticals):
        if index == skipped_corner:
            continue
        maker.Add(4.0, edge.wrapped)
    maker.Build()
    if not maker.IsDone():
        raise AssertionError("Synthetic corner rounds must build")
    return cq.Shape.cast(maker.Shape())


class SyntheticOddOneOutTest(unittest.TestCase):
    """The rule is 'the member that differs', measured on a controlled shape."""

    def test_the_one_unrounded_corner_is_the_only_finding(self) -> None:
        shape = _rounded_box(3)
        findings = find_symmetry_odd_ones_out(shape)

        self.assertEqual(len(findings), 1, findings)
        finding = findings[0]
        edge = _edges_by_handle(shape)[finding.handle]
        centre = edge.Center()
        self.assertEqual(finding.kind, "edge")
        self.assertAlmostEqual(centre.x, 20.0, places=6)
        self.assertAlmostEqual(centre.y, 20.0, places=6)
        self.assertAlmostEqual(edge.Length(), 10.0, places=6)
        self.assertIsNotNone(finding.sibling_radius_mm)
        self.assertAlmostEqual(finding.sibling_radius_mm or 0.0, 4.0, places=6)
        self.assertTrue(finding.family_handles)
        self.assertGreater(finding.confidence, 0.5)
        self.assertGreaterEqual(finding.symmetry_overlap, MIN_SYMMETRY_OVERLAP_FRACTION)

    def test_every_corner_is_recoverable_in_turn(self) -> None:
        expected = ((-20.0, -20.0), (-20.0, 20.0), (20.0, -20.0), (20.0, 20.0))
        for index, (x_mm, y_mm) in enumerate(expected):
            with self.subTest(corner=index):
                shape = _rounded_box(index)
                findings = find_symmetry_odd_ones_out(shape)
                self.assertEqual(len(findings), 1, findings)
                edge = _edges_by_handle(shape)[findings[0].handle]
                self.assertAlmostEqual(edge.Center().x, x_mm, places=6)
                self.assertAlmostEqual(edge.Center().y, y_mm, places=6)
                self.assertAlmostEqual(
                    findings[0].sibling_radius_mm or 0.0, 4.0, places=6
                )

    def test_symmetric_solids_report_nothing(self) -> None:
        plain = cq.Solid.makeBox(40.0, 40.0, 10.0, cq.Vector(-20.0, -20.0, -5.0))
        self.assertEqual(find_symmetry_odd_ones_out(plain), ())
        self.assertEqual(find_symmetry_odd_ones_out(_rounded_box(None)), ())

    def test_face_mode_names_the_hosts_of_the_sharp_corner(self) -> None:
        shape = _rounded_box(3)
        faces = find_symmetry_odd_ones_out(shape, kind="face")

        self.assertTrue(faces)
        self.assertTrue(all(item.kind == "face" for item in faces))
        handles = {
            handle: face
            for handle, _, face in _shape_records("face", list(shape.Faces()))
        }
        for item in faces:
            self.assertIn(item.handle, handles)
            self.assertAlmostEqual(item.sibling_radius_mm or 0.0, 4.0, places=6)

    def test_results_are_deterministic(self) -> None:
        shape = _rounded_box(1)
        first = find_symmetry_odd_ones_out(shape)
        second = find_symmetry_odd_ones_out(shape)
        self.assertEqual(first, second)

    def test_unknown_kind_is_rejected(self) -> None:
        shape = _rounded_box(0)
        with self.assertRaises(ValueError):
            find_symmetry_odd_ones_out(shape, kind=cast(Any, "vertex"))

    def test_budget_arguments_are_validated(self) -> None:
        shape = _rounded_box(0)
        with self.assertRaises(ValueError):
            find_symmetry_odd_ones_out(shape, max_solids=0)
        with self.assertRaises(ValueError):
            find_symmetry_odd_ones_out(shape, max_operations=0)

    def test_shape_without_solids_reports_nothing(self) -> None:
        wire = cq.Edge.makeLine(cq.Vector(0, 0, 0), cq.Vector(10, 0, 0))
        self.assertEqual(find_symmetry_odd_ones_out(wire), ())


class BladeOddOneOutTest(unittest.TestCase):
    """Request 10: which of the propeller's long edges lost its radius."""

    def setUp(self) -> None:
        if not BLADE_SOURCE.is_file():
            self.skipTest(f"missing source {BLADE_SOURCE}")

    def test_the_single_unrounded_long_edge_is_found_with_its_radius(self) -> None:
        shape = _imported(str(BLADE_SOURCE))
        findings = find_symmetry_odd_ones_out(shape)

        self.assertEqual(len(findings), 1, findings)
        finding = findings[0]
        edge = _edges_by_handle(shape)[finding.handle]
        self.assertEqual(edge.geomType(), "LINE")
        self.assertAlmostEqual(edge.Length(), 381.0, places=3)
        # The request says R=0,635cm.  The detector never reads the request; it
        # measures the radius its siblings already carry.
        self.assertAlmostEqual(finding.sibling_radius_mm or 0.0, 6.35, places=6)
        self.assertIn("half_turn_Y", finding.symmetry)
        self.assertGreaterEqual(finding.symmetry_overlap, MIN_SYMMETRY_OVERLAP_FRACTION)
        self.assertEqual(len(finding.family_handles), 4)

    def test_the_relation_is_a_half_turn_not_a_named_mirror(self) -> None:
        """A named datum plane cannot express this family.

        The blade solid is invariant under a half turn about Y, not under any
        axis-aligned mirror, so restricting the search to a named plane finds
        nothing.  Recording that keeps the plane argument honest.
        """

        shape = _imported(str(BLADE_SOURCE))
        for plane in ("XY", "XZ", "YZ"):
            with self.subTest(plane=plane):
                self.assertEqual(find_symmetry_odd_ones_out(shape, plane=plane), ())

    def test_the_found_edge_is_the_one_the_ground_truth_filleted(self) -> None:
        """Independent check against the request author's own edit.

        ``BRepFilletAPI`` refuses the requested 6.35 mm exactly, because that
        radius equals the adjacent wall's height and the blend degenerates into
        the round already above it.  One micron under, the same edge reproduces
        the ground-truth solid's volume to 0.0012%, which is what identifies it
        as the intended target.
        """

        if not BLADE_GROUND_TRUTH.is_file():
            self.skipTest(f"missing ground truth {BLADE_GROUND_TRUTH}")
        shape = _imported(str(BLADE_SOURCE))
        finding = find_symmetry_odd_ones_out(shape)[0]
        edge = _edges_by_handle(shape)[finding.handle]
        solid = max(shape.Solids(), key=lambda item: item.Volume())
        reference = max(
            _imported(str(BLADE_GROUND_TRUTH)).Solids(),
            key=lambda item: item.Volume(),
        )

        maker = BRepFilletAPI_MakeFillet(solid.wrapped)
        maker.Add(6.349, edge.wrapped)
        maker.Build()
        self.assertTrue(maker.IsDone())
        edited = max(
            cq.Shape.cast(maker.Shape()).Solids(),
            key=lambda item: item.Volume(),
        )
        self.assertLess(
            abs(edited.Volume() - reference.Volume()) / reference.Volume(),
            1.0e-4,
        )


class WhistleOddOneOutTest(unittest.TestCase):
    """Request 16: which side of the whistle lost its radii, and what radii."""

    def setUp(self) -> None:
        if not WHISTLE_SOURCE.is_file():
            self.skipTest(f"missing source {WHISTLE_SOURCE}")

    def test_every_finding_sits_on_the_unradiused_side(self) -> None:
        shape = _imported(str(WHISTLE_SOURCE))
        findings = find_symmetry_odd_ones_out(shape)

        self.assertEqual(len(findings), 6, findings)
        edges = _edges_by_handle(shape)
        for finding in findings:
            with self.subTest(handle=finding.handle):
                # The solid spans z in [-450, -340] and mirrors about z=-395.
                # Every odd member must sit on the flat z=-340 side.
                self.assertAlmostEqual(
                    edges[finding.handle].Center().z, -340.0, places=6
                )
                self.assertIn("mirror_XY@z=-395", finding.symmetry)
                self.assertGreaterEqual(
                    finding.symmetry_overlap, MIN_SYMMETRY_OVERLAP_FRACTION
                )

    def test_the_radii_are_measured_from_the_other_side(self) -> None:
        """The request never states a radius; the mirrored blends do."""

        findings = find_symmetry_odd_ones_out(_imported(str(WHISTLE_SOURCE)))
        radii = sorted({finding.sibling_radius_mm for finding in findings})
        self.assertEqual(radii, [5.0, 30.0])

    def test_the_named_xy_plane_reproduces_the_free_search(self) -> None:
        shape = _imported(str(WHISTLE_SOURCE))
        free = find_symmetry_odd_ones_out(shape)
        named = find_symmetry_odd_ones_out(shape, plane="XY")
        self.assertEqual(
            {item.handle for item in named}, {item.handle for item in free}
        )

    def test_a_resolved_plane_object_is_accepted_and_re_ranked(self) -> None:
        """The resolver's own top candidate is not automatically the family's.

        ``resolve_symmetry_plane`` ranks ``z=-392.806720`` (centroid,
        ``0.942168`` overlap) above ``z=-395`` (bbox mid, ``0.932381``) because
        it answers "which offset does the request mean".  The finish evidence
        answers a different question and picks the bbox mid plane, where every
        mirrored apex lands on prediction exactly.  The detector therefore
        consumes the whole ranked candidate list, not the single choice.
        """

        shape = _imported(str(WHISTLE_SOURCE))
        solid = max(shape.Solids(), key=lambda item: item.Volume())
        resolved = resolve_symmetry_plane(solid, "XY")
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertAlmostEqual(resolved.base_point_xyz_mm[2], -392.806720, places=5)

        findings = find_symmetry_odd_ones_out(shape, plane=resolved)
        self.assertEqual(len(findings), 6, findings)
        for finding in findings:
            self.assertIn("mirror_XY@z=-395", finding.symmetry)

    def test_face_mode_collects_the_side_that_lacks_the_blends(self) -> None:
        shape = _imported(str(WHISTLE_SOURCE))
        faces = find_symmetry_odd_ones_out(shape, kind="face")

        self.assertTrue(faces)
        leader = faces[0]
        self.assertEqual(leader.kind, "face")
        self.assertIn("6 boundary edge(s)", leader.difference)
        handles = {
            handle: face
            for handle, _, face in _shape_records("face", list(shape.Faces()))
        }
        self.assertAlmostEqual(handles[leader.handle].Center().z, -340.0, places=6)

    def test_findings_validate_as_strict_models(self) -> None:
        findings = find_symmetry_odd_ones_out(_imported(str(WHISTLE_SOURCE)))
        for finding in findings:
            self.assertIsInstance(finding, OddOneOut)
            payload: dict[str, Any] = dict(finding.model_dump())
            payload["unexpected"] = 1
            with self.assertRaises(Exception):
                OddOneOut(**payload)


if __name__ == "__main__":
    unittest.main()
