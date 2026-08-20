"""Focused source-only tests for sharp-edge semantic descriptors."""

from __future__ import annotations

import unittest

import cadquery as cq

from src.harnesses.neuralcad.edge_semantics import resolve_line_edge_semantics


class EdgeSemanticsTest(unittest.TestCase):
    def test_convex_box_edges_are_deterministic_and_exterior(self) -> None:
        box = cq.Solid.makeBox(10.0, 20.0, 30.0)

        first = resolve_line_edge_semantics(box, exterior_only=True)
        second = resolve_line_edge_semantics(box, exterior_only=True)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 12)
        self.assertTrue(all(item.corner_kind == "convex" for item in first))
        self.assertTrue(all(item.exterior for item in first))
        self.assertEqual(
            len(resolve_line_edge_semantics(box, dominant_axis="z")),
            4,
        )

    def test_l_step_retains_exterior_concave_shoulder(self) -> None:
        horizontal = cq.Solid.makeBox(20.0, 10.0, 10.0)
        vertical = cq.Solid.makeBox(10.0, 20.0, 10.0)
        step = horizontal.fuse(vertical)

        descriptors = resolve_line_edge_semantics(step, exterior_only=True)
        concave = [item for item in descriptors if item.corner_kind == "concave"]

        self.assertTrue(step.isValid())
        self.assertEqual(len(concave), 1)
        self.assertEqual(concave[0].dominant_axis, "z")
        self.assertTrue(concave[0].exterior)

    def test_sealed_airway_edges_are_not_exterior(self) -> None:
        outer = cq.Solid.makeBox(30.0, 30.0, 30.0)
        airway = cq.Solid.makeBox(10.0, 10.0, 10.0, cq.Vector(10.0, 10.0, 10.0))
        hollow = outer.cut(airway)

        all_edges = resolve_line_edge_semantics(hollow)
        exterior_edges = resolve_line_edge_semantics(hollow, exterior_only=True)
        internal = [item for item in all_edges if not item.exterior]

        self.assertTrue(hollow.isValid())
        self.assertEqual(len(all_edges), 24)
        self.assertEqual(len(internal), 12)
        self.assertEqual(len(exterior_edges), 12)
        self.assertTrue(all(item.corner_kind == "concave" for item in internal))


if __name__ == "__main__":
    unittest.main()
