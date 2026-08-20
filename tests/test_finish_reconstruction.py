"""Focused geometry controls for reference-rail finish reconstruction."""

from __future__ import annotations

import unittest

import cadquery as cq

from src.harnesses.neuralcad.finish_reconstruction import (
    build_reference_rail_restoration,
)
from src.harnesses.neuralcad.observer import _shape_records


class FinishReconstructionTests(unittest.TestCase):
    def test_offset_support_transition_uses_selected_rail_and_keeps_opening(
        self,
    ) -> None:
        """A reference-plane reconstruction matches its independent sharp control."""

        finished = (
            cq.Workplane("XY")
            .moveTo(-20.0, 0.0)
            .lineTo(0.0, 0.0)
            .threePointArc((3.0, 4.0), (4.0, 10.0))
            .lineTo(20.0, 10.0)
            .lineTo(20.0, -10.0)
            .lineTo(-20.0, -10.0)
            .close()
            .extrude(20.0)
            .val()
        )
        expected = (
            cq.Workplane("XY")
            .moveTo(-20.0, 0.0)
            .lineTo(0.0, 0.0)
            .lineTo(0.0, 10.0)
            .lineTo(20.0, 10.0)
            .lineTo(20.0, -10.0)
            .lineTo(-20.0, -10.0)
            .close()
            .extrude(20.0)
            .val()
        )
        assert isinstance(finished, cq.Shape)
        assert isinstance(expected, cq.Shape)
        bore = cq.Solid.makeCylinder(
            2.0,
            40.0,
            cq.Vector(-10.0, -20.0, 10.0),
            cq.Vector(0.0, 1.0, 0.0),
        )
        source = finished.cut(bore)
        expected = expected.cut(bore)

        records = _shape_records("face", list(source.Faces()))
        _, _, target = next(
            record
            for record in records
            if record[1]["geometry_type"] == "CYLINDER" and len(record[2].Edges()) == 4
        )
        assert isinstance(target, cq.Face)
        supports = [
            (handle, face)
            for handle, metadata, face in records
            if metadata["geometry_type"] == "PLANE"
            and any(
                target_edge.geomType() == "LINE"
                and any(
                    target_edge.wrapped.IsSame(support_edge.wrapped)
                    for support_edge in face.Edges()
                )
                for target_edge in target.Edges()
            )
        ]
        self.assertEqual(len(supports), 2)
        reference_handle, reference_support = min(
            supports,
            key=lambda item: item[1].Center().y,
        )
        restoration = build_reference_rail_restoration(
            target,
            (supports[0], supports[1]),
            reference_handle,
        )

        self.assertEqual(restoration.reference_support_handle, reference_handle)
        self.assertTrue(restoration.delta.isValid())
        self.assertEqual(len(restoration.delta.Solids()), 1)
        self.assertGreater(restoration.delta.Volume(), 0.0)
        self.assertEqual(restoration.opening_count, 1)
        reference_rail = next(
            target_edge
            for target_edge in target.Edges()
            if target_edge.geomType() == "LINE"
            and any(
                target_edge.wrapped.IsSame(support_edge.wrapped)
                for support_edge in reference_support.Edges()
            )
        )
        for vertex in reference_rail.Vertices():
            point = vertex.Center()
            self.assertAlmostEqual(
                restoration.plane_normal[0] * point.x
                + restoration.plane_normal[1] * point.y
                + restoration.plane_normal[2] * point.z,
                restoration.plane_offset,
                places=6,
            )

        output = source.fuse(restoration.delta)
        self.assertTrue(output.isValid())
        self.assertEqual(len(output.Solids()), 1)
        self.assertAlmostEqual(output.cut(expected).Volume(), 0.0, places=6)
        self.assertAlmostEqual(expected.cut(output).Volume(), 0.0, places=6)
        self.assertAlmostEqual(output.intersect(bore).Volume(), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
