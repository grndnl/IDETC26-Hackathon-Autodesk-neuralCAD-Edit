from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench.contracts import ValidationReport, WorkbenchFailure
from src.cad_workbench.shape_backend import (
    inspect_step,
    is_structurally_acceptable,
    load_step,
    structural_regressions,
)


FIXTURES = Path(__file__).with_name("fixtures")


class ShapeBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.step = self.root / "box.step"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_inspect_step_reports_valid_box(self) -> None:
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(self.step))

        summary, report = inspect_step(self.step)

        self.assertTrue(report.can_import)
        self.assertTrue(report.is_valid)
        self.assertTrue(report.has_finite_geometry)
        self.assertTrue(report.has_solid)
        self.assertEqual(report.issues, ())
        self.assertEqual(summary.body_count, 1)
        self.assertEqual(summary.solid_count, 1)
        self.assertEqual(summary.face_count, 6)
        self.assertEqual(summary.edge_count, 12)
        self.assertEqual(summary.vertex_count, 8)
        self.assertAlmostEqual(summary.volume, 6000.0, places=3)
        self.assertEqual(summary.center, (0.0, 0.0, 0.0))
        self.assertEqual(summary.bounds, (-5.0, -10.0, -15.0, 5.0, 10.0, 15.0))

    def test_inspect_step_rejects_unreadable_file(self) -> None:
        self.step.write_text("not a STEP file", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "reimport_failure") as caught:
            inspect_step(self.step)

        self.assertEqual(caught.exception.details["step_path"], str(self.step))

    def test_empty_assembly_child_is_removed_from_normalized_solid_root(self) -> None:
        fixture = FIXTURES / "compound_with_empty_child.step"

        shape = load_step(fixture)
        center = shape.val().Center()
        summary, report = inspect_step(fixture)

        self.assertEqual(len(shape.solids().vals()), 1)
        self.assertAlmostEqual(center.x, 0.0)
        self.assertAlmostEqual(center.y, 0.0)
        self.assertAlmostEqual(center.z, 0.0)
        self.assertTrue(report.is_valid)
        self.assertEqual(summary.solid_count, 1)
        self.assertAlmostEqual(summary.volume, 24.0)

    def test_load_step_rejects_geometry_without_a_solid(self) -> None:
        cq.exporters.export(cq.Workplane("XY").circle(2.0), str(self.step))

        with self.assertRaisesRegex(WorkbenchFailure, "no_solid"):
            load_step(self.step)

    def test_inspection_stops_before_unbounded_topology_enumeration(self) -> None:
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(self.step))

        with patch("src.cad_workbench.shape_backend.MAX_TOPOLOGY_ENTITIES", 3):
            with self.assertRaises(WorkbenchFailure) as caught:
                inspect_step(self.step)

        self.assertEqual(caught.exception.code, "geometry_resource_limit")
        self.assertEqual(caught.exception.details["entity_kind"], "faces")

    def test_structural_gate_accepts_inherited_brep_warnings_only_without_regression(
        self,
    ) -> None:
        inherited = ValidationReport(
            is_valid=False,
            can_import=True,
            has_finite_geometry=True,
            has_solid=True,
            issues=("BRepCheck_Analyzer reported invalid geometry",),
            brep_issue_counts=(("face:BRepCheck_IntersectingWires", 1),),
        )
        unchanged = ValidationReport(
            is_valid=False,
            can_import=True,
            has_finite_geometry=True,
            has_solid=True,
            issues=("BRepCheck_Analyzer reported invalid geometry",),
            brep_issue_counts=(("face:BRepCheck_IntersectingWires", 1),),
        )
        worsened = ValidationReport(
            is_valid=False,
            can_import=True,
            has_finite_geometry=True,
            has_solid=True,
            issues=("BRepCheck_Analyzer reported invalid geometry",),
            brep_issue_counts=(
                ("face:BRepCheck_IntersectingWires", 2),
                ("edge:BRepCheck_InvalidCurveOnSurface", 1),
            ),
        )

        self.assertTrue(is_structurally_acceptable(inherited))
        self.assertTrue(is_structurally_acceptable(unchanged, inherited))
        self.assertFalse(is_structurally_acceptable(worsened, inherited))
        self.assertEqual(
            structural_regressions(worsened, inherited),
            {
                "edge:BRepCheck_InvalidCurveOnSurface": {
                    "baseline": 0,
                    "candidate": 1,
                },
                "face:BRepCheck_IntersectingWires": {
                    "baseline": 1,
                    "candidate": 2,
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
