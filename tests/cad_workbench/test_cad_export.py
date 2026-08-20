from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq

from src.scripts_preprocess import cadquery_convert


class CanonicalStlExportTests(unittest.TestCase):
    def test_shared_exporter_pins_original_cadquery_stl_options(self) -> None:
        from src.utils.cad_export import (
            STL_ANGULAR_TOLERANCE,
            STL_LINEAR_TOLERANCE,
            export_stl,
        )

        workplane = cq.Workplane("XY").box(1, 2, 3)
        with patch("src.utils.cad_export.exporters.export") as export:
            export_stl(Path("candidate.stl"), workplane)

        export.assert_called_once_with(
            workplane,
            "candidate.stl",
            cq.exporters.ExportTypes.STL,
            tolerance=STL_LINEAR_TOLERANCE,
            angularTolerance=STL_ANGULAR_TOLERANCE,
            opt={"ascii": False},
        )
        self.assertEqual(STL_LINEAR_TOLERANCE, 0.1)
        self.assertEqual(STL_ANGULAR_TOLERANCE, 0.1)

    def test_original_preprocessor_routes_through_shared_exporter(self) -> None:
        workplane = cq.Workplane("XY").box(1, 2, 3)
        with patch(
            "src.scripts_preprocess.cadquery_convert.export_canonical_stl"
        ) as export:
            result = cadquery_convert.export_stl("candidate.stl", workplane)

        self.assertTrue(result)
        export.assert_called_once_with("candidate.stl", workplane)

    def test_shared_exporter_writes_importable_nonempty_stl(self) -> None:
        from src.utils.cad_export import export_stl

        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "box.stl"
            export_stl(target, cq.Workplane("XY").box(1, 2, 3))

            self.assertTrue(target.is_file())
            self.assertGreater(target.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
