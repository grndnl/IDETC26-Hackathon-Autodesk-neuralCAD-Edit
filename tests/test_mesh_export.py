"""The published mesh must resolve finer than the metric that scores it.

These tests pin the export tolerance so it cannot silently fall back to
CadQuery's defaults (``tolerance=0.1`` scaled by each edge's own length), which
re-tessellates untouched geometry far enough off the B-rep to register as
"changed" against the benchmark's own reference mesh.
"""

from __future__ import annotations

import inspect
import struct
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np

from src.harnesses.neuralcad import executor
from src.harnesses.neuralcad.routes import geometry as geometry_route
from src.harnesses.neuralcad.routes import passthrough as passthrough_route
from src.utils import mesh_export
from src.utils.evals_diff import diff_f1, volumetric_f1

CYLINDER_RADIUS = 100.0
CYLINDER_HEIGHT = 20.0


def read_binary_stl(path: Path) -> tuple[np.ndarray, int]:
    """Return the (n, 3, 3) triangle-vertex array of a binary STL."""

    raw = path.read_bytes()
    count = struct.unpack("<I", raw[80:84])[0]
    body = np.frombuffer(raw[84:], dtype=np.uint8).reshape(count, 50)
    floats = body[:, 12:48].copy().view(np.float32).reshape(count, 3, 3)
    return floats.astype(np.float64), count


def barrel_sagitta(path: Path, radius: float) -> float:
    """Largest chord-to-arc deviation of a cylinder's lateral tessellation.

    Every tessellation vertex on the barrel sits exactly on the circle, so the
    deviation is entirely a function of the angular step between consecutive
    vertices: ``sagitta = radius * (1 - cos(step / 2))``.
    """

    triangles, _ = read_binary_stl(path)
    vertices = triangles.reshape(-1, 3)
    on_barrel = np.abs(np.hypot(vertices[:, 0], vertices[:, 1]) - radius) < 1e-3
    angles = np.arctan2(vertices[on_barrel, 1], vertices[on_barrel, 0])
    unique = np.unique(np.round(angles, 6))
    if unique.size < 3:
        raise AssertionError("No lateral-surface arc found in the export")
    steps = np.diff(np.concatenate([unique, unique[:1] + 2.0 * np.pi]))
    return float(radius * (1.0 - np.cos(np.max(steps) / 2.0)))


class ExportResolutionTests(unittest.TestCase):
    def test_divisor_tracks_the_metric_that_scores_the_mesh(self) -> None:
        for metric in (diff_f1, volumetric_f1):
            default = inspect.signature(metric).parameters["voxel_divisor"].default
            self.assertEqual(
                mesh_export.VOXEL_DIVISOR,
                default,
                f"{metric.__name__} voxelizes at a divisor the exporter does not use",
            )

    def test_deflection_is_one_voxel_edge_over_the_safety_factor(self) -> None:
        self.assertGreaterEqual(mesh_export.DEFLECTION_SAFETY_FACTOR, 80)
        diagonal = 640.0
        voxel_edge = diagonal / mesh_export.VOXEL_DIVISOR
        self.assertAlmostEqual(
            mesh_export.linear_deflection(diagonal),
            voxel_edge / mesh_export.DEFLECTION_SAFETY_FACTOR,
            places=12,
        )

    def test_deflection_rejects_degenerate_geometry(self) -> None:
        for diagonal in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                mesh_export.linear_deflection(diagonal)

    def test_export_stays_inside_its_own_deflection_budget(self) -> None:
        shape = cq.Workplane("XY").cylinder(CYLINDER_HEIGHT, CYLINDER_RADIUS)
        deflection = mesh_export.shape_deflection(shape)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cylinder.stl"
            mesh_export.export_stl(shape, path)
            sagitta = barrel_sagitta(path, CYLINDER_RADIUS)
        self.assertLessEqual(sagitta, deflection * 1.05)

    def test_meshing_call_never_falls_back_to_cadquery_defaults(self) -> None:
        """Guards against a silent revert to ``cq.exporters.export`` defaults.

        CadQuery would mesh at ``tolerance=0.1`` *scaled by each edge's own
        length*; the published mesh must instead use one absolute deflection
        derived from the scorer's voxel edge.
        """

        shape = cq.Workplane("XY").cylinder(CYLINDER_HEIGHT, CYLINDER_RADIUS)
        expected = mesh_export.shape_deflection(shape)
        captured: dict[str, Any] = {}
        original = cq.Shape.exportStl

        def spy(
            self, file_name, tolerance, angular_tolerance, ascii_, relative, parallel
        ):  # noqa: ANN001, ANN202, PLR0913
            captured.update(
                tolerance=tolerance,
                angular_tolerance=angular_tolerance,
                relative=relative,
            )
            return original(
                self,
                file_name,
                tolerance,
                angular_tolerance,
                ascii_,
                relative,
                parallel,
            )

        with unittest.mock.patch.object(cq.Shape, "exportStl", spy):
            with tempfile.TemporaryDirectory() as temporary:
                mesh_export.export_stl(shape, Path(temporary) / "cylinder.stl")

        self.assertIs(captured["relative"], False)
        self.assertNotAlmostEqual(float(captured["tolerance"]), 0.1, places=6)
        self.assertAlmostEqual(float(captured["tolerance"]), expected, places=12)
        self.assertAlmostEqual(
            float(captured["angular_tolerance"]), mesh_export.ANGULAR_TOLERANCE
        )

    def test_deflection_is_scale_free(self) -> None:
        small = cq.Workplane("XY").box(10.0, 20.0, 30.0)
        large = cq.Workplane("XY").box(100.0, 200.0, 300.0)
        self.assertAlmostEqual(
            mesh_export.shape_deflection(large),
            10.0 * mesh_export.shape_deflection(small),
            places=9,
        )

    def test_publication_sites_use_the_shared_exporter(self) -> None:
        self.assertIs(executor.export_candidate_stl, mesh_export.export_stl)
        self.assertIs(passthrough_route.export_stl, mesh_export.export_stl)
        self.assertIs(geometry_route.export_stl, mesh_export.export_stl)

    def test_no_publication_site_exports_stl_through_cadquery_defaults(self) -> None:
        from src.harnesses.neuralcad import portfolio
        from src.scripts_preprocess import cadquery_convert

        modules = (
            executor,
            portfolio,
            passthrough_route,
            geometry_route,
            cadquery_convert,
        )
        for module in modules:
            source = Path(inspect.getfile(module)).read_text(encoding="utf-8")
            self.assertNotIn(
                'exportType="STL"',
                source,
                f"{module.__name__} publishes STL at CadQuery's default tolerance",
            )
            self.assertNotIn(
                "ExportTypes.STL",
                source,
                f"{module.__name__} publishes STL at CadQuery's default tolerance",
            )


if __name__ == "__main__":
    unittest.main()
