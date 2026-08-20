"""Public-interface controls for atomic edge-finish replacement."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from src.harnesses.neuralcad.edge_finish_replacement import replace_edge_finish
from src.harnesses.neuralcad.models import EditStep, EditTask, Operation
from src.harnesses.neuralcad.observer import _shape_records, inspect_step
from src.harnesses.neuralcad.target_group_discovery import discover_target_groups


_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL_SUJ2_SOURCE = (
    _REPO_ROOT / "data/edit_192_external/breps/SUJ2G2UMJQR7PMBX_1759209969.3178794.step"
)
_FRONT_CENTER_INSTRUCTION = (
    "Hi , Please remove the fillet at the front center and add a 1 millimeter "
    "chamfer instead"
)


def _step(handle: str, *, replacement_kind: str, amount_mm: float) -> EditStep:
    parameter_name = "distance_mm" if replacement_kind == "chamfer" else "radius_mm"
    return EditStep(
        step_id="replace-one-finish",
        operation=Operation.REPLACE_EDGE_FINISH,
        target_handles=(handle,),
        parameters={
            "source_finish_kind": "fillet",
            "replacement_kind": replacement_kind,
            parameter_name: amount_mm,
        },
    )


def _first_handle(shape: cq.Shape, geometry_type: str) -> str:
    return next(
        handle
        for handle, metadata, _ in _shape_records("face", list(shape.Faces()))
        if metadata["geometry_type"] == geometry_type
    )


class EdgeFinishReplacementTests(unittest.TestCase):
    def test_replaces_one_plane_plane_cylindrical_fillet_with_exact_chamfer(self):
        base = cq.Workplane("XY").box(20.0, 20.0, 20.0).val()
        assert isinstance(base, cq.Shape)
        source = cast(Any, base).fillet(2.0, [base.Edges()[0]])
        handle = _first_handle(source, "CYLINDER")

        execution = replace_edge_finish(
            source,
            _step(handle, replacement_kind="chamfer", amount_mm=1.0),
        )

        applied = execution.applied_parameters
        self.assertEqual(execution.expected_solids, 1)
        self.assertTrue(execution.candidate.isValid())
        self.assertEqual(len(execution.candidate.Solids()), 1)
        self.assertEqual(applied["support_case"], "plane_plane")
        self.assertEqual(applied["replacement_surface_type"], "PLANE")
        self.assertEqual(applied["replacement_surface_distance_mm"], [1.0, 1.0])
        self.assertTrue(applied["replacement_surface_verified"])

    def test_replaces_one_plane_cone_torus_fillet_with_exact_chamfer(self):
        base = cq.Workplane("XY").box(20.0, 20.0, 20.0).val()
        assert isinstance(base, cq.Shape)
        cone = cq.Solid.makeCone(
            5.0,
            10.0,
            15.0,
            cq.Vector(0.0, 0.0, 10.0),
            cq.Vector(0.0, 0.0, 1.0),
        )
        source_unfinished = base.fuse(cone)
        circle = next(
            edge
            for edge in source_unfinished.Edges()
            if edge.geomType() == "CIRCLE" and abs(edge.Center().z - 10.0) < 1e-5
        )
        source = cast(Any, source_unfinished).fillet(1.0, [circle])
        handle = _first_handle(source, "TORUS")

        execution = replace_edge_finish(
            source,
            _step(handle, replacement_kind="chamfer", amount_mm=0.5),
        )

        applied = execution.applied_parameters
        self.assertTrue(execution.candidate.isValid())
        self.assertEqual(len(execution.candidate.Solids()), 1)
        self.assertEqual(applied["support_case"], "plane_cone")
        self.assertEqual(applied["replacement_surface_type"], "CONE")
        self.assertEqual(applied["replacement_surface_distance_mm"], [0.5])

    def test_replaces_one_plane_plane_fillet_with_an_exact_smaller_fillet(self):
        base = cq.Workplane("XY").box(20.0, 20.0, 20.0).val()
        assert isinstance(base, cq.Shape)
        source = cast(Any, base).fillet(2.0, [base.Edges()[0]])
        handle = _first_handle(source, "CYLINDER")

        execution = replace_edge_finish(
            source,
            _step(handle, replacement_kind="fillet", amount_mm=1.0),
        )

        applied = execution.applied_parameters
        self.assertTrue(execution.candidate.isValid())
        self.assertEqual(len(execution.candidate.Solids()), 1)
        self.assertEqual(applied["replacement_surface_type"], "CYLINDER")
        self.assertEqual(applied["replacement_surface_radius_mm"], 1.0)

    def test_refuses_a_nonanalytic_or_ambiguous_finish(self):
        source = cq.Workplane("XY").box(20.0, 20.0, 20.0).val()
        assert isinstance(source, cq.Shape)
        plane_handle = _first_handle(source, "PLANE")

        with self.assertRaisesRegex(ValueError, "cylindrical or toroidal"):
            replace_edge_finish(
                source,
                _step(plane_handle, replacement_kind="chamfer", amount_mm=1.0),
            )

    def test_replacement_parameter_kind_must_be_exact(self):
        base = cq.Workplane("XY").box(20.0, 20.0, 20.0).val()
        assert isinstance(base, cq.Shape)
        source = cast(Any, base).fillet(2.0, [base.Edges()[0]])
        handle = _first_handle(source, "CYLINDER")
        invalid = EditStep(
            step_id="invalid-amount",
            operation=Operation.REPLACE_EDGE_FINISH,
            target_handles=(handle,),
            parameters={
                "source_finish_kind": "fillet",
                "replacement_kind": "chamfer",
                "distance_mm": 1.0,
                "radius_mm": 1.0,
            },
        )

        with self.assertRaisesRegex(ValueError, "match replacement_kind exactly"):
            replace_edge_finish(source, invalid)

    @unittest.skipUnless(
        _EXTERNAL_SUJ2_SOURCE.is_file(),
        "ignored local SUJ2 source is unavailable",
    )
    def test_source_only_tg03_accepts_bspline_chamfer_surface(self):
        task = EditTask(
            request_id="SUJ2G2UMJQR7PMBX_1759209917.917027",
            instruction=_FRONT_CENTER_INSTRUCTION,
            step_path=_EXTERNAL_SUJ2_SOURCE,
        )
        snapshot = inspect_step(task)
        tg03 = next(
            group
            for group in discover_target_groups(task, snapshot)
            if group.group_id == "TG03"
        )
        root = cq.importers.importStep(str(_EXTERNAL_SUJ2_SOURCE)).val()
        assert isinstance(root, cq.Shape)

        execution = replace_edge_finish(
            root,
            _step(
                tg03.member_handles[0],
                replacement_kind="chamfer",
                amount_mm=1.0,
            ),
        )

        applied = execution.applied_parameters
        self.assertEqual(applied["support_case"], "plane_cone")
        self.assertEqual(applied["replacement_surface_type"], "BSPLINE")
        self.assertEqual(applied["replacement_surface_distance_mm"], [1.0])
