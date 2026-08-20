"""Focused controls for semantic profile sweeps."""

from __future__ import annotations

import unittest
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad.models import EditStep, Operation
from src.harnesses.neuralcad.observer import _shape_records
from src.harnesses.neuralcad.profile_sweep import sweep_profile
from src.harnesses.neuralcad.semantic_operations import SemanticOperationError


class ProfileSweepTests(unittest.TestCase):
    def test_curved_single_edge_adds_connected_material_and_preserves_other_solid(
        self,
    ) -> None:
        owner = cq.Solid.makeCylinder(10.0, 4.0)
        untouched = cq.Solid.makeBox(3.0, 3.0, 3.0, cq.Vector(30.0, 0.0, 0.0))
        root = cq.Compound.makeCompound([owner, untouched])
        path_handle = _circular_handle_at_z(root, 4.0)
        result = sweep_profile(
            root,
            EditStep(
                step_id="S01",
                operation=Operation.SWEEP_PROFILE,
                target_handles=(path_handle,),
                parameters={
                    "profile_kind": "circle",
                    "radius_mm": 1.0,
                    "mode": "add",
                    "path_policy": "single_edge",
                },
            ),
        )

        self.assertTrue(result.candidate.isValid())
        self.assertEqual(len(result.candidate.Solids()), 2)
        self.assertEqual(result.expected_solids, 2)
        self.assertEqual(result.applied_target_handles, (path_handle,))
        self.assertGreater(
            _numeric(result.applied_parameters["source_intersection_volume_mm3"]),
            0.0,
        )
        self.assertGreater(
            _numeric(result.applied_parameters["operation_volume_delta_mm3"]),
            0.0,
        )
        untouched_after = min(
            result.candidate.Solids(),
            key=lambda solid: abs(float(solid.Center().x) - 31.5),
        )
        self.assertAlmostEqual(
            float(untouched_after.Volume()), float(untouched.Volume())
        )

    def test_discontinuous_tangent_chain_is_refused_before_kernel_sweep(self) -> None:
        root = cast(cq.Shape, cq.Workplane("XY").box(10.0, 10.0, 10.0).val())
        handles = tuple(
            handle
            for handle, _, edge in _shape_records("edge", list(root.Edges()))
            if cast(cq.Edge, edge).geomType() == "LINE"
            and abs(float(cast(cq.Edge, edge).Center().y) + 5.0) < 1e-6
            and abs(float(cast(cq.Edge, edge).Center().z)) == 5.0
        )
        self.assertEqual(len(handles), 2)

        with self.assertRaisesRegex(SemanticOperationError, "discontinuous"):
            sweep_profile(
                root,
                EditStep(
                    step_id="S02",
                    operation=Operation.SWEEP_PROFILE,
                    target_handles=handles,
                    parameters={
                        "profile_kind": "circle",
                        "radius_mm": 1.0,
                        "mode": "add",
                        "path_policy": "tangent_chain",
                    },
                ),
            )


def _circular_handle_at_z(root: cq.Shape, z: float) -> str:
    records = [
        (handle, cast(cq.Edge, edge))
        for handle, _, edge in _shape_records("edge", list(root.Edges()))
        if cast(cq.Edge, edge).geomType() == "CIRCLE"
    ]
    return min(records, key=lambda item: abs(float(item[1].Center().z) - z))[0]


def _numeric(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssertionError(f"Expected numeric evidence, got {value!r}")
    return float(value)


if __name__ == "__main__":
    unittest.main()
