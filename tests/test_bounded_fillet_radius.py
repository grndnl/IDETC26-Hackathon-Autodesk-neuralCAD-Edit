"""Regressions for the bounded relative fillet-radius retry under exact policy.

Request ``F332D3FXML85WLR2_1770204558.429523`` ("One of the long edges of the
blade does not have a radius. Add radius to that long edge R=0,635cm") selects
the right edge and then loses the whole request at the kernel: ``6.35`` mm
equals the adjacent wall height, so ``BRepFilletAPI`` refuses the blend, and an
exact policy that attempts exactly one radius has nothing left to try.

These tests fix both halves of the contract at once.  The retry must be wide
enough to recover that edge, and narrow enough that it can never become the
incident the project rule was written for: a ``0.2`` mm request published as
``0.05`` mm.  ``6.35 -> 6.3499365`` is a deviation of ``0.001 %``; ``0.2 ->
0.05`` is ``75 %``, four and a half decades outside the band.
"""

from __future__ import annotations

import unittest
from functools import lru_cache
from pathlib import Path
from unittest import mock

import cadquery as cq
from pydantic import JsonValue

from src.harnesses.neuralcad import executor as executor_module
from src.harnesses.neuralcad.capabilities.runtime import ExecutionRefusal
from src.harnesses.neuralcad.executor import (
    _EXACT_FILLET_RELATIVE_BAND,
    _EXACT_FILLET_REPAIR_FACTORS,
    _FILLET_REPAIR_FACTORS,
    ExecutionError,
    _bounded_exact_radii,
    _execute_fillet,
)
from src.harnesses.neuralcad.models import EditStep, Operation
from src.harnesses.neuralcad.observer import _shape_records

DATA = Path("data/edit_192_external/breps")

#: Request 10's source and the request author's own edit.
BLADE_SOURCE = DATA / "F332D3FXML85WLR2_1770204569.6643417.step"
BLADE_GROUND_TRUTH = DATA / "F332D3FXML85WLR2_1770204605.599328.step"

#: The one 381.000 mm blade edge the ground truth rounded.
BLADE_EDGE_HANDLE = "edge:0157:533a85c80d"

#: The request's stated radius, R=0,635 cm.
BLADE_RADIUS_MM = 6.35

EXACT_POLICIES = ("exact", "record_partial", "exact_topology_complete")


@lru_cache(maxsize=4)
def _imported(path: str) -> cq.Shape:
    shape = cq.importers.importStep(path).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError(f"Expected a CadQuery Shape from {path}")
    return shape


def _fillet_step(
    handle: str,
    radius_mm: float,
    policy: str,
    *,
    step_id: str = "S1",
) -> EditStep:
    parameters: dict[str, JsonValue] = {
        "radius_mm": radius_mm,
        "execution_policy": policy,
    }
    if policy == "exact_topology_complete":
        parameters["completion_postcondition"] = "no_exterior_sharp_planar_edges"
    return EditStep(
        step_id=step_id,
        operation=Operation.FILLET_EDGES,
        target_handles=(handle,),
        parameters=parameters,
    )


def _box(length_mm: float, width_mm: float, height_mm: float) -> cq.Shape:
    """A centred box as a plain :class:`cadquery.Shape`."""

    shape = cq.Workplane("XY").box(length_mm, width_mm, height_mm).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError("Expected a CadQuery Shape from a box")
    return shape


def _vertical_edge_handle(root: cq.Shape) -> str:
    """The handle of one vertical straight edge of ``root``."""

    vertical = next(
        edge
        for edge in root.Edges()
        if edge.geomType() == "LINE" and abs(edge.tangentAt(0.5).z) > 0.99
    )
    return next(
        item
        for item, _, shape in _shape_records("edge", list(root.Edges()))
        if shape.wrapped.IsSame(vertical.wrapped)
    )


def _slender_post() -> tuple[cq.Shape, str]:
    """A 0.15 x 0.15 x 5 mm post: 0.2 mm is infeasible, 0.05 mm is not.

    Measured with ``BRepFilletAPI``: ``0.2`` fails, the whole bounded band down
    to ``0.1998`` fails, and ``0.05`` builds a valid solid.  It is therefore the
    exact shape of the original incident — a floor-seeking retry would "succeed"
    here by quartering the user's radius.
    """

    root = _box(0.15, 0.15, 5.0)
    return root, _vertical_edge_handle(root)


class BoundedRadiusLadderTest(unittest.TestCase):
    """The ladder is a capped list of values, not a search for one that builds."""

    def test_the_band_is_at_most_one_tenth_of_one_percent(self) -> None:
        self.assertLessEqual(_EXACT_FILLET_RELATIVE_BAND, 1.0e-3)
        self.assertGreater(_EXACT_FILLET_RELATIVE_BAND, 0.0)

    def test_the_ladder_starts_at_the_request_and_only_ever_shrinks(self) -> None:
        self.assertEqual(_EXACT_FILLET_REPAIR_FACTORS[0], 1.0)
        deviations = [1.0 - factor for factor in _EXACT_FILLET_REPAIR_FACTORS]
        self.assertEqual(deviations, sorted(deviations))
        self.assertLessEqual(
            max(deviations), _EXACT_FILLET_RELATIVE_BAND * (1.0 + 1.0e-9)
        )

    def test_a_02_mm_request_can_never_reach_005_mm(self) -> None:
        """The headline guarantee, on the exact value from the incident."""

        radii = _bounded_exact_radii(0.2)

        self.assertEqual(radii[0], 0.2)
        self.assertNotIn(0.05, radii)
        self.assertAlmostEqual(min(radii), 0.1998, places=12)
        for radius in radii:
            with self.subTest(radius_mm=radius):
                self.assertLessEqual(radius, 0.2)
                self.assertGreaterEqual(
                    radius, 0.2 * (1.0 - _EXACT_FILLET_RELATIVE_BAND)
                )
                self.assertGreaterEqual(radius / 0.2, 0.999)

    def test_the_cap_is_enforced_not_assumed(self) -> None:
        """Widening the factor tuple must fail loudly instead of silently."""

        with mock.patch.object(
            executor_module,
            "_EXACT_FILLET_REPAIR_FACTORS",
            (1.0, 0.25),
        ):
            with self.assertRaises(ExecutionError) as caught:
                _bounded_exact_radii(0.2)
        self.assertIn("must stay within", str(caught.exception))

    def test_a_radius_above_the_request_is_also_rejected(self) -> None:
        with mock.patch.object(
            executor_module,
            "_EXACT_FILLET_REPAIR_FACTORS",
            (1.0, 1.5),
        ):
            with self.assertRaises(ExecutionError):
                _bounded_exact_radii(0.2)

    def test_a_non_positive_request_is_rejected(self) -> None:
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(radius_mm=value):
                with self.assertRaises(ExecutionError):
                    _bounded_exact_radii(value)


class ExhaustedBandRefusesTest(unittest.TestCase):
    """When the band runs out the request is refused, never widened."""

    def test_an_infeasible_02_mm_request_refuses_instead_of_publishing_005(
        self,
    ) -> None:
        root, handle = _slender_post()

        for policy in EXACT_POLICIES:
            with self.subTest(policy=policy):
                outcome = _execute_fillet(root, _fillet_step(handle, 0.2, policy))

                self.assertIsInstance(outcome, ExecutionRefusal)
                assert isinstance(outcome, ExecutionRefusal)
                self.assertEqual(outcome.code, "fillet_radius_infeasible")
                self.assertEqual(outcome.measurements["requested_radius_mm"], 0.2)
                self.assertTrue(outcome.measurements["requested_radius_preserved"])
                self.assertEqual(
                    outcome.measurements["radius_relative_band"],
                    _EXACT_FILLET_RELATIVE_BAND,
                )
                attempted = outcome.measurements["attempted_radii_mm"]
                assert isinstance(attempted, list)
                self.assertEqual(len(attempted), len(_EXACT_FILLET_REPAIR_FACTORS))
                self.assertEqual(attempted[0], 0.2)
                for radius in attempted:
                    self.assertIsInstance(radius, float)
                    assert isinstance(radius, float)
                    self.assertGreaterEqual(radius, 0.1998)
                    self.assertLessEqual(radius, 0.2)
                self.assertTrue(
                    all(not attempt.passed for attempt in outcome.kernel_attempts),
                    outcome.kernel_attempts,
                )

    def test_the_refused_radius_would_have_built_at_a_quarter_of_the_request(
        self,
    ) -> None:
        """The refusal above is a choice, not an absence of any feasible radius."""

        root, handle = _slender_post()
        edge = {
            item: shape for item, _, shape in _shape_records("edge", list(root.Edges()))
        }[handle]
        rescued = list(root.Solids())[0].fillet(0.05, [edge])

        self.assertTrue(rescued.isValid())

    def test_every_attempted_radius_is_kept_as_evidence(self) -> None:
        root, handle = _slender_post()

        outcome = _execute_fillet(root, _fillet_step(handle, 0.2, "exact"))

        assert isinstance(outcome, ExecutionRefusal)
        self.assertEqual(
            len(outcome.kernel_attempts), len(_EXACT_FILLET_REPAIR_FACTORS)
        )
        for attempt in outcome.kernel_attempts:
            self.assertEqual(attempt.parameters["requested_radius_mm"], 0.2)
            self.assertEqual(
                attempt.parameters["radius_relative_band"],
                _EXACT_FILLET_RELATIVE_BAND,
            )
            self.assertTrue(attempt.error)


class BladeEdgeRecoveryTest(unittest.TestCase):
    """Request 10's edge: the band recovers the ground-truth solid."""

    def setUp(self) -> None:
        if not BLADE_SOURCE.is_file():
            self.skipTest(f"missing source {BLADE_SOURCE}")

    def test_the_exact_requested_radius_is_tried_first_and_the_kernel_refuses_it(
        self,
    ) -> None:
        """The premise: the failure is the kernel's, not a wrong target."""

        shape = _imported(str(BLADE_SOURCE))
        edge = {
            item: value
            for item, _, value in _shape_records("edge", list(shape.Edges()))
        }[BLADE_EDGE_HANDLE]
        self.assertAlmostEqual(edge.Length(), 381.0, places=3)
        owner = next(
            solid
            for solid in shape.Solids()
            if any(item.wrapped.IsSame(edge.wrapped) for item in solid.Edges())
        )

        with self.assertRaises(Exception):
            owner.fillet(BLADE_RADIUS_MM, [edge])

    def test_the_bounded_band_fillets_the_edge_and_reports_both_radii(self) -> None:
        shape = _imported(str(BLADE_SOURCE))

        outcome = _execute_fillet(
            shape,
            _fillet_step(BLADE_EDGE_HANDLE, BLADE_RADIUS_MM, "exact"),
        )

        self.assertNotIsInstance(outcome, ExecutionRefusal)
        assert not isinstance(outcome, ExecutionRefusal)
        _, evidence = outcome
        applied = evidence.applied_parameters
        self.assertEqual(applied["requested_radius_mm"], BLADE_RADIUS_MM)
        self.assertNotEqual(applied["applied_radius_mm"], BLADE_RADIUS_MM)
        self.assertEqual(applied["radius_mm"], applied["applied_radius_mm"])
        deviation = applied["radius_relative_deviation"]
        assert isinstance(deviation, float)
        self.assertGreater(deviation, 0.0)
        self.assertLessEqual(deviation, _EXACT_FILLET_RELATIVE_BAND)
        self.assertIs(applied["radius_within_relative_band"], True)
        self.assertTrue(evidence.repair_applied)
        self.assertTrue(evidence.complete)
        self.assertEqual(evidence.applied_target_handles, (BLADE_EDGE_HANDLE,))
        # The refused exact attempt is still evidence.
        self.assertEqual(
            evidence.kernel_attempts[0].parameters["radius_mm"], BLADE_RADIUS_MM
        )
        self.assertFalse(evidence.kernel_attempts[0].passed)
        self.assertTrue(evidence.kernel_attempts[-1].passed)

    def test_the_result_reproduces_the_ground_truth_volume(self) -> None:
        if not BLADE_GROUND_TRUTH.is_file():
            self.skipTest(f"missing ground truth {BLADE_GROUND_TRUTH}")
        shape = _imported(str(BLADE_SOURCE))

        outcome = _execute_fillet(
            shape,
            _fillet_step(BLADE_EDGE_HANDLE, BLADE_RADIUS_MM, "exact"),
        )

        assert not isinstance(outcome, ExecutionRefusal)
        edited, _ = outcome
        candidate = max(edited.Solids(), key=lambda item: item.Volume())
        reference = max(
            _imported(str(BLADE_GROUND_TRUTH)).Solids(),
            key=lambda item: item.Volume(),
        )
        error = abs(candidate.Volume() - reference.Volume()) / reference.Volume()
        self.assertLess(error, 1.0e-4, f"relative volume error {error:.8%}")


class NonExactPolicyUnchangedTest(unittest.TestCase):
    """The permissive 1 % ladder still belongs to the permissive policy only."""

    def test_the_legacy_ladder_is_ten_times_wider_than_the_exact_band(self) -> None:
        legacy_band = 1.0 - _FILLET_REPAIR_FACTORS[-1]
        self.assertAlmostEqual(legacy_band, 0.01, places=12)
        self.assertGreater(legacy_band, _EXACT_FILLET_RELATIVE_BAND)

    def test_each_policy_publishes_the_band_that_governed_it(self) -> None:
        root = _box(10.0, 20.0, 30.0)
        handle = _vertical_edge_handle(root)
        expected = {
            "fail": 1.0 - _FILLET_REPAIR_FACTORS[-1],
            "exact": _EXACT_FILLET_RELATIVE_BAND,
            "record_partial": _EXACT_FILLET_RELATIVE_BAND,
        }
        for policy, band in expected.items():
            with self.subTest(policy=policy):
                outcome = _execute_fillet(root, _fillet_step(handle, 2.0, policy))

                assert not isinstance(outcome, ExecutionRefusal)
                _, evidence = outcome
                applied = evidence.applied_parameters
                self.assertAlmostEqual(
                    float(str(applied["radius_relative_band"])), band, places=12
                )
                # A feasible request is applied exactly, under every policy.
                self.assertEqual(applied["applied_radius_mm"], 2.0)
                self.assertEqual(applied["radius_relative_deviation"], 0.0)
                self.assertFalse(evidence.repair_applied)
                self.assertEqual(len(evidence.kernel_attempts), 1)


if __name__ == "__main__":
    unittest.main()
