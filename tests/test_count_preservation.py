"""The count-preservation invariant and the intent gate that keeps it silent."""

from __future__ import annotations

import unittest

from src.harnesses.neuralcad.count_preservation import (
    COUNT_MISMATCH_CODE,
    count_change_intent,
    count_preservation_issues_for_families,
)
from src.harnesses.neuralcad.models import PeriodicFamily, PeriodicKind

SHAPE_ONLY_REQUEST = (
    "Please convert the round edges of the gear into straight spur gear teeth."
)

COUNT_CHANGING_REQUESTS = (
    "Add third rotor blade to the part.",
    "Bearing plus seven radial copies around the hub.",
    "Add bigger amount of cylindrical holes into the red platforms to decrease "
    "their weights. Amount of patterns can be chosen by editor.",
    "Change the three point mounting into a four point mounting.",
    "Remove all the fillets from the part.",
    "Insert screws to both holes to be able to fix tool on the table.",
)


def _ring(
    *,
    order: int,
    ring: float = 54.698,
    axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    radius: float = 8.827,
    kind: PeriodicKind = "rotational",
) -> PeriodicFamily:
    return PeriodicFamily(
        family_id="PF01",
        kind=kind,
        order=order,
        member_handles=tuple(f"edge:{index:04d}" for index in range(order * 2)),
        member_radius_mm=radius,
        axis_direction_xyz=axis,
        axis_point_xyz_mm=(0.0, 0.0, 0.0),
        reference_direction_xyz=(1.0, 0.0, 0.0),
        ring_radius_mm=ring,
        pitch_deg=360.0 / order,
        phase_deg=0.0,
        regularity=1.0,
    )


class IntentGateTests(unittest.TestCase):
    def test_a_pure_shape_request_leaves_the_predicate_active(self) -> None:
        self.assertFalse(count_change_intent(SHAPE_ONLY_REQUEST))

    def test_every_count_changing_request_stands_the_predicate_down(self) -> None:
        for instruction in COUNT_CHANGING_REQUESTS:
            with self.subTest(instruction=instruction):
                self.assertTrue(count_change_intent(instruction))

    def test_a_bare_numeral_stands_the_predicate_down(self) -> None:
        self.assertTrue(count_change_intent("Chamfer the rim by 1 mm."))

    def test_delegating_the_choice_stands_the_predicate_down(self) -> None:
        self.assertTrue(count_change_intent("The editor may choose the layout."))


class PredicateTests(unittest.TestCase):
    def test_a_changed_order_is_rejected(self) -> None:
        issues = count_preservation_issues_for_families(
            (_ring(order=27),), (_ring(order=32),), SHAPE_ONLY_REQUEST
        )
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].code, COUNT_MISMATCH_CODE)
        self.assertIn("27", issues[0].message)
        self.assertIn("32", issues[0].message)

    def test_a_preserved_order_is_accepted(self) -> None:
        self.assertEqual(
            count_preservation_issues_for_families(
                (_ring(order=27),), (_ring(order=27),), SHAPE_ONLY_REQUEST
            ),
            (),
        )

    def test_the_gate_suppresses_a_real_mismatch(self) -> None:
        """The count-changing requests are exactly the ones that must survive."""

        for instruction in COUNT_CHANGING_REQUESTS:
            with self.subTest(instruction=instruction):
                self.assertEqual(
                    count_preservation_issues_for_families(
                        (_ring(order=2 * 1 + 0),), (_ring(order=3),), instruction
                    ),
                    (),
                )

    def test_a_candidate_without_any_pattern_is_not_rejected(self) -> None:
        """A detector that cannot see the teeth has not proved they changed."""

        self.assertEqual(
            count_preservation_issues_for_families(
                (_ring(order=27),), (), SHAPE_ONLY_REQUEST
            ),
            (),
        )

    def test_a_source_without_a_pattern_never_rejects(self) -> None:
        self.assertEqual(
            count_preservation_issues_for_families(
                (), (_ring(order=32),), SHAPE_ONLY_REQUEST
            ),
            (),
        )

    def test_a_candidate_ring_on_another_axis_is_not_the_same_family(self) -> None:
        self.assertEqual(
            count_preservation_issues_for_families(
                (_ring(order=27, axis=(0.0, 1.0, 0.0)),),
                (_ring(order=32, axis=(1.0, 0.0, 0.0)),),
                SHAPE_ONLY_REQUEST,
            ),
            (),
        )

    def test_a_candidate_ring_at_a_distant_radius_is_not_the_same_family(self) -> None:
        self.assertEqual(
            count_preservation_issues_for_families(
                (_ring(order=27, ring=54.698),),
                (_ring(order=32, ring=8.0),),
                SHAPE_ONLY_REQUEST,
            ),
            (),
        )

    def test_a_modestly_moved_ring_is_still_the_same_family(self) -> None:
        issues = count_preservation_issues_for_families(
            (_ring(order=27, ring=54.698),),
            (_ring(order=32, ring=53.8),),
            SHAPE_ONLY_REQUEST,
        )
        self.assertEqual(len(issues), 1)

    def test_linear_families_are_out_of_scope(self) -> None:
        self.assertEqual(
            count_preservation_issues_for_families(
                (_ring(order=4, kind="linear"),),
                (_ring(order=6, kind="linear"),),
                SHAPE_ONLY_REQUEST,
            ),
            (),
        )


if __name__ == "__main__":
    unittest.main()
