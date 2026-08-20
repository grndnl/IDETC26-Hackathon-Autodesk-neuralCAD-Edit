from __future__ import annotations

import unittest

from src.cad_workbench.robust_features import isolate_compatible_subset


class RobustFeatureTests(unittest.TestCase):
    def test_full_compatible_set_uses_one_attempt(self) -> None:
        result = isolate_compatible_subset(
            [0, 1, 2], lambda values: tuple(values), max_attempts=8
        )
        self.assertEqual(result.shape, (0, 1, 2))
        self.assertEqual(result.applied_edge_indices, (0, 1, 2))
        self.assertEqual(result.rejected_edge_indices, ())
        self.assertEqual(result.attempt_count, 1)
        self.assertTrue(result.maximality_verified)
        self.assertEqual(result.attempted_subsets, ((0, 1, 2),))

    def test_conflicting_edge_is_isolated_deterministically(self) -> None:
        def apply(values):
            if 1 in values and 2 in values:
                raise RuntimeError("OCC command not done")
            return tuple(values)

        result = isolate_compatible_subset([0, 1, 2, 3], apply, max_attempts=8)

        self.assertEqual(result.shape, (0, 1, 3))
        self.assertEqual(result.applied_edge_indices, (0, 1, 3))
        self.assertEqual(result.rejected_edge_indices, (2,))
        self.assertGreaterEqual(len(result.failures), 2)
        self.assertLessEqual(result.attempt_count, 8)
        self.assertTrue(result.maximality_verified)

    def test_stable_key_makes_selection_independent_of_input_order(self) -> None:
        def apply(values):
            if "b" in values and "c" in values:
                raise RuntimeError("incompatible pair")
            return tuple(values)

        first = isolate_compatible_subset(
            ["a", "b", "c", "d"],
            apply,
            stable_key=lambda value: value,
            max_attempts=12,
        )
        second = isolate_compatible_subset(
            ["d", "c", "b", "a"],
            apply,
            stable_key=lambda value: value,
            max_attempts=12,
        )

        self.assertEqual(first.shape, ("a", "b", "d"))
        self.assertEqual(second.shape, first.shape)
        self.assertEqual(first.edge_signatures, ("a", "b", "c", "d"))
        self.assertEqual(second.edge_signatures, first.edge_signatures)
        self.assertTrue(first.maximality_verified)
        self.assertTrue(second.maximality_verified)

    def test_budget_exhaustion_does_not_claim_maximality(self) -> None:
        def apply(values):
            if len(values) > 1:
                raise RuntimeError("only singleton subsets work")
            return tuple(values)

        result = isolate_compatible_subset(
            ["a", "b", "c"],
            apply,
            stable_key=lambda value: value,
            max_attempts=3,
        )

        self.assertFalse(result.maximality_verified)
        self.assertEqual(result.attempt_count, 3)
        self.assertEqual(result.shape, ("a",))

    def test_no_working_edge_raises_bounded_failure(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no compatible edge subset"):
            isolate_compatible_subset(
                [0, 1],
                lambda _values: (_ for _ in ()).throw(RuntimeError("bad edge")),
                max_attempts=3,
            )


if __name__ == "__main__":
    unittest.main()
