from __future__ import annotations

import unittest

from src.utils.evals_diff import _grid_exceeds_cap


class EvalsDiffConfigurationTests(unittest.TestCase):
    def test_none_disables_grid_cap_without_changing_finite_cap_behavior(self) -> None:
        dimensions = (100, 100, 100)

        self.assertFalse(_grid_exceeds_cap(dimensions, None))
        self.assertTrue(_grid_exceeds_cap(dimensions, 999_999))
        self.assertFalse(_grid_exceeds_cap(dimensions, 1_000_000))


if __name__ == "__main__":
    unittest.main()
