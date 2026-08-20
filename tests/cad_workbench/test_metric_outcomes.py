from __future__ import annotations

import unittest

from src.cad_workbench.metric_outcomes import MetricOutcome, MetricStatus


class MetricOutcomeTests(unittest.TestCase):
    def test_computed_zero_is_not_a_failure_zero(self) -> None:
        outcome = MetricOutcome.computed(0.0, config={"resolution": 512})
        self.assertEqual(outcome.status, MetricStatus.COMPUTED)
        self.assertEqual(outcome.raw_value, 0.0)
        self.assertEqual(outcome.reported_value, 0.0)

    def test_only_official_case_failures_report_synthetic_zero(self) -> None:
        failed = MetricOutcome.official_zero(
            MetricStatus.FAILED_CASE_ZERO,
            failure={"code": "failed_case"},
            config={},
        )
        missing = MetricOutcome.official_zero(
            MetricStatus.NO_CANDIDATE_ZERO,
            failure={"code": "no_candidate"},
            config={},
        )
        evaluator = MetricOutcome.unavailable(
            MetricStatus.EVALUATOR_ERROR,
            failure={"code": "exception"},
            config={},
        )
        capped = MetricOutcome.unavailable(
            MetricStatus.UNCOMPUTED_GRID_CAP,
            failure={"required_voxels": 300},
            config={"max_grid_voxels": 200},
        )
        cancelled = MetricOutcome.unavailable(
            MetricStatus.CANCELLED,
            failure={"code": "cancelled"},
            config={},
        )
        self.assertEqual(failed.reported_value, 0.0)
        self.assertEqual(missing.reported_value, 0.0)
        self.assertIsNone(evaluator.reported_value)
        self.assertIsNone(capped.reported_value)
        self.assertIsNone(cancelled.reported_value)


if __name__ == "__main__":
    unittest.main()
