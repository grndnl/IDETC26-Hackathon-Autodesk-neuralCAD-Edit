from __future__ import annotations

import unittest

from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from src.cad_workbench.run_budget import (
    PHASE_BUDGET_SHARES,
    estimate_input_tokens,
    estimated_next_request_cost,
    phase_warnings,
)


class RunBudgetTests(unittest.TestCase):
    def test_measured_compact_reserve_is_less_than_legacy_worst_case(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(model="gpt-5.6-sol")

        measured = config.measured_critic_reserve_usd(3_000)

        self.assertLess(measured, config.final_critic_reserve_usd())
        self.assertGreater(measured, 0)

    def test_next_request_estimate_accounts_for_input_and_output(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case()
        output_only = estimated_next_request_cost(
            config.prices,
            input_tokens=0,
            cached_input_tokens=0,
            output_tokens=100,
        )
        full = estimated_next_request_cost(
            config.prices,
            input_tokens=1_000,
            cached_input_tokens=250,
            output_tokens=100,
        )

        self.assertGreater(full, output_only)

    def test_input_estimate_counts_text_and_images(self) -> None:
        text_only = estimate_input_tokens([{"type": "input_text", "text": "x" * 400}])
        with_image = estimate_input_tokens(
            [
                {"type": "input_text", "text": "x" * 400},
                {"type": "input_image", "image_url": "data:image/png;base64,abc"},
            ]
        )

        self.assertGreater(with_image, text_only)

    def test_phase_targets_are_complete_and_only_emit_advisory_warnings(self) -> None:
        self.assertAlmostEqual(sum(PHASE_BUDGET_SHARES.values()), 1.0)
        warnings = phase_warnings({"critic": 2.0}, aggregate_limit_usd=5.0)

        self.assertEqual(warnings[0]["phase"], "critic")
        self.assertEqual(warnings[0]["soft_target_usd"], 1.0)


if __name__ == "__main__":
    unittest.main()
