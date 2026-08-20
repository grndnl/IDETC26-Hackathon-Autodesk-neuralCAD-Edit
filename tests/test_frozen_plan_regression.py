"""Discovery contract for the zero-model frozen-plan regression suite."""

from __future__ import annotations

import unittest
from dataclasses import replace

from pydantic import ValidationError

from experiments.frozen_plan_regression.replay import (
    CONTRACT_FIXTURE_DIR,
    MEASURED_BASELINES,
    REPO_ROOT,
    _trace_reference,
    apply_measured_baseline,
    discover_contract_fixtures,
    discover_frozen_plans,
)
from experiments.frozen_plan_regression.verify_frozen_plans import regression_failures
from src.harnesses.neuralcad.models import EditContract
from src.harnesses.neuralcad.plan_normalization import normalize_contract


class FrozenPlanRegressionTests(unittest.TestCase):
    def test_public48_contract_fixtures_reject_before_and_parse_after(self) -> None:
        fixtures = discover_contract_fixtures()

        self.assertEqual(CONTRACT_FIXTURE_DIR.name, "contract_v1")
        self.assertEqual(
            [fixture["fixture_id"] for fixture in fixtures],
            ["public48_01", "public48_02", "public48_03", "public48_07", "public48_08"],
        )
        for fixture in fixtures:
            with self.subTest(fixture=fixture["fixture_id"]):
                contract = fixture["contract"]
                self.assertIsInstance(contract, dict)
                with self.assertRaisesRegex(
                    ValidationError,
                    str(fixture["expected_before_error"]),
                ):
                    EditContract.model_validate(contract)

                normalized = normalize_contract(contract)

                self.assertEqual(
                    [item.rule for item in normalized.normalizations],
                    fixture["expected_rules"],
                )
                self.assertEqual(
                    normalized.contract["route"],
                    fixture["expected_route"],
                )
                EditContract.model_validate(normalized.contract)

    def test_trace_reference_supports_repo_and_external_output_roots(self) -> None:
        inside = REPO_ROOT / "experiments/frozen_plan_regression/artifacts/example"
        outside = REPO_ROOT.parent / "external-frozen-replay"

        self.assertEqual(
            _trace_reference(inside),
            "experiments/frozen_plan_regression/artifacts/example",
        )
        self.assertEqual(_trace_reference(outside), str(outside.resolve()))

    def test_discovery_finds_original_tracked_planner_responses(self) -> None:
        entries = discover_frozen_plans()
        raw_paths = {entry.raw_path for entry in entries}

        required = {
            "experiments/openai_loop/artifacts/terra_terra_v3/runs/central-part-covers/attempt_01_raw.json",
            "experiments/openai_loop/artifacts/terra_terra_v3/runs/platform-hole-pattern/attempt_01_raw.json",
            "experiments/openai_loop/artifacts/terra_terra_v3/runs/spanner-slot-depth/attempt_01_raw.json",
            "experiments/compact_variants/artifacts/live_terra_v1/runs/button-pair/attempt_02_raw.json",
            "experiments/compact_variants/artifacts/live_terra_v1/runs/lever-extension/attempt_01_raw.json",
            "experiments/closed_loop/artifacts/run_v1/runs/all-edge-rounds/attempt_01_raw.json",
            "experiments/closed_loop/artifacts/run_v1/runs/wheel-slot-fillet/attempt_01_raw.json",
        }
        self.assertTrue(required.issubset(raw_paths))
        self.assertTrue(
            any("/operation_breadth/artifacts/" in path for path in raw_paths)
        )
        self.assertTrue(
            any("milestone11a_offline_replay" in path for path in raw_paths)
        )
        self.assertEqual(len(entries), 137)
        self.assertEqual(len(raw_paths), len(entries))
        self.assertTrue(
            all(entry.task_path.endswith("/task.json") for entry in entries)
        )
        by_id = {entry.entry_id: entry for entry in entries}
        bracket_rib = by_id[
            "operation_breadth/batch_b_plan_draft_v2/bracket-rib/attempt_02"
        ]
        self.assertEqual(bracket_rib.historical_terminal_status, "failed")
        self.assertEqual(bracket_rib.historical_failure_stage, "verification")
        self.assertFalse(bracket_rib.must_reach_executed)
        button = by_id["compact_variants/live_terra_v1/button-pair/attempt_02"]
        self.assertEqual(button.historical_terminal_status, "failed")
        self.assertEqual(button.historical_failure_stage, "verification")
        self.assertTrue(button.must_reach_executed)

    def test_measured_baselines_preserve_the_five_phase_three_seeds(self) -> None:
        by_suffix = {
            key.rsplit("/", 2)[-2]: value for key, value in MEASURED_BASELINES.items()
        }
        self.assertEqual(
            by_suffix["central-part-covers"],
            {"status": "executed", "diff_f1": 0.998739},
        )
        self.assertEqual(
            by_suffix["platform-hole-pattern"],
            {"status": "executed", "diff_f1": 0.160654},
        )
        self.assertEqual(
            by_suffix["spanner-slot-depth"],
            {"status": "executed", "diff_f1": 0.982036},
        )
        self.assertEqual(
            by_suffix["button-pair"],
            {"status": "executed", "diff_f1": 0.037975},
        )
        self.assertEqual(
            by_suffix["lever-extension"],
            {"status": "failed", "failure_stage": "schema", "diff_f1": None},
        )

    def test_measured_replay_baseline_controls_the_executed_gate(self) -> None:
        template = discover_frozen_plans()[0]
        retired = replace(
            template,
            entry_id="suite/retired/attempt_01",
            historical_terminal_status="executed",
            historical_failure_stage=None,
            expected_terminal_status="executed",
            must_reach_executed=True,
        )
        recovered = replace(
            template,
            entry_id="compact_variants/live_terra_v1/lever-extension/attempt_01",
            historical_terminal_status="executed",
            historical_failure_stage=None,
            expected_terminal_status="executed",
            must_reach_executed=True,
        )
        replay = {
            "rows": [
                {
                    "entry_id": retired.entry_id,
                    "status": "failed",
                    "failure_stage": "execution",
                    "normalization_rules": [],
                },
                {
                    "entry_id": recovered.entry_id,
                    "status": "executed",
                    "failure_stage": None,
                    "normalization_rules": ["route_from_fields"],
                },
            ]
        }

        retired_result, recovered_result = apply_measured_baseline(
            (retired, recovered),
            replay,
        )

        self.assertEqual(retired_result.measured_baseline_status, "failed")
        self.assertEqual(retired_result.expected_terminal_status, "failed")
        self.assertFalse(retired_result.must_reach_executed)
        self.assertEqual(recovered_result.measured_baseline_status, "failed")
        self.assertEqual(recovered_result.measured_baseline_failure_stage, "schema")
        self.assertEqual(recovered_result.expected_terminal_status, "executed")
        self.assertTrue(recovered_result.must_reach_executed)

    def test_verifier_fails_only_executed_downgrades_and_lever_evidence(self) -> None:
        manifest = {
            "entries": [
                {
                    "entry_id": "suite/stable/attempt_01",
                    "must_reach_executed": True,
                    "raw_path": "stable.json",
                    "raw_sha256": "a" * 64,
                    "task_path": "stable-task.json",
                    "task_sha256": "b" * 64,
                },
                {
                    "entry_id": "compact_variants/live_terra_v1/lever-extension/attempt_01",
                    "must_reach_executed": True,
                    "raw_path": "lever.json",
                    "raw_sha256": "c" * 64,
                    "task_path": "lever-task.json",
                    "task_sha256": "d" * 64,
                },
                {
                    "entry_id": "suite/historical-failure/attempt_01",
                    "must_reach_executed": False,
                    "raw_path": "failed.json",
                    "raw_sha256": "e" * 64,
                    "task_path": "failed-task.json",
                    "task_sha256": "f" * 64,
                },
            ]
        }
        rows = {
            "rows": [
                {
                    "entry_id": "suite/stable/attempt_01",
                    "status": "failed",
                    "failure_stage": "execution",
                    "normalization_rules": [],
                },
                {
                    "entry_id": "compact_variants/live_terra_v1/lever-extension/attempt_01",
                    "status": "executed",
                    "failure_stage": None,
                    "normalization_rules": [],
                },
                {
                    "entry_id": "suite/historical-failure/attempt_01",
                    "status": "failed",
                    "failure_stage": "schema",
                    "normalization_rules": [],
                },
            ]
        }

        failures = regression_failures(manifest, rows, check_discovery=False)

        self.assertEqual(len(failures), 2)
        self.assertTrue(any("suite/stable" in failure for failure in failures))
        self.assertTrue(any("route_from_fields" in failure for failure in failures))


if __name__ == "__main__":
    unittest.main()
