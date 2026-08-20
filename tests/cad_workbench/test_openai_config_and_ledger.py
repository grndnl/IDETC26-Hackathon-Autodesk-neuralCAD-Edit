from __future__ import annotations

import json
import re
import tempfile
import unittest
import uuid
from dataclasses import FrozenInstanceError
from pathlib import Path

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.openai_config import (
    ARCHITECTURE_PROFILES,
    OpenAIOrchestratorConfig,
    PriceSchedule,
    UsageTotals,
)
from src.cad_workbench.run_ledger import (
    RunLedger,
    capture_code_provenance,
    redact_secrets,
)


class OpenAIConfigTests(unittest.TestCase):
    def test_default_live_profile_is_the_canonical_score_first_config(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case()

        self.assertEqual(config.run_mode, "strict")

        self.assertEqual(
            config.to_data(),
            {
                "architecture_profile": "late_commitment_portfolio_v2",
                "model": "gpt-5.6-sol",
                "reasoning_effort": "high",
                "reasoning_summary": "auto",
                "run_mode": "strict",
                "critic_enabled": True,
                "interpretation_scout_enabled": False,
                "phase_checkpoints_enabled": False,
                "scout_reasoning_effort": "high",
                "scout_max_output_tokens": 16384,
                "scout_correction_limit": 3,
                "scout_views": ["toprightiso", "front", "top"],
                "critic_reasoning_effort": "high",
                "critic_max_output_tokens": 16384,
                "critic_correction_limit": 2,
                "final_critic_input_token_allowance": 32768,
                "compact_critic_input_token_floor": 2048,
                "recovery_max_output_tokens": 4096,
                "max_model_turns": None,
                "max_candidate_trials": 64,
                "max_interactive_renders": None,
                "max_wall_time_seconds": None,
                "max_estimated_cost_usd": 10.0,
                "max_output_tokens_per_turn": 16384,
                "max_tool_output_chars": 65536,
                "api_timeout_seconds": 300.0,
                "api_max_retries": 2,
                "worker_timeout_seconds": 120.0,
                "store": True,
                "parallel_tool_calls": False,
                "portfolio_expansion_enabled": False,
                "portfolio_candidate_limit": 2,
                "portfolio_expansion_limit": 1,
                "portfolio_repair_limit": 3,
                "review_protocol_retry_limit": 1,
                "prices": {
                    "input_per_million": 5.0,
                    "cached_input_per_million": 0.5,
                    "output_per_million": 30.0,
                    "effective_date": "2026-08-15",
                },
            },
        )
        self.assertNotIn("critic_views", config.to_data())
        with self.assertRaises(FrozenInstanceError):
            config.model = "other"  # type: ignore[misc]

    def test_minimal_adaptive_profile_disables_the_dedicated_scout(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive"
        )

        self.assertEqual(
            ARCHITECTURE_PROFILES,
            ("legacy", "minimal_adaptive", "late_commitment_portfolio_v2"),
        )
        self.assertEqual(config.architecture_profile, "minimal_adaptive")
        self.assertFalse(config.interpretation_scout_enabled)
        self.assertEqual(
            OpenAIOrchestratorConfig.from_data(config.to_data()), config
        )

    def test_legacy_config_without_architecture_profile_remains_readable(self) -> None:
        data = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="legacy"
        ).to_data()
        data.pop("architecture_profile")

        restored = OpenAIOrchestratorConfig.from_data(data)

        self.assertEqual(restored.architecture_profile, "legacy")

    def test_minimal_adaptive_profile_rejects_a_dedicated_scout(self) -> None:
        with self.assertRaisesRegex(ValueError, "interpretation_scout_enabled"):
            OpenAIOrchestratorConfig(
                architecture_profile="minimal_adaptive",
                interpretation_scout_enabled=True,
            )

    def test_live_profile_selects_sol_with_matching_prices(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(model="gpt-5.6-sol")

        self.assertEqual(config.model, "gpt-5.6-sol")
        self.assertEqual(config.reasoning_effort, "high")
        self.assertEqual(config.max_estimated_cost_usd, 10.0)
        self.assertIsNone(config.max_model_turns)
        self.assertEqual(config.max_candidate_trials, 64)
        self.assertIsNone(config.max_interactive_renders)
        self.assertIsNone(config.max_wall_time_seconds)
        self.assertEqual(config.prices, PriceSchedule.sol_2026_08_15())

    def test_minimal_live_profile_bounds_local_trials_without_two_attempt_cap(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            model="gpt-5.6-sol", architecture_profile="minimal_adaptive"
        )

        self.assertEqual(config.max_candidate_trials, 64)

    def test_late_commitment_profile_uses_independent_portfolio_budgets(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            model="gpt-5.6-sol",
            architecture_profile="late_commitment_portfolio_v2",
        )

        self.assertFalse(config.interpretation_scout_enabled)
        self.assertEqual(config.max_candidate_trials, 64)
        self.assertEqual(config.portfolio_candidate_limit, 2)
        self.assertEqual(config.portfolio_expansion_limit, 1)
        self.assertEqual(config.portfolio_repair_limit, 3)
        self.assertEqual(config.review_protocol_retry_limit, 1)
        self.assertFalse(config.portfolio_expansion_enabled)
        self.assertEqual(OpenAIOrchestratorConfig.from_data(config.to_data()), config)

    def test_portfolio_limits_are_strictly_typed_and_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "portfolio_candidate_limit"):
            OpenAIOrchestratorConfig(portfolio_candidate_limit=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "portfolio_repair_limit"):
            OpenAIOrchestratorConfig(portfolio_repair_limit=0)

    def test_live_profile_rejects_an_unpriced_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported OpenAI model profile"):
            OpenAIOrchestratorConfig.live_one_case(model="unpriced-model")

    def test_config_rejects_nonpositive_limits(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_model_turns"):
            OpenAIOrchestratorConfig(max_model_turns=0)
        with self.assertRaisesRegex(ValueError, "worker_timeout_seconds"):
            OpenAIOrchestratorConfig(worker_timeout_seconds=0)
        with self.assertRaisesRegex(ValueError, "scout_correction_limit"):
            OpenAIOrchestratorConfig(scout_correction_limit=0)
        with self.assertRaisesRegex(ValueError, "critic_correction_limit"):
            OpenAIOrchestratorConfig(critic_correction_limit=0)
        with self.assertRaisesRegex(
            ValueError, "final_critic_input_token_allowance"
        ):
            OpenAIOrchestratorConfig(final_critic_input_token_allowance=0)

    def test_config_rejects_unknown_run_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "run_mode"):
            OpenAIOrchestratorConfig(run_mode="custom")  # type: ignore[arg-type]

    def test_semantic_run_modes_cannot_disable_the_critic(self) -> None:
        for run_mode in ("strict", "submission"):
            with self.subTest(run_mode=run_mode):
                with self.assertRaisesRegex(ValueError, "critic_enabled"):
                    OpenAIOrchestratorConfig(
                        run_mode=run_mode, critic_enabled=False
                    )

        config = OpenAIOrchestratorConfig(run_mode="off", critic_enabled=False)
        self.assertEqual(config.run_mode, "off")

    def test_legacy_design_intent_flag_upgrades_to_run_mode(self) -> None:
        strict = OpenAIOrchestratorConfig.live_one_case().to_data()
        strict.pop("run_mode")
        strict["design_intent_enabled"] = False

        upgraded = OpenAIOrchestratorConfig.from_data(strict)

        self.assertEqual(upgraded.run_mode, "off")
        self.assertNotIn("design_intent_enabled", upgraded.to_data())

    def test_config_rejects_invalid_scout_controls(self) -> None:
        with self.assertRaisesRegex(ValueError, "interpretation_scout_enabled"):
            OpenAIOrchestratorConfig(interpretation_scout_enabled=1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "scout_max_output_tokens"):
            OpenAIOrchestratorConfig(scout_max_output_tokens=0)
        with self.assertRaisesRegex(ValueError, "scout_views"):
            OpenAIOrchestratorConfig(scout_views=())

    def test_config_rejects_non_boolean_phase_checkpoint_flag(self) -> None:
        with self.assertRaisesRegex(ValueError, "phase_checkpoints_enabled"):
            OpenAIOrchestratorConfig(phase_checkpoints_enabled=1)  # type: ignore[arg-type]

    def test_config_accepts_positive_bounded_run_limits(self) -> None:
        config = OpenAIOrchestratorConfig(
            max_model_turns=3,
            max_candidate_trials=4,
            max_interactive_renders=5,
            max_wall_time_seconds=6.0,
        )

        self.assertEqual(config.max_model_turns, 3)
        self.assertEqual(config.max_candidate_trials, 4)
        self.assertEqual(config.max_interactive_renders, 5)
        self.assertEqual(config.max_wall_time_seconds, 6.0)

    def test_usage_cost_charges_cached_tokens_only_at_cached_rate(self) -> None:
        usage = UsageTotals().add(
            input_tokens=1000,
            cached_input_tokens=800,
            output_tokens=500,
        )

        self.assertEqual(usage.input_tokens, 1000)
        self.assertEqual(usage.cached_input_tokens, 800)
        self.assertEqual(usage.output_tokens, 500)
        self.assertAlmostEqual(
            usage.estimated_cost_usd(PriceSchedule.terra_2026_08_14()),
            0.0082,
        )

    def test_usage_rejects_cached_tokens_above_total_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "cached_input_tokens"):
            UsageTotals().add(
                input_tokens=4,
                cached_input_tokens=5,
                output_tokens=0,
            )


class RunLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "case"
        self.config = OpenAIOrchestratorConfig.live_one_case()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_initialize_writes_an_exact_create_only_manifest(self) -> None:
        RunLedger.initialize(self.root, task_id="request-1", config=self.config)

        manifest = json.loads(
            (self.root / "openai_run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["task_id"], "request-1")
        self.assertEqual(manifest["config"], self.config.to_data())
        self.assertEqual(manifest["config"]["run_mode"], "strict")
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(str(uuid.UUID(manifest["run_id"])), manifest["run_id"])
        code = manifest["code_provenance"]
        self.assertTrue(code["available"], code)
        self.assertRegex(code["git_commit"], r"^[0-9a-f]{40}$")
        self.assertIsInstance(code["git_branch"], str)
        self.assertIsInstance(code["git_dirty"], bool)
        self.assertTrue(Path(code["worktree_root"]).is_dir())
        self.assertEqual(
            set(code["protocol_versions"]),
            {
                "solver_prompt",
                "minimal_adaptive_solver_prompt",
                "late_commitment_solver_prompt",
                "decision_critic_prompt",
                "minimal_candidate_critic_prompt",
                "interpretation_scout_prompt",
                "candidate_critic_prompt",
                "request_contract_schema",
            },
        )
        dependencies = manifest["dependency_provenance"]
        self.assertRegex(dependencies["python"], r"^3\.12\.")
        self.assertTrue(dependencies["cadquery"])
        self.assertTrue(dependencies["ocp"])
        self.assertEqual(
            {path.name for path in (self.root / "transcripts").glob("*.jsonl")},
            {
                "scout.jsonl",
                "solver.jsonl",
                "decision_critic.jsonl",
                "candidate_critic.jsonl",
                "selection_reviewer.jsonl",
                "verification_reviewer.jsonl",
            },
        )

        with self.assertRaisesRegex(WorkbenchFailure, "run_manifest_exists"):
            RunLedger.initialize(self.root, task_id="request-1", config=self.config)

    def test_capture_code_provenance_reports_non_git_directory_explicitly(self) -> None:
        provenance = capture_code_provenance(self.root)

        self.assertFalse(provenance["available"])
        self.assertIsNone(provenance["git_commit"])
        self.assertIsNone(provenance["git_branch"])
        self.assertIsNone(provenance["git_dirty"])
        self.assertEqual(provenance["worktree_root"], str(self.root.resolve()))
        self.assertTrue(provenance["limitations"])
        self.assertFalse(
            any(re.search(r"sk-[A-Za-z0-9_-]+", item) for item in provenance["limitations"])
        )

    def test_append_writes_one_json_object_per_line(self) -> None:
        ledger = RunLedger.initialize(
            self.root, task_id="request-1", config=self.config
        )

        ledger.append({"kind": "request", "turn": 1})
        ledger.append({"kind": "response", "turn": 1})

        lines = (self.root / "openai_events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        self.assertEqual(
            [json.loads(line) for line in lines],
            [
                {"kind": "request", "turn": 1},
                {"kind": "response", "turn": 1},
            ],
        )

    def test_ledger_redacts_secret_shaped_text_recursively(self) -> None:
        ledger = RunLedger.initialize(
            self.root, task_id="request-1", config=self.config
        )

        ledger.append(
            {
                "kind": "api_error",
                "message": "Bearer sk-proj-secretvalue123456",
                "nested": ["sk-admin-anothersecret123"],
            }
        )

        text = (self.root / "openai_events.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("secretvalue", text)
        self.assertNotIn("anothersecret", text)
        self.assertEqual(text.count("[REDACTED_OPENAI_KEY]"), 2)

    def test_agent_usage_records_each_role_as_an_increment(self) -> None:
        ledger = RunLedger.initialize(
            self.root, task_id="request-1", config=self.config
        )

        ledger.record_agent_usage(
            "decision_critic",
            UsageTotals(input_tokens=10, cached_input_tokens=2, output_tokens=3),
        )

        event = json.loads(
            (self.root / "openai_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(event["kind"], "agent_usage")
        self.assertEqual(event["agent_role"], "decision_critic")
        self.assertEqual(
            event["usage_increment"],
            {"input_tokens": 10, "cached_input_tokens": 2, "output_tokens": 3},
        )

        with self.assertRaisesRegex(ValueError, "agent role"):
            ledger.record_agent_usage("unknown", UsageTotals())

    def test_transcript_preserves_chat_but_omits_binary_and_secrets(self) -> None:
        ledger = RunLedger.initialize(
            self.root, task_id="request-1", config=self.config
        )
        ledger.record_api_request(
            "candidate_critic",
            {
                "model": "gpt-test",
                "instructions": "Review sk-proj-secretvalue123456",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Inspect this view."},
                            {
                                "type": "input_image",
                                "image_url": "data:image/png;base64,AAAA",
                            },
                        ],
                    }
                ],
                "tools": [{"name": "critic_python"}],
            },
        )
        ledger.append_transcript(
            "candidate_critic",
            {"kind": "tool_execution", "name": "critic_python", "output": "ok"},
        )

        text = (self.root / "transcripts/candidate_critic.jsonl").read_text(
            encoding="utf-8"
        )
        records = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(records[0]["kind"], "api_request")
        self.assertEqual(records[0]["tool_names"], ["critic_python"])
        self.assertIn("Inspect this view.", text)
        self.assertIn("[OMITTED_DATA_URL]", text)
        self.assertIn("[REDACTED_OPENAI_KEY]", text)
        self.assertNotIn("base64,AAAA", text)
        self.assertEqual(records[1]["kind"], "tool_execution")

    def test_redaction_does_not_mutate_the_input(self) -> None:
        event = {"message": "sk-proj-secretvalue123456"}

        redacted = redact_secrets(event)

        self.assertEqual(event["message"], "sk-proj-secretvalue123456")
        self.assertEqual(redacted["message"], "[REDACTED_OPENAI_KEY]")


if __name__ == "__main__":
    unittest.main()
