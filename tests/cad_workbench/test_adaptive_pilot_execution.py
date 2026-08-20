from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cadquery as cq
import pandas as pd

from scripts.run_adaptive_pilot import (
    PaidExecutionAuthorization,
    PilotCase,
    RunProfile,
    execute_pilot,
    run_pair,
)
from src.cad_workbench.contracts import WorkbenchFailure


PROTOCOL_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs/evaluations/adaptive-harness-pilot-protocol.json"
)


class FakeHarnessRunner:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def __call__(self, command, **_kwargs):
        argv = [str(item) for item in command]
        self.commands.append(argv)
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.01)
        try:
            return self._complete(argv)
        finally:
            with self.lock:
                self.active -= 1

    def _complete(self, argv: list[str]):
        if "src.scripts_benchmark_inference.run_harness" in argv:
            output_root = Path(argv[argv.index("--output_dir") + 1])
            packet = output_root / "published" / "packet"
            packet.mkdir(parents=True)
            step = packet / "tmp.step"
            cq.exporters.export(cq.Workplane("XY").box(1, 2, 3), str(step))
            (packet / "settings.json").write_text(
                json.dumps(
                    {
                        "edit_request_id": "request-1",
                        "failed_run": False,
                        "filename": str(step),
                        "token_counts": {
                            "input_tokens": 100,
                            "output_tokens": 20,
                            "total_tokens": 120,
                            "cost_estimate": 0.0011,
                        },
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(argv, 0, "baseline stdout", "")

        case_root = Path(argv[argv.index("--case-root") + 1])
        output_root = case_root / "final"
        case_root.mkdir(parents=True)
        packet = output_root / "adaptive" / "packet"
        packet.mkdir(parents=True)
        step = packet / "tmp.step"
        cq.exporters.export(cq.Workplane("XY").box(1, 2, 3), str(step))
        (packet / "settings.json").write_text(
            json.dumps(
                {
                    "edit_request_id": "request-1",
                    "failed_run": False,
                    "filename": str(step),
                }
            ),
            encoding="utf-8",
        )
        (packet / "workbench.json").write_text(
            json.dumps({"validation": {"is_valid": True}}), encoding="utf-8"
        )
        payload = {
            "ok": True,
            "result": {
                "success": True,
                "stop_reason": "finalized",
                "submission_compatible": True,
                "estimated_cost_usd": 0.0022,
                "trial_count": 2,
                "render_count": 4,
                "stage_usage": {"solver": {"input_tokens": 200}},
                "final_paths": {
                    "settings": str(packet / "settings.json"),
                    "step": str(step),
                },
            },
            "error": None,
        }
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")


class AdaptivePilotExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "breps").mkdir(parents=True)
        cq.exporters.export(
            cq.Workplane("XY").box(2, 3, 4),
            str(self.dataset / "breps" / "start.step"),
        )
        self.parquet = self.root / "tasks.parquet"
        pd.DataFrame(
            [
                {
                    "request": "request-1",
                    "request_text": "Add one hole.",
                    "request_type": "edit",
                    "file_name": "start.step",
                    "brep_start_path": [["breps/start.step"]],
                    "views": [],
                    "brep_end_path": "TARGET_SENTINEL",
                    "human_edit": "TARGET_SENTINEL",
                }
            ]
        ).to_parquet(self.parquet, index=False)
        self.baseline = RunProfile(
            label="published_autodesk",
            harness="src.scripts_benchmark_inference.run_harness",
            semantic_policy="published_neuralcad_edit",
            model="gpt-5.6-sol",
            reasoning_effort="high",
            run_mode="strict",
            max_estimated_cost_usd=5.0,
        )
        self.adaptive = RunProfile(
            label="adaptive_workbench",
            harness="src.cad_workbench.openai_cli",
            semantic_policy="decision-obligations-v1",
            model="gpt-5.6-sol",
            reasoning_effort="high",
            run_mode="strict",
            max_estimated_cost_usd=5.0,
        )
        self.case = PilotCase(
            request_id="request-1",
            parquet_path=self.parquet,
            dataset_root=self.dataset,
            artifact_root=self.root / "artifacts",
        )
        self.authorization = PaidExecutionAuthorization(
            protocol_id="adaptive-harness-paired-pilot-v1",
        )

    def test_run_pair_uses_original_and_adaptive_entrypoints_and_freezes_artifacts(
        self,
    ) -> None:
        runner = FakeHarnessRunner()

        result = run_pair(
            self.case,
            self.baseline,
            self.adaptive,
            authorization=self.authorization,
            process_runner=runner,
        )

        self.assertEqual(result.request_id, "request-1")
        self.assertTrue(result.baseline["structural_validity"])
        self.assertTrue(result.adaptive["packet_ingestible"])
        self.assertEqual(result.adaptive["completion_status"], "finalized")
        self.assertEqual(result.baseline["estimated_cost_usd"], 0.0011)
        self.assertEqual(result.adaptive["candidate_trial_count"], 2)
        self.assertIsNone(result.baseline["false_finalization"])
        self.assertEqual(result.adaptive["offline_metric_paths"], [])
        for outcome in (result.baseline, result.adaptive):
            manifest = Path(str(outcome["frozen_artifact_manifest_path"]))
            self.assertTrue(manifest.is_file())
            frozen = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertGreater(frozen["artifact_count"], 0)
            self.assertTrue(
                all(len(item["sha256"]) == 64 for item in frozen["artifacts"])
            )
        self.assertEqual(len(runner.commands), 2)
        self.assertTrue(
            all(
                command[2] == str(Path(sys.executable).absolute())
                for command in runner.commands
            )
        )
        self.assertIn("src.scripts_benchmark_inference.run_harness", runner.commands[0])
        self.assertIn("src.cad_workbench.openai_cli", runner.commands[1])
        self.assertNotIn("--output-root", runner.commands[1])
        baseline_input = pd.read_parquet(
            self.root
            / "artifacts/request-1/published_autodesk/request.parquet"
        )
        self.assertNotIn("brep_end_path", baseline_input.columns)
        self.assertNotIn("human_edit", baseline_input.columns)
        self.assertNotIn("TARGET_SENTINEL", json.dumps(result.to_data()))

    def test_paid_execution_requires_runtime_authorization_matching_profiles(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "paid_execution_not_authorized"):
            run_pair(
                self.case,
                self.baseline,
                self.adaptive,
                authorization=None,
                process_runner=FakeHarnessRunner(),
            )

        wrong = PaidExecutionAuthorization(
            protocol_id="different-protocol",
        )
        with self.assertRaisesRegex(WorkbenchFailure, "authorization_mismatch"):
            run_pair(
                self.case,
                self.baseline,
                self.adaptive,
                authorization=wrong,
                process_runner=FakeHarnessRunner(),
            )

    def test_execute_pilot_rejects_committed_protocol_as_authorization(self) -> None:
        protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))

        with self.assertRaisesRegex(WorkbenchFailure, "paid_execution_not_authorized"):
            execute_pilot(
                protocol,
                parquet_path=self.parquet,
                dataset_root=self.dataset,
                artifact_root=self.root / "pilot",
                authorization=None,
                process_runner=FakeHarnessRunner(),
            )

    def test_execute_pilot_runs_selected_pairs_with_four_profile_workers(self) -> None:
        protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        selected = protocol["inference_configuration"]["request_ids"][:2]
        runner = FakeHarnessRunner()
        rows = pd.read_parquet(self.parquet).to_dict("records")
        for request_id in selected:
            rows.append({**rows[0], "request": request_id})
        pd.DataFrame(rows).to_parquet(self.parquet, index=False)

        results = execute_pilot(
            protocol,
            parquet_path=self.parquet,
            dataset_root=self.dataset,
            artifact_root=self.root / "parallel-pilot",
            authorization=self.authorization,
            process_runner=runner,
            request_ids=selected,
            max_workers=4,
        )

        self.assertEqual([result.request_id for result in results], selected)
        self.assertEqual(len(runner.commands), 4)
        self.assertEqual(runner.max_active, 4)


if __name__ == "__main__":
    unittest.main()
