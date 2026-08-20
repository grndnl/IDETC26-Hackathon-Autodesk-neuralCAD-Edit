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

from scripts.run_adaptive_campaign import (
    CAMPAIGN_ID,
    CampaignAuthorization,
    _run_process_bounded,
    execute_campaign,
    prepare_campaign,
)
from src.cad_workbench.contracts import WorkbenchFailure


class _Runner:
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
            task_path = Path(argv[argv.index("--task-json") + 1])
            case_root = Path(argv[argv.index("--case-root") + 1])
            task = json.loads(task_path.read_text(encoding="utf-8"))
            case_root.mkdir(parents=True)
            (case_root / "runtime_environment.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "display": ":123",
                        "pid": 123,
                        "parent_pid": 1,
                        "xauthority_present": True,
                    }
                ),
                encoding="utf-8",
            )
            (case_root / "manifest.json").write_text(
                json.dumps({"schema_version": 1, "task": task}),
                encoding="utf-8",
            )
            failed = task["task_id"] == "request-2"
            (case_root / "case_state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "task_id": task["task_id"],
                        "state": "FAILED" if failed else "SUCCEEDED",
                        "started_at": 1.0,
                        "ended_at": 2.0,
                        "stop_reason": "model_error" if failed else "finalized",
                        "error": None,
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(
                argv,
                1 if failed else 0,
                json.dumps({"ok": not failed}),
                "",
            )
        finally:
            with self.lock:
                self.active -= 1


class _Metrics:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, case_root, reference_manifest, external_root, output, **kwargs):
        self.calls.append(
            {
                "case_root": str(case_root),
                "reference_manifest": str(reference_manifest),
                "external_root": str(external_root),
                "output": str(output),
                **kwargs,
            }
        )
        state = json.loads(
            (Path(case_root) / "case_state.json").read_text(encoding="utf-8")
        )["state"]
        report = {"status": "scored" if state == "SUCCEEDED" else "failed_zero"}
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(report), encoding="utf-8")
        return report


class AdaptiveCampaignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "breps").mkdir(parents=True)
        cq.exporters.export(
            cq.Workplane("XY").box(2, 3, 4),
            str(self.dataset / "breps/start.step"),
        )
        rows = []
        for index in (1, 2):
            rows.append(
                {
                    "request": f"request-{index}",
                    "request_text": f"Edit case {index}.",
                    "request_type": "edit",
                    "file_name": "start.step",
                    "brep_start_path": [["breps/start.step"]],
                    "views": [],
                    "brep_end_path": "TARGET_SENTINEL",
                    "human_edit": "TARGET_SENTINEL",
                }
            )
        rows.append(
            {
                "request": "request-video",
                "request_text": None,
                "request_type": "edit",
                "file_name": "start.step",
                "brep_start_path": [["breps/start.step"]],
                "views": [],
            }
        )
        self.parquet = self.root / "val_edit_all.parquet"
        pd.DataFrame(rows).to_parquet(self.parquet, index=False)
        self.references = self.root / "human-references.json"
        self.references.write_text("{}", encoding="utf-8")

    def test_campaign_is_target_blind_bounded_resumable_and_scores_failures(self) -> None:
        runner = _Runner()
        metrics = _Metrics()
        artifact_root = self.root / "campaign"
        prepared = prepare_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            expected_case_count=2,
            portfolio_expansion_enabled=True,
        )
        authorization = CampaignAuthorization(
            CAMPAIGN_ID, str(prepared["manifest_sha256"])
        )

        first = execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            max_workers=2,
            expected_case_count=2,
            process_runner=runner,
            metrics_recorder=metrics,
            portfolio_expansion_enabled=True,
        )

        self.assertEqual(len(first), 2)
        self.assertEqual(runner.max_active, 2)
        self.assertEqual(len(metrics.calls), 2)
        self.assertEqual({item["case_state"] for item in first}, {"SUCCEEDED", "FAILED"})
        self.assertTrue(all(item["metrics_path"] for item in first))
        self.assertTrue(all(call["voxel_divisor"] == 128 for call in metrics.calls))
        self.assertTrue(
            all(call["max_grid_voxels"] == 250_000_000 for call in metrics.calls)
        )
        self.assertTrue(all("--output-root" not in command for command in runner.commands))
        self.assertTrue(all(command[:2] == ["xvfb-run", "-a"] for command in runner.commands))
        self.assertTrue(
            all(
                command[command.index("--architecture-profile") + 1]
                == "late_commitment_portfolio_v2"
                for command in runner.commands
            )
        )
        self.assertTrue(
            all("--portfolio-expansion-enabled" in command for command in runner.commands)
        )
        self.assertTrue(
            all(
                str(self.references) not in " ".join(command)
                for command in runner.commands
            )
        )
        manifest_text = (artifact_root / "campaign_manifest.json").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("TARGET_SENTINEL", manifest_text)
        self.assertNotIn("human-references", manifest_text)
        self.assertEqual(
            json.loads(manifest_text)["configuration"]["architecture_profile"],
            "late_commitment_portfolio_v2",
        )
        self.assertTrue(
            json.loads(manifest_text)["configuration"][
                "portfolio_expansion_enabled"
            ]
        )
        for task_path in (artifact_root / "tasks").glob("*.json"):
            text = task_path.read_text(encoding="utf-8")
            self.assertNotIn("brep_end_path", text)
            self.assertNotIn("human_edit", text)
        for process_path in (artifact_root / "process").glob("*.json"):
            process = json.loads(process_path.read_text(encoding="utf-8"))
            self.assertEqual(process["runtime_environment"]["display"], ":123")

        second_runner = _Runner()
        second_metrics = _Metrics()
        second = execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            max_workers=2,
            expected_case_count=2,
            process_runner=second_runner,
            metrics_recorder=second_metrics,
            portfolio_expansion_enabled=True,
        )

        self.assertEqual(second, first)
        self.assertEqual(second_runner.commands, [])
        self.assertEqual(second_metrics.calls, [])

    def test_score_first_campaign_disables_portfolio_expansion_by_default(self) -> None:
        artifact_root = self.root / "score-first-default"

        prepared = prepare_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            expected_case_count=2,
        )

        manifest = json.loads(
            Path(str(prepared["manifest_path"])).read_text(encoding="utf-8")
        )
        self.assertEqual(
            manifest["configuration"]["architecture_profile"],
            "late_commitment_portfolio_v2",
        )
        self.assertEqual(manifest["configuration"]["model"], "gpt-5.6-sol")
        self.assertEqual(
            manifest["configuration"]["max_estimated_cost_usd_per_case"],
            10.0,
        )
        self.assertEqual(manifest["configuration"]["maximum_concurrency"], 5)
        self.assertFalse(
            manifest["configuration"]["portfolio_expansion_enabled"]
        )
        self.assertEqual(
            manifest["configuration"]["evaluator"],
            {"voxel_divisor": 128, "max_grid_voxels": 250_000_000},
        )

    def test_campaign_supports_six_workers_and_records_the_limit(self) -> None:
        frame = pd.read_parquet(self.parquet)
        source = frame.loc[frame["request"] == "request-1"].iloc[0].to_dict()
        additional = []
        for index in range(3, 7):
            row = dict(source)
            row["request"] = f"request-{index}"
            row["request_text"] = f"Edit case {index}."
            additional.append(row)
        parallel_parquet = self.root / "parallel-six.parquet"
        pd.concat([frame, pd.DataFrame(additional)], ignore_index=True).to_parquet(
            parallel_parquet, index=False
        )
        artifact_root = self.root / "parallel-six"
        prepared = prepare_campaign(
            parallel_parquet,
            self.dataset,
            artifact_root,
            expected_case_count=6,
            maximum_concurrency=6,
        )
        runner = _Runner()

        records = execute_campaign(
            parallel_parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=CampaignAuthorization(
                CAMPAIGN_ID, str(prepared["manifest_sha256"])
            ),
            max_workers=6,
            expected_case_count=6,
            process_runner=runner,
            metrics_recorder=_Metrics(),
        )

        manifest = json.loads(
            (artifact_root / "campaign_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(records), 6)
        self.assertEqual(runner.max_active, 6)
        self.assertEqual(manifest["configuration"]["maximum_concurrency"], 6)

    def test_generation_only_skips_metrics_and_resumes_from_terminal_record(self) -> None:
        artifact_root = self.root / "generation-only"
        prepared = prepare_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            expected_case_count=2,
        )
        authorization = CampaignAuthorization(
            CAMPAIGN_ID, str(prepared["manifest_sha256"])
        )
        first_runner = _Runner()
        first_metrics = _Metrics()

        first = execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            max_workers=2,
            expected_case_count=2,
            process_runner=first_runner,
            metrics_recorder=first_metrics,
            defer_evaluation=True,
        )

        self.assertEqual(len(first_runner.commands), 2)
        self.assertEqual(first_metrics.calls, [])
        self.assertTrue(all(item["evaluation_status"] == "PENDING" for item in first))
        self.assertTrue(all(item["metrics_path"] is None for item in first))

        second_runner = _Runner()
        second_metrics = _Metrics()
        second = execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            max_workers=2,
            expected_case_count=2,
            process_runner=second_runner,
            metrics_recorder=second_metrics,
            defer_evaluation=True,
        )

        self.assertEqual(second, first)
        self.assertEqual(second_runner.commands, [])
        self.assertEqual(second_metrics.calls, [])

    def test_failed_case_retries_only_when_explicitly_authorized(self) -> None:
        artifact_root = self.root / "retry-failed"
        prepared = prepare_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            request_ids=["request-2"],
            expected_case_count=1,
        )
        authorization = CampaignAuthorization(
            CAMPAIGN_ID, str(prepared["manifest_sha256"])
        )
        first_runner = _Runner()
        execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            request_ids=["request-2"],
            max_workers=1,
            expected_case_count=1,
            process_runner=first_runner,
            metrics_recorder=_Metrics(),
            defer_evaluation=True,
        )
        skipped_runner = _Runner()
        execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            request_ids=["request-2"],
            max_workers=1,
            expected_case_count=1,
            process_runner=skipped_runner,
            metrics_recorder=_Metrics(),
            defer_evaluation=True,
        )
        retry_runner = _Runner()
        records = execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            request_ids=["request-2"],
            max_workers=1,
            expected_case_count=1,
            process_runner=retry_runner,
            metrics_recorder=_Metrics(),
            defer_evaluation=True,
            retry_failed=True,
        )

        self.assertEqual(len(first_runner.commands), 1)
        self.assertEqual(skipped_runner.commands, [])
        self.assertEqual(len(retry_runner.commands), 1)
        self.assertEqual(records[0]["attempt_count"], 2)
        second_attempt = json.loads(
            (
                artifact_root
                / "cases/request-2/attempts/a-000001/attempt.json"
            ).read_text()
        )
        self.assertEqual(second_attempt["parent_attempt_id"], "a-000000")

    def test_nonterminal_attempt_is_relaunched_in_a_new_root(self) -> None:
        artifact_root = self.root / "nonterminal-retry"
        prepared = prepare_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            request_ids=["request-1"],
            expected_case_count=1,
        )
        authorization = CampaignAuthorization(
            CAMPAIGN_ID, str(prepared["manifest_sha256"])
        )
        calls: list[Path] = []

        def runner(command, **_kwargs):
            argv = [str(item) for item in command]
            task = json.loads(Path(argv[argv.index("--task-json") + 1]).read_text())
            case_root = Path(argv[argv.index("--case-root") + 1])
            calls.append(case_root)
            case_root.mkdir(parents=True)
            write_state = "RUNNING" if len(calls) == 1 else "SUCCEEDED"
            (case_root / "manifest.json").write_text(
                json.dumps({"schema_version": 1, "task": task})
            )
            (case_root / "case_state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "task_id": "request-1",
                        "state": write_state,
                        "started_at": 1.0,
                        "ended_at": None if write_state == "RUNNING" else 2.0,
                        "stop_reason": None if write_state == "RUNNING" else "finalized",
                        "error": None,
                    }
                )
            )
            return subprocess.CompletedProcess(argv, 0, "", "")

        first = execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            request_ids=["request-1"],
            max_workers=1,
            expected_case_count=1,
            process_runner=runner,
            metrics_recorder=_Metrics(),
            defer_evaluation=True,
        )
        second = execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=authorization,
            request_ids=["request-1"],
            max_workers=1,
            expected_case_count=1,
            process_runner=runner,
            metrics_recorder=_Metrics(),
            defer_evaluation=True,
        )

        self.assertIsNotNone(first[0]["error"])
        self.assertEqual(second[0]["case_state"], "SUCCEEDED")
        self.assertEqual([path.parent.name for path in calls], ["a-000000", "a-000001"])

    def test_campaign_rejects_parallelism_above_six_and_wrong_authorization(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "invalid_parallelism"):
            execute_campaign(
                self.parquet,
                self.dataset,
                self.root / "parallel",
                self.references,
                self.dataset,
                authorization=CampaignAuthorization(CAMPAIGN_ID, "unused"),
                max_workers=7,
                expected_case_count=2,
            )

        with self.assertRaisesRegex(WorkbenchFailure, "authorization_mismatch"):
            execute_campaign(
                self.parquet,
                self.dataset,
                self.root / "wrong-auth",
                self.references,
                self.dataset,
                authorization=CampaignAuthorization("different", "wrong-digest"),
                expected_case_count=2,
            )

    def test_campaign_rejects_explicit_non_text_request(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "invalid_campaign_selection"):
            prepare_campaign(
                self.parquet,
                self.dataset,
                self.root / "non-text",
                request_ids=["request-video"],
                expected_case_count=1,
            )

    def test_process_launch_failure_becomes_a_scored_canonical_failure(self) -> None:
        metrics = _Metrics()
        artifact_root = self.root / "launch-failure"
        prepared = prepare_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            request_ids=["request-1"],
            expected_case_count=1,
        )

        def fail_to_launch(_command, **_kwargs):
            raise OSError("simulated process launch failure")

        records = execute_campaign(
            self.parquet,
            self.dataset,
            artifact_root,
            self.references,
            self.dataset,
            authorization=CampaignAuthorization(
                CAMPAIGN_ID, str(prepared["manifest_sha256"])
            ),
            request_ids=["request-1"],
            max_workers=1,
            expected_case_count=1,
            process_runner=fail_to_launch,
            metrics_recorder=metrics,
        )

        self.assertEqual(records[0]["case_state"], "FAILED")
        self.assertEqual(records[0]["case_stop_reason"], "campaign_process_error")
        self.assertIsNotNone(records[0]["metrics_path"])
        self.assertEqual(len(metrics.calls), 1)
        state = json.loads(
            (
                artifact_root
                / "cases/request-1/attempts/a-000000/case/case_state.json"
            ).read_text()
        )
        self.assertEqual(state["state"], "FAILED")
        self.assertEqual(state["error"]["code"], "campaign_process_error")

    def test_process_runner_terminates_lingering_terminal_case(self) -> None:
        case_root = self.root / "lingering-case"
        source = "\n".join(
            [
                "import json, pathlib, sys, time",
                "root = pathlib.Path(sys.argv[sys.argv.index('--case-root') + 1])",
                "root.mkdir(parents=True)",
                "(root / 'case_state.json').write_text(json.dumps({",
                "    'schema_version': 1,",
                "    'task_id': 'lingering-case',",
                "    'state': 'FAILED',",
                "    'started_at': 1.0,",
                "    'ended_at': 2.0,",
                "    'stop_reason': 'test_terminal',",
                "    'error': None,",
                "}), encoding='utf-8')",
                "time.sleep(2.0)",
            ]
        )
        command = [
            sys.executable,
            "-c",
            source,
            "--case-root",
            str(case_root),
        ]

        started = time.monotonic()
        completed = _run_process_bounded(
            command,
            cwd=self.root,
            terminal_grace_seconds=0.05,
            terminate_grace_seconds=0.5,
            poll_interval_seconds=0.01,
        )
        elapsed = time.monotonic() - started

        self.assertLess(elapsed, 1.0)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(
            "campaign terminated lingering process group after terminal case state",
            completed.stderr,
        )


if __name__ == "__main__":
    unittest.main()
