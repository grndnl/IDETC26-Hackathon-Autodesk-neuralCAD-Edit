from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq
import pandas as pd

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.openai_cli import (
    main,
    preflight,
    prepare_task_json,
    run_one_case,
)
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig


class OpenAICliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "breps").mkdir(parents=True)
        cq.exporters.export(
            cq.Workplane("XY").box(2, 3, 4),
            str(self.dataset / "breps" / "start.step"),
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_parquet(self, rows: list[dict[str, object]]) -> Path:
        path = self.root / "tasks.parquet"
        pd.DataFrame(rows).to_parquet(path)
        return path

    def _row(self) -> dict[str, object]:
        return {
            "request": "request-1",
            "request_text": "Move the body.",
            "request_type": "edit",
            "file_name": "part",
            "brep_start_path": [["breps/start.step"]],
            "views": [],
            "brep_end_path": [["targets/end.step"]],
            "human_edit": "secret target operation",
        }

    def test_prepare_task_keeps_only_inference_safe_fields(self) -> None:
        output = self.root / "task.json"

        task = prepare_task_json(
            self._write_parquet([self._row()]),
            "request-1",
            self.dataset,
            output,
        )

        serialized = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(task.task_id, "request-1")
        self.assertEqual(serialized, task.to_data())
        self.assertNotIn("brep_end_path", serialized)
        self.assertNotIn("human_edit", serialized)
        self.assertEqual(serialized["start_step"], str(self.dataset / "breps/start.step"))

    def test_prepare_task_rejects_zero_or_duplicate_matches(self) -> None:
        parquet = self._write_parquet([self._row(), self._row()])
        with self.assertRaisesRegex(WorkbenchFailure, "duplicate_task"):
            prepare_task_json(
                parquet, "request-1", self.dataset, self.root / "duplicate.json"
            )
        with self.assertRaisesRegex(WorkbenchFailure, "task_not_found"):
            prepare_task_json(
                parquet, "missing", self.dataset, self.root / "missing.json"
            )

    def test_prepare_task_refuses_to_overwrite_normalized_task(self) -> None:
        parquet = self._write_parquet([self._row()])
        output = self.root / "task.json"
        output.write_text("existing", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "task_output_exists"):
            prepare_task_json(parquet, "request-1", self.dataset, output)
        self.assertEqual(output.read_text(encoding="utf-8"), "existing")

    @patch("src.cad_workbench.openai_cli.build_inference_sandbox_policy")
    @patch("src.cad_workbench.openai_cli.verify_sandbox_support")
    def test_initialization_error_records_terminal_failed_case(
        self, support, build_policy
    ) -> None:
        support.return_value = {
            "supported": True,
            "abi_version": 6,
            "filesystem_read_restriction": True,
            "error_number": None,
        }
        build_policy.side_effect = WorkbenchFailure(
            "sandbox_setup_failed", "cannot construct policy"
        )
        task_json = self.root / "task.json"
        prepare_task_json(
            self._write_parquet([self._row()]),
            "request-1",
            self.dataset,
            task_json,
        )
        case = self.root / "case"

        with self.assertRaisesRegex(WorkbenchFailure, "sandbox_setup_failed"):
            run_one_case(
                task_json,
                self.dataset,
                case,
                config=OpenAIOrchestratorConfig.live_one_case(run_mode="off"),
                transport=SimpleNamespace(),
            )

        state = json.loads((case / "case_state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["state"], "FAILED")
        self.assertEqual(state["error"]["code"], "sandbox_setup_failed")

    @patch("src.cad_workbench.openai_cli.verify_sandbox_support")
    def test_unreadable_start_step_is_a_canonical_failed_case(self, support) -> None:
        support.return_value = {
            "supported": True,
            "abi_version": 6,
            "filesystem_read_restriction": True,
            "error_number": None,
        }
        (self.dataset / "breps" / "start.step").write_text(
            "ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8"
        )
        task_json = self.root / "task-invalid.json"
        prepare_task_json(
            self._write_parquet([self._row()]),
            "request-1",
            self.dataset,
            task_json,
        )
        case = self.root / "invalid-case"

        with self.assertRaises(WorkbenchFailure):
            run_one_case(
                task_json,
                self.dataset,
                case,
                config=OpenAIOrchestratorConfig.live_one_case(run_mode="off"),
                transport=SimpleNamespace(),
            )

        state = json.loads((case / "case_state.json").read_text(encoding="utf-8"))
        manifest = json.loads((case / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(state["state"], "FAILED")
        self.assertEqual(state["stop_reason"], "preflight_failure")
        self.assertEqual(state["error"]["code"], "reimport_failure")
        self.assertEqual(manifest["task"]["task_id"], "request-1")

    @patch.dict(os.environ, {}, clear=True)
    def test_preflight_fails_without_printing_or_persisting_key(self) -> None:
        result = preflight(OpenAIOrchestratorConfig.live_one_case(), network=False)

        self.assertFalse(result.ok)
        self.assertEqual(result.error["code"], "missing_api_key")

    @patch.dict(os.environ, {"OPENAI_API_KEY": "sk-proj-test-secret123"})
    def test_local_preflight_reports_presence_not_value(self) -> None:
        result = preflight(OpenAIOrchestratorConfig.live_one_case(), network=False)

        text = json.dumps(result.to_data())
        self.assertTrue(result.ok)
        self.assertNotIn("sk-proj-test-secret123", text)
        self.assertEqual(result.metadata["openai_sdk_version"], "2.48.0")
        self.assertEqual(result.metadata["network_checked"], False)
        self.assertTrue(result.metadata["inference_sandbox"]["supported"])

    @patch.dict(os.environ, {"OPENAI_API_KEY": "sk-proj-test-secret123"})
    @patch("src.cad_workbench.openai_cli.verify_sandbox_support")
    def test_strict_preflight_fails_closed_without_landlock(self, support) -> None:
        support.return_value = {
            "supported": False,
            "abi_version": None,
            "filesystem_read_restriction": False,
            "error_number": 38,
        }

        result = preflight(OpenAIOrchestratorConfig.live_one_case(), network=False)

        self.assertFalse(result.ok)
        self.assertEqual(result.error["code"], "inference_isolation_unavailable")

    @patch.dict(os.environ, {"OPENAI_API_KEY": "sk-proj-test-secret123"})
    @patch("src.cad_workbench.openai_cli.verify_sandbox_support")
    def test_off_preflight_remains_non_submittable_without_landlock(self, support) -> None:
        support.return_value = {
            "supported": False,
            "abi_version": None,
            "filesystem_read_restriction": False,
            "error_number": 38,
        }

        result = preflight(
            OpenAIOrchestratorConfig.live_one_case(run_mode="off"), network=False
        )

        self.assertTrue(result.ok)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "sk-proj-test-secret123"})
    def test_preflight_cli_selects_sol_without_exposing_key(self) -> None:
        stdout = StringIO()

        with redirect_stdout(stdout):
            exit_code = main(["preflight", "--model", "gpt-5.6-sol"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["result"]["model"], "gpt-5.6-sol")
        self.assertEqual(payload["result"]["reasoning_effort"], "high")
        self.assertNotIn("sk-proj-test-secret123", stdout.getvalue())

    @patch("src.cad_workbench.openai_cli.run_one_case")
    def test_run_cli_forwards_explicit_submission_mode(self, run_one_case) -> None:
        run_one_case.return_value = SimpleNamespace(
            success=False,
            error=None,
            to_data=lambda: {
                "success": False,
                "stop_reason": "model_stopped_without_finalizing",
                "run_mode": "submission",
                "submission_compatible": False,
            },
        )
        stdout = StringIO()

        with redirect_stdout(stdout):
            exit_code = main(
                [
                    "run",
                    "--run-mode",
                    "submission",
                    "--task-json",
                    str(self.root / "task.json"),
                    "--dataset-root",
                    str(self.dataset),
                    "--case-root",
                    str(self.root / "case"),
                ]
            )

        self.assertEqual(exit_code, 1)
        config = run_one_case.call_args.kwargs["config"]
        self.assertEqual(config.run_mode, "submission")
        self.assertEqual(
            config.architecture_profile, "late_commitment_portfolio_v2"
        )
        self.assertEqual(config.model, "gpt-5.6-sol")
        self.assertEqual(config.max_estimated_cost_usd, 10.0)
        self.assertFalse(config.portfolio_expansion_enabled)

    @patch("src.cad_workbench.openai_cli.run_one_case")
    def test_run_cli_can_select_legacy_profile_explicitly(self, run_one_case) -> None:
        run_one_case.return_value = SimpleNamespace(
            success=False,
            error=None,
            to_data=lambda: {"success": False, "stop_reason": "stopped"},
        )
        stdout = StringIO()

        with redirect_stdout(stdout):
            main(
                [
                    "run",
                    "--architecture-profile",
                    "legacy",
                    "--task-json",
                    str(self.root / "task.json"),
                    "--dataset-root",
                    str(self.dataset),
                    "--case-root",
                    str(self.root / "case"),
                ]
            )

        config = run_one_case.call_args.kwargs["config"]
        self.assertEqual(config.architecture_profile, "legacy")

    @patch("src.cad_workbench.openai_cli.run_one_case")
    def test_run_cli_forwards_explicit_cost_cap(self, run_one_case) -> None:
        run_one_case.return_value = SimpleNamespace(
            success=False,
            error=None,
            to_data=lambda: {
                "success": False,
                "stop_reason": "model_stopped_without_finalizing",
            },
        )
        stdout = StringIO()

        with redirect_stdout(stdout):
            exit_code = main(
                [
                    "run",
                    "--max-estimated-cost-usd",
                    "10",
                    "--task-json",
                    str(self.root / "task.json"),
                    "--dataset-root",
                    str(self.dataset),
                    "--case-root",
                    str(self.root / "case"),
                ]
            )

        self.assertEqual(exit_code, 1)
        config = run_one_case.call_args.kwargs["config"]
        self.assertEqual(config.max_estimated_cost_usd, 10.0)

    @patch("src.cad_workbench.openai_cli.run_one_case")
    def test_run_cli_forwards_portfolio_expansion_flag(self, run_one_case) -> None:
        run_one_case.return_value = SimpleNamespace(
            success=False,
            error=None,
            to_data=lambda: {"success": False, "stop_reason": "stopped"},
        )
        stdout = StringIO()

        with redirect_stdout(stdout):
            main(
                [
                    "run",
                    "--architecture-profile",
                    "late_commitment_portfolio_v2",
                    "--portfolio-expansion-enabled",
                    "--task-json",
                    str(self.root / "task.json"),
                    "--dataset-root",
                    str(self.dataset),
                    "--case-root",
                    str(self.root / "case"),
                ]
            )

        config = run_one_case.call_args.kwargs["config"]
        self.assertTrue(config.portfolio_expansion_enabled)

    @patch("src.cad_workbench.openai_cli.run_one_case")
    def test_run_cli_can_disable_portfolio_expansion_explicitly(
        self, run_one_case
    ) -> None:
        run_one_case.return_value = SimpleNamespace(
            success=False,
            error=None,
            to_data=lambda: {"success": False, "stop_reason": "stopped"},
        )

        with redirect_stdout(StringIO()):
            main(
                [
                    "run",
                    "--no-portfolio-expansion-enabled",
                    "--task-json",
                    str(self.root / "task.json"),
                    "--dataset-root",
                    str(self.dataset),
                    "--case-root",
                    str(self.root / "case"),
                ]
            )

        config = run_one_case.call_args.kwargs["config"]
        self.assertFalse(config.portfolio_expansion_enabled)

    def test_prepare_task_cli_prints_exactly_one_json_object(self) -> None:
        parquet = self._write_parquet([self._row()])
        output = self.root / "task.json"
        stdout = StringIO()

        with redirect_stdout(stdout):
            exit_code = main(
                [
                    "prepare-task",
                    "--parquet",
                    str(parquet),
                    "--request-id",
                    "request-1",
                    "--dataset-root",
                    str(self.dataset),
                    "--output",
                    str(output),
                ]
            )

        self.assertEqual(exit_code, 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(json.loads(lines[0])["ok"])

    def test_keyring_launcher_executes_local_preflight_without_leaking_key(self) -> None:
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        secret_tool = fake_bin / "secret-tool"
        secret_tool.write_text(
            "#!/usr/bin/env bash\nprintf '%s' 'sk-proj-launcher-secret123'\n",
            encoding="utf-8",
        )
        secret_tool.chmod(0o700)
        environment = dict(os.environ)
        environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
        environment["NEURALCAD_PYTHON"] = sys.executable

        completed = subprocess.run(
            ["bash", "scripts/run_openai_workbench.sh", "preflight"],
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("launcher-secret", completed.stdout + completed.stderr)
        self.assertTrue(json.loads(completed.stdout)["ok"])

    def test_launcher_prefers_an_existing_environment_key(self) -> None:
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        secret_tool = fake_bin / "secret-tool"
        secret_tool.write_text(
            "#!/usr/bin/env bash\necho 'secret-tool must not be called' >&2\nexit 99\n",
            encoding="utf-8",
        )
        secret_tool.chmod(0o700)
        environment = dict(os.environ)
        environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
        environment["OPENAI_API_KEY"] = "sk-proj-environment-secret123"
        environment["NEURALCAD_PYTHON"] = sys.executable

        completed = subprocess.run(
            ["bash", "scripts/run_openai_workbench.sh", "preflight"],
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("environment-secret", completed.stdout + completed.stderr)
        self.assertNotIn("must not be called", completed.stderr)
        self.assertTrue(json.loads(completed.stdout)["ok"])

    def test_keyring_launcher_reports_a_missing_stored_key(self) -> None:
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        secret_tool = fake_bin / "secret-tool"
        secret_tool.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        secret_tool.chmod(0o700)
        environment = dict(os.environ)
        environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
        environment["NEURALCAD_PYTHON"] = sys.executable

        completed = subprocess.run(
            ["bash", "scripts/run_openai_workbench.sh", "preflight"],
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 2)
        self.assertIn("OPENAI_API_KEY is not configured", completed.stderr)

    def test_keyring_launcher_works_outside_repository_cwd(self) -> None:
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        secret_tool = fake_bin / "secret-tool"
        secret_tool.write_text(
            "#!/usr/bin/env bash\nprintf '%s' 'sk-proj-cwd-secret123'\n",
            encoding="utf-8",
        )
        secret_tool.chmod(0o700)
        environment = dict(os.environ)
        environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
        environment["NEURALCAD_PYTHON"] = sys.executable
        repository = Path(__file__).resolve().parents[2]

        completed = subprocess.run(
            ["bash", str(repository / "scripts/run_openai_workbench.sh"), "preflight"],
            cwd=self.root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(json.loads(completed.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
