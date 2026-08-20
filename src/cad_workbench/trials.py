"""Parent-owned execution and recording of detached CadQuery trials."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from .artifacts import SnapshotStore
from .contracts import TrialRecord, WorkbenchFailure
from .inference_sandbox import InferenceSandboxPolicy
from .process_safety import read_capped_text, terminate_process_group
from .shape_backend import inspect_step


def _write_new(path: Path, content: str) -> None:
    if path.exists():
        raise WorkbenchFailure(
            "artifact_exists",
            "refusing to overwrite a trial artifact",
            details={"path": str(path)},
        )
    path.write_text(content, encoding="utf-8")


def _failure_data(failure: WorkbenchFailure | None) -> dict[str, object] | None:
    return None if failure is None else failure.to_data()


def _trial_data(trial: TrialRecord) -> dict[str, object]:
    return {
        "trial_id": trial.trial_id,
        "task_id": trial.task_id,
        "base_snapshot_id": trial.base_snapshot_id,
        "status": trial.status,
        "candidate_step": (
            None if trial.candidate_step is None else str(trial.candidate_step)
        ),
        "label": trial.label,
        "candidate_sha256": trial.candidate_sha256,
        "summary": None if trial.summary is None else trial.summary.to_data(),
        "validation": (
            None if trial.validation is None else trial.validation.to_data()
        ),
        "failure": _failure_data(trial.failure),
    }


class TrialExecutor:
    """Create candidate trials without mutating accepted snapshot state."""

    def __init__(
        self,
        store: SnapshotStore,
        *,
        python_executable: Path,
        timeout_seconds: float = 60.0,
        sandbox_policy: InferenceSandboxPolicy | None = None,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        executable = Path(python_executable).expanduser().absolute()
        if not executable.is_file():
            raise ValueError("python_executable must name an existing file")
        self.store = store
        self.python_executable = executable
        self.timeout_seconds = float(timeout_seconds)
        self.sandbox_policy = sandbox_policy
        self._trial_sequence = 0
        self._trials: dict[str, TrialRecord] = {}
        self._repository_root = Path(__file__).resolve().parents[2]

    @property
    def trials(self) -> tuple[TrialRecord, ...]:
        return tuple(self._trials.values())

    def configure_sandbox_policy(self, policy: InferenceSandboxPolicy) -> None:
        if self.sandbox_policy is not None or self._trials:
            raise WorkbenchFailure(
                "sandbox_already_configured",
                "trial sandbox policy must be configured once before execution",
            )
        self.sandbox_policy = policy

    def trial(self, trial_id: str) -> TrialRecord:
        try:
            trial = self._trials[trial_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_trial",
                "trial ID is not present in this task",
                details={"trial_id": trial_id},
            ) from error
        self._verify_candidate_integrity(trial)
        return trial

    def try_code(
        self,
        base_snapshot_id: str,
        source: str,
        *,
        label: str | None = None,
    ) -> TrialRecord:
        parent = self.store.snapshot(base_snapshot_id)
        if not isinstance(source, str) or not source.strip():
            raise WorkbenchFailure(
                "candidate_exception", "candidate source must be non-empty"
            )

        trial_id = f"t-{self._trial_sequence:06d}"
        self._trial_sequence += 1
        trial_dir = self.store.root / "trials" / trial_id
        trial_dir.mkdir()
        source_path = trial_dir / "source.py"
        input_step = trial_dir / "input.step"
        request_path = trial_dir / "request.json"
        runner_result_path = trial_dir / "runner_result.json"
        candidate_step = trial_dir / "candidate.step"
        _write_new(source_path, source)
        shutil.copyfile(parent.step_path, input_step)
        _write_new(
            request_path,
            json.dumps(
                {
                    "candidate_step": str(candidate_step),
                    "input_step": str(input_step),
                    "result_path": str(runner_result_path),
                    "source_path": str(source_path),
                    "trial_dir": str(trial_dir),
                    "sandbox_policy": (
                        None
                        if self.sandbox_policy is None
                        else self.sandbox_policy.with_writable_roots(
                            (trial_dir,)
                        ).to_data()
                    ),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )

        started = time.monotonic()
        stdout = ""
        stderr = ""
        stdout_capture = trial_dir / "stdout.capture"
        stderr_capture = trial_dir / "stderr.capture"
        try:
            with stdout_capture.open("xb") as stdout_stream, stderr_capture.open(
                "xb"
            ) as stderr_stream:
                process = subprocess.Popen(
                    [
                        str(self.python_executable),
                        "-m",
                        "src.cad_workbench.candidate_runner",
                        str(request_path),
                    ],
                    cwd=trial_dir,
                    env=self._candidate_environment(),
                    stdout=stdout_stream,
                    stderr=stderr_stream,
                    start_new_session=True,
                )
                try:
                    process.wait(timeout=self.timeout_seconds)
                except subprocess.TimeoutExpired:
                    terminate_process_group(process.pid, force=False)
                    try:
                        process.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        terminate_process_group(process.pid, force=True)
                        process.wait(timeout=2.0)
                    raise
            stdout = read_capped_text(stdout_capture)
            stderr = read_capped_text(stderr_capture)
        except subprocess.TimeoutExpired:
            stdout = read_capped_text(stdout_capture)
            stderr = read_capped_text(stderr_capture)
            stdout_capture.unlink(missing_ok=True)
            stderr_capture.unlink(missing_ok=True)
            failure = WorkbenchFailure(
                "candidate_timeout",
                f"candidate exceeded {self.timeout_seconds:g} second limit",
            )
            return self._record_failed(
                trial_id,
                base_snapshot_id,
                label,
                trial_dir,
                failure,
                stdout,
                stderr,
                started,
            )

        stdout_capture.unlink(missing_ok=True)
        stderr_capture.unlink(missing_ok=True)

        _write_new(trial_dir / "stdout.txt", stdout)
        _write_new(trial_dir / "stderr.txt", stderr)
        runner_result = self._read_runner_result(runner_result_path)
        if not runner_result.get("ok"):
            error_code = runner_result.get("error_code")
            failure = WorkbenchFailure(
                (
                    str(error_code)
                    if error_code in {"candidate_exception", "export_failure"}
                    else "candidate_exception"
                ),
                self._runner_error_message(runner_result, stderr),
            )
            return self._record_failed(
                trial_id,
                base_snapshot_id,
                label,
                trial_dir,
                failure,
                stdout,
                stderr,
                started,
                streams_written=True,
            )
        if not candidate_step.is_file():
            failure = WorkbenchFailure(
                "export_failure", "candidate runner produced no STEP artifact"
            )
            return self._record_failed(
                trial_id,
                base_snapshot_id,
                label,
                trial_dir,
                failure,
                stdout,
                stderr,
                started,
                streams_written=True,
            )

        try:
            summary, validation = inspect_step(candidate_step)
        except WorkbenchFailure as error:
            failure = WorkbenchFailure(
                "reimport_failure",
                error.message,
                details=error.details,
            )
            return self._record_failed(
                trial_id,
                base_snapshot_id,
                label,
                trial_dir,
                failure,
                stdout,
                stderr,
                started,
                streams_written=True,
                status="invalid",
            )
        if not self.store.is_structurally_acceptable(validation):
            failure = WorkbenchFailure(
                "invalid_brep",
                "candidate introduced a structural regression",
                details={
                    "issues": list(validation.issues),
                    "structural_regressions": self.store.structural_regressions(
                        validation
                    ),
                },
            )
            return self._record_failed(
                trial_id,
                base_snapshot_id,
                label,
                trial_dir,
                failure,
                stdout,
                stderr,
                started,
                streams_written=True,
                status="invalid",
            )

        trial = TrialRecord(
            trial_id=trial_id,
            task_id=self.store.task.task_id,
            base_snapshot_id=base_snapshot_id,
            status="validated",
            candidate_step=candidate_step,
            label=label,
            candidate_sha256=self._sha256(candidate_step),
            summary=summary,
            validation=validation,
        )
        self._persist_trial(trial, trial_dir, started)
        return trial

    def _record_failed(
        self,
        trial_id: str,
        base_snapshot_id: str,
        label: str | None,
        trial_dir: Path,
        failure: WorkbenchFailure,
        stdout: str,
        stderr: str,
        started: float,
        *,
        streams_written: bool = False,
        status: str = "failed",
    ) -> TrialRecord:
        if not streams_written:
            _write_new(trial_dir / "stdout.txt", stdout)
            _write_new(trial_dir / "stderr.txt", stderr)
        trial = TrialRecord(
            trial_id=trial_id,
            task_id=self.store.task.task_id,
            base_snapshot_id=base_snapshot_id,
            status=status,
            candidate_step=None,
            label=label,
            failure=failure,
        )
        self._persist_trial(trial, trial_dir, started)
        return trial

    def _persist_trial(
        self, trial: TrialRecord, trial_dir: Path, started: float
    ) -> None:
        data = _trial_data(trial)
        data["runtime_seconds"] = max(0.0, time.monotonic() - started)
        _write_new(
            trial_dir / "record.json",
            json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        self._trials[trial.trial_id] = trial
        self.store.append_event(
            {
                "kind": "trial_recorded",
                "trial_id": trial.trial_id,
                "base_snapshot_id": trial.base_snapshot_id,
                "status": trial.status,
            }
        )

    def _candidate_environment(self) -> dict[str, str]:
        allowed = (
            "DISPLAY",
            "LANG",
            "LC_ALL",
            "LD_LIBRARY_PATH",
            "PATH",
            "QT_QPA_PLATFORM",
        )
        environment = {
            key: os.environ[key] for key in allowed if key in os.environ
        }
        environment["PYTHONPATH"] = str(self._repository_root)
        return environment

    @staticmethod
    def _read_runner_result(path: Path) -> dict[str, object]:
        if not path.is_file():
            return {"ok": False, "message": "runner produced no result record"}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            return {"ok": False, "message": f"malformed runner result: {error}"}
        return value if isinstance(value, dict) else {
            "ok": False,
            "message": "runner result is not an object",
        }

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _verify_candidate_integrity(self, trial: TrialRecord) -> None:
        if trial.status != "validated":
            return
        path = trial.candidate_step
        expected = trial.candidate_sha256
        actual = None if path is None or not path.is_file() else self._sha256(path)
        if expected is None or actual != expected:
            raise WorkbenchFailure(
                "trial_artifact_integrity_error",
                "validated candidate STEP no longer matches its recorded bytes",
                details={
                    "trial_id": trial.trial_id,
                    "candidate_step": None if path is None else str(path),
                    "expected_sha256": expected,
                    "actual_sha256": actual,
                },
            )

    @staticmethod
    def _runner_error_message(result: dict[str, object], stderr: str) -> str:
        error_type = result.get("error_type")
        message = result.get("message")
        if error_type and message:
            return f"{error_type}: {message}"
        if message:
            return str(message)
        return stderr.strip() or "candidate runner failed without an error message"
