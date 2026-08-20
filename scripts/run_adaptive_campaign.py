#!/usr/bin/env python3
"""Run a frozen target-blind adaptive campaign and score each terminal case."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from scripts.record_completed_case_metrics import record_completed_case_metrics
from src.cad_workbench.case_lifecycle import (
    TERMINAL_CASE_STATES,
    CaseLifecycle,
    read_case_state,
)
from src.cad_workbench.attempts import AttemptStore, select_canonical_attempt
from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.openai_cli import prepare_task_json
from src.cad_workbench.openai_config import (
    ARCHITECTURE_PROFILES,
    SCORE_FIRST_ARCHITECTURE_PROFILE,
    SCORE_FIRST_CAMPAIGN_CONCURRENCY,
    SCORE_FIRST_MAX_ESTIMATED_COST_USD,
    SCORE_FIRST_MODEL,
)
from src.cad_workbench.input_field_policy import (
    INPUT_FIELD_POLICY_VERSION,
    allowed_inference_fields,
    audit_input_record,
)
from src.cad_workbench.process_safety import (
    read_capped_text,
    terminate_process_group,
)
from src.cad_workbench.run_ledger import capture_code_provenance, redact_secrets


CAMPAIGN_ID = "adaptive-all48-v1"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_MAX_CAPTURE_CHARS = 1_000_000


@dataclass(frozen=True, slots=True)
class CampaignAuthorization:
    campaign_id: str
    manifest_sha256: str


ProcessRunner = Callable[..., subprocess.CompletedProcess[str]]
MetricsRecorder = Callable[..., dict[str, object]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkbenchFailure(
            "invalid_campaign_artifact", f"could not read {path.name}"
        ) from error
    if not isinstance(value, dict):
        raise WorkbenchFailure(
            "invalid_campaign_artifact", f"{path.name} must contain an object"
        )
    return value


def _write_atomic(path: Path, payload: dict[str, object], *, replace: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise WorkbenchFailure(
            "campaign_artifact_exists", f"refusing to replace {path.name}"
        )
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _bounded_output(value: object) -> str:
    text = value if isinstance(value, str) else ""
    if len(text) <= _MAX_CAPTURE_CHARS:
        return text
    omitted = len(text) - _MAX_CAPTURE_CHARS
    return text[:_MAX_CAPTURE_CHARS] + f"\n[TRUNCATED {omitted} CHARACTERS]\n"


def _run_process_bounded(
    command,
    *,
    cwd,
    terminal_grace_seconds: float = 30.0,
    terminate_grace_seconds: float = 10.0,
    poll_interval_seconds: float = 0.25,
    **_kwargs,
) -> subprocess.CompletedProcess[str]:
    """Capture bounded output and collect a child after canonical terminal state."""

    for name, value in {
        "terminal_grace_seconds": terminal_grace_seconds,
        "terminate_grace_seconds": terminate_grace_seconds,
        "poll_interval_seconds": poll_interval_seconds,
    }.items():
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{name} must be positive")
    argv = [str(item) for item in command]
    try:
        case_root = Path(argv[argv.index("--case-root") + 1]).resolve()
    except (ValueError, IndexError) as error:
        raise WorkbenchFailure(
            "invalid_campaign_command", "case command has no case root"
        ) from error

    with tempfile.TemporaryDirectory(prefix="adaptive-campaign-process-") as raw:
        root = Path(raw)
        stdout_path = root / "stdout.txt"
        stderr_path = root / "stderr.txt"
        cleanup_marker = ""
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            terminal_seen_at: float | None = None
            while True:
                returncode = process.poll()
                if returncode is not None:
                    break
                if terminal_seen_at is None:
                    try:
                        state = read_case_state(case_root).get("state")
                    except WorkbenchFailure:
                        state = None
                    if state in TERMINAL_CASE_STATES:
                        terminal_seen_at = time.monotonic()
                if (
                    terminal_seen_at is not None
                    and time.monotonic() - terminal_seen_at
                    >= terminal_grace_seconds
                ):
                    cleanup_marker = (
                        "campaign terminated lingering process group after "
                        "terminal case state"
                    )
                    terminate_process_group(process.pid, force=False)
                    try:
                        returncode = process.wait(timeout=terminate_grace_seconds)
                    except subprocess.TimeoutExpired:
                        terminate_process_group(process.pid, force=True)
                        returncode = process.wait(timeout=terminate_grace_seconds)
                    break
                time.sleep(poll_interval_seconds)
        stdout_text = read_capped_text(stdout_path, _MAX_CAPTURE_CHARS)
        stderr_text = read_capped_text(stderr_path, _MAX_CAPTURE_CHARS)
        if cleanup_marker:
            stderr_text = _bounded_output(
                f"{stderr_text}\n[{cleanup_marker}]\n"
            )
    return subprocess.CompletedProcess(command, returncode, stdout_text, stderr_text)


def _request_ids(
    parquet_path: Path,
    selected: list[str] | None,
    expected_case_count: int | None,
) -> list[str]:
    frame = pd.read_parquet(parquet_path, columns=["request", "request_text"])
    text_rows = frame[
        frame["request_text"].notna()
        & frame["request_text"].astype(str).str.strip().ne("")
    ]
    available = [str(value) for value in text_rows["request"].tolist()]
    if len(available) != len(set(available)):
        raise WorkbenchFailure(
            "duplicate_task", "campaign Parquet has duplicate request IDs"
        )
    request_ids = available if selected is None else list(selected)
    if not request_ids or len(request_ids) != len(set(request_ids)):
        raise WorkbenchFailure(
            "invalid_campaign_selection", "request IDs must be non-empty and unique"
        )
    if not set(request_ids).issubset(available):
        raise WorkbenchFailure(
            "invalid_campaign_selection", "selected request ID is not in the Parquet"
        )
    for request_id in request_ids:
        if Path(request_id).name != request_id or request_id in {".", ".."}:
            raise WorkbenchFailure(
                "invalid_campaign_selection", "request ID is not a safe path component"
            )
    if expected_case_count is not None and len(request_ids) != expected_case_count:
        raise WorkbenchFailure(
            "campaign_case_count_mismatch",
            "campaign selection does not match the expected case count",
            details={"expected": expected_case_count, "observed": len(request_ids)},
        )
    return request_ids


def _prepare_manifest(
    parquet_path: Path,
    dataset_root: Path,
    artifact_root: Path,
    request_ids: list[str],
    *,
    model: str,
    run_mode: str,
    max_estimated_cost_usd: float,
    maximum_concurrency: int,
    architecture_profile: str,
    portfolio_expansion_enabled: bool,
) -> dict[str, object]:
    tasks_root = artifact_root / "tasks"
    tasks_root.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, object]] = []
    for request_id in request_ids:
        task_path = tasks_root / f"{request_id}.json"
        if not task_path.exists():
            prepare_task_json(
                parquet_path, request_id, dataset_root, task_path
            )
        task = _read_object(task_path)
        if task.get("task_id") != request_id:
            raise WorkbenchFailure(
                "campaign_task_mismatch", "frozen task identity does not match"
            )
        cases.append(
            {
                "request_id": request_id,
                "task_path": str(task_path.resolve()),
                "task_sha256": _sha256(task_path),
                "input_field_audit": audit_input_record(task).to_data(),
            }
        )
    provenance = capture_code_provenance(_REPOSITORY_ROOT)
    return {
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "target_blind": True,
        "input_contract": "original_hackathon_request_and_start_fields",
        "input_field_policy": {
            "version": INPUT_FIELD_POLICY_VERSION,
            "allowed_fields": sorted(allowed_inference_fields()),
        },
        "dataset": {
            "parquet_path": str(parquet_path),
            "parquet_sha256": _sha256(parquet_path),
            "dataset_root": str(dataset_root),
        },
        "configuration": {
            "architecture_profile": architecture_profile,
            "portfolio_expansion_enabled": portfolio_expansion_enabled,
            "model": model,
            "reasoning_effort": "high",
            "run_mode": run_mode,
            "max_estimated_cost_usd_per_case": max_estimated_cost_usd,
            "maximum_concurrency": maximum_concurrency,
            "semantic_reruns": 0,
            "render_size": 1024,
            "evaluator": {
                "voxel_divisor": 128,
                "max_grid_voxels": 250_000_000,
            },
        },
        "git_commit": provenance.get("git_commit"),
        "cases": cases,
    }


def _freeze_campaign(
    parquet_path: Path,
    dataset_root: Path,
    artifact_root: Path,
    *,
    expected_case_count: int | None,
    request_ids: list[str] | None,
    model: str,
    run_mode: str,
    max_estimated_cost_usd: float,
    maximum_concurrency: int,
    architecture_profile: str,
    portfolio_expansion_enabled: bool,
) -> tuple[Path, str, list[str]]:
    parquet = Path(parquet_path).resolve()
    dataset = Path(dataset_root).resolve()
    root = Path(artifact_root).resolve()
    selected = _request_ids(parquet, request_ids, expected_case_count)
    manifest_path = root / "campaign_manifest.json"
    if root.exists() and not manifest_path.exists() and any(root.iterdir()):
        raise WorkbenchFailure(
            "campaign_artifact_exists",
            "non-empty campaign root has no frozen manifest",
        )
    root.mkdir(parents=True, exist_ok=True)
    desired_manifest = _prepare_manifest(
        parquet,
        dataset,
        root,
        selected,
        model=model,
        run_mode=run_mode,
        max_estimated_cost_usd=max_estimated_cost_usd,
        maximum_concurrency=maximum_concurrency,
        architecture_profile=architecture_profile,
        portfolio_expansion_enabled=portfolio_expansion_enabled,
    )
    if manifest_path.exists():
        if _read_object(manifest_path) != desired_manifest:
            raise WorkbenchFailure(
                "campaign_manifest_mismatch",
                "resume inputs or configuration differ from the frozen campaign",
            )
    else:
        _write_atomic(manifest_path, desired_manifest, replace=False)
    return root, _sha256(manifest_path), selected


def prepare_campaign(
    parquet_path: Path,
    dataset_root: Path,
    artifact_root: Path,
    *,
    expected_case_count: int | None = 48,
    request_ids: list[str] | None = None,
    model: str = SCORE_FIRST_MODEL,
    run_mode: str = "strict",
    max_estimated_cost_usd: float = SCORE_FIRST_MAX_ESTIMATED_COST_USD,
    maximum_concurrency: int = SCORE_FIRST_CAMPAIGN_CONCURRENCY,
    architecture_profile: str = SCORE_FIRST_ARCHITECTURE_PROFILE,
    portfolio_expansion_enabled: bool = False,
) -> dict[str, object]:
    """Freeze target-blind inputs without making any paid model call."""

    if type(maximum_concurrency) is not int or not 1 <= maximum_concurrency <= 6:
        raise WorkbenchFailure(
            "invalid_parallelism", "campaign concurrency must be between one and six"
        )

    root, digest, selected = _freeze_campaign(
        parquet_path,
        dataset_root,
        artifact_root,
        expected_case_count=expected_case_count,
        request_ids=request_ids,
        model=model,
        run_mode=run_mode,
        max_estimated_cost_usd=max_estimated_cost_usd,
        maximum_concurrency=maximum_concurrency,
        architecture_profile=architecture_profile,
        portfolio_expansion_enabled=portfolio_expansion_enabled,
    )
    return {
        "campaign_id": CAMPAIGN_ID,
        "manifest_path": str((root / "campaign_manifest.json").resolve()),
        "manifest_sha256": digest,
        "case_count": len(selected),
    }


def _command(
    task_path: Path,
    dataset_root: Path,
    case_root: Path,
    *,
    python_executable: Path,
    model: str,
    run_mode: str,
    max_estimated_cost_usd: float,
    architecture_profile: str,
    portfolio_expansion_enabled: bool,
) -> list[str]:
    command = [
        "xvfb-run",
        "-a",
        str(Path(python_executable).absolute()),
        "-m",
        "src.cad_workbench.openai_cli",
        "run",
        "--model",
        model,
        "--run-mode",
        run_mode,
        "--architecture-profile",
        architecture_profile,
        "--task-json",
        str(task_path),
        "--dataset-root",
        str(dataset_root),
        "--case-root",
        str(case_root),
        "--user-id",
        f"{model}_adaptive_campaign",
        "--render-size",
        "1024",
        "--max-estimated-cost-usd",
        str(max_estimated_cost_usd),
    ]
    if portfolio_expansion_enabled:
        command.append("--portfolio-expansion-enabled")
    return command


def _materialize_campaign_failure(
    task_path: Path,
    case_root: Path,
    *,
    request_id: str,
    stop_reason: str,
    error: dict[str, object],
) -> None:
    if case_root.exists():
        raise WorkbenchFailure(
            "campaign_case_integrity_error",
            "refusing to replace a partial case with a synthetic failure",
        )
    task = _read_object(task_path)
    if task.get("task_id") != request_id:
        raise WorkbenchFailure(
            "campaign_task_mismatch",
            "campaign task identity differs from its frozen request ID",
        )
    case_root.mkdir(parents=True)
    _write_atomic(
        case_root / "manifest.json",
        {"schema_version": 1, "task": task},
        replace=False,
    )
    lifecycle = CaseLifecycle.start(case_root, task_id=request_id)
    lifecycle.finish("FAILED", stop_reason=stop_reason, error=error)


def _case_estimated_cost(case_root: Path) -> float | None:
    events_path = case_root / "openai_events.jsonl"
    if not events_path.is_file():
        return None
    costs: list[float] = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        value = event.get("estimated_cost_usd") if isinstance(event, dict) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            costs.append(float(value))
    return max(costs) if costs else None


def _case_record(
    request_id: str,
    *,
    artifact_root: Path,
    dataset_root: Path,
    reference_manifest: Path,
    external_root: Path,
    process_runner: ProcessRunner,
    metrics_recorder: MetricsRecorder,
    python_executable: Path,
    model: str,
    run_mode: str,
    max_estimated_cost_usd: float,
    defer_evaluation: bool,
    configuration_sha256: str,
    retry_failed: bool,
    architecture_profile: str,
    portfolio_expansion_enabled: bool,
) -> dict[str, object]:
    task_path = artifact_root / "tasks" / f"{request_id}.json"
    attempt_store = AttemptStore(
        artifact_root / "cases" / request_id, request_id=request_id
    )
    metrics_path = artifact_root / "metrics" / f"{request_id}.json"
    record_path = artifact_root / "records" / f"{request_id}.json"
    records = attempt_store.records()
    latest = records[-1] if records else None
    canonical = select_canonical_attempt(records)
    should_launch = latest is None or latest.state == "RUNNING"
    if not should_launch and canonical is not None:
        should_launch = canonical.state == "FAILED" and retry_failed
    existing_record = _read_object(record_path) if record_path.is_file() else None
    if (
        not should_launch
        and existing_record is not None
        and existing_record.get("request_id") == request_id
        and (
            metrics_path.is_file()
            or (
                defer_evaluation
                and existing_record.get("case_state") in TERMINAL_CASE_STATES
                and existing_record.get("error") is None
            )
        )
    ):
        return existing_record

    attempt = None
    completed: subprocess.CompletedProcess[str] | None = None
    if should_launch:
        attempt = attempt_store.create(configuration_sha256=configuration_sha256)
        case_root = Path(attempt.case_root)
        process_path = case_root.parent / "process.json"
        command = _command(
            task_path,
            dataset_root,
            case_root,
            python_executable=python_executable,
            model=model,
            run_mode=run_mode,
            max_estimated_cost_usd=max_estimated_cost_usd,
            architecture_profile=architecture_profile,
            portfolio_expansion_enabled=portfolio_expansion_enabled,
        )
        try:
            completed = process_runner(
                command,
                cwd=_REPOSITORY_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception as error:
            raw_error = {
                "code": "campaign_process_error",
                "message": f"{type(error).__name__}: {error}",
            }
            sanitized = redact_secrets(raw_error)
            canonical_error = (
                sanitized if isinstance(sanitized, dict) else raw_error
            )
            _write_atomic(
                process_path,
                {
                    "schema_version": 1,
                    "request_id": request_id,
                    "command": command,
                    "returncode": None,
                    "stdout": "",
                    "stderr": canonical_error["message"],
                },
                replace=process_path.exists(),
            )
            _materialize_campaign_failure(
                task_path,
                case_root,
                request_id=request_id,
                stop_reason="campaign_process_error",
                error=canonical_error,
            )
        else:
            runtime_environment_path = case_root / "runtime_environment.json"
            runtime_environment = (
                _read_object(runtime_environment_path)
                if runtime_environment_path.is_file()
                else None
            )
            _write_atomic(
                process_path,
                {
                    "schema_version": 1,
                    "request_id": request_id,
                    "command": completed.args,
                    "returncode": completed.returncode,
                    "stdout": _bounded_output(completed.stdout),
                    "stderr": _bounded_output(completed.stderr),
                    "runtime_environment": runtime_environment,
                },
                replace=process_path.exists(),
            )
            if not case_root.exists():
                _materialize_campaign_failure(
                    task_path,
                    case_root,
                    request_id=request_id,
                    stop_reason="campaign_process_error",
                    error={
                        "code": "campaign_process_error",
                        "message": (
                            "case process exited without creating a canonical case"
                        ),
                    },
                )
        try:
            launched_state = read_case_state(case_root)
        except WorkbenchFailure:
            launched_state = None
        if (
            isinstance(launched_state, dict)
            and launched_state.get("state") in TERMINAL_CASE_STATES
        ):
            attempt_store.finalize(
                attempt.attempt_id,
                state=str(launched_state["state"]),
                stop_reason=(
                    str(launched_state["stop_reason"])
                    if launched_state.get("stop_reason") is not None
                    else None
                ),
                estimated_cost_usd=_case_estimated_cost(case_root),
            )

    canonical = attempt_store.write_canonical()
    state: object = None if canonical is None else canonical.state
    try:
        if canonical is None:
            raise WorkbenchFailure(
                "case_not_terminal", "campaign has no terminal attempt"
            )
        case_root = Path(canonical.case_root)
        case_state = read_case_state(case_root)
        state = case_state.get("state")
        if state not in TERMINAL_CASE_STATES:
            raise WorkbenchFailure(
                "case_not_terminal", "campaign case remains RUNNING"
            )
        if completed is not None and completed.returncode == 0 and state == "FAILED":
            # The lifecycle is authoritative; a zero shell status cannot promote it.
            pass
        if not defer_evaluation:
            metrics_recorder(
                case_root,
                reference_manifest,
                external_root,
                metrics_path,
                offline_evaluation=True,
                surface_sampling_seed=20260817,
                voxel_divisor=128,
                max_grid_voxels=250_000_000,
            )
        record = {
            "schema_version": 1,
            "request_id": request_id,
            "canonical_attempt_id": canonical.attempt_id,
            "canonical_case_root": str(case_root),
            "case_state": state,
            "case_stop_reason": case_state.get("stop_reason"),
            "process_attempted": attempt is not None or bool(records),
            "process_returncode": (
                None if completed is None else completed.returncode
            ),
            "evaluation_status": "PENDING" if defer_evaluation else "SCORED",
            "metrics_path": None if defer_evaluation else str(metrics_path.resolve()),
            "attempt_count": len(attempt_store.records()),
            "accumulated_estimated_cost_usd": attempt_store.accumulated_cost_usd,
            "error": None,
        }
    except Exception as error:
        record = {
            "schema_version": 1,
            "request_id": request_id,
            "case_state": state,
            "process_attempted": completed is not None or bool(attempt_store.records()),
            "process_returncode": (
                None if completed is None else completed.returncode
            ),
            "attempt_count": len(attempt_store.records()),
            "accumulated_estimated_cost_usd": attempt_store.accumulated_cost_usd,
            "metrics_path": None,
            "error": redact_secrets(
                {
                    "code": "campaign_case_error",
                    "message": f"{type(error).__name__}: {error}",
                }
            ),
        }
    _write_atomic(record_path, record, replace=record_path.exists())
    return record


def execute_campaign(
    parquet_path: Path,
    dataset_root: Path,
    artifact_root: Path,
    reference_manifest: Path,
    external_root: Path,
    *,
    authorization: CampaignAuthorization | None,
    max_workers: int = SCORE_FIRST_CAMPAIGN_CONCURRENCY,
    expected_case_count: int | None = 48,
    request_ids: list[str] | None = None,
    process_runner: ProcessRunner | None = None,
    metrics_recorder: MetricsRecorder = record_completed_case_metrics,
    python_executable: Path = Path(sys.executable),
    model: str = SCORE_FIRST_MODEL,
    run_mode: str = "strict",
    max_estimated_cost_usd: float = SCORE_FIRST_MAX_ESTIMATED_COST_USD,
    defer_evaluation: bool = False,
    retry_failed: bool = False,
    architecture_profile: str = SCORE_FIRST_ARCHITECTURE_PROFILE,
    portfolio_expansion_enabled: bool = False,
) -> list[dict[str, object]]:
    """Execute or resume one frozen campaign without semantic reruns."""

    if type(max_workers) is not int or not 1 <= max_workers <= 6:
        raise WorkbenchFailure(
            "invalid_parallelism", "campaign concurrency must be between one and six"
        )
    dataset = Path(dataset_root).resolve()
    references = Path(reference_manifest).resolve()
    external = Path(external_root).resolve()
    selected_process_runner = process_runner or _run_process_bounded
    root = Path(artifact_root).resolve()
    frozen_concurrency = max_workers
    manifest_path = root / "campaign_manifest.json"
    if manifest_path.exists():
        manifest = _read_object(manifest_path)
        configuration = manifest.get("configuration")
        if not isinstance(configuration, dict):
            raise WorkbenchFailure(
                "campaign_manifest_mismatch",
                "frozen campaign configuration is missing",
            )
        frozen_concurrency = configuration.get("maximum_concurrency")
        if (
            type(frozen_concurrency) is not int
            or not 1 <= frozen_concurrency <= 6
            or max_workers > frozen_concurrency
        ):
            raise WorkbenchFailure(
                "invalid_parallelism",
                "requested workers exceed the frozen campaign concurrency",
            )
    root, manifest_sha256, selected = _freeze_campaign(
        parquet_path,
        dataset,
        artifact_root,
        expected_case_count=expected_case_count,
        request_ids=request_ids,
        model=model,
        run_mode=run_mode,
        max_estimated_cost_usd=max_estimated_cost_usd,
        maximum_concurrency=frozen_concurrency,
        architecture_profile=architecture_profile,
        portfolio_expansion_enabled=portfolio_expansion_enabled,
    )
    if authorization is None:
        raise WorkbenchFailure(
            "paid_execution_not_authorized",
            "campaign requires the frozen manifest digest at runtime",
        )
    if (
        authorization.campaign_id != CAMPAIGN_ID
        or authorization.manifest_sha256 != manifest_sha256
    ):
        raise WorkbenchFailure(
            "authorization_mismatch",
            "authorization does not match this frozen campaign manifest",
        )

    records_by_id: dict[str, dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _case_record,
                request_id,
                artifact_root=root,
                dataset_root=dataset,
                reference_manifest=references,
                external_root=external,
                process_runner=selected_process_runner,
                metrics_recorder=metrics_recorder,
                python_executable=python_executable,
                model=model,
                run_mode=run_mode,
                max_estimated_cost_usd=max_estimated_cost_usd,
                defer_evaluation=defer_evaluation,
                configuration_sha256=manifest_sha256,
                retry_failed=retry_failed,
                architecture_profile=architecture_profile,
                portfolio_expansion_enabled=portfolio_expansion_enabled,
            ): request_id
            for request_id in selected
        }
        for future in as_completed(futures):
            request_id = futures[future]
            try:
                records_by_id[request_id] = future.result()
            except Exception as error:
                records_by_id[request_id] = {
                    "schema_version": 1,
                    "request_id": request_id,
                    "case_state": None,
                    "process_attempted": None,
                    "process_returncode": None,
                    "metrics_path": None,
                    "error": redact_secrets(
                        {
                            "code": "campaign_worker_error",
                            "message": f"{type(error).__name__}: {error}",
                        }
                    ),
                }
    records = [records_by_id[request_id] for request_id in selected]
    _write_atomic(
        root / "campaign_results.json",
        {
            "schema_version": 1,
            "campaign_id": CAMPAIGN_ID,
            "evaluation_status": "PENDING" if defer_evaluation else "SCORED",
            "records": records,
        },
        replace=(root / "campaign_results.json").exists(),
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument(
        "--parallel-runs", type=int, default=SCORE_FIRST_CAMPAIGN_CONCURRENCY
    )
    parser.add_argument("--expected-case-count", type=int, default=48)
    parser.add_argument("--request-id", action="append", dest="request_ids")
    parser.add_argument("--model", default=SCORE_FIRST_MODEL)
    parser.add_argument("--run-mode", default="strict")
    parser.add_argument(
        "--architecture-profile",
        choices=ARCHITECTURE_PROFILES,
        default=SCORE_FIRST_ARCHITECTURE_PROFILE,
    )
    parser.add_argument(
        "--portfolio-expansion-enabled",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="allow one Reviewer-directed expansion in the late-commitment profile (default: disabled)",
    )
    parser.add_argument(
        "--max-estimated-cost-usd",
        type=float,
        default=SCORE_FIRST_MAX_ESTIMATED_COST_USD,
    )
    parser.add_argument(
        "--defer-evaluation",
        action="store_true",
        help="record terminal generation results without running the evaluator",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="authorize one new attempt for terminal failed cases",
    )
    parser.add_argument("--execute-paid", action="store_true")
    parser.add_argument("--authorization-campaign-id")
    parser.add_argument("--authorization-manifest-sha256")
    args = parser.parse_args()
    if not args.execute_paid:
        print(
            json.dumps(
                prepare_campaign(
                    args.parquet,
                    args.dataset_root,
                    args.artifact_root,
                    expected_case_count=args.expected_case_count,
                    request_ids=args.request_ids,
                    model=args.model,
                    run_mode=args.run_mode,
                    max_estimated_cost_usd=args.max_estimated_cost_usd,
                    maximum_concurrency=args.parallel_runs,
                    architecture_profile=args.architecture_profile,
                    portfolio_expansion_enabled=args.portfolio_expansion_enabled,
                )
            )
        )
        return
    records = execute_campaign(
        args.parquet,
        args.dataset_root,
        args.artifact_root,
        args.reference_manifest,
        args.external_root,
        authorization=CampaignAuthorization(
            str(args.authorization_campaign_id or ""),
            str(args.authorization_manifest_sha256 or ""),
        ),
        max_workers=args.parallel_runs,
        expected_case_count=args.expected_case_count,
        request_ids=args.request_ids,
        model=args.model,
        run_mode=args.run_mode,
        max_estimated_cost_usd=args.max_estimated_cost_usd,
        defer_evaluation=args.defer_evaluation,
        retry_failed=args.retry_failed,
        architecture_profile=args.architecture_profile,
        portfolio_expansion_enabled=args.portfolio_expansion_enabled,
    )
    print(json.dumps({"campaign_id": CAMPAIGN_ID, "records": records}))


if __name__ == "__main__":
    main()
