"""Prepare, preflight, and run one autonomous OpenAI CAD workbench case."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import openai
import pandas as pd
from openai import OpenAI

from .budget import BudgetGuard
from .case_lifecycle import CaseLifecycle
from .context import WorkbenchService
from .contracts import TaskSpec, WorkbenchFailure
from .controller import WorkbenchController
from .inference_sandbox import (
    build_inference_sandbox_policy,
    verify_sandbox_support,
)
from .openai_config import (
    ARCHITECTURE_PROFILES,
    RUN_MODES,
    OpenAIOrchestratorConfig,
    SCORE_FIRST_ARCHITECTURE_PROFILE,
    SCORE_FIRST_MAX_ESTIMATED_COST_USD,
    SCORE_FIRST_MODEL,
    SUPPORTED_OPENAI_MODELS,
)
from .openai_orchestrator import (
    OpenAIOrchestrator,
    OrchestrationResult,
    ResponsesTransport,
)
from .run_ledger import RunLedger, redact_secrets
from .runtime import WorkbenchRuntime
from .task_loader import load_task_json, load_text_task
from .worker import PersistentWorker

_SAFE_PARQUET_COLUMNS = (
    "request",
    "request_text",
    "request_type",
    "file_name",
    "brep_start_path",
    "views",
)


@dataclass(frozen=True, slots=True)
class PreflightResult:
    ok: bool
    metadata: dict[str, object]
    error: dict[str, object] | None = None

    def to_data(self) -> dict[str, object]:
        return {"ok": self.ok, "metadata": self.metadata, "error": self.error}


def prepare_task_json(
    parquet_path: Path,
    request_id: str,
    dataset_root: Path,
    output_path: Path,
) -> TaskSpec:
    """Extract only allowlisted inference fields for one exact request ID."""

    parquet = Path(parquet_path).resolve()
    root = Path(dataset_root).resolve()
    output = Path(output_path).resolve()
    if output.exists():
        raise WorkbenchFailure(
            "task_output_exists",
            "normalized task output already exists",
            details={"output_path": str(output)},
        )
    try:
        frame = pd.read_parquet(parquet, columns=list(_SAFE_PARQUET_COLUMNS))
    except Exception as error:
        raise WorkbenchFailure(
            "invalid_dataset", f"cannot read safe task columns: {error}"
        ) from error
    matches = frame.loc[frame["request"] == request_id]
    if len(matches) == 0:
        raise WorkbenchFailure(
            "task_not_found", "request ID is not present in the Parquet file"
        )
    if len(matches) != 1:
        raise WorkbenchFailure(
            "duplicate_task",
            "request ID occurs more than once in the Parquet file",
            details={"match_count": len(matches)},
        )
    row = {column: matches.iloc[0][column] for column in _SAFE_PARQUET_COLUMNS}
    task = load_text_task(row, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(task.to_data(), stream, indent=2, sort_keys=True)
            stream.write("\n")
    except FileExistsError as error:
        raise WorkbenchFailure(
            "task_output_exists", "normalized task output already exists"
        ) from error
    return task


def preflight(
    config: OpenAIOrchestratorConfig,
    *,
    network: bool,
    client: object | None = None,
) -> PreflightResult:
    metadata: dict[str, object] = {
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "run_mode": config.run_mode,
        "openai_sdk_version": openai.__version__,
        "network_checked": False,
        "api_key_present": bool(os.environ.get("OPENAI_API_KEY")),
        "inference_sandbox": verify_sandbox_support(),
    }
    if not metadata["api_key_present"]:
        return PreflightResult(
            False,
            metadata,
            WorkbenchFailure("missing_api_key", "OPENAI_API_KEY is not set").to_data(),
        )
    sandbox = metadata["inference_sandbox"]
    assert isinstance(sandbox, dict)
    if config.run_mode in {"strict", "submission"} and not sandbox.get(
        "supported"
    ):
        return PreflightResult(
            False,
            metadata,
            WorkbenchFailure(
                "inference_isolation_unavailable",
                "strict and submission runs require Landlock filesystem isolation",
                details=sandbox,
            ).to_data(),
        )
    if not network:
        return PreflightResult(True, metadata)
    try:
        api_client = client or OpenAI(
            timeout=config.api_timeout_seconds,
            max_retries=config.api_max_retries,
        )
        model = api_client.models.retrieve(config.model)
        metadata["network_checked"] = True
        metadata["model_access"] = getattr(model, "id", config.model)
        return PreflightResult(True, metadata)
    except Exception as error:
        safe_message = redact_secrets(f"{type(error).__name__}: {error}")
        metadata["network_checked"] = True
        details = {
            "status_code": getattr(error, "status_code", None),
            "request_id": getattr(error, "request_id", None),
        }
        failure = WorkbenchFailure(
            "network_preflight_failed", str(safe_message), details=details
        )
        return PreflightResult(False, metadata, failure.to_data())


def _cleanup_run_resources(
    worker: PersistentWorker | None,
    service: WorkbenchService | None,
    ledger: RunLedger | None,
) -> None:
    resources = (
        ("persistent_worker", None if worker is None else worker.shutdown),
        ("workbench_service", None if service is None else service.close),
    )
    for resource, cleanup in resources:
        if cleanup is None:
            continue
        try:
            cleanup()
        except Exception as error:
            if ledger is not None:
                try:
                    ledger.append(
                        {
                            "kind": "cleanup_error",
                            "resource": resource,
                            "message": f"{type(error).__name__}: {error}",
                        }
                    )
                except Exception:
                    # Cleanup reporting must not replace the primary outcome.
                    pass


def run_one_case(
    task_json: Path,
    dataset_root: Path,
    case_root: Path,
    *,
    config: OpenAIOrchestratorConfig | None = None,
    transport: ResponsesTransport | None = None,
    python_executable: Path | None = None,
    trial_timeout_seconds: float = 60.0,
    render_size: int = 1024,
    output_root: Path | None = None,
    user_id: str | None = None,
) -> OrchestrationResult:
    selected_config = config or OpenAIOrchestratorConfig.live_one_case()
    if transport is None:
        local = preflight(selected_config, network=False)
        if not local.ok:
            assert local.error is not None
            raise WorkbenchFailure(
                str(local.error["code"]), str(local.error["message"])
            )
    root = Path(case_root).resolve()
    if root.exists():
        raise WorkbenchFailure(
            "case_root_exists",
            "case root already exists; choose a new run directory",
            details={"case_root": str(root)},
        )
    task = load_task_json(task_json, dataset_root)
    root.mkdir(parents=True)
    lifecycle = CaseLifecycle.start(root, task_id=task.task_id)
    controller: WorkbenchController | None = None
    service: WorkbenchService | None = None
    worker: PersistentWorker | None = None
    ledger: RunLedger | None = None
    phase = "preflight"
    try:
        controller = WorkbenchController.start(
            task,
            root,
            python_executable=Path(python_executable or sys.executable),
            trial_timeout_seconds=trial_timeout_seconds,
            render_size=(render_size, render_size),
            packet_output_root=output_root,
            packet_user_id=user_id or selected_config.model,
            packet_run_mode=selected_config.run_mode,
        )
        with (root / "runtime_environment.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "schema_version": 1,
                    "display": os.environ.get("DISPLAY"),
                    "pid": os.getpid(),
                    "parent_pid": os.getppid(),
                    "xauthority_present": "XAUTHORITY" in os.environ,
                },
                stream,
                indent=2,
                sort_keys=True,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sandbox_support = verify_sandbox_support()
        if selected_config.run_mode in {
            "strict",
            "submission",
        } and not sandbox_support["supported"]:
            raise WorkbenchFailure(
                "inference_isolation_unavailable",
                "strict and submission runs require Landlock filesystem isolation",
                details=sandbox_support,
            )
        sandbox_policy = None
        if sandbox_support["supported"]:
            repository_data = Path(__file__).resolve().parents[2] / "data"
            sandbox_policy = build_inference_sandbox_policy(
                controller.store.root,
                writable_roots=(controller.store.root / "intent",),
                denied_roots=(Path(dataset_root), repository_data),
            )
            controller.configure_inference_sandbox(sandbox_policy)
        guard = BudgetGuard(
            max_trials=selected_config.max_candidate_trials,
            max_renders=selected_config.max_interactive_renders,
            max_wall_time_seconds=selected_config.max_wall_time_seconds,
        )
        service = WorkbenchService(
            controller,
            viewport_size=(render_size, render_size),
            budget_guard=guard,
            allow_worker_finish=False,
            run_mode=selected_config.run_mode,
            architecture_profile=selected_config.architecture_profile,
        )
        worker = PersistentWorker(
            controller.store.root,
            service,
            response_timeout_seconds=selected_config.worker_timeout_seconds,
            sandbox_policy=sandbox_policy,
        ).start()
        runtime = WorkbenchRuntime(controller, service, worker)
        ledger = RunLedger.initialize(
            controller.store.root,
            task_id=task.task_id,
            config=selected_config,
        )
        phase = "orchestration"
        result = OpenAIOrchestrator(
            runtime,
            selected_config,
            ledger,
            transport=transport,
        ).run()
    except BaseException as error:
        _cleanup_run_resources(worker, service, ledger)
        raw_error = (
            error.to_data()
            if isinstance(error, WorkbenchFailure)
            else {
                "code": "unhandled_exception",
                "message": f"{type(error).__name__}: {error}",
                "details": {},
            }
        )
        sanitized = redact_secrets(raw_error)
        try:
            lifecycle.finish(
                "FAILED",
                stop_reason=f"{phase}_failure",
                error=sanitized if isinstance(sanitized, dict) else None,
            )
        except Exception as lifecycle_error:
            error.add_note(
                "case lifecycle could not record FAILED: "
                f"{type(lifecycle_error).__name__}: {lifecycle_error}"
            )
        raise
    _cleanup_run_resources(worker, service, ledger)
    lifecycle.finish(
        "SUCCEEDED" if result.success else "FAILED",
        stop_reason=result.stop_reason,
        error=result.error,
    )
    return result


def _emit(payload: dict[str, object]) -> int:
    print(json.dumps(redact_secrets(payload), ensure_ascii=False, sort_keys=True))
    return 0 if payload.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-task")
    prepare.add_argument("--parquet", type=Path, required=True)
    prepare.add_argument("--request-id", required=True)
    prepare.add_argument("--dataset-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    check = subparsers.add_parser("preflight")
    check.add_argument("--network", action="store_true")
    check.add_argument(
        "--model",
        choices=SUPPORTED_OPENAI_MODELS,
        default=SCORE_FIRST_MODEL,
    )
    run = subparsers.add_parser("run")
    run.add_argument(
        "--model",
        choices=SUPPORTED_OPENAI_MODELS,
        default=SCORE_FIRST_MODEL,
    )
    run.add_argument("--run-mode", choices=RUN_MODES, default="strict")
    run.add_argument(
        "--architecture-profile",
        choices=ARCHITECTURE_PROFILES,
        default=SCORE_FIRST_ARCHITECTURE_PROFILE,
        help="Harness authority path (default: late_commitment_portfolio_v2)",
    )
    run.add_argument("--task-json", type=Path, required=True)
    run.add_argument("--dataset-root", type=Path, required=True)
    run.add_argument("--case-root", type=Path, required=True)
    run.add_argument(
        "--output-root",
        type=Path,
        help="Original benchmark packet root (defaults to <case-root>/final)",
    )
    run.add_argument(
        "--user-id",
        help="Original settings userId (defaults to the selected model name)",
    )
    run.add_argument("--trial-timeout", type=float, default=60.0)
    run.add_argument("--render-size", type=int, default=1024)
    run.add_argument(
        "--max-estimated-cost-usd",
        type=float,
        default=SCORE_FIRST_MAX_ESTIMATED_COST_USD,
        help="Per-run estimated API cost ceiling in USD (default: 10.0)",
    )
    run.add_argument(
        "--portfolio-expansion-enabled",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow one Reviewer-directed portfolio expansion (default: disabled)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prepare-task":
            task = prepare_task_json(
                args.parquet, args.request_id, args.dataset_root, args.output
            )
            payload = {"ok": True, "result": task.to_data(), "error": None}
        elif args.command == "preflight":
            config = OpenAIOrchestratorConfig.live_one_case(model=args.model)
            result = preflight(config, network=args.network)
            payload = {
                "ok": result.ok,
                "result": result.metadata,
                "error": result.error,
            }
        else:
            config = OpenAIOrchestratorConfig.live_one_case(
                model=args.model,
                run_mode=args.run_mode,
                architecture_profile=args.architecture_profile,
            )
            config = replace(
                config,
                max_estimated_cost_usd=args.max_estimated_cost_usd,
                portfolio_expansion_enabled=args.portfolio_expansion_enabled,
            )
            result = run_one_case(
                args.task_json,
                args.dataset_root,
                args.case_root,
                config=config,
                trial_timeout_seconds=args.trial_timeout,
                render_size=args.render_size,
                output_root=args.output_root,
                user_id=args.user_id,
            )
            payload = {
                "ok": result.success,
                "result": result.to_data(),
                "error": result.error,
            }
    except WorkbenchFailure as error:
        payload = {"ok": False, "result": None, "error": error.to_data()}
    except Exception as error:
        payload = {
            "ok": False,
            "result": None,
            "error": {
                "code": "internal_error",
                "message": f"{type(error).__name__}: {error}",
                "details": {},
            },
        }
    return _emit(payload)


if __name__ == "__main__":
    raise SystemExit(main())
