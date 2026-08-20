#!/usr/bin/env python3
"""Run one named harness condition across the canonical Public-48 requests."""

from __future__ import annotations

import argparse
import faulthandler
import itertools
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

from experiments.public48.cases import DATA, ROOT, Case, load_cases
from experiments.public48.conditions import (
    COLOR_VIEW_CONDITIONS,
    CONDITION_ROUTE_NAMES,
    CONFIGURABLE_ROUTE_NAMES,
    CONDITIONS,
    LIVE_MODEL_CONDITIONS,
    HarnessBuilder,
)
from src.harnesses.neuralcad.active_perception import PerceptionPacket
from src.harnesses.neuralcad.grounded_views import (
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.live_models import (
    apply_model_provider,
    load_env_value,
    provider_api_key_names,
)
from src.harnesses.neuralcad.models import EditTask, HarnessResult
from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

DEFAULT_CASE_TIMEOUT_SECONDS = 900
MINIMUM_WATCHDOG_SECONDS = 120
CHILD_TERMINATION_GRACE_SECONDS = 15.0
CHILD_EXIT_GRACE_SECONDS = 60.0

# The dataset ships one colour render per camera, named in its own convention, and
# that convention is not the harness's. Which camera each file actually came from
# is derived per source below; this tuple only fixes the order they are read in.
DATASET_VIEW_ORDER = (
    "toprightiso",
    "front",
    "back",
    "top",
    "bottom",
    "left",
    "right",
)
UNKNOWN_CAMERA_LABEL = "unknown_camera"
# Silhouette matching constants. The two gates are measured, not chosen: over the
# forty-eight Public-48 sources every correctly matched view scores at least 0.931
# outline agreement and a single view's score moves by at most 0.13 under
# rasterisation and ink-threshold perturbation, which puts the floor at 0.80; and
# the gap between the largest residual tie (0.0005) and the smallest decisive
# hypothesis margin (0.0158) is empty, which puts the tolerance at 0.005.
DERIVATION_RENDER_PX = 256
SILHOUETTE_PX = 160
SILHOUETTE_INK_LEVELS = 4.0
VIEW_MATCH_FLOOR = 0.80
HYPOTHESIS_TOLERANCE = 0.005


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--only-request", action="append")
    parser.add_argument("--allow-live-models", action="store_true")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--no-observation-cache", action="store_true")
    parser.add_argument("--skip-render-preflight", action="store_true")
    parser.add_argument(
        "--case-timeout-seconds",
        type=int,
        default=DEFAULT_CASE_TIMEOUT_SECONDS,
        help=(
            "Wall-clock bound for one case. Each bounded case runs in a killable "
            "child process. Zero runs cases in-process without a bound and keeps "
            "only the hang watchdog."
        ),
    )
    parser.add_argument(
        "--disable-route",
        action="append",
        choices=CONFIGURABLE_ROUTE_NAMES,
        default=[],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    condition = str(args.condition)
    case_timeout = int(args.case_timeout_seconds)
    if case_timeout < 0:
        raise ValueError("--case-timeout-seconds cannot be negative")
    requested_disabled = frozenset(str(name) for name in args.disable_route)
    unavailable = requested_disabled - CONDITION_ROUTE_NAMES.get(
        condition,
        frozenset(),
    )
    if unavailable:
        raise ValueError(
            f"Routes are not configurable for condition {condition}: "
            + ", ".join(sorted(unavailable))
        )
    disabled_routes = tuple(
        name for name in CONFIGURABLE_ROUTE_NAMES if name in requested_disabled
    )
    if condition in LIVE_MODEL_CONDITIONS and not args.allow_live_models:
        raise RuntimeError(
            f"Condition {condition} requires explicit --allow-live-models"
        )
    if args.skip_render_preflight and condition in LIVE_MODEL_CONDITIONS:
        raise RuntimeError(
            "--skip-render-preflight is restricted to offline conditions"
        )
    api_key = _api_key(condition, args.env_file)
    if not args.skip_render_preflight:
        _rendering_preflight()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    _validate_existing_summary(
        output / "summary.json",
        condition,
        disabled_routes,
    )

    cases = load_cases()
    requested = set(args.only_request or ())
    unknown = requested - {case.request_id for case in cases}
    if unknown:
        raise ValueError("Unknown request IDs: " + ", ".join(sorted(unknown)))
    selected = [case for case in cases if not requested or case.request_id in requested]
    builder = CONDITIONS[condition]

    records: list[dict[str, Any]] = []
    # A forked case process inherits every OS thread state of this parent. The
    # parent must therefore never run OpenCascade meshing: a live OSD_ThreadPool
    # at fork time deadlocks the child inside its first mesh call.
    thread_baseline = _os_thread_count()
    for completed, case in enumerate(selected, start=1):
        case_root = output / "cases" / f"{case.index:02d}-{_safe(case.request_id)}"
        summary_path = case_root / "case_summary.json"
        resumed = summary_path.is_file()
        if resumed:
            record = _read_object(summary_path)
            if record.get("condition") != condition:
                raise ValueError(f"Condition mismatch in {summary_path}")
        else:
            case_root.mkdir(parents=True, exist_ok=True)
            run_dir = _new_run_dir(case_root)
            thread_baseline = _report_thread_growth(thread_baseline, case_timeout)
            record = _bounded_case_record(
                case,
                run_dir,
                condition,
                builder,
                api_key,
                disabled_routes=requested_disabled,
                no_observation_cache=args.no_observation_cache,
                timeout_seconds=case_timeout,
            )
            _write_json(summary_path, record)
        records.append(record)
        _write_json(
            output / "progress.json",
            {
                "condition": condition,
                "disabled_routes": list(disabled_routes),
                "completed": completed,
                "selected": len(selected),
                "status_counts": _counts(records, "status"),
                "causal_counts": _counts(records, "causal_class"),
            },
        )
        print(
            json.dumps(
                {
                    "condition": condition,
                    "index": case.index,
                    "request_id": case.request_id,
                    "status": record.get("status"),
                    "failure_stage": record.get("failure_stage"),
                    "causal_class": record.get("causal_class"),
                    "elapsed_seconds": record.get("elapsed_seconds"),
                    "resumed": resumed,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    payload: dict[str, Any] = {
        "condition": condition,
        "disabled_routes": list(disabled_routes),
        "case_timeout_seconds": case_timeout,
        "parent_thread_count": thread_baseline,
        "created_utc": datetime.now(UTC).isoformat(),
        "source_only": True,
        "ground_truth_opened": False,
        "git": _git_state(),
        "case_count": len(records),
        "status_counts": _counts(records, "status"),
        "causal_counts": _counts(records, "causal_class"),
        "failure_stage_counts": _counts(records, "failure_stage"),
        "model_calls": _sum_model_calls(records),
        "route_trial_status_counts": _route_trial_status_counts(records),
        "route_yield": _route_yield(records),
        "winning_route_counts": _counts(records, "selected_route"),
        "selection_rule_counts": _counts(records, "selection_rule"),
        "magnitude_tiebreak_wins": sum(
            record.get("selection_rule") == "magnitude_tiebreak" for record in records
        ),
        "results": records,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    summary_path = output / "summary.json"
    _write_json(summary_path, payload)
    print(summary_path)


def _bounded_case_record(
    case: Case,
    run_dir: Path,
    condition: str,
    builder: HarnessBuilder,
    api_key: str | None,
    *,
    disabled_routes: frozenset[str],
    no_observation_cache: bool,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Run one case under a wall-clock bound that can never abort the batch."""

    watchdog_seconds = _watchdog_seconds(timeout_seconds)
    started = time.monotonic()
    if timeout_seconds <= 0:
        try:
            with _hang_watchdog(watchdog_seconds):
                return _run_case(
                    case,
                    run_dir,
                    condition,
                    builder,
                    api_key,
                    disabled_routes=disabled_routes,
                    no_observation_cache=no_observation_cache,
                )
        except Exception as exc:  # noqa: BLE001 - batch failures remain evidence
            return _orchestration_record(
                case,
                condition,
                run_dir,
                f"{type(exc).__name__}: {exc}",
            )

    outcome, payload = _run_case_in_child(
        case,
        run_dir,
        condition,
        builder,
        api_key,
        disabled_routes=disabled_routes,
        no_observation_cache=no_observation_cache,
        timeout_seconds=timeout_seconds,
        watchdog_seconds=watchdog_seconds,
    )
    elapsed = time.monotonic() - started
    if outcome == "record":
        record = json.loads(payload)
        if not isinstance(record, dict):
            raise TypeError("A case process must return a JSON object")
        record["elapsed_seconds"] = round(elapsed, 3)
        return record
    if outcome == "error":
        record = _orchestration_record(case, condition, run_dir, payload)
        record["elapsed_seconds"] = round(elapsed, 3)
        return record
    return _unbounded_case_record(
        case,
        condition,
        run_dir,
        failure_stage="timeout" if outcome == "timeout" else "case_process",
        error=payload,
        elapsed=elapsed,
        timeout_seconds=timeout_seconds,
    )


def _run_case_in_child(
    case: Case,
    run_dir: Path,
    condition: str,
    builder: HarnessBuilder,
    api_key: str | None,
    *,
    disabled_routes: frozenset[str],
    no_observation_cache: bool,
    timeout_seconds: int,
    watchdog_seconds: float,
) -> tuple[str, str]:
    """Execute one case in a forked child that a hung C call cannot outlive."""

    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_case_child,
        args=(
            sender,
            case,
            run_dir,
            condition,
            builder,
            api_key,
            disabled_routes,
            no_observation_cache,
            watchdog_seconds,
        ),
        daemon=True,
    )
    process.start()
    sender.close()
    payload: tuple[str, str] | None = None
    deadline = time.monotonic() + timeout_seconds
    try:
        while payload is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            alive = process.is_alive()
            if receiver.poll(min(remaining, 1.0)):
                try:
                    payload = receiver.recv()
                except EOFError:
                    break
                break
            if not alive:
                break
    finally:
        receiver.close()

    if payload is None:
        if process.is_alive():
            _terminate(process)
            return (
                "timeout",
                f"Case exceeded the {timeout_seconds}s wall-clock bound and its "
                f"process (pid {process.pid}) was terminated.",
            )
        process.join(CHILD_TERMINATION_GRACE_SECONDS)
        return (
            "process",
            "The case process exited without returning a record "
            f"(exit code {process.exitcode}).",
        )

    process.join(CHILD_EXIT_GRACE_SECONDS)
    if process.is_alive():
        _terminate(process)
    kind, body = payload
    return (str(kind), str(body))


def _case_child(
    sender: Any,
    case: Case,
    run_dir: Path,
    condition: str,
    builder: HarnessBuilder,
    api_key: str | None,
    disabled_routes: frozenset[str],
    no_observation_cache: bool,
    watchdog_seconds: float,
) -> None:
    """Child entry point: return one serialized case record or one traceback."""

    try:
        with _hang_watchdog(watchdog_seconds):
            record = _run_case(
                case,
                run_dir,
                condition,
                builder,
                api_key,
                disabled_routes=disabled_routes,
                no_observation_cache=no_observation_cache,
            )
        sender.send(("record", json.dumps(record, sort_keys=True, allow_nan=False)))
    except BaseException:  # noqa: BLE001 - every child failure is batch evidence
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        try:
            sender.send(("error", error))
        except Exception:  # noqa: BLE001 - the parent records the silent exit
            pass
    finally:
        sender.close()


def _terminate(process: Any) -> None:
    """Kill a case process even when it is stuck inside an OpenCascade call."""

    process.terminate()
    process.join(CHILD_TERMINATION_GRACE_SECONDS)
    if process.is_alive():
        process.kill()
        process.join(CHILD_TERMINATION_GRACE_SECONDS)


def _safe_model_calls(run_dir: Path) -> dict[str, int]:
    """Read provider accounting from a trace a killed case may have truncated."""

    try:
        return _model_calls(run_dir)
    except Exception:  # noqa: BLE001 - a killed case still needs a valid summary
        return {
            "count": 0,
            "errors": 0,
            "duration_ms": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }


def _os_thread_count() -> int:
    """Count this process's OS threads, which a forked child inherits state from."""

    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Threads:"):
                return int(line.split()[1])
    except Exception:  # noqa: BLE001 - telemetry must never break a batch
        return -1
    return -1


def _report_thread_growth(baseline: int, timeout_seconds: int) -> int:
    """Surface parent thread growth, which makes forked case processes unsafe."""

    if timeout_seconds <= 0 or baseline <= 0:
        return baseline
    current = _os_thread_count()
    if current <= baseline:
        return baseline
    print(
        json.dumps(
            {
                "warning": "parent_thread_growth_before_fork",
                "baseline_threads": baseline,
                "current_threads": current,
                "risk": (
                    "A forked case process can deadlock inside OpenCascade when "
                    "the parent holds live worker threads."
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return current


def _watchdog_seconds(timeout_seconds: int) -> float:
    if timeout_seconds <= 0:
        return float(MINIMUM_WATCHDOG_SECONDS)
    return float(max(MINIMUM_WATCHDOG_SECONDS, timeout_seconds / 2))


@contextmanager
def _hang_watchdog(seconds: float) -> Iterator[bool]:
    """Dump a full stack trace to stderr while a case is still hanging."""

    armed = False
    try:
        faulthandler.enable()
        faulthandler.dump_traceback_later(seconds, exit=False, repeat=True)
        armed = True
    except Exception:  # noqa: BLE001 - diagnosis must never break a batch
        armed = False
    try:
        yield armed
    finally:
        if armed:
            faulthandler.cancel_dump_traceback_later()


def _orchestration_record(
    case: Case,
    condition: str,
    run_dir: Path,
    error: str,
) -> dict[str, Any]:
    return {
        **_case_fields(case),
        "condition": condition,
        "status": "failed",
        "failure_stage": "orchestration",
        "error": error,
        "causal_class": "orchestration",
        "candidate_step": None,
        "candidate_stl": None,
        "model_calls": _safe_model_calls(run_dir),
        "trace_dir": str(run_dir),
        "prior_incomplete_run_count": len(_prior_runs(run_dir.parent)) - 1,
    }


def _unbounded_case_record(
    case: Case,
    condition: str,
    run_dir: Path,
    *,
    failure_stage: str,
    error: str,
    elapsed: float,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Record a killed case so the batch stays resumable and fully scored."""

    candidate_step, candidate_stl, disposition, selected_route = _killed_case_candidate(
        case,
        run_dir,
    )
    return {
        **_case_fields(case),
        "condition": condition,
        "source_sha256": file_sha256(case.source_step),
        "status": "failed",
        "failure_stage": failure_stage,
        "error": error,
        "causal_class": failure_stage,
        "timeout_seconds": timeout_seconds,
        "elapsed_seconds": round(elapsed, 3),
        "candidate_disposition": disposition,
        "selected_route": selected_route,
        "candidate_step": candidate_step,
        "candidate_stl": candidate_stl,
        "model_calls": _safe_model_calls(run_dir),
        "trace_dir": str(run_dir.resolve()),
        "prior_incomplete_run_count": len(_prior_runs(run_dir.parent)) - 1,
    }


def _killed_case_candidate(
    case: Case,
    run_dir: Path,
) -> tuple[str, str | None, str, str | None]:
    """Prefer an already published candidate, else the unedited source geometry."""

    published_step = run_dir / "candidate.step"
    if published_step.is_file():
        published_stl = run_dir / "candidate.stl"
        try:
            portfolio = _read_optional(run_dir / "portfolio.json")
        except Exception:  # noqa: BLE001 - a killed case can truncate a trace
            portfolio = {}
        selected_route = portfolio.get("selected_route")
        return (
            str(published_step.resolve()),
            str(published_stl.resolve()) if published_stl.is_file() else None,
            _published_disposition(portfolio, selected_route),
            selected_route if isinstance(selected_route, str) else None,
        )
    source_stl = (DATA / case.source_stl_rel).resolve()
    return (
        str(case.source_step.resolve()),
        str(source_stl) if source_stl.is_file() else None,
        "source_fallback",
        None,
    )


def _published_disposition(portfolio: dict[str, Any], selected_route: Any) -> str:
    trials = portfolio.get("trials")
    if isinstance(trials, list) and isinstance(selected_route, str):
        for trial in trials:
            if not isinstance(trial, dict) or trial.get("route") != selected_route:
                continue
            disposition = trial.get("disposition")
            if isinstance(disposition, str) and disposition:
                return disposition
    return "best_effort"


def _run_case(
    case: Case,
    run_dir: Path,
    condition: str,
    builder: HarnessBuilder,
    api_key: str | None,
    *,
    disabled_routes: frozenset[str],
    no_observation_cache: bool,
) -> dict[str, Any]:
    source_views = (
        _appearance_views(case.source_step, run_dir.parent)
        if condition in COLOR_VIEW_CONDITIONS
        else {}
    )
    task = EditTask(
        request_id=case.request_id,
        instruction=case.instruction,
        step_path=case.source_step,
        source_views=source_views,
        metadata={
            "experiment": "public48_measurement_spine_phase0",
            "condition": condition,
            "batch": case.batch,
            "difficulty": case.difficulty,
            "source_only": True,
            "source_stl_path": str((DATA / case.source_stl_rel).resolve()),
            "no_observation_cache": no_observation_cache,
        },
    )
    result = builder(api_key, disabled_routes).run(task, run_dir)
    return _record(case, condition, run_dir, result)


def _record(
    case: Case,
    condition: str,
    run_dir: Path,
    result: HarnessResult,
) -> dict[str, Any]:
    interpretation = _read_optional(
        run_dir / "semantic_discovery" / "02_interpretation.json"
    )
    hypotheses = [
        item for item in interpretation.get("hypotheses", []) if isinstance(item, dict)
    ]
    packet_path = run_dir / "active_perception" / "04_perception_packet.json"
    packet = (
        PerceptionPacket.model_validate_json(packet_path.read_text(encoding="utf-8"))
        if packet_path.is_file()
        else None
    )
    planning_task = _read_optional(run_dir / "planning_task.json")
    grounding = planning_task.get("grounding")
    groups = (
        grounding.get("candidate_groups", []) if isinstance(grounding, dict) else []
    )
    selected_ids = tuple(packet.selected_group_ids) if packet else ()
    selected_groups = [
        _public_group(group)
        for group in groups
        if isinstance(group, dict) and group.get("group_id") in selected_ids
    ]
    execution = result.execution
    certification = result.certification
    plan_operations = (
        [step.operation.value for step in result.plan.steps] if result.plan else []
    )
    source_sha256 = (
        result.snapshot.source_sha256
        if result.snapshot is not None
        else file_sha256(case.source_step)
    )
    candidate_step = result.candidate_step or (
        execution.output_step_path if execution else None
    )
    candidate_stl = result.candidate_stl or (
        execution.output_stl_path if execution else None
    )
    portfolio = _read_optional(run_dir / "portfolio.json")
    return {
        **_case_fields(case),
        "condition": condition,
        "source_sha256": source_sha256,
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "causal_class": _causal_class(result),
        "decision_class": interpretation.get("decision_class"),
        "semantic_queries": [item.get("geometry_query") for item in hypotheses],
        "semantic_roles": [item.get("target_role") for item in hypotheses],
        "candidate_group_count": len(groups),
        "perception_outcome": packet.outcome.value if packet else None,
        "selected_group_ids": list(selected_ids),
        "selected_groups": selected_groups,
        "plan_operations": plan_operations,
        "plan_step_count": len(result.plan.steps) if result.plan else 0,
        "variant_count": len(result.plan_variants),
        "variant_trial_count": len(result.variant_trials),
        "execution_valid": execution.valid if execution else None,
        "execution_complete": execution.complete if execution else None,
        "source_solids": execution.source_solids if execution else None,
        "output_solids": execution.output_solids if execution else None,
        "volume_delta_mm3": execution.volume_delta_mm3 if execution else None,
        "roundtrip_volume_drift_mm3": (
            execution.roundtrip_volume_drift_mm3 if execution else None
        ),
        "certification_status": certification.status.value if certification else None,
        "request_complete": certification.request_complete if certification else False,
        "candidate_disposition": result.candidate_disposition.value,
        "selected_route": result.selected_route,
        "selection_rule": result.selection_rule or portfolio.get("deciding_rule"),
        "route_trials": [
            {
                "route": trial.route,
                "status": trial.status.value,
                "disposition": trial.disposition.value,
                "source_similarity": trial.source_similarity,
                "verdict": (
                    "absent"
                    if trial.route == "passthrough"
                    else trial.visual_verdict.value
                ),
                "visual_evidence": trial.visual_evidence,
                "hard_predicates_passed": trial.hard_predicates_passed,
                "hard_predicates_total": trial.hard_predicates_total,
                "obligation_executed": trial.obligation_executed,
                "obligation_total": trial.obligation_total,
                "failure_stage": trial.failure_stage,
                "model_calls": trial.model_calls,
                "attempt_count": trial.attempt_count,
                "input_tokens": trial.input_tokens,
                "output_tokens": trial.output_tokens,
                "duration_ms": trial.duration_ms,
            }
            for trial in result.route_trials
        ],
        "model_calls": _model_calls(run_dir),
        "candidate_step": candidate_step,
        "candidate_stl": candidate_stl,
        "trace_dir": str(run_dir.resolve()),
        "prior_incomplete_run_count": len(_prior_runs(run_dir.parent)) - 1,
    }


def _causal_class(result: HarnessResult) -> str:
    stage = result.failure_stage or ""
    error = (result.error or "").casefold()
    if result.candidate_disposition.value == "source_fallback":
        return "source_fallback"
    if result.status.value == "observed":
        return "observed"
    if result.execution is not None:
        if result.certification and result.certification.request_complete:
            return "complete"
        return "certification_or_semantic_postcondition"
    if result.status.value == "clarification_required":
        return "semantic_grounding_or_design_choice"
    if stage in {"semantic_discovery", "perception", "target_contract"}:
        return "semantic_grounding"
    if stage == "obligation":
        return "semantic_grounding_or_design_choice"
    if stage in {"grounding", "feature_binding", "preflight"}:
        return "planner_or_contract"
    if stage in {"planner", "routing", "parameter_binding", "compilation"}:
        if any(
            phrase in error
            for phrase in (
                "no catalog executor",
                "unsupported",
                "python_fallback",
                "no executable",
            )
        ):
            return "missing_hand"
        return "planner_or_contract"
    if stage == "execution":
        if any(
            phrase in error
            for phrase in ("kernel", "stdfail", "notdone", "invalid geometry")
        ):
            return "kernel_feasibility"
        if "no catalog executor" in error or "unsupported" in error:
            return "missing_hand"
        return "hand_execution"
    return "orchestration_or_unknown"


def _case_fields(case: Case) -> dict[str, Any]:
    return {
        "index": case.index,
        "request_id": case.request_id,
        "batch": case.batch,
        "difficulty": case.difficulty,
        "title": case.title,
        "instruction": case.instruction,
        "source_step": str(case.source_step),
    }


def _new_run_dir(case_root: Path) -> Path:
    index = len(_prior_runs(case_root)) + 1
    run_dir = case_root / f"run_{index:02d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _prior_runs(case_root: Path) -> list[Path]:
    return sorted(path for path in case_root.glob("run_*") if path.is_dir())


def _public_group(group: dict[str, Any]) -> dict[str, Any]:
    evidence = group.get("source_evidence")
    return {
        "group_id": group.get("group_id"),
        "member_kind": group.get("member_kind"),
        "member_count": len(group.get("member_handles", [])),
        "reference_count": len(group.get("reference_handles", [])),
        "semantic_summary": group.get("semantic_summary"),
        "compatible_operations": group.get("compatible_operations", []),
        "source_evidence": evidence if isinstance(evidence, dict) else {},
    }


def _model_calls(run_dir: Path) -> dict[str, int]:
    calls = [
        _read_optional(path) for path in sorted(run_dir.rglob("*model_call*.json"))
    ]
    return {
        "count": len(calls),
        "errors": sum(bool(call.get("error")) for call in calls),
        "duration_ms": sum(_integer(call.get("duration_ms")) for call in calls),
        "input_tokens": sum(
            _usage(call, "input_tokens", "prompt_tokens") for call in calls
        ),
        "output_tokens": sum(
            _usage(call, "output_tokens", "completion_tokens") for call in calls
        ),
    }


def _usage(call: dict[str, Any], *names: str) -> int:
    usage = call.get("usage")
    if not isinstance(usage, dict):
        return 0
    for name in names:
        value = usage.get(name)
        if isinstance(value, int):
            return value
    return 0


def _sum_model_calls(records: list[dict[str, Any]]) -> dict[str, int]:
    keys = ("count", "input_tokens", "output_tokens", "duration_ms", "errors")
    return {
        key: sum(
            _integer(record.get("model_calls", {}).get(key))
            for record in records
            if isinstance(record.get("model_calls"), dict)
        )
        for key in keys
    }


def _integer(value: Any) -> int:
    return int(value) if isinstance(value, int | float) else 0


def _counts(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    output: dict[str, int] = {}
    for record in records:
        value = str(record.get(key) or "none")
        output[value] = output.get(value, 0) + 1
    return dict(sorted(output.items()))


def _api_key(condition: str, env_file: Path | None) -> str | None:
    """Resolve the key the active provider needs, adopting the env-file switch.

    ``NEURALCAD_MODEL_PROVIDER`` is read here — from the process environment
    first, then from ``--env-file`` — and published back into the environment so
    every forked case process builds the same transport.
    """

    if condition not in LIVE_MODEL_CONDITIONS:
        return None
    names = provider_api_key_names(apply_model_provider(env_file))
    if env_file is not None:
        value = load_env_value(env_file.expanduser().resolve(), *names)
    else:
        value = ""
        for name in names:
            value = os.environ.get(name, "")
            if value:
                break
    if not value:
        raise RuntimeError(f"Condition {condition} requires " + " or ".join(names))
    return value


def _rendering_preflight() -> None:
    try:
        with tempfile.TemporaryDirectory(prefix="public48-render-preflight-") as raw:
            root = Path(raw)
            source_step = root / "source.step"
            cq.exporters.export(
                cq.Workplane("XY").box(1.0, 1.0, 1.0),
                str(source_step),
            )
            build_grounded_view_packet(
                EditTask(
                    request_id="render-preflight",
                    instruction="Render the source without editing it.",
                    step_path=source_step,
                ),
                canonical_camera_set(),
                root / "views",
                marker_mode="none",
                width=256,
                height=256,
            )
    except Exception as exc:
        display = os.environ.get("DISPLAY", "")
        raise RuntimeError(
            f"Rendering preflight failed with DISPLAY={display!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _orthographic_axes() -> dict[str, tuple[int, int, int]]:
    """Return each axis-aligned canonical camera name and the axis it looks from.

    Read from :func:`canonical_camera_set` rather than restated, so the derivation
    below cannot drift away from the cameras the harness actually renders.
    """

    axes: dict[str, tuple[int, int, int]] = {}
    for spec in canonical_camera_set():
        direction = spec.eye_offset_direction_xyz
        if sorted(abs(value) for value in direction) != [0.0, 0.0, 1.0]:
            continue
        axes[spec.name] = (
            int(round(direction[0])),
            int(round(direction[1])),
            int(round(direction[2])),
        )
    if len(axes) != 6:
        raise ValueError("The canonical camera set must contain six axis views")
    return axes


def _oblique_camera_name() -> str:
    """Return the single canonical camera that is not axis-aligned."""

    axes = _orthographic_axes()
    oblique = [spec.name for spec in canonical_camera_set() if spec.name not in axes]
    if len(oblique) != 1:
        raise ValueError("The canonical camera set must contain one oblique view")
    return oblique[0]


def _camera_relabelings() -> tuple[dict[str, str], ...]:
    """Return every rigid renaming of the six axis cameras a frame change can cause.

    Two renderers that place cameras on the coordinate axes can disagree about
    which axis is called ``front`` only by a rotation of the frame, so the space
    of honest hypotheses is the twenty-four proper octahedral rotations -- not the
    seven hundred and twenty arbitrary permutations. Restricting to the group is
    what lets four confident views decide the names of the other two.
    """

    axes = _orthographic_axes()
    name_of = {axis: name for name, axis in axes.items()}
    relabelings: list[dict[str, str]] = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            rotation = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            for row, column in enumerate(permutation):
                rotation[row][column] = signs[row]
            if _determinant(rotation) != 1:
                continue
            relabelings.append(
                {
                    name: name_of[
                        (
                            sum(rotation[0][i] * axis[i] for i in range(3)),
                            sum(rotation[1][i] * axis[i] for i in range(3)),
                            sum(rotation[2][i] * axis[i] for i in range(3)),
                        )
                    ]
                    for name, axis in axes.items()
                }
            )
    if len(relabelings) != 24:
        raise ValueError("The octahedral rotation group must have twenty-four members")
    return tuple(relabelings)


def _determinant(matrix: list[list[int]]) -> int:
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def _silhouette(path: Path) -> Any:
    """Return one image reduced to a size-and-position-free binary outline.

    Cropping to the object, padding to a square and resampling removes the framing
    difference between two renderers; filling holes removes the difference between
    one that draws interior edges and one that does not. What survives is the
    outline, which is a property of the geometry and the camera alone.
    """

    image = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    corners = np.concatenate(
        [
            image[:4, :4].ravel(),
            image[:4, -4:].ravel(),
            image[-4:, :4].ravel(),
            image[-4:, -4:].ravel(),
        ]
    )
    ink = np.abs(image - float(np.median(corners))) > SILHOUETTE_INK_LEVELS
    filled = binary_fill_holes(ink)
    ink = ink if filled is None else np.asarray(filled, dtype=bool)
    rows, columns = np.nonzero(ink)
    if rows.size == 0:
        return np.zeros((SILHOUETTE_PX, SILHOUETTE_PX), dtype=bool)
    cropped = ink[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    height, width = cropped.shape
    side = max(height, width)
    square = np.zeros((side, side), dtype=bool)
    top = (side - height) // 2
    left = (side - width) // 2
    square[top : top + height, left : left + width] = cropped
    resized = Image.fromarray(square.astype(np.uint8) * 255).resize(
        (SILHOUETTE_PX, SILHOUETTE_PX),
        Image.Resampling.BILINEAR,
    )
    return np.asarray(resized) > 127


def _silhouette_iou(left: Any, right: Any) -> float:
    """Return outline agreement, allowing the four in-plane quarter turns.

    The two renderers do not share an up-vector convention, so a quarter-turn
    difference is a naming difference and not a geometry difference. Allowing it
    can only merge hypotheses that the pixels fail to separate; it can never split
    a correct one away from its own image.
    """

    best = 0.0
    for turns in range(4):
        rolled = np.rot90(right, turns)
        union = int(np.logical_or(left, rolled).sum())
        if union:
            best = max(best, float(np.logical_and(left, rolled).sum()) / float(union))
    return best


def _view_derivation_settings() -> dict[str, Any]:
    return {
        "algorithm": "octahedral-silhouette-match-v1",
        "cameras": [
            camera.model_dump(mode="json") for camera in canonical_camera_set()
        ],
        "render_px": DERIVATION_RENDER_PX,
        "silhouette_px": SILHOUETTE_PX,
        "ink_levels": SILHOUETTE_INK_LEVELS,
        "match_floor": VIEW_MATCH_FLOOR,
        "hypothesis_tolerance": HYPOTHESIS_TOLERANCE,
        "dataset_view_order": list(DATASET_VIEW_ORDER),
    }


def _dataset_view_paths(source_step: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for suffix in DATASET_VIEW_ORDER:
        path = source_step.with_name(f"{source_step.stem}_{suffix}.jpg")
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[suffix] = path
    return paths


def _canonical_render_paths(source_step: Path, cache_dir: Path) -> dict[str, Path]:
    """Render this source's own canonical views once, at silhouette resolution."""

    view_dir = cache_dir / "canonical"
    expected = {
        spec.name: view_dir / f"{spec.sequence_index:02d}_{spec.name}.png"
        for spec in canonical_camera_set()
    }
    if not all(path.is_file() for path in expected.values()):
        build_grounded_view_packet(
            EditTask(
                request_id="appearance-view-derivation",
                instruction="Render the source without editing it.",
                step_path=source_step,
            ),
            canonical_camera_set(),
            view_dir,
            marker_mode="none",
            width=DERIVATION_RENDER_PX,
            height=DERIVATION_RENDER_PX,
        )
    missing = [str(path) for path in expected.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Canonical render is missing: " + ", ".join(missing))
    return expected


def _match_dataset_views(source_step: Path, cache_dir: Path) -> dict[str, Any]:
    """Decide which camera each supplied colour view was rendered from.

    The rule has two gates and no tie-break. A view is named only when every
    relabeling that fits the outlines as well as the best one agrees on its name,
    and only when its own outline agreement clears the floor. Anything else is
    left unnamed: a guessed name asserts a camera the pixels may not have, and a
    position asserts nothing.
    """

    dataset_paths = _dataset_view_paths(source_step)
    render_paths = _canonical_render_paths(source_step, cache_dir)
    renders = {name: _silhouette(path) for name, path in render_paths.items()}
    supplied = {name: _silhouette(path) for name, path in dataset_paths.items()}

    axis_names = tuple(_orthographic_axes())
    agreement = {
        (camera, supplied_name): _silhouette_iou(
            renders[camera], supplied[supplied_name]
        )
        for camera in axis_names
        for supplied_name in axis_names
    }
    relabelings = _camera_relabelings()
    scores = [
        sum(agreement[(camera, relabeling[camera])] for camera in axis_names)
        / len(axis_names)
        for relabeling in relabelings
    ]
    fit = max(scores)
    plausible = [
        relabeling
        for relabeling, score in zip(relabelings, scores, strict=True)
        if score >= fit - HYPOTHESIS_TOLERANCE
    ]
    rejected = [score for score in scores if score < fit - HYPOTHESIS_TOLERANCE]

    # Relabelings are bijections, so a camera has one candidate file across the
    # plausible set exactly when that file has one candidate camera. Naming the
    # pair is therefore safe whenever the set does not split.
    camera_of: dict[str, str] = {}
    for camera in axis_names:
        candidates = {relabeling[camera] for relabeling in plausible}
        if len(candidates) != 1:
            continue
        supplied_name = candidates.pop()
        if agreement[(camera, supplied_name)] < VIEW_MATCH_FLOOR:
            continue
        camera_of[supplied_name] = camera

    oblique = _oblique_camera_name()
    oblique_agreement = _silhouette_iou(renders[oblique], supplied[oblique])
    if oblique_agreement >= VIEW_MATCH_FLOOR:
        camera_of[oblique] = oblique

    views = []
    for supplied_name in DATASET_VIEW_ORDER:
        camera = camera_of.get(supplied_name)
        claimants = (
            {oblique}
            if supplied_name == oblique
            else {
                name
                for name in axis_names
                if any(relabeling[name] == supplied_name for relabeling in plausible)
            }
        )
        if supplied_name == oblique:
            strength = oblique_agreement
        elif camera is not None:
            strength = agreement[(camera, supplied_name)]
        else:
            strength = max(agreement[(name, supplied_name)] for name in claimants)
        views.append(
            {
                "supplied_view": supplied_name,
                "camera": camera,
                "outline_agreement": round(strength, 4),
                "candidate_cameras": sorted(claimants),
                "reason": (
                    "decided"
                    if camera is not None
                    else (
                        "below_match_floor"
                        if len(claimants) == 1
                        else "relabelings_disagree"
                    )
                ),
            }
        )
    return {
        "source_path": str(source_step),
        "fit": round(fit, 4),
        "runner_up": round(max(rejected), 4) if rejected else None,
        "plausible_relabelings": len(plausible),
        "match_floor": VIEW_MATCH_FLOOR,
        "hypothesis_tolerance": HYPOTHESIS_TOLERANCE,
        "views": views,
    }


def _derive_appearance_view_names(
    source_step: Path, cache_root: Path
) -> dict[str, Any]:
    """Return the cached per-source camera derivation, computing it once.

    Keyed by source hash and derivation settings exactly as the harness keys its
    shared observation, so every route and every repair attempt in a case reads
    one immutable answer instead of re-deriving it.
    """

    resolved = source_step.expanduser().resolve()
    settings = _view_derivation_settings()
    cache_dir = (
        cache_root
        / "_appearance_view_cache"
        / file_sha256(resolved)
        / canonical_sha256(settings)
    )
    record_path = cache_dir / "view_names.json"
    if record_path.is_file():
        try:
            cached = _read_object(record_path)
        except Exception:  # noqa: BLE001 - a truncated cache is rebuilt
            cached = {}
        if isinstance(cached.get("views"), list):
            return cached
    cache_dir.mkdir(parents=True, exist_ok=True)
    record = _match_dataset_views(resolved, cache_dir)
    _write_json(record_path, record)
    return record


def _appearance_views(source_step: Path, cache_root: Path) -> dict[str, Path]:
    """Publish each supplied colour view under the camera it was rendered from.

    A view the evidence does not decide is published under its position alone.
    ``routes/script.py`` labels every image by the name its caller declares, so
    this key is what the model is told the image is; it must never say more than
    the pixels support.
    """

    record = _derive_appearance_view_names(source_step, cache_root)
    camera_of = {
        str(view["supplied_view"]): view["camera"]
        for view in record["views"]
        if isinstance(view, dict)
    }
    views: dict[str, Path] = {}
    for index, supplied_name in enumerate(DATASET_VIEW_ORDER):
        path = source_step.with_name(f"{source_step.stem}_{supplied_name}.jpg")
        if not path.is_file():
            raise FileNotFoundError(path)
        camera = camera_of.get(supplied_name) or UNKNOWN_CAMERA_LABEL
        views[f"color_{index:02d}_{camera}"] = path
    return views


def _route_trial_status_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        trials = record.get("route_trials")
        if not isinstance(trials, list):
            continue
        for trial in trials:
            if not isinstance(trial, dict):
                continue
            status = str(trial.get("status") or "none")
            counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def _route_yield(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    output: dict[str, dict[str, int]] = {}
    for record in records:
        winner = record.get("selected_route")
        trials = record.get("route_trials")
        if not isinstance(trials, list):
            continue
        for trial in trials:
            if not isinstance(trial, dict) or not isinstance(trial.get("route"), str):
                continue
            route = trial["route"]
            values = output.setdefault(
                route,
                {
                    "produced": 0,
                    "empty": 0,
                    "error": 0,
                    "wins": 0,
                    "model_calls": 0,
                    "total_ms": 0,
                },
            )
            status = trial.get("status")
            if status in {"produced", "empty", "error"}:
                values[status] += 1
            values["wins"] += int(winner == route)
            values["model_calls"] += _integer(trial.get("model_calls"))
            values["total_ms"] += _integer(trial.get("duration_ms"))
    return dict(sorted(output.items()))


def _validate_existing_summary(
    path: Path,
    condition: str,
    disabled_routes: tuple[str, ...],
) -> None:
    if not path.is_file():
        return
    existing = _read_object(path)
    if existing.get("condition") != condition:
        raise ValueError(f"Condition mismatch in existing summary: {path}")
    existing_disabled = existing.get("disabled_routes", [])
    if existing_disabled != list(disabled_routes):
        raise ValueError(f"Disabled-route mismatch in existing summary: {path}")


def _git_state() -> dict[str, Any]:
    return {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip(),
        "dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        ),
    }


def _read_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return _read_object(path)


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _safe(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value)[
        :72
    ]


if __name__ == "__main__":
    main()
