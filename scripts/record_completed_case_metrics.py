#!/usr/bin/env python3
"""Record hackathon metrics for one terminal case in an offline-only phase."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

from src.cad_workbench.case_lifecycle import (
    TERMINAL_CASE_STATES,
    read_case_state,
)
from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.metric_outcomes import MetricOutcome, MetricStatus
from src.cad_workbench.run_ledger import AGENT_ROLES
from src.utils import evals_diff, evals_feature_geometric


_METRIC_NAMES = (
    "chamfer_similarity_norm",
    "volumetric_f1",
    "diff_f1",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_object(path: Path, code: str) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkbenchFailure(code, f"could not read {path.name}") from error
    if not isinstance(raw, dict):
        raise WorkbenchFailure(code, f"{path.name} must contain a JSON object")
    return raw


def _external_file(root: Path, raw: object) -> Path:
    if not isinstance(raw, str) or not raw:
        raise WorkbenchFailure(
            "invalid_reference_manifest", "reference paths must be non-empty text"
        )
    path = (root / raw).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise WorkbenchFailure(
            "invalid_reference_manifest",
            "reference path must be an existing file inside the external root",
            details={"path": raw},
        )
    return path


def _single_final_packet(
    case: Path,
) -> tuple[Path, dict[str, object]] | None:
    packets = sorted((case / "final").glob("*/brep_end/*/workbench.json"))
    if not packets:
        return None
    if len(packets) != 1:
        raise WorkbenchFailure(
            "invalid_final_packet",
            "case must contain exactly one finalized workbench packet",
            details={"packet_count": len(packets)},
        )
    workbench_path = packets[0].resolve()
    if not workbench_path.is_relative_to(case):
        raise WorkbenchFailure("invalid_final_packet", "final packet escapes case root")
    return workbench_path.parent, _load_object(
        workbench_path, "invalid_final_packet"
    )


def _reference_record(
    manifest: dict[str, object], request_id: str
) -> dict[str, object]:
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise WorkbenchFailure(
            "invalid_reference_manifest", "reference manifest requires a cases list"
        )
    matches = [
        item
        for item in cases
        if isinstance(item, dict) and item.get("request_id") == request_id
    ]
    if len(matches) != 1:
        raise WorkbenchFailure(
            "request_mismatch",
            "reference manifest must contain exactly one record for the case request",
            details={"request_id": request_id, "match_count": len(matches)},
        )
    return matches[0]


def _seed_sampling(seed: int) -> None:
    evals_feature_geometric.np.random.seed(seed)
    evals_feature_geometric.o3d.utility.random.seed(seed)


def _score_reference(
    reference: Path,
    prediction: Path,
    start: Path,
    external_root: Path,
    seed: int,
    reference_name: str,
    voxel_divisor: int,
    max_grid_voxels: int | None,
) -> tuple[dict[str, float | None], list[str], dict[str, dict[str, object]]]:
    db = SimpleNamespace(root_dir=str(external_root))
    reference_rel = reference.relative_to(external_root).as_posix()
    start_rel = start.relative_to(external_root).as_posix()
    prediction_abs = str(prediction)
    calls = {
        "chamfer_similarity_norm": lambda: (
            evals_feature_geometric.chamfer_similarity_norm(
                reference_rel, prediction_abs, db
            )
        ),
        "volumetric_f1": lambda: evals_diff.volumetric_f1(
            reference_rel,
            prediction_abs,
            db,
            voxel_divisor=voxel_divisor,
            max_grid_voxels=max_grid_voxels,
        ),
        "diff_f1": lambda: evals_diff.diff_f1(
            reference_rel,
            prediction_abs,
            db,
            voxel_divisor=voxel_divisor,
            start_rel=start_rel,
            max_grid_voxels=max_grid_voxels,
        ),
    }
    values: dict[str, float | None] = {}
    failures: list[str] = []
    outcomes: dict[str, dict[str, object]] = {}
    for name, call in calls.items():
        config = {
            "reference_name": reference_name,
            "metric": name,
            "voxel_divisor": voxel_divisor,
            "max_grid_voxels": max_grid_voxels,
        }
        try:
            grid_failure = _grid_cap_precondition(
                name,
                reference=reference,
                prediction=prediction,
                start=start,
                external_root=external_root,
                voxel_divisor=voxel_divisor,
                max_grid_voxels=max_grid_voxels,
            )
            if grid_failure is not None:
                outcome = MetricOutcome.unavailable(
                    MetricStatus.UNCOMPUTED_GRID_CAP,
                    failure=grid_failure,
                    config=config,
                )
                values[name] = None
                outcomes[name] = outcome.to_data()
                failures.append(
                    f"{reference_name}.{name}: UNCOMPUTED_GRID_CAP: "
                    f"required={grid_failure['required_voxels']} cap={max_grid_voxels}"
                )
                continue
            _seed_sampling(seed)
            value = float(call())
            if not math.isfinite(value):
                raise ValueError("non-finite result")
        except Exception as error:
            failure = {
                "code": "evaluator_error",
                "exception_type": type(error).__name__,
                "message": str(error),
            }
            outcome = MetricOutcome.unavailable(
                MetricStatus.EVALUATOR_ERROR,
                failure=failure,
                config=config,
            )
            values[name] = None
            outcomes[name] = outcome.to_data()
            failures.append(f"{reference_name}.{name}: {type(error).__name__}: {error}")
        else:
            outcome = MetricOutcome.computed(value, config=config)
            values[name] = value
            outcomes[name] = outcome.to_data()
    return values, failures, outcomes


def _grid_cap_precondition(
    metric_name: str,
    *,
    reference: Path,
    prediction: Path,
    start: Path,
    external_root: Path,
    voxel_divisor: int,
    max_grid_voxels: int | None,
) -> dict[str, object] | None:
    if max_grid_voxels is None or metric_name == "chamfer_similarity_norm":
        return None
    db = SimpleNamespace(root_dir=str(external_root))
    reference_rel = reference.relative_to(external_root).as_posix()
    start_rel = start.relative_to(external_root).as_posix()
    gt_mesh = evals_diff._load_mesh(reference_rel, db)
    pred_mesh = evals_diff._load_mesh(str(prediction), db)
    start_mesh = evals_diff._load_mesh(start_rel, db)
    if gt_mesh is None or pred_mesh is None or start_mesh is None:
        return None
    if metric_name == "volumetric_f1":
        meshes = [gt_mesh, pred_mesh]
        size_meshes = [gt_mesh]
        mask_count_lower_bound = 2
    else:
        meshes = [start_mesh, gt_mesh, pred_mesh]
        size_meshes = [start_mesh, gt_mesh]
        mask_count_lower_bound = 3
    voxel_size, min_bound, max_bound = evals_diff._shared_voxel_frame(
        meshes, voxel_divisor, size_meshes=size_meshes
    )
    if voxel_size <= 0:
        return None
    dimensions = evals_diff._grid_dims(voxel_size, min_bound, max_bound)
    required_voxels = math.prod(dimensions)
    if required_voxels <= max_grid_voxels:
        return None
    return {
        "code": "grid_cap_exceeded",
        "dimensions": list(dimensions),
        "required_voxels": required_voxels,
        "max_grid_voxels": max_grid_voxels,
        "voxel_size": float(voxel_size),
        "estimated_boolean_grid_bytes_lower_bound": (
            required_voxels * mask_count_lower_bound
        ),
    }


def _official_zero_outcomes(
    status: MetricStatus, *, message: str, voxel_divisor: int, max_grid_voxels: int | None
) -> tuple[dict[str, float], dict[str, dict[str, object]]]:
    values: dict[str, float] = {}
    outcomes: dict[str, dict[str, object]] = {}
    for name in _METRIC_NAMES:
        outcome = MetricOutcome.official_zero(
            status,
            failure={"code": status.value.lower(), "message": message},
            config={
                "metric": name,
                "voxel_divisor": voxel_divisor,
                "max_grid_voxels": max_grid_voxels,
            },
        )
        values[name] = 0.0
        outcomes[name] = outcome.to_data()
    return values, outcomes


def _aggregate_pair(
    left: dict[str, float | None],
    right: dict[str, float | None],
    reducer,
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for name in _METRIC_NAMES:
        pair = (left[name], right[name])
        result[name] = (
            reducer([float(pair[0]), float(pair[1])])
            if pair[0] is not None and pair[1] is not None
            else None
        )
    return result


def _run_telemetry(case: Path, settings: dict[str, object]) -> dict[str, object]:
    manifest_path = case / "openai_run_manifest.json"
    run_manifest = (
        _load_object(manifest_path, "invalid_run_manifest")
        if manifest_path.is_file()
        else {}
    )
    costs: list[float] = []
    response_count = 0
    tool_call_count = 0
    usage_keys = ("input_tokens", "cached_input_tokens", "output_tokens")
    agent_usage = {
        role: {key: 0 for key in usage_keys} for role in sorted(AGENT_ROLES)
    }
    response_kinds = {
        "api_response": "solver",
        "scout_api_response": "scout",
        "decision_critic_api_response": "decision_critic",
        "minimal_candidate_critic_api_response": "candidate_critic",
        "critic_api_response": "candidate_critic",
    }
    tool_kinds = {
        "tool_execution": "solver",
        "scout_tool_execution": "scout",
        "decision_critic_tool_execution": "decision_critic",
        "minimal_candidate_critic_tool_execution": "candidate_critic",
        "critic_tool_execution": "candidate_critic",
    }
    responses_by_agent = {role: 0 for role in sorted(AGENT_ROLES)}
    tools_by_agent = {role: 0 for role in sorted(AGENT_ROLES)}
    stage_metrics: dict[str, dict[str, object]] | None = None
    expected_stages = {
        "scout",
        "solver",
        "critic",
        "recovery",
        "render",
        "finalize",
    }
    events_path = case / "openai_events.jsonl"
    if events_path.is_file():
        for line_number, line in enumerate(
            events_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise WorkbenchFailure(
                    "invalid_run_events",
                    "openai_events.jsonl contains malformed JSON",
                    details={"line": line_number},
                ) from error
            if not isinstance(event, dict):
                continue
            kind = event.get("kind")
            response_role = response_kinds.get(kind)
            tool_role = tool_kinds.get(kind)
            if kind == "late_commitment_review_api_response":
                candidate_role = event.get("agent_role")
                if candidate_role in {
                    "selection_reviewer",
                    "verification_reviewer",
                }:
                    response_role = str(candidate_role)
            if kind == "late_commitment_review_tool_execution":
                candidate_role = event.get("agent_role")
                if candidate_role in {
                    "selection_reviewer",
                    "verification_reviewer",
                }:
                    tool_role = str(candidate_role)
            if response_role is not None:
                response_count += 1
                responses_by_agent[response_role] += 1
                if kind == "api_response":
                    cost = event.get("estimated_cost_usd")
                    if isinstance(cost, (int, float)) and math.isfinite(float(cost)):
                        costs.append(float(cost))
            elif tool_role is not None:
                tool_call_count += 1
                tools_by_agent[tool_role] += 1
            elif kind == "agent_usage":
                role = event.get("agent_role")
                increment = event.get("usage_increment")
                if role not in AGENT_ROLES or not isinstance(increment, dict):
                    raise WorkbenchFailure(
                        "invalid_run_events", "agent usage event is malformed"
                    )
                for key in usage_keys:
                    value = increment.get(key)
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < 0
                    ):
                        raise WorkbenchFailure(
                            "invalid_run_events", "agent usage token count is invalid"
                        )
                    agent_usage[str(role)][key] += value
            elif kind == "orchestration_stage_metrics":
                raw_metrics = event.get("metrics")
                if not isinstance(raw_metrics, dict) or set(raw_metrics) != expected_stages:
                    raise WorkbenchFailure(
                        "invalid_run_events", "stage metrics event is malformed"
                    )
                parsed_metrics: dict[str, dict[str, object]] = {}
                for stage, raw_stage in raw_metrics.items():
                    if not isinstance(raw_stage, dict) or set(raw_stage) != {
                        "count",
                        "elapsed_seconds",
                    }:
                        raise WorkbenchFailure(
                            "invalid_run_events", "stage metrics entry is malformed"
                        )
                    count = raw_stage.get("count")
                    elapsed = raw_stage.get("elapsed_seconds")
                    if (
                        isinstance(count, bool)
                        or not isinstance(count, int)
                        or count < 0
                        or isinstance(elapsed, bool)
                        or not isinstance(elapsed, (int, float))
                        or not math.isfinite(float(elapsed))
                        or float(elapsed) < 0
                    ):
                        raise WorkbenchFailure(
                            "invalid_run_events", "stage metric value is invalid"
                        )
                    parsed_metrics[str(stage)] = {
                        "count": count,
                        "elapsed_seconds": float(elapsed),
                    }
                stage_metrics = parsed_metrics
    start_time = settings.get("start_time")
    end_time = settings.get("end_time")
    duration = None
    if isinstance(start_time, (int, float)) and isinstance(end_time, (int, float)):
        duration = max(0.0, float(end_time) - float(start_time))
    code = run_manifest.get("code_provenance")
    config = run_manifest.get("config")
    total_agent_usage = {
        key: sum(role_usage[key] for role_usage in agent_usage.values())
        for key in usage_keys
    }
    return {
        "run_id": run_manifest.get("run_id"),
        "model": config.get("model") if isinstance(config, dict) else None,
        "git_commit": code.get("git_commit") if isinstance(code, dict) else None,
        "estimated_cost_usd": max(costs) if costs else None,
        "duration_seconds": duration,
        "api_response_count": response_count,
        "api_response_count_by_agent": responses_by_agent,
        "tool_call_count": tool_call_count,
        "tool_call_count_by_agent": tools_by_agent,
        "agent_usage": agent_usage,
        "total_agent_usage": total_agent_usage,
        "stage_metrics": stage_metrics,
        "trial_count": len([path for path in (case / "trials").glob("*") if path.is_dir()]),
        "critic_record_count": len(list((case / "critic").glob("cr-*/review.json")))
        + len(
            list(
                (case / "decisions/revisions").glob(
                    "d-*/interpretation/dc-*/review.json"
                )
            )
        ),
    }


def record_completed_case_metrics(
    case_root: Path,
    reference_manifest: Path,
    external_root: Path,
    output_path: Path,
    *,
    offline_evaluation: bool,
    surface_sampling_seed: int,
    voxel_divisor: int = 512,
    max_grid_voxels: int | None = None,
    process_memory_limit_bytes: int | None = None,
) -> dict[str, object]:
    if not offline_evaluation:
        raise WorkbenchFailure(
            "offline_evaluation_required",
            "completed-case scoring is forbidden without --offline-evaluation",
        )
    if isinstance(surface_sampling_seed, bool) or not isinstance(
        surface_sampling_seed, int
    ):
        raise WorkbenchFailure(
            "invalid_sampling_seed", "surface sampling seed must be an integer"
        )
    if (
        isinstance(voxel_divisor, bool)
        or not isinstance(voxel_divisor, int)
        or voxel_divisor <= 0
    ):
        raise WorkbenchFailure(
            "invalid_voxel_divisor", "voxel divisor must be a positive integer"
        )
    if max_grid_voxels is not None and (
        isinstance(max_grid_voxels, bool)
        or not isinstance(max_grid_voxels, int)
        or max_grid_voxels <= 0
    ):
        raise WorkbenchFailure(
            "invalid_grid_cap", "grid cap must be a positive integer or null"
        )
    if process_memory_limit_bytes is not None and (
        isinstance(process_memory_limit_bytes, bool)
        or not isinstance(process_memory_limit_bytes, int)
        or process_memory_limit_bytes <= 0
    ):
        raise WorkbenchFailure(
            "invalid_memory_limit",
            "process memory limit must be a positive integer or null",
        )
    case = Path(case_root).resolve()
    references_path = Path(reference_manifest).resolve()
    root = Path(external_root).resolve()
    output = Path(output_path).resolve()
    if output.is_relative_to(case):
        raise WorkbenchFailure(
            "output_inside_case", "offline metrics output must be outside the case root"
        )
    if references_path.is_relative_to(case):
        raise WorkbenchFailure(
            "references_inside_case",
            "human-reference manifest must be outside the case root",
        )
    if output.exists():
        raise WorkbenchFailure(
            "metrics_output_exists", "completed-case metrics output already exists"
        )
    case_manifest = _load_object(case / "manifest.json", "invalid_case_manifest")
    task = case_manifest.get("task")
    if not isinstance(task, dict) or not isinstance(task.get("task_id"), str):
        raise WorkbenchFailure("invalid_case_manifest", "case task is malformed")
    request_id = task["task_id"]
    request_text = task.get("request_text")
    case_state = read_case_state(case)
    if case_state.get("task_id") != request_id:
        raise WorkbenchFailure(
            "case_state_task_mismatch",
            "case lifecycle and manifest task identities do not match",
        )
    terminal_state = case_state.get("state")
    if terminal_state not in TERMINAL_CASE_STATES:
        raise WorkbenchFailure(
            "case_not_terminal", "only terminal cases can be scored"
        )
    references = _load_object(references_path, "invalid_reference_manifest")
    reference = _reference_record(references, request_id)
    if reference.get("request_text") not in (None, request_text):
        raise WorkbenchFailure(
            "request_mismatch", "reference request text does not match the case"
        )
    start = _external_file(root, reference.get("start_stl"))
    primary = _external_file(root, reference.get("primary_human_stl"))
    second = _external_file(root, reference.get("second_human_stl"))
    final = _single_final_packet(case)
    if final is None and terminal_state == "SUCCEEDED":
        raise WorkbenchFailure(
            "invalid_final_packet", "succeeded case has no finalized packet"
        )
    if final is None:
        workbench: dict[str, object] = {}
        settings: dict[str, object] = {}
        candidate_hash = None
        primary_metrics, primary_outcomes = _official_zero_outcomes(
            MetricStatus.NO_CANDIDATE_ZERO,
            message="terminal FAILED case has no finalized STL",
            voxel_divisor=voxel_divisor,
            max_grid_voxels=max_grid_voxels,
        )
        second_metrics, second_outcomes = _official_zero_outcomes(
            MetricStatus.NO_CANDIDATE_ZERO,
            message="terminal FAILED case has no finalized STL",
            voxel_divisor=voxel_divisor,
            max_grid_voxels=max_grid_voxels,
        )
        agreement_metrics = {name: None for name in _METRIC_NAMES}
        agreement_outcomes: dict[str, dict[str, object]] = {}
        primary_failures = [
            "candidate: terminal FAILED case has no finalized STL; metrics scored as zero"
        ]
        second_failures: list[str] = []
        status = "failed_zero"
    else:
        assert final is not None
        packet, workbench = final
        settings_name = workbench.get("artifacts", {}).get("settings") if isinstance(
            workbench.get("artifacts"), dict
        ) else None
        settings_path = packet / (
            settings_name if isinstance(settings_name, str) else "settings.json"
        )
        settings = _load_object(settings_path, "invalid_final_packet")
        observed_ids = {
            workbench.get("task_id"),
            settings.get("edit_request_id"),
        }
        observed_text = workbench.get("request_text")
        if observed_ids != {request_id} or observed_text != request_text:
            raise WorkbenchFailure(
                "request_mismatch", "case manifest and finalized packet do not match"
            )
        if terminal_state == "FAILED":
            candidate_hash = None
            primary_metrics, primary_outcomes = _official_zero_outcomes(
                MetricStatus.FAILED_CASE_ZERO,
                message="canonical case state is FAILED",
                voxel_divisor=voxel_divisor,
                max_grid_voxels=max_grid_voxels,
            )
            second_metrics, second_outcomes = _official_zero_outcomes(
                MetricStatus.FAILED_CASE_ZERO,
                message="canonical case state is FAILED",
                voxel_divisor=voxel_divisor,
                max_grid_voxels=max_grid_voxels,
            )
            agreement_metrics = {name: None for name in _METRIC_NAMES}
            agreement_outcomes = {}
            primary_failures = [
                "candidate: canonical case state is FAILED; metrics scored as zero"
            ]
            second_failures = []
            status = "failed_zero"
        else:
            artifacts = workbench.get("artifacts")
            candidate_name = (
                artifacts.get("stl") if isinstance(artifacts, dict) else None
            )
            if not isinstance(candidate_name, str):
                raise WorkbenchFailure(
                    "invalid_final_packet", "final packet has no STL"
                )
            candidate = (packet / candidate_name).resolve()
            if not candidate.is_relative_to(packet) or not candidate.is_file():
                raise WorkbenchFailure(
                    "invalid_final_packet", "final STL is missing or unsafe"
                )
            declared_hashes = workbench.get("artifact_sha256")
            declared_stl_hash = (
                declared_hashes.get("stl")
                if isinstance(declared_hashes, dict)
                else None
            )
            candidate_hash = _sha256(candidate)
            if declared_stl_hash is not None and declared_stl_hash != candidate_hash:
                raise WorkbenchFailure(
                    "artifact_hash_mismatch",
                    "final STL does not match workbench metadata",
                )
            primary_metrics, primary_failures, primary_outcomes = _score_reference(
                primary,
                candidate,
                start,
                root,
                surface_sampling_seed,
                "primary_human",
                voxel_divisor,
                max_grid_voxels,
            )
            second_metrics, second_failures, second_outcomes = _score_reference(
                second,
                candidate,
                start,
                root,
                surface_sampling_seed,
                "second_human",
                voxel_divisor,
                max_grid_voxels,
            )
            agreement_metrics, agreement_failures, agreement_outcomes = _score_reference(
                primary,
                second,
                start,
                root,
                surface_sampling_seed,
                "human_reference_agreement",
                voxel_divisor,
                max_grid_voxels,
            )
            primary_failures.extend(agreement_failures)
            all_outcomes = [*primary_outcomes.values(), *second_outcomes.values()]
            status = (
                "scored"
                if all(item["status"] == MetricStatus.COMPUTED.value for item in all_outcomes)
                else "evaluation_incomplete"
            )
    means = _aggregate_pair(primary_metrics, second_metrics, statistics.fmean)
    worst = _aggregate_pair(primary_metrics, second_metrics, min)
    divergence_threshold = 0.2
    human_divergence = any(
        primary_metrics[name] is not None
        and second_metrics[name] is not None
        and abs(float(primary_metrics[name]) - float(second_metrics[name]))
        > divergence_threshold
        for name in _METRIC_NAMES
    )
    evaluator_configuration: dict[str, object] = {
        "voxel_divisor": voxel_divisor,
        "max_grid_voxels": max_grid_voxels,
    }
    if process_memory_limit_bytes is not None:
        evaluator_configuration["process_memory_limit_bytes"] = (
            process_memory_limit_bytes
        )
    report = {
        "schema_version": 2,
        "offline_evaluation": True,
        "status": status,
        "case_state": terminal_state,
        "case_stop_reason": case_state.get("stop_reason"),
        "request_id": request_id,
        "request_text": request_text,
        "surface_sampling_seed": surface_sampling_seed,
        "evaluator_configuration": evaluator_configuration,
        "primary_human": primary_metrics,
        "second_human": second_metrics,
        "mean_across_humans": means,
        "worst_across_humans": worst,
        "human_reference_agreement": agreement_metrics,
        "human_reference_divergence": {
            "threshold": divergence_threshold,
            "flagged": human_divergence,
        },
        "metric_outcomes": {
            "primary_human": primary_outcomes,
            "second_human": second_outcomes,
            "human_reference_agreement": agreement_outcomes,
        },
        "failures": primary_failures + second_failures,
        "input_sha256": {
            "start_stl": _sha256(start),
            "primary_human_stl": _sha256(primary),
            "second_human_stl": _sha256(second),
            "candidate_stl": candidate_hash,
        },
        "reference_manifest_sha256": _sha256(references_path),
        "evaluator_sources": {
            "evals_feature_geometric.py": _sha256(
                Path(evals_feature_geometric.__file__).resolve()
            ),
            "evals_diff.py": _sha256(Path(evals_diff.__file__).resolve()),
        },
        "final_packet": {
            "selected_snapshot_id": workbench.get("selected_snapshot_id"),
            "semantic_status": workbench.get("semantic_status"),
            "semantic_outcome": settings.get("semantic_outcome"),
            "validation": workbench.get("validation"),
        },
        "run": _run_telemetry(case, settings),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-root", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--surface-sampling-seed", type=int, default=20260817)
    parser.add_argument("--voxel-divisor", type=int, default=512)
    parser.add_argument("--max-grid-voxels", type=int)
    parser.add_argument("--process-memory-limit-bytes", type=int)
    parser.add_argument("--offline-evaluation", action="store_true")
    args = parser.parse_args()
    report = record_completed_case_metrics(
        args.case_root,
        args.reference_manifest,
        args.external_root,
        args.output,
        offline_evaluation=args.offline_evaluation,
        surface_sampling_seed=args.surface_sampling_seed,
        voxel_divisor=args.voxel_divisor,
        max_grid_voxels=args.max_grid_voxels,
        process_memory_limit_bytes=args.process_memory_limit_bytes,
    )
    print(f"Scored {report['request_id']}")


if __name__ == "__main__":
    main()
