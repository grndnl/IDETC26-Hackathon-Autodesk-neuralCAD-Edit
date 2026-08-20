#!/usr/bin/env python3
"""Run offline evaluation jobs in memory-limited child processes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Callable

from scripts.consolidate_all48_results import (
    aggregate_metrics,
    evaluation_jobs,
    evaluation_paths,
    load_object,
    reference_request_ids,
    score_baseline_case,
    validate_existing_metric,
    write_json_atomic,
)
from scripts.record_completed_case_metrics import record_completed_case_metrics
from src.cad_workbench.metric_outcomes import MetricOutcome, MetricStatus


DEFAULT_VOXEL_DIVISOR = 512
DEFAULT_MAX_GRID_VOXELS = 250_000_000
DEFAULT_MEMORY_LIMIT_BYTES = 16 * 1024**3
DEFAULT_SURFACE_SAMPLING_SEED = 20260817
DEFAULT_TIMEOUT_SECONDS = 3600


def _select_request_ids(
    reference_manifest: Path, requested: Sequence[str] | None
) -> list[str]:
    manifest = load_object(reference_manifest)
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise ValueError("reference manifest cases must be a list")
    available = [
        str(item["request_id"])
        for item in cases
        if isinstance(item, dict) and isinstance(item.get("request_id"), str)
    ]
    if len(available) != len(cases) or len(set(available)) != len(available):
        raise ValueError("reference manifest request IDs must be present and unique")
    if requested is None:
        return available
    selected = [str(item) for item in requested]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("request_ids must be a nonempty unique sequence")
    unknown = [item for item in selected if item not in available]
    if unknown:
        raise ValueError(
            "request_ids are absent from the frozen reference manifest: "
            + ", ".join(unknown)
        )
    return selected


def _adaptive_case_root(case_container: Path, request_id: str) -> Path:
    container = Path(case_container).resolve()
    if (container / "manifest.json").is_file():
        return container
    canonical_path = container / "canonical_attempt.json"
    canonical = load_object(canonical_path)
    case_root = canonical.get("case_root")
    if canonical.get("request_id") != request_id or not isinstance(case_root, str):
        raise RuntimeError("canonical attempt identity is malformed")
    selected = Path(case_root).resolve()
    if not selected.is_relative_to(container) or not (selected / "manifest.json").is_file():
        raise RuntimeError("canonical attempt case root is invalid")
    return selected


def build_worker_command(
    *,
    python_executable: Path,
    collection_root: Path,
    reference_manifest: Path,
    external_root: Path,
    method: str,
    request_id: str,
    voxel_divisor: int,
    max_grid_voxels: int,
    memory_limit_bytes: int,
    surface_sampling_seed: int,
) -> list[str]:
    return [
        str(python_executable),
        "-m",
        "scripts.run_resource_limited_evaluation",
        "worker",
        f"--collection-root={collection_root}",
        f"--reference-manifest={reference_manifest}",
        f"--external-root={external_root}",
        f"--method={method}",
        f"--request-id={request_id}",
        f"--voxel-divisor={voxel_divisor}",
        f"--max-grid-voxels={max_grid_voxels}",
        f"--memory-limit-bytes={memory_limit_bytes}",
        f"--surface-sampling-seed={surface_sampling_seed}",
    ]


def _limit_address_space(memory_limit_bytes: int) -> None:
    resource.setrlimit(
        resource.RLIMIT_AS,
        (memory_limit_bytes, memory_limit_bytes),
    )


def run_isolated_command(
    command: Sequence[str],
    *,
    memory_limit_bytes: int,
    timeout_seconds: int,
) -> subprocess.CompletedProcess[str]:
    if memory_limit_bytes <= 0:
        raise ValueError("memory limit must be positive")
    if timeout_seconds <= 0:
        raise ValueError("timeout must be positive")
    environment = dict(os.environ)
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment.setdefault("MPLCONFIGDIR", "/tmp/codex-evaluator-matplotlib")
    return subprocess.run(
        list(command),
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        env=environment,
        preexec_fn=lambda: _limit_address_space(memory_limit_bytes),
    )


def _replace_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _configuration(
    *,
    voxel_divisor: int,
    max_grid_voxels: int,
    memory_limit_bytes: int,
) -> dict[str, int]:
    return {
        "voxel_divisor": voxel_divisor,
        "max_grid_voxels": max_grid_voxels,
        "process_memory_limit_bytes": memory_limit_bytes,
    }


def evaluate_one(
    *,
    collection_root: Path,
    reference_manifest: Path,
    external_root: Path,
    method: str,
    request_id: str,
    voxel_divisor: int,
    max_grid_voxels: int,
    memory_limit_bytes: int,
    surface_sampling_seed: int,
) -> dict[str, object]:
    collection = collection_root.resolve()
    references_path = reference_manifest.resolve()
    external = external_root.resolve()
    request_ids = reference_request_ids(references_path)
    if request_id not in request_ids:
        raise RuntimeError(f"request is not in frozen manifest: {request_id}")
    if method not in {"adaptive", "baseline"}:
        raise RuntimeError(f"unsupported evaluation method: {method}")
    paths = evaluation_paths(collection, voxel_divisor=voxel_divisor)
    output = collection / method / paths.metrics_directory_name / f"{request_id}.json"
    if output.is_file():
        return validate_existing_metric(
            output,
            request_id=request_id,
            voxel_divisor=voxel_divisor,
            max_grid_voxels=max_grid_voxels,
            process_memory_limit_bytes=memory_limit_bytes,
        )
    if method == "adaptive":
        case_root = _adaptive_case_root(
            collection / "adaptive" / "cases" / request_id,
            request_id,
        )
        return record_completed_case_metrics(
            case_root,
            references_path,
            external,
            output,
            offline_evaluation=True,
            surface_sampling_seed=surface_sampling_seed,
            voxel_divisor=voxel_divisor,
            max_grid_voxels=max_grid_voxels,
            process_memory_limit_bytes=memory_limit_bytes,
        )
    references = load_object(references_path)
    reference = next(
        item
        for item in references["cases"]
        if isinstance(item, dict) and item.get("request_id") == request_id
    )
    return score_baseline_case(
        case_root=collection / "baseline" / "cases" / request_id,
        reference=reference,
        reference_manifest=references_path,
        external_root=external,
        output_path=output,
        voxel_divisor=voxel_divisor,
        max_grid_voxels=max_grid_voxels,
        process_memory_limit_bytes=memory_limit_bytes,
        surface_sampling_seed=surface_sampling_seed,
    )


def run_campaign(
    *,
    collection_root: Path,
    reference_manifest: Path,
    external_root: Path,
    python_executable: Path,
    voxel_divisor: int = DEFAULT_VOXEL_DIVISOR,
    max_grid_voxels: int = DEFAULT_MAX_GRID_VOXELS,
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
    surface_sampling_seed: int = DEFAULT_SURFACE_SAMPLING_SEED,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    request_ids: Sequence[str] | None = None,
    launcher: Callable[..., subprocess.CompletedProcess[str]] = run_isolated_command,
) -> dict[str, object]:
    collection = collection_root.resolve()
    references = reference_manifest.resolve()
    external = external_root.resolve()
    selected_request_ids = _select_request_ids(references, request_ids)
    paths = evaluation_paths(collection, voxel_divisor=voxel_divisor)
    configuration = _configuration(
        voxel_divisor=voxel_divisor,
        max_grid_voxels=max_grid_voxels,
        memory_limit_bytes=memory_limit_bytes,
    )
    completed: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    jobs = evaluation_jobs(selected_request_ids)
    for index, (method, request_id) in enumerate(jobs, start=1):
        output = collection / method / paths.metrics_directory_name / f"{request_id}.json"
        outcome_path = (
            collection
            / f"evaluation_{voxel_divisor}_outcomes"
            / method
            / f"{request_id}.json"
        )
        started = time.monotonic()
        try:
            if output.is_file():
                record = validate_existing_metric(
                    output,
                    request_id=request_id,
                    voxel_divisor=voxel_divisor,
                    max_grid_voxels=max_grid_voxels,
                    process_memory_limit_bytes=memory_limit_bytes,
                )
                status = "already_scored"
            else:
                command = build_worker_command(
                    python_executable=python_executable,
                    collection_root=collection,
                    reference_manifest=references,
                    external_root=external,
                    method=method,
                    request_id=request_id,
                    voxel_divisor=voxel_divisor,
                    max_grid_voxels=max_grid_voxels,
                    memory_limit_bytes=memory_limit_bytes,
                    surface_sampling_seed=surface_sampling_seed,
                )
                result = launcher(
                    command,
                    memory_limit_bytes=memory_limit_bytes,
                    timeout_seconds=timeout_seconds,
                )
                if result.returncode != 0:
                    raise RuntimeError(
                        f"worker exited {result.returncode}; "
                        f"stderr={result.stderr[-4000:]!r}; stdout={result.stdout[-4000:]!r}"
                    )
                record = validate_existing_metric(
                    output,
                    request_id=request_id,
                    voxel_divisor=voxel_divisor,
                    max_grid_voxels=max_grid_voxels,
                    process_memory_limit_bytes=memory_limit_bytes,
                )
                status = str(record.get("status"))
            item = {
                "index": index,
                "method": method,
                "request_id": request_id,
                "status": status,
                "elapsed_seconds": time.monotonic() - started,
                "metric_path": str(output.resolve()),
            }
            completed.append(item)
            _replace_json_atomic(
                outcome_path,
                {
                    "schema_version": 1,
                    "method": method,
                    "request_id": request_id,
                    "status": str(record.get("status")),
                    "metric_path": str(output.resolve()),
                    "evaluator_configuration": configuration,
                },
            )
            print(json.dumps(item), flush=True)
        except KeyboardInterrupt:
            cancelled = MetricOutcome.unavailable(
                MetricStatus.CANCELLED,
                failure={"code": "user_interrupt", "message": "evaluation cancelled"},
                config=configuration,
            )
            _replace_json_atomic(
                outcome_path,
                {
                    "schema_version": 1,
                    "method": method,
                    "request_id": request_id,
                    "job_outcome": cancelled.to_data(),
                },
            )
            raise
        except Exception as error:
            failure_details = {
                "code": (
                    "timeout"
                    if isinstance(error, subprocess.TimeoutExpired)
                    else "evaluator_process_error"
                ),
                "exception_type": type(error).__name__,
                "message": str(error),
            }
            unavailable = MetricOutcome.unavailable(
                MetricStatus.EVALUATOR_ERROR,
                failure=failure_details,
                config=configuration,
            )
            _replace_json_atomic(
                outcome_path,
                {
                    "schema_version": 1,
                    "method": method,
                    "request_id": request_id,
                    "job_outcome": unavailable.to_data(),
                },
            )
            failure = {
                "index": index,
                "method": method,
                "request_id": request_id,
                "elapsed_seconds": time.monotonic() - started,
                "error": f"{type(error).__name__}: {error}",
            }
            errors.append(failure)
            print(json.dumps(failure), flush=True)
        progress = {
            "schema_version": 1,
            "evaluator_configuration": configuration,
            "timeout_seconds_per_case": timeout_seconds,
            "planned_count": len(jobs),
            "completed_count": len(completed),
            "error_count": len(errors),
            "records": completed,
            "errors": errors,
        }
        _replace_json_atomic(paths.progress_path, progress)
    if errors:
        raise RuntimeError(f"resource-limited evaluation had {len(errors)} errors")
    summary = aggregate_metrics(
        collection,
        selected_request_ids,
        voxel_divisor=voxel_divisor,
        max_grid_voxels=max_grid_voxels,
        process_memory_limit_bytes=memory_limit_bytes,
    )
    write_json_atomic(paths.summary_path, summary)
    return summary


def run_resolution_queue(
    *,
    collection_root: Path,
    reference_manifest: Path,
    external_root: Path,
    python_executable: Path,
    voxel_divisors: Sequence[int] = (128, 512),
    max_grid_voxels: int = DEFAULT_MAX_GRID_VOXELS,
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
    surface_sampling_seed: int = DEFAULT_SURFACE_SAMPLING_SEED,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    request_ids: Sequence[str] | None = None,
    campaign_runner: Callable[..., dict[str, object]] = run_campaign,
) -> dict[str, object]:
    """Run frozen evaluation resolutions serially with durable queue provenance."""

    divisors = tuple(voxel_divisors)
    if (
        not divisors
        or any(type(value) is not int or value <= 0 for value in divisors)
        or len(set(divisors)) != len(divisors)
    ):
        raise ValueError("voxel_divisors must be unique positive integers")
    collection = Path(collection_root).resolve()
    references = Path(reference_manifest).resolve()
    external = Path(external_root).resolve()
    # Keep the virtual-environment launcher path. Resolving this symlink selects
    # the base interpreter and drops the venv site-packages in worker processes.
    python = Path(python_executable).absolute()
    reference_sha256 = hashlib.sha256(references.read_bytes()).hexdigest()
    selected_request_ids = _select_request_ids(references, request_ids)
    manifest = {
        "schema_version": 1,
        "serial": True,
        "collection_root": str(collection),
        "reference_manifest": str(references),
        "reference_manifest_sha256": reference_sha256,
        "request_ids": selected_request_ids,
        "external_root": str(external),
        "python_executable": str(python),
        "voxel_divisors": list(divisors),
        "max_grid_voxels": max_grid_voxels,
        "process_memory_limit_bytes": memory_limit_bytes,
        "surface_sampling_seed": surface_sampling_seed,
        "timeout_seconds_per_case": timeout_seconds,
    }
    collection.mkdir(parents=True, exist_ok=True)
    manifest_path = collection / "evaluation_queue_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise RuntimeError("evaluation queue configuration differs from manifest")
    else:
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")

    completed: list[dict[str, object]] = []
    for index, divisor in enumerate(divisors, start=1):
        started = time.monotonic()
        try:
            summary = campaign_runner(
                collection_root=collection,
                reference_manifest=references,
                external_root=external,
                python_executable=python,
                voxel_divisor=divisor,
                max_grid_voxels=max_grid_voxels,
                memory_limit_bytes=memory_limit_bytes,
                surface_sampling_seed=surface_sampling_seed,
                timeout_seconds=timeout_seconds,
                request_ids=selected_request_ids,
            )
        except BaseException as error:
            _replace_json_atomic(
                collection / "evaluation_queue_progress.json",
                {
                    "schema_version": 1,
                    "status": "FAILED",
                    "completed_divisors": [
                        item["voxel_divisor"] for item in completed
                    ],
                    "failed_divisor": divisor,
                    "error": f"{type(error).__name__}: {error}",
                },
            )
            raise
        completed.append(
            {
                "index": index,
                "voxel_divisor": divisor,
                "elapsed_seconds": time.monotonic() - started,
                "summary": summary,
            }
        )
        _replace_json_atomic(
            collection / "evaluation_queue_progress.json",
            {
                "schema_version": 1,
                "status": "RUNNING" if index < len(divisors) else "SUCCEEDED",
                "completed_divisors": [
                    item["voxel_divisor"] for item in completed
                ],
                "records": completed,
            },
        )
    result = {
        "schema_version": 1,
        "status": "SUCCEEDED",
        "completed_divisors": [item["voxel_divisor"] for item in completed],
        "records": completed,
        "manifest_path": str(manifest_path),
    }
    _replace_json_atomic(collection / "evaluation_queue_summary.json", result)
    return result


def _common_arguments(
    parser: argparse.ArgumentParser, *, include_voxel_divisor: bool = True
) -> None:
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    if include_voxel_divisor:
        parser.add_argument(
            "--voxel-divisor", type=int, default=DEFAULT_VOXEL_DIVISOR
        )
    parser.add_argument(
        "--max-grid-voxels", type=int, default=DEFAULT_MAX_GRID_VOXELS
    )
    parser.add_argument(
        "--memory-limit-bytes", type=int, default=DEFAULT_MEMORY_LIMIT_BYTES
    )
    parser.add_argument(
        "--surface-sampling-seed",
        type=int,
        default=DEFAULT_SURFACE_SAMPLING_SEED,
    )


def _parse_voxel_divisors(value: str) -> tuple[int, ...]:
    try:
        divisors = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "voxel divisors must be comma-separated integers"
        ) from error
    if (
        not divisors
        or any(item <= 0 for item in divisors)
        or len(set(divisors)) != len(divisors)
    ):
        raise argparse.ArgumentTypeError(
            "voxel divisors must be unique positive integers"
        )
    return divisors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    worker = subparsers.add_parser("worker")
    _common_arguments(worker)
    worker.add_argument("--method", choices=("adaptive", "baseline"), required=True)
    worker.add_argument("--request-id", required=True)
    campaign = subparsers.add_parser("campaign")
    _common_arguments(campaign)
    campaign.add_argument(
        "--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS
    )
    campaign.add_argument("--request-id", action="append", dest="request_ids")
    queue = subparsers.add_parser("queue")
    _common_arguments(queue, include_voxel_divisor=False)
    queue.add_argument(
        "--voxel-divisors",
        type=_parse_voxel_divisors,
        default=(128,),
    )
    queue.add_argument(
        "--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS
    )
    queue.add_argument("--request-id", action="append", dest="request_ids")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "worker":
        current_limit = resource.getrlimit(resource.RLIMIT_AS)
        expected = (args.memory_limit_bytes, args.memory_limit_bytes)
        if current_limit != expected:
            raise RuntimeError(
                f"worker address-space limit mismatch: {current_limit} != {expected}"
            )
        result = evaluate_one(
            collection_root=args.collection_root,
            reference_manifest=args.reference_manifest,
            external_root=args.external_root,
            method=args.method,
            request_id=args.request_id,
            voxel_divisor=args.voxel_divisor,
            max_grid_voxels=args.max_grid_voxels,
            memory_limit_bytes=args.memory_limit_bytes,
            surface_sampling_seed=args.surface_sampling_seed,
        )
    elif args.command == "campaign":
        result = run_campaign(
            collection_root=args.collection_root,
            reference_manifest=args.reference_manifest,
            external_root=args.external_root,
            python_executable=Path(sys.executable),
            voxel_divisor=args.voxel_divisor,
            max_grid_voxels=args.max_grid_voxels,
            memory_limit_bytes=args.memory_limit_bytes,
            surface_sampling_seed=args.surface_sampling_seed,
            timeout_seconds=args.timeout_seconds,
            request_ids=args.request_ids,
        )
    else:
        result = run_resolution_queue(
            collection_root=args.collection_root,
            reference_manifest=args.reference_manifest,
            external_root=args.external_root,
            python_executable=Path(sys.executable),
            voxel_divisors=args.voxel_divisors,
            max_grid_voxels=args.max_grid_voxels,
            memory_limit_bytes=args.memory_limit_bytes,
            surface_sampling_seed=args.surface_sampling_seed,
            timeout_seconds=args.timeout_seconds,
            request_ids=args.request_ids,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
