#!/usr/bin/env python3
"""Collect canonical all-48 results and evaluate them sequentially offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cadquery as cq

from scripts.record_completed_case_metrics import (
    _score_reference,
    record_completed_case_metrics,
)
from src.cad_workbench.attempts import AttemptRecord, select_canonical_attempt
from src.utils import evals_diff, evals_feature_geometric
from src.utils.cad_export import export_stl


BASELINE_USER_ID = "gpt-5.6-sol_openai-high_cadquery-script"
METRIC_NAMES = ("chamfer_similarity_norm", "volumetric_f1", "diff_f1")
TERMINAL_STATES = {"SUCCEEDED", "FAILED"}


@dataclass(frozen=True)
class AdaptiveCase:
    request_id: str
    case_root: Path
    state: str
    stop_reason: str | None


@dataclass(frozen=True)
class BaselineCase:
    request_id: str
    settings_path: Path
    candidate_step: Path


@dataclass(frozen=True)
class EvaluationPaths:
    collection_root: Path
    voxel_divisor: int

    @property
    def metrics_directory_name(self) -> str:
        return f"metrics_{self.voxel_divisor}"

    @property
    def progress_path(self) -> Path:
        return self.collection_root / f"evaluation_{self.voxel_divisor}_progress.json"

    @property
    def summary_path(self) -> Path:
        return self.collection_root / f"evaluation_{self.voxel_divisor}_summary.json"


def evaluation_paths(collection_root: Path, *, voxel_divisor: int) -> EvaluationPaths:
    if voxel_divisor <= 0:
        raise ValueError("voxel divisor must be positive")
    return EvaluationPaths(Path(collection_root), voxel_divisor)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError(f"refusing to replace different artifact: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(encoded, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def ensure_symlink(path: Path, target: Path) -> None:
    target = target.resolve()
    if path.is_symlink():
        if path.resolve() != target:
            raise RuntimeError(f"symlink target mismatch: {path}")
        return
    if path.exists():
        raise RuntimeError(f"collection path already exists and is not a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target, target_is_directory=target.is_dir())


def select_adaptive_cases(
    campaign_roots: Iterable[Path],
) -> tuple[dict[str, AdaptiveCase], dict[str, list[Path]]]:
    """Select explicit canonical attempts; never infer precedence from root order."""

    selected: dict[str, AdaptiveCase] = {}
    superseded: dict[str, list[Path]] = {}
    for raw_root in campaign_roots:
        root = Path(raw_root).resolve()
        for case_container in sorted((root / "cases").glob("*")):
            canonical_path = case_container / "canonical_attempt.json"
            if canonical_path.is_file():
                canonical = load_object(canonical_path)
                request_id = canonical.get("request_id")
                attempt_id = canonical.get("attempt_id")
                if request_id != case_container.name or not isinstance(attempt_id, str):
                    raise RuntimeError(
                        f"malformed canonical attempt: {canonical_path}"
                    )
                attempt_records: list[AttemptRecord] = []
                for attempt_path in sorted(
                    (case_container / "attempts").glob("a-*/attempt.json")
                ):
                    attempt_records.append(
                        AttemptRecord.from_data(load_object(attempt_path))
                    )
                selected_attempt = select_canonical_attempt(attempt_records)
                if selected_attempt is None or selected_attempt.attempt_id != attempt_id:
                    raise RuntimeError(
                        f"canonical attempt policy mismatch: {canonical_path}"
                    )
                case_root = Path(selected_attempt.case_root).resolve()
                superseded[request_id] = [
                    Path(item.case_root).resolve()
                    for item in attempt_records
                    if item.attempt_id != attempt_id
                ]
            else:
                # Backward-compatible read of an unambiguous legacy case root.
                case_root = case_container
                request_id = case_container.name
            manifest_path = case_root / "manifest.json"
            state_path = case_root / "case_state.json"
            if not manifest_path.is_file() or not state_path.is_file():
                continue
            manifest = load_object(manifest_path)
            task = manifest.get("task")
            if not isinstance(task, dict) or not isinstance(task.get("task_id"), str):
                raise RuntimeError(f"malformed adaptive manifest: {manifest_path}")
            manifest_request_id = str(task["task_id"])
            if manifest_request_id != request_id:
                raise RuntimeError(f"adaptive case directory identity mismatch: {case_root}")
            state_record = load_object(state_path)
            if state_record.get("task_id") != request_id:
                raise RuntimeError(f"adaptive state identity mismatch: {state_path}")
            state = state_record.get("state")
            if state not in TERMINAL_STATES:
                continue
            previous = selected.get(request_id)
            if previous is not None:
                raise RuntimeError(
                    "ambiguous duplicate adaptive case; explicit cross-root attempt "
                    f"lineage is required: {request_id}"
                )
            stop_reason = state_record.get("stop_reason")
            selected[request_id] = AdaptiveCase(
                request_id=request_id,
                case_root=Path(case_root).resolve(),
                state=str(state),
                stop_reason=str(stop_reason) if stop_reason is not None else None,
            )
    return selected, superseded


def discover_baseline_settings(
    output_roots: Iterable[Path],
) -> dict[str, BaselineCase]:
    selected: dict[str, BaselineCase] = {}
    for raw_root in output_roots:
        root = Path(raw_root).resolve()
        for settings_path in sorted(root.rglob("settings.json")):
            settings = load_object(settings_path)
            request_id = settings.get("edit_request_id")
            if not isinstance(request_id, str) or not request_id:
                continue
            if settings.get("userId") != BASELINE_USER_ID:
                raise RuntimeError(f"unexpected baseline user ID: {settings_path}")
            if request_id in selected:
                raise RuntimeError(f"duplicate baseline settings for {request_id}")
            raw_candidate = settings.get("filename")
            if not isinstance(raw_candidate, str) or not raw_candidate:
                raise RuntimeError(f"baseline settings has no candidate STEP: {settings_path}")
            candidate = Path(raw_candidate).resolve()
            if not candidate.is_file():
                raise RuntimeError(f"baseline candidate STEP is missing: {candidate}")
            selected[request_id] = BaselineCase(
                request_id=request_id,
                settings_path=settings_path.resolve(),
                candidate_step=candidate,
            )
    return selected


def validate_exact_request_set(
    expected: set[str], observed: set[str], *, label: str
) -> None:
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise RuntimeError(f"{label} request set mismatch: missing={missing}, extra={extra}")


def evaluation_jobs(request_ids: Iterable[str]) -> list[tuple[str, str]]:
    ordered = list(request_ids)
    return [("adaptive", item) for item in ordered] + [
        ("baseline", item) for item in ordered
    ]


def reference_request_ids(reference_manifest: Path) -> list[str]:
    manifest = load_object(reference_manifest.resolve())
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise RuntimeError("reference manifest requires a cases list")
    request_ids = [
        item.get("request_id") for item in cases if isinstance(item, dict)
    ]
    if (
        len(request_ids) != 48
        or any(not isinstance(item, str) or not item for item in request_ids)
        or len(set(request_ids)) != 48
    ):
        raise RuntimeError("reference manifest must contain exactly 48 unique requests")
    return [str(item) for item in request_ids]


def adaptive_candidate_hash(case: AdaptiveCase) -> str | None:
    if case.state != "SUCCEEDED":
        return None
    packets = sorted((case.case_root / "final").glob("*/brep_end/*/workbench.json"))
    if len(packets) != 1:
        raise RuntimeError(
            f"successful adaptive case requires one final packet: {case.request_id}"
        )
    packet = load_object(packets[0])
    artifacts = packet.get("artifacts")
    stl_name = artifacts.get("stl") if isinstance(artifacts, dict) else None
    if not isinstance(stl_name, str):
        raise RuntimeError(f"adaptive final packet has no STL: {case.request_id}")
    stl_path = packets[0].parent / stl_name
    if not stl_path.is_file():
        raise RuntimeError(f"adaptive final STL is missing: {case.request_id}")
    return sha256(stl_path)


def materialize_baseline_case(
    collection_root: Path, case: BaselineCase
) -> dict[str, object]:
    case_root = collection_root / "cases" / case.request_id
    case_root.mkdir(parents=True, exist_ok=True)
    source_settings_link = case_root / "source_settings.json"
    candidate_step_link = case_root / "candidate.step"
    candidate_stl = case_root / "candidate.stl"
    ensure_symlink(source_settings_link, case.settings_path)
    ensure_symlink(candidate_step_link, case.candidate_step)

    source_settings = load_object(case.settings_path)
    normalized_settings = dict(source_settings)
    # Keep the normalized record self-contained. Resolving this symlink would
    # point back to the immutable source tree instead of the collection path.
    normalized_settings["filename"] = str(candidate_step_link.absolute())
    normalized_settings["collection_provenance"] = {
        "source_settings": str(case.settings_path),
        "source_candidate_step": str(case.candidate_step),
        "transform": "canonical STL tessellation only; STEP geometry unchanged",
    }
    write_json_atomic(case_root / "settings.json", normalized_settings)

    if not candidate_stl.is_file():
        imported = cq.importers.importStep(str(case.candidate_step))
        temporary = candidate_stl.with_name(f".{candidate_stl.name}.{os.getpid()}.tmp")
        try:
            export_stl(temporary, imported)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError(f"empty canonical STL for {case.request_id}")
            os.replace(temporary, candidate_stl)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    return {
        "request_id": case.request_id,
        "case_root": str(case_root.resolve()),
        "source_settings": str(case.settings_path),
        "source_candidate_step": str(case.candidate_step),
        "source_settings_sha256": sha256(case.settings_path),
        "candidate_step_sha256": sha256(case.candidate_step),
        "candidate_stl_sha256": sha256(candidate_stl),
        "normalized_settings_sha256": sha256(case_root / "settings.json"),
    }


def collect_results(
    *,
    collection_root: Path,
    reference_manifest: Path,
    adaptive_sources: list[Path],
    baseline_sources: list[Path],
) -> dict[str, object]:
    collection = collection_root.resolve()
    reference = reference_manifest.resolve()
    request_ids = reference_request_ids(reference)
    expected = set(request_ids)
    adaptive, superseded = select_adaptive_cases(adaptive_sources)
    baseline = discover_baseline_settings(baseline_sources)
    validate_exact_request_set(expected, set(adaptive), label="adaptive")
    validate_exact_request_set(expected, set(baseline), label="baseline")

    adaptive_root = collection / "adaptive"
    baseline_root = collection / "baseline"
    adaptive_records = []
    baseline_records = []
    for request_id in request_ids:
        selected = adaptive[request_id]
        link = adaptive_root / "cases" / request_id
        ensure_symlink(link, selected.case_root)
        adaptive_records.append(
            {
                "request_id": request_id,
                "case_state": selected.state,
                "case_stop_reason": selected.stop_reason,
                "case_link": str(link),
                "source_case_root": str(selected.case_root),
                "superseded_case_roots": [
                    str(path) for path in superseded.get(request_id, [])
                ],
                "candidate_stl_sha256": adaptive_candidate_hash(selected),
            }
        )
        baseline_records.append(
            materialize_baseline_case(baseline_root, baseline[request_id])
        )

    common = {
        "schema_version": 1,
        "case_count": 48,
        "request_ids": request_ids,
        "reference_manifest": str(reference),
        "reference_manifest_sha256": sha256(reference),
    }
    adaptive_manifest = {
        **common,
        "method": "score_first_late_commitment_harness",
        "records": adaptive_records,
    }
    baseline_manifest = {
        **common,
        "method": "original_hackathon_baseline_harness_gpt_5_6_sol",
        "baseline_user_id": BASELINE_USER_ID,
        "stl_export": {
            "implementation": "src.utils.cad_export.export_stl",
            "linear_tolerance": 0.1,
            "angular_tolerance": 0.1,
            "ascii": False,
        },
        "records": baseline_records,
    }
    write_json_atomic(adaptive_root / "manifest.json", adaptive_manifest)
    write_json_atomic(baseline_root / "manifest.json", baseline_manifest)
    combined = {
        **common,
        "adaptive_manifest": str((adaptive_root / "manifest.json").resolve()),
        "adaptive_manifest_sha256": sha256(adaptive_root / "manifest.json"),
        "baseline_manifest": str((baseline_root / "manifest.json").resolve()),
        "baseline_manifest_sha256": sha256(baseline_root / "manifest.json"),
    }
    write_json_atomic(collection / "manifest.json", combined)
    return combined


def _external_file(external_root: Path, raw: object) -> Path:
    if not isinstance(raw, str) or not raw:
        raise RuntimeError("reference path must be non-empty text")
    path = (external_root / raw).resolve()
    if not path.is_relative_to(external_root) or not path.is_file():
        raise RuntimeError(f"reference file is missing or unsafe: {raw}")
    return path


def score_baseline_case(
    *,
    case_root: Path,
    reference: dict[str, object],
    reference_manifest: Path,
    external_root: Path,
    output_path: Path,
    voxel_divisor: int,
    surface_sampling_seed: int,
    max_grid_voxels: int | None = None,
    process_memory_limit_bytes: int | None = None,
) -> dict[str, object]:
    settings_path = case_root / "settings.json"
    settings = load_object(settings_path)
    request_id = settings.get("edit_request_id")
    if request_id != reference.get("request_id"):
        raise RuntimeError(f"baseline request identity mismatch: {case_root}")
    if settings.get("userId") != BASELINE_USER_ID:
        raise RuntimeError(f"unexpected baseline user ID: {case_root}")
    candidate_step = case_root / "candidate.step"
    candidate_stl = case_root / "candidate.stl"
    if not candidate_step.is_file() or not candidate_stl.is_file():
        raise RuntimeError(f"baseline collection candidate is incomplete: {case_root}")
    start = _external_file(external_root, reference.get("start_stl"))
    primary = _external_file(external_root, reference.get("primary_human_stl"))
    second = _external_file(external_root, reference.get("second_human_stl"))
    primary_metrics, primary_failures, primary_outcomes = _score_reference(
        primary,
        candidate_stl,
        start,
        external_root,
        surface_sampling_seed,
        "primary_human",
        voxel_divisor,
        max_grid_voxels,
    )
    second_metrics, second_failures, second_outcomes = _score_reference(
        second,
        candidate_stl,
        start,
        external_root,
        surface_sampling_seed,
        "second_human",
        voxel_divisor,
        max_grid_voxels,
    )
    agreement_metrics, agreement_failures, agreement_outcomes = _score_reference(
        primary,
        second,
        start,
        external_root,
        surface_sampling_seed,
        "human_reference_agreement",
        voxel_divisor,
        max_grid_voxels,
    )
    mean_metrics = {
        metric: (
            statistics.fmean([primary_metrics[metric], second_metrics[metric]])
            if primary_metrics[metric] is not None and second_metrics[metric] is not None
            else None
        )
        for metric in METRIC_NAMES
    }
    worst_metrics = {
        metric: (
            min(primary_metrics[metric], second_metrics[metric])
            if primary_metrics[metric] is not None and second_metrics[metric] is not None
            else None
        )
        for metric in METRIC_NAMES
    }
    divergence_threshold = 0.2
    divergent = any(
        primary_metrics[metric] is not None
        and second_metrics[metric] is not None
        and abs(float(primary_metrics[metric]) - float(second_metrics[metric]))
        > divergence_threshold
        for metric in METRIC_NAMES
    )
    scored = all(
        outcome["status"] == "COMPUTED"
        for outcome in [*primary_outcomes.values(), *second_outcomes.values()]
    )
    start_time = settings.get("start_time")
    end_time = settings.get("end_time")
    duration = (
        float(end_time) - float(start_time)
        if isinstance(start_time, (int, float)) and isinstance(end_time, (int, float))
        else None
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
        "schema_version": 1,
        "request_id": request_id,
        "request_text": reference.get("request_text"),
        "method": "original_hackathon_baseline_harness",
        "case_state": "SUCCEEDED",
        "case_stop_reason": None,
        "status": "scored" if scored else "evaluation_incomplete",
        "offline_evaluation": True,
        "surface_sampling_seed": surface_sampling_seed,
        "evaluator_configuration": evaluator_configuration,
        "evaluator_sources": {
            "evals_diff.py": sha256(Path(evals_diff.__file__).resolve()),
            "evals_feature_geometric.py": sha256(
                Path(evals_feature_geometric.__file__).resolve()
            ),
        },
        "reference_manifest_sha256": sha256(reference_manifest),
        "input_sha256": {
            "start_stl": sha256(start),
            "primary_human_stl": sha256(primary),
            "second_human_stl": sha256(second),
            "candidate_step": sha256(candidate_step),
            "candidate_stl": sha256(candidate_stl),
        },
        "run": {
            "model": "gpt-5.6-sol",
            "reasoning_effort": "high",
            "user_id": BASELINE_USER_ID,
            "edit_id": settings.get("edit_id"),
            "duration_seconds": duration,
            "token_counts": settings.get("token_counts"),
        },
        "final_packet": {
            "candidate_step": str(candidate_step.resolve()),
            "candidate_stl": str(candidate_stl.resolve()),
            "settings_path": str(settings_path.resolve()),
            "source_settings_path": str((case_root / "source_settings.json").resolve()),
        },
        "primary_human": primary_metrics,
        "second_human": second_metrics,
        "mean_across_humans": mean_metrics,
        "worst_across_humans": worst_metrics,
        "human_reference_agreement": agreement_metrics,
        "human_reference_divergence": {
            "threshold": divergence_threshold,
            "flagged": divergent,
        },
        "metric_outcomes": {
            "primary_human": primary_outcomes,
            "second_human": second_outcomes,
            "human_reference_agreement": agreement_outcomes,
        },
        "failures": primary_failures + second_failures + agreement_failures,
    }
    write_json_atomic(output_path, report)
    return report


def validate_existing_metric(
    path: Path,
    *,
    request_id: str,
    voxel_divisor: int,
    max_grid_voxels: int | None = None,
    process_memory_limit_bytes: int | None = None,
) -> dict[str, object]:
    record = load_object(path)
    configuration = record.get("evaluator_configuration")
    if (
        record.get("request_id") != request_id
        or not isinstance(configuration, dict)
        or configuration.get("voxel_divisor") != voxel_divisor
        or configuration.get("max_grid_voxels") != max_grid_voxels
        or configuration.get("process_memory_limit_bytes")
        != process_memory_limit_bytes
    ):
        raise RuntimeError(f"existing metric identity/configuration mismatch: {path}")
    return record


def aggregate_metrics(
    collection_root: Path,
    request_ids: list[str],
    *,
    voxel_divisor: int = 128,
    max_grid_voxels: int | None = None,
    process_memory_limit_bytes: int | None = None,
) -> dict[str, object]:
    paths = evaluation_paths(collection_root, voxel_divisor=voxel_divisor)
    methods: dict[str, object] = {}
    for method in ("adaptive", "baseline"):
        records = [
            load_object(
                collection_root
                / method
                / paths.metrics_directory_name
                / f"{item}.json"
            )
            for item in request_ids
        ]
        status_counts: dict[str, int] = {}
        for record in records:
            outcomes = record.get("metric_outcomes")
            if not isinstance(outcomes, dict):
                continue
            for reference_name in ("primary_human", "second_human"):
                reference_outcomes = outcomes.get(reference_name)
                if not isinstance(reference_outcomes, dict):
                    continue
                for outcome in reference_outcomes.values():
                    status = outcome.get("status") if isinstance(outcome, dict) else None
                    if isinstance(status, str):
                        status_counts[status] = status_counts.get(status, 0) + 1
        methods[method] = {
            "case_count": len(records),
            "scored_count": sum(record.get("status") == "scored" for record in records),
            "failed_zero_count": sum(
                record.get("status") == "failed_zero" for record in records
            ),
            "evaluation_incomplete_count": sum(
                record.get("status") == "evaluation_incomplete" for record in records
            ),
            "metric_outcome_status_counts": status_counts,
            "records_with_failure_messages_count": sum(
                bool(record.get("failures")) for record in records
            ),
            "mean_across_cases_of_mean_across_humans": {
                metric: (
                    statistics.fmean(values)
                    if (
                        values := [
                            float(record["mean_across_humans"][metric])
                            for record in records
                            if record["mean_across_humans"].get(metric) is not None
                        ]
                    )
                    else None
                )
                for metric in METRIC_NAMES
            },
        }
    return {
        "schema_version": 2,
        "case_count_per_method": len(request_ids),
        "evaluation_count": 2 * len(request_ids),
        "evaluator_configuration": {
            "voxel_divisor": voxel_divisor,
            "max_grid_voxels": max_grid_voxels,
            "process_memory_limit_bytes": process_memory_limit_bytes,
        },
        "methods": methods,
    }


def evaluate_results(
    *,
    collection_root: Path,
    reference_manifest: Path,
    external_root: Path,
    voxel_divisor: int = 128,
    surface_sampling_seed: int = 20260817,
) -> dict[str, object]:
    collection = collection_root.resolve()
    reference_path = reference_manifest.resolve()
    external = external_root.resolve()
    request_ids = reference_request_ids(reference_path)
    references = load_object(reference_path)
    reference_by_id = {
        str(item["request_id"]): item
        for item in references["cases"]
        if isinstance(item, dict)
    }
    errors: list[dict[str, str]] = []
    completed: list[dict[str, object]] = []
    progress_path = collection / "evaluation_128_progress.json"
    for index, (method, request_id) in enumerate(evaluation_jobs(request_ids), start=1):
        output = collection / method / "metrics_128" / f"{request_id}.json"
        started = time.monotonic()
        try:
            if output.is_file():
                record = validate_existing_metric(
                    output, request_id=request_id, voxel_divisor=voxel_divisor
                )
                status = "already_scored"
            elif method == "adaptive":
                record = record_completed_case_metrics(
                    collection / "adaptive" / "cases" / request_id,
                    reference_path,
                    external,
                    output,
                    offline_evaluation=True,
                    surface_sampling_seed=surface_sampling_seed,
                    voxel_divisor=voxel_divisor,
                    max_grid_voxels=None,
                )
                status = str(record["status"])
            else:
                record = score_baseline_case(
                    case_root=collection / "baseline" / "cases" / request_id,
                    reference=reference_by_id[request_id],
                    reference_manifest=reference_path,
                    external_root=external,
                    output_path=output,
                    voxel_divisor=voxel_divisor,
                    surface_sampling_seed=surface_sampling_seed,
                )
                status = str(record["status"])
            item = {
                "index": index,
                "method": method,
                "request_id": request_id,
                "status": status,
                "elapsed_seconds": time.monotonic() - started,
                "metric_path": str(output.resolve()),
            }
            completed.append(item)
            print(json.dumps(item), flush=True)
        except BaseException as error:
            failure = {
                "index": str(index),
                "method": method,
                "request_id": request_id,
                "error": f"{type(error).__name__}: {error}",
            }
            errors.append(failure)
            print(json.dumps(failure), flush=True)
        progress = {
            "schema_version": 1,
            "evaluator_configuration": {
                "voxel_divisor": voxel_divisor,
                "max_grid_voxels": None,
            },
            "planned_count": 96,
            "completed_count": len(completed),
            "error_count": len(errors),
            "records": completed,
            "errors": errors,
        }
        temporary = progress_path.with_name(f".{progress_path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(progress, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, progress_path)
    if errors:
        raise RuntimeError(f"sequential evaluation completed with {len(errors)} errors")
    aggregate = aggregate_metrics(collection, request_ids)
    write_json_atomic(collection / "evaluation_128_summary.json", aggregate)
    return aggregate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    collect = subparsers.add_parser("collect")
    collect.add_argument("--collection-root", type=Path, required=True)
    collect.add_argument("--reference-manifest", type=Path, required=True)
    collect.add_argument("--adaptive-source", type=Path, action="append", required=True)
    collect.add_argument("--baseline-source", type=Path, action="append", required=True)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--collection-root", type=Path, required=True)
    evaluate.add_argument("--reference-manifest", type=Path, required=True)
    evaluate.add_argument("--external-root", type=Path, required=True)
    evaluate.add_argument("--voxel-divisor", type=int, default=128)
    evaluate.add_argument("--surface-sampling-seed", type=int, default=20260817)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "collect":
        result = collect_results(
            collection_root=args.collection_root,
            reference_manifest=args.reference_manifest,
            adaptive_sources=args.adaptive_source,
            baseline_sources=args.baseline_source,
        )
    else:
        if args.voxel_divisor != 128:
            raise RuntimeError("this frozen campaign evaluates only at resolution 128")
        result = evaluate_results(
            collection_root=args.collection_root,
            reference_manifest=args.reference_manifest,
            external_root=args.external_root,
            voxel_divisor=args.voxel_divisor,
            surface_sampling_seed=args.surface_sampling_seed,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
