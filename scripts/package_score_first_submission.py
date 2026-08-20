#!/usr/bin/env python3
"""Package one complete score-first campaign for the hackathon PR."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from src.utils.visualise_results import faceted_bar_plot


METRICS = {
    "chamfer_similarity_norm": "chamfer_similarity_norm",
    "volume_f1": "volumetric_f1",
    "diff_f1": "diff_f1",
}


def _json_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_exact(
    source: Path, destination: Path, *, manifest_root: Path
) -> dict[str, object]:
    source_hash = _sha256(source)
    if destination.exists():
        if not destination.is_file() or _sha256(destination) != source_hash:
            raise RuntimeError(f"refusing to overwrite different bytes: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    return {
        "path": destination.relative_to(manifest_root).as_posix(),
        "sha256": source_hash,
        "size_bytes": source.stat().st_size,
    }


def _final_packet(case_root: Path, request_id: str) -> tuple[Path, dict[str, object]]:
    state = _json_object(case_root / "case_state.json")
    if state.get("task_id") != request_id or state.get("state") != "SUCCEEDED":
        raise RuntimeError(f"case is not a terminal success: {request_id}")
    packets = sorted(case_root.glob("final/*/brep_end/*/workbench.json"))
    if len(packets) != 1:
        raise RuntimeError(f"expected exactly one final packet: {request_id}")
    workbench = _json_object(packets[0])
    if workbench.get("task_id") != request_id:
        raise RuntimeError(f"final packet request mismatch: {request_id}")
    return packets[0].parent, workbench


def package(
    campaign_root: Path,
    metrics_root: Path,
    evaluation_summary_path: Path,
    output_root: Path,
) -> dict[str, object]:
    campaign = campaign_root.resolve()
    metrics = metrics_root.resolve()
    output = output_root.resolve()
    campaign_manifest_path = campaign / "campaign_manifest.json"
    campaign_manifest = _json_object(campaign_manifest_path)
    cases = campaign_manifest.get("cases")
    if not isinstance(cases, list):
        raise RuntimeError("campaign manifest has no cases array")
    request_ids = [item.get("request_id") for item in cases if isinstance(item, dict)]
    if (
        len(request_ids) != 48
        or len(set(request_ids)) != 48
        or any(not isinstance(item, str) for item in request_ids)
    ):
        raise RuntimeError("submission requires exactly 48 unique request IDs")

    compact: dict[str, dict[str, float | None]] = {}
    chart_results = {
        "edit": {
            "neuralcad-score-first": {name: {} for name in METRICS}
        }
    }
    exported_cases: list[dict[str, object]] = []
    evaluator_configurations: dict[str, int] = {}

    for request_id in request_ids:
        assert isinstance(request_id, str)
        case_root = campaign / "cases" / request_id / "attempts" / "a-000000" / "case"
        packet_root, workbench = _final_packet(case_root, request_id)
        artifacts = workbench.get("artifacts")
        declared = workbench.get("artifact_sha256")
        if not isinstance(artifacts, dict) or not isinstance(declared, dict):
            raise RuntimeError(f"final packet artifact contract is invalid: {request_id}")
        step_name, stl_name = artifacts.get("step"), artifacts.get("stl")
        if not isinstance(step_name, str) or not isinstance(stl_name, str):
            raise RuntimeError(f"final STEP/STL declaration is missing: {request_id}")
        source_step, source_stl = packet_root / step_name, packet_root / stl_name
        for name, source in (("step", source_step), ("stl", source_stl)):
            if not source.is_file() or declared.get(name) != _sha256(source):
                raise RuntimeError(f"final artifact hash mismatch: {request_id}.{name}")

        metric_path = metrics / f"{request_id}.json"
        metric_record = _json_object(metric_path)
        if metric_record.get("request_id") != request_id:
            raise RuntimeError(f"metric request mismatch: {request_id}")
        config = metric_record.get("evaluator_configuration")
        if not isinstance(config, dict):
            raise RuntimeError(f"metric evaluator configuration is missing: {request_id}")
        config_key = json.dumps(config, sort_keys=True, separators=(",", ":"))
        evaluator_configurations[config_key] = evaluator_configurations.get(config_key, 0) + 1
        means = metric_record.get("mean_across_humans")
        if not isinstance(means, dict):
            raise RuntimeError(f"mean-across-humans metrics are missing: {request_id}")
        compact[request_id] = {}
        for chart_name, source_name in METRICS.items():
            value = means.get(source_name)
            if value is None:
                compact[request_id][source_name] = None
                continue
            if not isinstance(value, (int, float)):
                raise RuntimeError(f"metric is missing: {request_id}.{source_name}")
            score = float(value)
            compact[request_id][source_name] = score
            chart_results["edit"]["neuralcad-score-first"][chart_name][request_id] = score

        exported_cases.append(
            {
                "request_id": request_id,
                "step": _copy_exact(
                    source_step,
                    output / "cad" / f"{request_id}.step",
                    manifest_root=output,
                ),
                "stl": _copy_exact(
                    source_stl,
                    output / "cad" / f"{request_id}.stl",
                    manifest_root=output,
                ),
                "metrics": _copy_exact(
                    metric_path,
                    output / "results" / "per_case" / f"{request_id}.json",
                    manifest_root=output,
                ),
            }
        )

    evaluation_summary = _json_object(evaluation_summary_path.resolve())
    methods = evaluation_summary.get("methods")
    adaptive = methods.get("adaptive") if isinstance(methods, dict) else None
    organizer_scores = (
        adaptive.get("mean_across_cases_of_mean_across_humans")
        if isinstance(adaptive, dict)
        else None
    )
    if not isinstance(organizer_scores, dict):
        raise RuntimeError("organizer evaluation summary has no adaptive aggregate")
    evaluator_configuration = evaluation_summary.get("evaluator_configuration")
    if not isinstance(evaluator_configuration, dict):
        raise RuntimeError("organizer evaluator configuration is missing")
    for config_key in evaluator_configurations:
        config = json.loads(config_key)
        if (
            config.get("voxel_divisor") != evaluator_configuration.get("voxel_divisor")
            or config.get("process_memory_limit_bytes")
            != evaluator_configuration.get("process_memory_limit_bytes")
            or not isinstance(config.get("max_grid_voxels"), int)
            or config["max_grid_voxels"]
            > evaluator_configuration.get("max_grid_voxels", -1)
        ):
            raise RuntimeError("per-case evaluator configuration violates summary policy")
    evaluator_configuration_counts = [
        {"configuration": json.loads(config_key), "case_count": count}
        for config_key, count in sorted(evaluator_configurations.items())
    ]
    aggregate: dict[str, float] = {}
    for metric_name in METRICS.values():
        organizer_value = organizer_scores.get(metric_name)
        if not isinstance(organizer_value, (int, float)):
            raise RuntimeError(f"organizer aggregate is missing: {metric_name}")
        aggregate[metric_name] = float(organizer_value)

    results_root = output / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "per_case_results.json").write_text(
        json.dumps(compact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (results_root / "aggregate_results.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "case_count": 48,
                "scored_count": adaptive.get("scored_count"),
                "evaluation_incomplete_count": adaptive.get("evaluation_incomplete_count"),
                "metric_outcome_status_counts": adaptive.get("metric_outcome_status_counts"),
                "aggregation": (
                    "organizer evaluator metric-wise mean of computed per-case means "
                    "across two human references"
                ),
                "evaluator_configuration": evaluator_configuration,
                "per_case_evaluator_configuration_counts": evaluator_configuration_counts,
                "scores": aggregate,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (results_root / "all_results.json").write_text(
        json.dumps(chart_results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    organizer_summary = _copy_exact(
        evaluation_summary_path.resolve(),
        results_root / "organizer_evaluation_summary.json",
        manifest_root=output,
    )
    chart_config = {
        "storage_dir": {"path": str(output)},
        "benchmark_eval_users": {"edit": ["neuralcad-score-first"]},
    }
    faceted_bar_plot(config=chart_config, results=chart_results)

    packaged_results = {
        name: {
            "path": path.resolve().relative_to(output).as_posix(),
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in {
            "per_case_results": results_root / "per_case_results.json",
            "aggregate_results": results_root / "aggregate_results.json",
            "all_results": results_root / "all_results.json",
            "metric_bar_facets": results_root / "metric_bar_facets.png",
        }.items()
    }

    manifest = {
        "schema_version": 1,
        "campaign_manifest": {
            "sha256": _sha256(campaign_manifest_path),
            "git_commit": campaign_manifest.get("git_commit"),
        },
        "case_count": 48,
        "cases": exported_cases,
        "aggregate_scores": aggregate,
        "evaluator_configuration": evaluator_configuration,
        "per_case_evaluator_configuration_counts": evaluator_configuration_counts,
        "organizer_evaluation_summary": organizer_summary,
        "packaged_results": packaged_results,
    }
    (output / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--evaluation-summary", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = package(
        args.campaign_root,
        args.metrics_root,
        args.evaluation_summary,
        args.output_root,
    )
    print(json.dumps({"case_count": result["case_count"], "scores": result["aggregate_scores"]}, sort_keys=True))


if __name__ == "__main__":
    main()
