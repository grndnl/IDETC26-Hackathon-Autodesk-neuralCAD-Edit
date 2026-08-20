#!/usr/bin/env python3
"""Verify operation-breadth manifests and immutable source-only evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = Path(
    "experiments/operation_breadth/artifacts/batch_b_terra_luna_v1/manifest.json"
)
COVERAGE = Path("experiments/operation_breadth/artifacts/coverage_matrix.json")
BATCH_B = Path("experiments/bottleneck_study/batches/batch_B.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RUN)
    return parser.parse_args()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        return REPO_ROOT / path
    if path.exists():
        return path
    for anchor in ("experiments", "reports", "data"):
        indices = [index for index, part in enumerate(path.parts) if part == anchor]
        if not indices:
            continue
        relocated = REPO_ROOT.joinpath(*path.parts[indices[-1] :])
        if relocated.exists():
            return relocated
    return path


def _assert_source_only_call(path: Path) -> None:
    call = _json(path)
    forbidden = ("groundtruth", "ground_truth", "/gt/", "reference_edit")
    for image_path in call.get("image_paths", []):
        lowered = str(image_path).lower().replace("\\", "/")
        assert not any(token in lowered for token in forbidden), (
            f"Reference-like image path in provider call {path}: {image_path}"
        )


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")

    coverage = _json(COVERAGE)
    assert coverage["ground_truth_opened"] is False
    assert coverage["request_count"] == 36
    assert coverage["typed_path_count"] == 29
    assert coverage["fallback_path_count"] == 7
    assert len({row["request_id"] for row in coverage["records"]}) == 36

    manifest_path = args.manifest.resolve()
    manifest = _json(manifest_path)
    assert manifest["ground_truth_opened"] is False
    assert manifest["reference_edit_opened"] is False
    assert manifest["batch_d_opened"] is False
    assert manifest["task_count"] == 12
    assert len(manifest["tasks"]) == 12

    with BATCH_B.open(newline="", encoding="utf-8") as handle:
        batch = {row["request_id"]: row["text"] for row in csv.DictReader(handle)}
    observed_ids = {task["request_id"] for task in manifest["tasks"]}
    assert observed_ids == set(batch)

    provider_call_count = 0
    for task in manifest["tasks"]:
        assert task["instruction"] == batch[task["request_id"]]
        source = _path(task["source_step"])
        assert source.is_file(), source
        assert file_sha256(source) == task["source_step_sha256"]
        planner_packet = _path(task["planner_packet"])
        assert planner_packet.is_file(), planner_packet
        packet = _json(planner_packet)
        assert packet["request_id"] == task["request_id"]
        assert len(packet["views"]) == 7
        assert packet["marker_mode"] == "handles"

        calls = [_path(raw) for raw in task["provider_calls"]]
        provider_call_count += len(calls)
        for call in calls:
            assert call.is_file(), call
            _assert_source_only_call(call)

        execution = task.get("execution")
        if execution is not None:
            assert execution["valid"] is True
            candidate = _path(execution["output_step_path"])
            assert candidate.is_file(), candidate
            assert execution["steps"]
            checks = task["deterministic_checks"]
            assert checks
        review_packet = task.get("review_packet")
        if review_packet is not None:
            assert _path(review_packet).is_file(), review_packet

    assert provider_call_count == manifest["model_calls_made"]
    print(
        json.dumps(
            {
                "coverage_requests": coverage["request_count"],
                "typed_paths": coverage["typed_path_count"],
                "fallback_paths": coverage["fallback_path_count"],
                "batch_b_tasks": manifest["task_count"],
                "status_counts": manifest["status_counts"],
                "failure_stage_counts": manifest["failure_stage_counts"],
                "provider_calls": provider_call_count,
                "verified": True,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
