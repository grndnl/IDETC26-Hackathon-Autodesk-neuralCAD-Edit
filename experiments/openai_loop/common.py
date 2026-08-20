"""Shared paths and small utilities for the OpenAI-only broader-edit experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import EditTask

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = Path(
    "experiments/coverage_pilot/artifacts/run_v1/source_only_manifest.json"
)
TASK_LABELS = (
    "platform-hole-pattern",
    "spanner-slot-depth",
    "central-part-covers",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def source_records() -> list[dict[str, Any]]:
    manifest = read_json(SOURCE_MANIFEST)
    if manifest["ground_truth_read_during_generation"]:
        raise RuntimeError("OpenAI-loop inputs must remain source-only")
    by_label = {item["label"]: item for item in manifest["tasks"]}
    if not set(TASK_LABELS).issubset(by_label):
        raise RuntimeError("The source manifest is missing a selected task")
    return [by_label[label] for label in TASK_LABELS]


def edit_task(record: dict[str, Any]) -> EditTask:
    return EditTask(
        request_id=record["request_id"],
        instruction=record["instruction"],
        step_path=Path(record["source_step"]),
        metadata={
            "experiment_label": record["label"],
            "difficulty": record["difficulty"],
            "structural_class": record["structural_class"],
        },
    )


def model_call_files(trace_dir: Path) -> list[Path]:
    return sorted(trace_dir.glob("**/*_model_call_*.json"))


def token_totals(paths: list[Path]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for path in paths:
        usage = read_json(path).get("usage", {})
        for key, value in usage.items():
            if isinstance(value, int) and "token" in key:
                totals[key] = totals.get(key, 0) + value
    return dict(sorted(totals.items()))
