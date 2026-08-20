"""Shared source-only inputs for the compact-inventory variant experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import EditTask

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_MANIFEST = Path("experiments/bottleneck_study/batches/batch_B.csv")
INPUT_AUDIT = Path("experiments/bottleneck_study/outputs/harness_input_audit.csv")
DATA_CONFIG = Path("src/config/edit_192_external.json")
TASK_IDS = {
    "lever-extension": "B7A2N74ZJBF9MZHU_1770174133.012106",
    "button-pair": "B7A2N74ZJBF9MZHU_1770174308.67968",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def source_records() -> list[dict[str, Any]]:
    batch_rows = _rows(BATCH_MANIFEST)
    audit_rows = _rows(INPUT_AUDIT)
    batch_by_id = {row["request_id"]: row for row in batch_rows}
    audit_by_id = {row["request_id"]: row for row in audit_rows}
    storage_root = _storage_root()
    records: list[dict[str, Any]] = []
    for label, request_id in TASK_IDS.items():
        batch = batch_by_id[request_id]
        audit = audit_by_id[request_id]
        if batch["batch"] != "B":
            raise RuntimeError(f"Selected request {request_id} is not in Batch B")
        step_path = storage_root / audit["step_path"]
        if not step_path.is_file():
            raise FileNotFoundError(step_path)
        records.append(
            {
                "label": label,
                "request_id": request_id,
                "instruction": batch["text"],
                "difficulty": batch["difficulty"],
                "structural_class": batch["structural_class"],
                "operation_tags": batch["operation_tags"],
                "source_step": str(step_path.resolve()),
            }
        )
    return records


def edit_task(
    record: dict[str, Any],
    *,
    source_views: dict[str, Path] | None = None,
    planner_markers: list[dict[str, Any]] | None = None,
) -> EditTask:
    metadata: dict[str, Any] = {
        "experiment_label": record["label"],
        "batch": "B",
        "difficulty": record["difficulty"],
        "structural_class": record["structural_class"],
        "operation_tags": record["operation_tags"],
    }
    if planner_markers:
        metadata["planner_markers"] = planner_markers
    return EditTask(
        request_id=record["request_id"],
        instruction=record["instruction"],
        step_path=Path(record["source_step"]),
        source_views=source_views or {},
        metadata=metadata,
    )


def model_call_files(path: Path) -> list[Path]:
    return sorted(path.glob("**/*_model_call_*.json"))


def token_totals(paths: list[Path]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for path in paths:
        usage = read_json(path).get("usage", {})
        for key, value in usage.items():
            if isinstance(value, int) and "token" in key:
                totals[key] = totals.get(key, 0) + value
    return dict(sorted(totals.items()))


def relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _storage_root() -> Path:
    config = read_json(DATA_CONFIG)
    root = Path(config["storage_dir"]["path"])
    return root if root.is_absolute() else REPO_ROOT / root
