"""Normalize neuralCAD-Edit dataset rows into inference-safe task records."""

from __future__ import annotations

import json
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .contracts import TaskSpec, WorkbenchFailure
from .input_field_policy import audit_input_record
from .xcaf_metadata import XcafOccurrenceRecord, inspect_start_xcaf


def _flatten_paths(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, Path)):
        return (str(value),)
    if hasattr(value, "tolist"):
        return _flatten_paths(value.tolist())
    if isinstance(value, (list, tuple)):
        flattened: list[str] = []
        for item in value:
            flattened.extend(_flatten_paths(item))
        return tuple(flattened)
    return ()


def _resolve_inside_dataset(raw_path: str, dataset_root: Path) -> Path:
    candidate = Path(raw_path)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (dataset_root / candidate).resolve()
    )
    if not resolved.is_relative_to(dataset_root):
        raise WorkbenchFailure(
            "invalid_task",
            "task path escapes the declared dataset root",
            details={"path": raw_path, "dataset_root": str(dataset_root)},
        )
    return resolved


def _required_text(
    row: Mapping[str, object], key: str, *, preserve_literal: bool = False
) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise WorkbenchFailure(
            "invalid_task",
            f"task field {key!r} must be a non-empty string",
        )
    return value if preserve_literal else value.strip()


def load_text_task(row: Mapping[str, object], dataset_root: Path) -> TaskSpec:
    """Load one text-edit row without exposing target-edit fields."""

    if not isinstance(row, Mapping):
        raise WorkbenchFailure("invalid_task", "task row must be a mapping")
    field_audit = audit_input_record(row)
    if not field_audit.allowed:
        raise WorkbenchFailure(
            "unsafe_inference_fields",
            "task row contains fields outside the frozen inference policy",
            details=field_audit.to_data(),
        )
    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise WorkbenchFailure(
            "invalid_task",
            "dataset root does not exist",
            details={"dataset_root": str(root)},
        )

    step_candidates = tuple(
        raw
        for raw in _flatten_paths(row.get("brep_start_path"))
        if Path(raw).suffix.lower() in {".step", ".stp"}
    )
    if len(step_candidates) != 1:
        raise WorkbenchFailure(
            "invalid_task",
            "task must declare exactly one starting STEP path",
            details={"step_candidates": list(step_candidates)},
        )
    start_step = _resolve_inside_dataset(step_candidates[0], root)
    if not start_step.is_file():
        raise WorkbenchFailure(
            "invalid_task",
            "starting STEP file does not exist",
            details={"start_step": str(start_step)},
        )

    permitted_views: list[Path] = []
    for raw_view in _flatten_paths(row.get("views")):
        view = _resolve_inside_dataset(raw_view, root)
        if not view.is_file():
            raise WorkbenchFailure(
                "invalid_task",
                "declared starting view does not exist",
                details={"view": str(view)},
            )
        permitted_views.append(view)

    return TaskSpec(
        task_id=_required_text(row, "request"),
        request_text=_required_text(row, "request_text", preserve_literal=True),
        request_type=_required_text(row, "request_type"),
        source_name=_required_text(row, "file_name"),
        start_step=start_step,
        permitted_views=tuple(permitted_views),
    )


def load_task_json(path: Path, dataset_root: Path | None = None) -> TaskSpec:
    """Load either a source dataset row or an inference-safe normalized task."""

    task_path = Path(path).resolve()
    try:
        row = json.loads(task_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkbenchFailure("invalid_task", "task JSON cannot be read") from error
    if not isinstance(row, dict):
        raise WorkbenchFailure("invalid_task", "task JSON must contain an object")
    field_audit = audit_input_record(row)
    if not field_audit.allowed:
        raise WorkbenchFailure(
            "unsafe_inference_fields",
            "normalized task contains fields outside the frozen inference policy",
            details=field_audit.to_data(),
        )
    root = Path(dataset_root or task_path.parent).resolve()
    if "brep_start_path" in row:
        return load_text_task(row, root)
    required = ("task_id", "request_text", "request_type", "source_name", "start_step")
    missing = [
        name
        for name in required
        if not isinstance(row.get(name), str) or not row[name]
    ]
    if missing:
        raise WorkbenchFailure(
            "invalid_task",
            "normalized task JSON is missing fields",
            details={"missing": missing},
        )
    start = Path(str(row["start_step"]))
    start = start.resolve() if start.is_absolute() else (root / start).resolve()
    if not start.is_relative_to(root) or not start.is_file():
        raise WorkbenchFailure(
            "invalid_task", "starting STEP must be an existing file inside dataset_root"
        )
    raw_views = row.get("permitted_views", [])
    if not isinstance(raw_views, list):
        raise WorkbenchFailure("invalid_task", "permitted_views must be a list")
    views: list[Path] = []
    for raw in raw_views:
        view = Path(str(raw))
        view = view.resolve() if view.is_absolute() else (root / view).resolve()
        if not view.is_relative_to(root) or not view.is_file():
            raise WorkbenchFailure(
                "invalid_task", "permitted view must exist inside dataset_root"
            )
        views.append(view)
    return TaskSpec(
        str(row["task_id"]),
        str(row["request_text"]),
        str(row["request_type"]),
        str(row["source_name"]),
        start,
        tuple(views),
    )


def allowed_input_manifest_sha256(task: TaskSpec) -> str:
    """Hash the exact target-blind inputs allowed for one request."""

    def file_record(path: Path) -> dict[str, object]:
        content = path.read_bytes()
        return {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        }

    request_bytes = task.request_text.encode("utf-8")
    manifest = {
        "request": {
            "sha256": hashlib.sha256(request_bytes).hexdigest(),
            "size_bytes": len(request_bytes),
        },
        "starting_geometry": file_record(task.start_step),
        "starting_views": [file_record(path) for path in task.permitted_views],
    }
    canonical = json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_start_xcaf_inventory(
    task: TaskSpec,
) -> tuple[XcafOccurrenceRecord, ...]:
    """Load optional starting-file metadata without altering task geometry."""

    return inspect_start_xcaf(task.start_step)
