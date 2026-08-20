"""Shared source-mesh helpers for candidate-producing routes."""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq

from src.utils.mesh_export import export_stl

from ..models import EditTask
from ..portfolio import mesh_volumetric_f1


def source_similarity(
    task: EditTask,
    output_dir: Path,
    candidate_stl: Path | None,
) -> float | None:
    if candidate_stl is None or not candidate_stl.is_file():
        return None
    source = source_stl(task, output_dir)
    if source is None:
        return None
    try:
        similarity = mesh_volumetric_f1(source, candidate_stl)
    except Exception:  # noqa: BLE001 - advisory source-only evidence may be absent
        return None
    return similarity if math.isfinite(similarity) else None


def source_stl(task: EditTask, output_dir: Path) -> Path | None:
    raw_path = task.metadata.get("source_stl_path")
    if isinstance(raw_path, str):
        path = Path(raw_path).expanduser().resolve()
        if path.is_file():
            return path
    destination = output_dir / "source.stl"
    try:
        imported = cq.importers.importStep(str(task.step_path.expanduser().resolve()))
        export_stl(imported, destination)
    except Exception:  # noqa: BLE001 - selector can proceed without similarity
        return None
    return destination if destination.is_file() else None
