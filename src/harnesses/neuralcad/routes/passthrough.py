"""Source-geometry publication floor for a route portfolio."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cadquery as cq

from src.utils.mesh_export import export_stl

from ..models import (
    CandidateDisposition,
    EditTask,
    HarnessResult,
    HarnessStatus,
    RouteStatus,
    RouteTrial,
)
from ..trace import file_sha256
from .base import Route


class PassthroughRoute(Route):
    """Publish the unedited source as the portfolio's guaranteed floor."""

    name = "passthrough"

    def run_route(
        self,
        task: EditTask,
        output_dir: Path,
        observation: Any | None,
    ) -> RouteTrial:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        source_step = task.step_path.expanduser().resolve()
        candidate_step = output_dir / "candidate.step"
        published_step = _copy_or_source(source_step, candidate_step)
        candidate_stl = output_dir / "candidate.stl"
        published_stl = _publish_stl(task, source_step, candidate_stl)
        snapshot = getattr(observation, "snapshot", None)
        result = HarnessResult(
            request_id=task.request_id,
            status=HarnessStatus.EXECUTED,
            snapshot=snapshot,
            candidate_disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(published_step),
            candidate_stl=str(published_stl) if published_stl is not None else None,
            artifact_dir=str(output_dir.resolve()),
        )
        return RouteTrial(
            route=self.name,
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(published_step),
            candidate_stl=str(published_stl) if published_stl is not None else None,
            candidate_sha256=file_sha256(published_step),
            harness_status=result.status,
            source_similarity=1.0,
            artifact_dir=str(output_dir.resolve()),
            result=result,
        )


def _copy_or_source(source: Path, destination: Path) -> Path:
    try:
        shutil.copyfile(source, destination)
    except OSError:
        return source
    return destination


def _publish_stl(task: EditTask, source_step: Path, destination: Path) -> Path | None:
    raw_source_stl = task.metadata.get("source_stl_path")
    if isinstance(raw_source_stl, str):
        source_stl = Path(raw_source_stl).expanduser().resolve()
        if source_stl.is_file():
            try:
                shutil.copyfile(source_stl, destination)
                return destination
            except OSError:
                return source_stl
    try:
        imported = cq.importers.importStep(str(source_step))
        export_stl(imported, destination)
    except Exception:  # noqa: BLE001 - STEP remains a valid publication floor
        return None
    return destination if destination.is_file() else None
