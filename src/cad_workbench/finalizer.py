"""Independent final materialization of one accepted CAD snapshot."""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.utils.cad_export import export_stl as export_canonical_stl

from .artifacts import SnapshotStore
from .benchmark_packet import (
    BenchmarkPacketMetadata,
    original_settings,
    packet_directory,
)
from .contracts import SnapshotRecord, WorkbenchFailure
from .shape_backend import inspect_step, load_step
from .rendering import render_step_views

STANDARD_VIEWS = (
    "toprightiso",
    "front",
    "back",
    "left",
    "right",
    "top",
    "bottom",
)


@dataclass(frozen=True, slots=True)
class FinalizationResult:
    snapshot_id: str
    step_path: Path
    stl_path: Path
    settings_path: Path
    workbench_path: Path
    views: dict[str, Path]


class Finalizer:
    def __init__(
        self,
        store: SnapshotStore,
        *,
        python_executable: Path,
        render_size: tuple[int, int] = (1024, 1024),
        render_timeout_seconds: float = 120.0,
        packet_output_root: Path | None = None,
        packet_user_id: str = "cad-workbench",
        packet_edit_id: str | None = None,
        packet_start_time: float | None = None,
        packet_run_mode: str = "unconfigured",
    ) -> None:
        self.store = store
        self.python_executable = Path(python_executable).expanduser().absolute()
        self.render_size = render_size
        self.render_timeout_seconds = render_timeout_seconds
        self._repository_root = Path(__file__).resolve().parents[2]
        self.packet_output_root = Path(
            packet_output_root or (self.store.root / "final")
        ).expanduser().resolve()
        self.packet_user_id = packet_user_id
        self.packet_start_time = float(
            time.time() if packet_start_time is None else packet_start_time
        )
        self.packet_edit_id = packet_edit_id or (
            f"{self.packet_user_id}_{self.packet_start_time}"
        )
        self.packet_run_mode = packet_run_mode

    def finalize(
        self,
        snapshot: SnapshotRecord,
        *,
        semantic_resolution: Mapping[str, object] | None = None,
        require_views: bool = True,
    ) -> FinalizationResult:
        metadata = self._metadata(failed_run=False)
        final_root = packet_directory(self.packet_output_root, metadata)
        if final_root.exists():
            raise WorkbenchFailure(
                "artifact_exists", "benchmark packet output already exists"
            )
        final_root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=final_root.parent))
        try:
            step_path = staging / "tmp.step"
            shutil.copyfile(snapshot.step_path, step_path)
            summary, validation = inspect_step(step_path)
            if not self.store.is_structurally_acceptable(validation):
                raise WorkbenchFailure(
                    "finalization_failure",
                    "selected snapshot introduced a structural regression",
                    details={
                        "issues": list(validation.issues),
                        "structural_regressions": self.store.structural_regressions(
                            validation
                        ),
                    },
                )

            imported = load_step(step_path)
            stl_path = staging / "tmp.stl"
            export_canonical_stl(stl_path, imported)
            render_error: dict[str, object] | None = None
            try:
                rendered_views = self._render_views(step_path, staging)
            except WorkbenchFailure as error:
                if require_views:
                    raise
                rendered_views = {}
                render_error = error.to_data()
            if require_views and set(rendered_views) != set(STANDARD_VIEWS):
                raise WorkbenchFailure(
                    "finalization_failure",
                    "Autodesk renderer did not produce all standard views",
                )
            for transient_name in (
                "render_request.json",
                "render_stdout.txt",
                "render_stderr.txt",
            ):
                (staging / transient_name).unlink(missing_ok=True)

            settings_path = staging / "settings.json"
            settings = original_settings(metadata, filename=final_root / "tmp.step")
            if semantic_resolution is not None:
                settings["semantic_outcome"] = semantic_resolution.get("outcome")
                settings["unresolved_obligation_ids"] = list(
                    semantic_resolution.get("unresolved_obligation_ids", [])
                )
            settings_path.write_text(
                json.dumps(
                    settings,
                    indent=4,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            artifact_paths = {
                "settings": settings_path,
                "step": step_path,
                "stl": stl_path,
                **{
                    name: staging / f"tmp_{name}.png" for name in rendered_views
                },
            }
            workbench_path = staging / "workbench.json"
            workbench_path.write_text(
                json.dumps(
                    {
                        "artifact_sha256": {
                            name: self._sha256(path)
                            for name, path in artifact_paths.items()
                        },
                        "artifacts": {
                            "settings": "settings.json",
                            "step": "tmp.step",
                            "stl": "tmp.stl",
                            "views": {
                                name: f"tmp_{name}.png" for name in rendered_views
                            },
                        },
                        "fallback_noop": snapshot.producer_trial_id is None,
                        "request_text": self.store.task.request_text,
                        "run_mode": self.packet_run_mode,
                        "schema_version": 1,
                        "selected_snapshot_id": snapshot.snapshot_id,
                        "semantic_finalization": (
                            None
                            if semantic_resolution is None
                            else dict(semantic_resolution)
                        ),
                        "semantic_status": (
                            "no_op_failure"
                            if snapshot.producer_trial_id is None
                            else (
                                str(semantic_resolution.get("outcome")).lower()
                                if semantic_resolution is not None
                                else "candidate_not_ground_truth_verified"
                            )
                        ),
                        "render_limitation": render_error,
                        "summary": summary.to_data(),
                        "task_id": self.store.task.task_id,
                        "validation": validation.to_data(),
                    },
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(staging, final_root)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        return FinalizationResult(
            snapshot_id=snapshot.snapshot_id,
            step_path=final_root / "tmp.step",
            stl_path=final_root / "tmp.stl",
            settings_path=final_root / "settings.json",
            workbench_path=final_root / "workbench.json",
            views={name: final_root / f"tmp_{name}.png" for name in rendered_views},
        )

    def materialize_failed_packet(
        self,
        reason: str,
        error: dict[str, object] | None,
        *,
        audit: dict[str, object],
    ) -> dict[str, object]:
        """Emit an original-readable failure packet without fake geometry."""

        metadata = self._metadata(failed_run=True)
        final_root = packet_directory(self.packet_output_root, metadata)
        if final_root.exists():
            raise WorkbenchFailure(
                "artifact_exists", "benchmark packet output already exists"
            )
        final_root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=final_root.parent))
        try:
            settings_path = staging / "settings.json"
            settings_path.write_text(
                json.dumps(
                    original_settings(metadata, filename=None),
                    indent=4,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            workbench_path = staging / "workbench.json"
            workbench_path.write_text(
                json.dumps(
                    {
                        **audit,
                        "artifacts": {
                            "settings": "settings.json",
                            "step": None,
                            "stl": None,
                            "views": {},
                        },
                        "error": error,
                        "failed_run": True,
                        "request_text": self.store.task.request_text,
                        "run_mode": self.packet_run_mode,
                        "schema_version": 1,
                        "stop_reason": reason,
                        "task_id": self.store.task.task_id,
                    },
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(staging, final_root)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return {
            "settings": str(final_root / "settings.json"),
            "workbench": str(final_root / "workbench.json"),
        }

    def _metadata(self, *, failed_run: bool) -> BenchmarkPacketMetadata:
        return BenchmarkPacketMetadata(
            edit_request_id=self.store.task.task_id,
            edit_id=self.packet_edit_id,
            start_time=self.packet_start_time,
            end_time=max(self.packet_start_time, time.time()),
            user_id=self.packet_user_id,
            failed_run=failed_run,
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _render_views(self, step_path: Path, output_dir: Path) -> dict[str, Path]:
        return render_step_views(
            step_path,
            output_dir,
            views=STANDARD_VIEWS,
            size=self.render_size,
            python_executable=self.python_executable,
            timeout_seconds=self.render_timeout_seconds,
            failure_code="finalization_failure",
        )

    def rollback(self, result: FinalizationResult) -> None:
        """Remove only the packet paths materialized by this finalizer result."""

        final_root = result.settings_path.parent.resolve()
        recorded = (
            result.step_path,
            result.stl_path,
            result.settings_path,
            result.workbench_path,
            *result.views.values(),
        )
        for raw_path in recorded:
            path = raw_path.resolve()
            if path.parent != final_root:
                raise WorkbenchFailure(
                    "invalid_finalization_result",
                    "rollback path is outside the recorded packet directory",
                    details={"path": str(path), "packet_root": str(final_root)},
                )
            try:
                path.unlink()
            except FileNotFoundError:
                pass
