"""Source-hash-bound observation shared by every route in one portfolio."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from .grounded_views import (
    GroundedViewPacket,
    build_grounded_view_packet,
    canonical_camera_set,
)
from .models import EditTask, SceneSnapshot, SourceView
from .observer import inspect_step
from .trace import canonical_sha256, file_sha256, harness_code_sha256

RENDER_WIDTH_PX = 700
RENDER_HEIGHT_PX = 700


@dataclass(frozen=True, slots=True)
class SharedObservation:
    """One immutable source inventory plus reusable neutral/color views."""

    snapshot: SceneSnapshot
    canonical_views: GroundedViewPacket | None
    colored_views: tuple[SourceView, ...]
    cache_dir: Path

    def task_for_typed_route(self, task: EditTask) -> EditTask:
        views = (
            {
                f"{view.camera.spec.sequence_index:02d}_{view.camera.spec.name}": Path(
                    view.plain_path
                )
                for view in self.canonical_views.views
            }
            if self.canonical_views is not None
            else {view.name: Path(view.path) for view in self.colored_views}
        )
        return task.model_copy(update={"source_views": views})


def prepare_shared_observation(
    task: EditTask,
    output_dir: Path,
    *,
    require_canonical_views: bool,
    use_disk_cache: bool,
) -> SharedObservation:
    """Load or create one validated observation for a portfolio invocation."""

    source_path = task.step_path.expanduser().resolve()
    source_sha256 = file_sha256(source_path)
    settings = _renderer_settings()
    renderer_settings_sha256 = canonical_sha256(settings)
    code_sha256 = harness_code_sha256()
    cache_key = canonical_sha256(
        {
            "harness_code_sha256": code_sha256,
            "renderer_settings_sha256": renderer_settings_sha256,
        }
    )
    cache_dir = (
        output_dir.parent / "_observation_cache" / source_sha256 / cache_key
        if use_disk_cache
        else output_dir / "observation"
    )
    snapshot_path = cache_dir / "snapshot.json"
    packet_path = cache_dir / "canonical_views.json"
    snapshot = _load_snapshot(snapshot_path, source_path, source_sha256)
    if snapshot is None:
        if cache_dir.exists() and not use_disk_cache:
            shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        source_task = task.model_copy(update={"source_views": {}})
        snapshot = inspect_step(source_task)
        snapshot_path.write_text(
            snapshot.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    packet = None
    if require_canonical_views:
        packet = _load_packet(
            packet_path,
            source_sha256,
            request_id=task.request_id,
            source_path=source_path,
        )
        if packet is None:
            view_dir = cache_dir / "canonical"
            if view_dir.exists():
                shutil.rmtree(view_dir)
            packet = build_grounded_view_packet(
                task.model_copy(update={"source_views": {}}),
                canonical_camera_set(),
                view_dir,
                marker_mode="none",
                width=RENDER_WIDTH_PX,
                height=RENDER_HEIGHT_PX,
                snapshot=snapshot,
            )
            packet_path.write_text(
                packet.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
    colored_views = _source_views(task)
    route_views = (
        tuple(
            SourceView(
                name=f"{view.camera.spec.sequence_index:02d}_{view.camera.spec.name}",
                path=view.plain_path,
                sha256=view.plain_sha256,
            )
            for view in packet.views
        )
        if packet is not None
        else colored_views
    )
    (cache_dir / "manifest.json").write_text(
        json.dumps(
            {
                "cache_key": cache_key,
                "harness_code_sha256": code_sha256,
                "renderer_settings_sha256": renderer_settings_sha256,
                "source_sha256": source_sha256,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return SharedObservation(
        snapshot=snapshot.model_copy(update={"views": route_views}),
        canonical_views=packet,
        colored_views=colored_views,
        cache_dir=cache_dir,
    )


def _renderer_settings() -> dict[str, object]:
    return {
        "cameras": [
            camera.model_dump(mode="json") for camera in canonical_camera_set()
        ],
        "marker_mode": "none",
        "width": RENDER_WIDTH_PX,
        "height": RENDER_HEIGHT_PX,
    }


def _load_snapshot(
    path: Path,
    source_path: Path,
    source_sha256: str,
) -> SceneSnapshot | None:
    if not path.is_file():
        return None
    try:
        snapshot = SceneSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - stale cache is rebuilt
        return None
    if snapshot.source_sha256 != source_sha256:
        return None
    return snapshot.model_copy(update={"source_path": str(source_path), "views": ()})


def _load_packet(
    path: Path,
    source_sha256: str,
    *,
    request_id: str,
    source_path: Path,
) -> GroundedViewPacket | None:
    if not path.is_file():
        return None
    try:
        packet = GroundedViewPacket.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except Exception:  # noqa: BLE001 - stale cache is rebuilt
        return None
    if packet.source_sha256 != source_sha256:
        return None
    if any(
        not Path(view.plain_path).is_file()
        or file_sha256(Path(view.plain_path)) != view.plain_sha256
        for view in packet.views
    ):
        return None
    return packet.model_copy(
        update={"request_id": request_id, "source_path": str(source_path)}
    )


def _source_views(task: EditTask) -> tuple[SourceView, ...]:
    output = []
    for name, raw_path in sorted(task.source_views.items()):
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Source view does not exist: {path}")
        output.append(SourceView(name=name, path=str(path), sha256=file_sha256(path)))
    return tuple(output)
