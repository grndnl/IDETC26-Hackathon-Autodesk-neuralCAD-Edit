"""Render exact post-compilation targets before CAD execution."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .grounded_views import (
    GroundedViewPacket,
    build_grounded_view_packet,
    canonical_camera_set,
)
from .models import EditPlan, EditTask, GeometricFeature, SceneSnapshot, Vector3


def build_target_audit(
    task: EditTask,
    snapshot: SceneSnapshot,
    plan: EditPlan,
    output_dir: Path,
) -> dict[str, Any]:
    """Create overlays and a compact index for every exact compiled target set."""

    output_dir.mkdir(parents=True, exist_ok=True)
    width = _audit_width(task)
    features = {feature.handle: feature for feature in snapshot.features}
    step_records: list[dict[str, Any]] = []
    for step_index, step in enumerate(plan.steps, start=1):
        target_handles = tuple(dict.fromkeys(step.target_handles))
        record: dict[str, Any] = {
            "step_id": step.step_id,
            "operation": step.operation.value,
            "target_handles": list(target_handles),
            "views": [],
            "recommended_views": [],
            "packets": [],
        }
        if target_handles:
            for chunk_index in range(0, len(target_handles), 14):
                chunk = target_handles[chunk_index : chunk_index + 14]
                packet_dir = output_dir / (
                    f"{step_index:02d}_{_safe_name(step.step_id)}_"
                    f"{chunk_index // 14 + 1:02d}"
                )
                packet = build_grounded_view_packet(
                    task,
                    canonical_camera_set(),
                    packet_dir,
                    marker_mode="handles",
                    candidate_handles=chunk,
                    width=width,
                    height=width,
                    snapshot=snapshot,
                )
                packet_path = packet_dir / "packet.json"
                packet_path.write_text(
                    json.dumps(
                        packet.model_dump(mode="json"),
                        indent=2,
                        ensure_ascii=True,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                grounded = [
                    view.grounded_path
                    for view in packet.views
                    if view.grounded_path is not None
                ]
                recommended = _recommended_views(
                    packet,
                    [features[handle] for handle in chunk],
                    limit=3,
                )
                record["packets"].append(str(packet_path.resolve()))
                record["views"].extend(grounded)
                record["recommended_views"].extend(recommended)
        step_records.append(record)
    index = {
        "request_id": task.request_id,
        "source_sha256": snapshot.source_sha256,
        "audit_stage": "post_compilation_pre_execution",
        "camera_family": "canonical",
        "steps": step_records,
    }
    (output_dir / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return index


def _audit_width(task: EditTask) -> int:
    raw = task.metadata.get("target_audit_width_px", 768)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError("target_audit_width_px must be an integer")
    if not 256 <= raw <= 2048:
        raise ValueError("target_audit_width_px must be between 256 and 2048")
    return raw


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-")
    return cleaned[:80] or "step"


def _recommended_views(
    packet: GroundedViewPacket,
    features: list[GeometricFeature],
    *,
    limit: int,
) -> list[str]:
    ranked: list[tuple[float, int, str]] = []
    for view in packet.views:
        path = view.grounded_path
        if path is None:
            continue
        direction = view.camera.view_direction_xyz
        visibility = sum(
            _feature_visibility(feature, direction) for feature in features
        )
        in_frame = sum(marker.in_frame for marker in view.projected_markers)
        spread = _projected_spread(view.projected_markers)
        iso_bonus = 0.1 if view.camera.spec.name == "toprightiso" else 0.0
        score = visibility + in_frame + spread + iso_bonus
        ranked.append((score, -view.camera.spec.sequence_index, path))
    ranked.sort(reverse=True)
    return [path for _, _, path in ranked[:limit]]


def _feature_visibility(feature: GeometricFeature, camera_direction: Vector3) -> float:
    direction = feature.direction_xyz
    if direction is None:
        return 0.5
    alignment = abs(_dot(_unit(direction), _unit(camera_direction)))
    if feature.kind == "face":
        return alignment
    if feature.kind == "edge":
        return 1.0 - alignment
    return 0.5


def _projected_spread(markers: tuple[Any, ...]) -> float:
    visible = [marker for marker in markers if marker.in_frame]
    if len(visible) < 2:
        return 0.0
    xs = [marker.u_px for marker in visible]
    ys = [marker.v_px for marker in visible]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys)) / 1000.0


def _unit(vector: Vector3) -> Vector3:
    length = math.sqrt(sum(value * value for value in vector))
    if length < 1e-12:
        return (0.0, 0.0, 0.0)
    return (
        vector[0] / length,
        vector[1] / length,
        vector[2] / length,
    )


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))
