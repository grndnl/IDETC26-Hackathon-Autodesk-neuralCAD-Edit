#!/usr/bin/env python3
"""Render canonical views for the three Milestone 27 v2 geometry revisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.grounded_views import (
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import EditTask

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    ROOT / "experiments/public48_semantic_repair/artifacts/"
    "milestone27_public48_semantic_repair_v2"
)
RENDER_LABELS = {"flower-to-hex", "perimeter-flange", "cyclops-four-point"}


def main() -> None:
    summary = _read(ARTIFACT / "summary.json")
    rendered = []
    for case in summary["cases"]:
        label = str(case["label"])
        if label not in RENDER_LABELS:
            continue
        output = ARTIFACT / "report_renders" / label
        packet_path = output / "packet.json"
        if packet_path.exists():
            rendered.append(str(packet_path))
            continue
        packet = build_grounded_view_packet(
            EditTask(
                request_id=f"{case['request_id']}-v2-report",
                instruction=str(case["instruction"]),
                step_path=Path(str(case["candidate_step"])),
            ),
            canonical_camera_set(),
            output,
            marker_mode="none",
            width=900,
            height=900,
        )
        packet_path.write_text(
            json.dumps(packet.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        rendered.append(str(packet_path))
        print(f"rendered {label}", flush=True)
    print(json.dumps(rendered, indent=2))


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
