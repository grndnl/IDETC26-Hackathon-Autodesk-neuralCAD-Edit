#!/usr/bin/env python3
"""Render the source edges that reject the explicit all-edge fillet radius."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from experiments.intent_contract.run_batch_b import write_json
from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_DIR = REPO_ROOT / "experiments/intent_repair/artifacts/execution_gate_all_edges_v1"
SHEET_PATH = GATE_DIR / "contact_sheets/failed-edges.png"


def main() -> None:
    if SHEET_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite {SHEET_PATH}")
    manifest = json.loads((GATE_DIR / "manifest.json").read_text(encoding="utf-8"))
    diagnostics = json.loads(
        (GATE_DIR / "diagnostics.json").read_text(encoding="utf-8")
    )
    failed_handles = [
        row["handle"]
        for row in diagnostics["individual_requested_radius"]
        if not row["passed"]
    ]
    task = EditTask(
        request_id=manifest["request_id"],
        instruction=manifest["instruction"],
        step_path=REPO_ROOT / manifest["source_step"],
    )
    packet = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        GATE_DIR / "views/failed_edges",
        marker_mode="handles",
        candidate_handles=failed_handles,
        width=1024,
        height=1024,
    )
    write_json(
        GATE_DIR / "failed_edge_packet.json",
        packet.model_dump(mode="json"),
    )
    make_contact_sheet(
        packet,
        SHEET_PATH,
        grounded=True,
        task_label="Eight source edges that reject R=0.2 mm individually",
    )
    print(SHEET_PATH)


if __name__ == "__main__":
    main()
