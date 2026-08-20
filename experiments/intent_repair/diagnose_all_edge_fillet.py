#!/usr/bin/env python3
"""Diagnose the failed all-edge fillet without changing execution behavior."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiments.intent_contract.run_batch_b import write_json
from src.harnesses.neuralcad import EditTask
from src.harnesses.neuralcad.executor import _import_root
from src.harnesses.neuralcad.observer import _shape_records, inspect_step

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_DIR = REPO_ROOT / "experiments/intent_repair/artifacts/execution_gate_all_edges_v1"
OUTPUT = GATE_DIR / "diagnostics.json"


def attempt_fillet(owner: Any, radius: float, edges: list[Any]) -> dict[str, Any]:
    try:
        candidate = owner.fillet(radius, edges)
        return {
            "radius_mm": radius,
            "passed": bool(candidate.isValid()),
            "error": None if candidate.isValid() else "kernel returned invalid shape",
        }
    except Exception as exc:  # noqa: BLE001 - raw kernel evidence
        return {
            "radius_mm": radius,
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    manifest = json.loads((GATE_DIR / "manifest.json").read_text(encoding="utf-8"))
    task = EditTask(
        request_id=manifest["request_id"],
        instruction=manifest["instruction"],
        step_path=REPO_ROOT / manifest["source_step"],
    )
    snapshot = inspect_step(task)
    features = {
        feature.handle: feature
        for feature in snapshot.features
        if feature.kind == "edge"
    }
    root = _import_root(task.step_path)
    solids = list(root.Solids())
    if len(solids) != 1:
        raise ValueError(f"Expected one source solid, found {len(solids)}")
    owner = solids[0]
    edge_records = _shape_records("edge", list(root.Edges()))
    edge_by_handle = {handle: shape for handle, _, shape in edge_records}

    all_edge_attempts = [
        attempt_fillet(owner, radius, list(edge_by_handle.values()))
        for radius in (0.2, 0.1, 0.05, 0.01)
    ]
    individual = []
    for handle, edge in edge_by_handle.items():
        attempt = attempt_fillet(owner, 0.2, [edge])
        feature = features[handle]
        individual.append(
            {
                "handle": handle,
                "geometry_type": feature.geometry_type,
                "length_mm": feature.length_mm,
                "radius_mm": feature.radius_mm,
                **attempt,
            }
        )
    failed = [row for row in individual if not row["passed"]]
    write_json(
        OUTPUT,
        {
            "experiment": "batch-c-all-edge-fillet-diagnostic-v1",
            "ground_truth_opened": False,
            "source_edge_count": len(edge_by_handle),
            "all_edge_attempts": all_edge_attempts,
            "individual_requested_radius": individual,
            "individual_passed": len(individual) - len(failed),
            "individual_failed": len(failed),
            "failed_geometry_types": dict(
                sorted(Counter(row["geometry_type"] for row in failed).items())
            ),
        },
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
