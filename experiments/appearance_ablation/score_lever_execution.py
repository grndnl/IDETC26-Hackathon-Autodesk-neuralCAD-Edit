#!/usr/bin/env python3
"""Score the appearance-aware lever execution after its candidate is frozen."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.public48_breadth.score_posthoc import (
    _export_step,
    _gt_step_paths,
    _metric_scores,
)
from src.harnesses.neuralcad.trace import file_sha256

ROOT = Path(__file__).resolve().parents[2]
CASE = next(
    (
        ROOT / "experiments/public48_breadth/artifacts/m29_lever_recovery_B_v1/cases"
    ).glob("01-*/case_summary.json")
)
ARTIFACT = ROOT / "experiments/appearance_ablation/artifacts/m29_appearance_ablation_v3"


def main() -> None:
    output = ARTIFACT / "lever_execution_posthoc.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace post-hoc evidence: {output}")
    case = _read(CASE)
    request_id = str(case["request_id"])
    trace = Path(str(case["trace_dir"]))
    task = _read(trace / "task.json")
    execution = _read(trace / "execution.json")
    source = Path(str(task["step_path"]))
    candidate = Path(str(case["candidate_step"]))
    reference = _gt_step_paths([request_id])[request_id]
    mesh_dir = ARTIFACT / "lever_execution_meshes"
    source_stl = mesh_dir / "source.stl"
    candidate_stl = mesh_dir / "candidate.stl"
    reference_stl = mesh_dir / "reference.stl"
    _export_step(source, source_stl)
    _export_step(candidate, candidate_stl)
    _export_step(reference, reference_stl)
    source_scores = _metric_scores(reference_stl, source_stl, source_stl)
    candidate_scores = _metric_scores(reference_stl, candidate_stl, source_stl)
    step = execution["steps"][0]
    payload = {
        "phase": "posthoc_after_appearance_aware_candidate_freeze",
        "request_id": request_id,
        "instruction": case["instruction"],
        "source_step": str(source),
        "candidate_step": str(candidate),
        "candidate_sha256": file_sha256(candidate),
        "human_reference_step": str(reference),
        "human_reference_sha256": file_sha256(reference),
        "selected_target_handles": step["applied_target_handles"],
        "applied_distance_mm": step["applied_parameters"]["distance_mm"],
        "operation_volume_delta_mm3": step["applied_parameters"][
            "operation_volume_delta_mm3"
        ],
        "source_scores": source_scores,
        "candidate_scores": candidate_scores,
        "score_delta": {
            key: round(candidate_scores[key] - source_scores[key], 6)
            for key in candidate_scores
        },
    }
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
