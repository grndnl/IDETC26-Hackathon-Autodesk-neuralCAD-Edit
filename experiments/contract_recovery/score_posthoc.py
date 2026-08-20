#!/usr/bin/env python3
"""Score recovery candidates only after the source-only aggregate is frozen."""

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
ARTIFACT = ROOT / "experiments/contract_recovery/artifacts/m29_contract_recovery_v2"


def main() -> None:
    aggregate_path = ARTIFACT / "summary.json"
    output = ARTIFACT / "posthoc.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace post-hoc evidence: {output}")
    aggregate = _read(aggregate_path)
    candidates = [
        record for record in aggregate["records"] if record["candidate_produced"]
    ]
    references = _gt_step_paths([record["request_id"] for record in candidates])
    cases = []
    for record in candidates:
        request_id = str(record["request_id"])
        source = Path(str(record["best_trace_dir"]))
        task = _read(source / "task.json")
        source_step = Path(str(task["step_path"]))
        candidate_step = Path(str(record["candidate_step"]))
        reference_step = references[request_id]
        mesh_dir = ARTIFACT / "posthoc_meshes" / request_id.replace(".", "-")
        source_stl = mesh_dir / "source.stl"
        candidate_stl = mesh_dir / "candidate.stl"
        reference_stl = mesh_dir / "reference.stl"
        _export_step(source_step, source_stl)
        _export_step(candidate_step, candidate_stl)
        _export_step(reference_step, reference_stl)
        source_scores = _metric_scores(reference_stl, source_stl, source_stl)
        candidate_scores = _metric_scores(reference_stl, candidate_stl, source_stl)
        cases.append(
            {
                "request_id": request_id,
                "instruction": record["instruction"],
                "assumption_policy": (
                    "Two fused raised cover layers are accepted as the non-interactive "
                    "interpretation of two cover parts."
                ),
                "source_step": str(source_step),
                "candidate_step": str(candidate_step),
                "candidate_sha256": file_sha256(candidate_step),
                "human_reference_step": str(reference_step),
                "human_reference_sha256": file_sha256(reference_step),
                "source_scores": source_scores,
                "candidate_scores": candidate_scores,
                "score_delta": {
                    key: round(candidate_scores[key] - source_scores[key], 6)
                    for key in candidate_scores
                },
            }
        )
    payload = {
        "phase": "posthoc_after_source_only_recovery_freeze",
        "source_only_summary_sha256": file_sha256(aggregate_path),
        "case_count": len(cases),
        "cases": cases,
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
