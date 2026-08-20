#!/usr/bin/env python3
"""Score frozen host-frame and plural-feature recovery candidates post-hoc."""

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
HOST = ROOT / "experiments/host_frame_recovery/artifacts/m30_host_frame_recovery_v1"
PLURAL = (
    ROOT
    / "experiments/plural_feature_recovery/artifacts/m30_plural_feature_recovery_v1"
)
OUTPUT = ROOT / "experiments/frame_plural_evaluation/artifacts/m30_frame_plural_v1"


def main() -> None:
    output = OUTPUT / "posthoc.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace post-hoc evidence: {output}")
    host_summary = _read(HOST / "summary.json")
    plural_summary = _read(PLURAL / "summary.json")
    candidates = []
    for record in host_summary["records"]:
        if record["execution_valid"] is True:
            task = _read(Path(record["run_dir"]) / "task.json")
            candidates.append(
                {
                    "label": record["label"],
                    "request_id": record["request_id"],
                    "instruction": record["instruction"],
                    "source_step": task["step_path"],
                    "candidate_step": record["candidate_step"],
                }
            )
    if plural_summary["execution_valid"] is True:
        task = _read(PLURAL / "run/task.json")
        candidates.append(
            {
                "label": "red-platform-holes",
                "request_id": plural_summary["request_id"],
                "instruction": plural_summary["instruction"],
                "source_step": task["step_path"],
                "candidate_step": plural_summary["candidate_step"],
            }
        )
    references = _gt_step_paths([item["request_id"] for item in candidates])
    cases = []
    for item in candidates:
        label = item["label"]
        request_id = item["request_id"]
        source = Path(item["source_step"])
        candidate = Path(item["candidate_step"])
        reference = references[request_id]
        mesh_dir = OUTPUT / "meshes" / label
        source_stl = mesh_dir / "source.stl"
        candidate_stl = mesh_dir / "candidate.stl"
        reference_stl = mesh_dir / "reference.stl"
        _export_step(source, source_stl)
        _export_step(candidate, candidate_stl)
        _export_step(reference, reference_stl)
        source_scores = _metric_scores(reference_stl, source_stl, source_stl)
        candidate_scores = _metric_scores(reference_stl, candidate_stl, source_stl)
        cases.append(
            {
                **item,
                "candidate_sha256": file_sha256(candidate),
                "human_reference_step": str(reference),
                "human_reference_sha256": file_sha256(reference),
                "source_scores": source_scores,
                "candidate_scores": candidate_scores,
                "score_delta": {
                    key: round(candidate_scores[key] - source_scores[key], 6)
                    for key in candidate_scores
                },
            }
        )
    payload = {
        "phase": "posthoc_after_source_only_candidate_freeze",
        "host_summary_sha256": file_sha256(HOST / "summary.json"),
        "plural_summary_sha256": file_sha256(PLURAL / "summary.json"),
        "case_count": len(cases),
        "cases": cases,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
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
