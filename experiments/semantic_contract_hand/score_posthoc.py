#!/usr/bin/env python3
"""Open held-back edits after source-only execution and score real cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from experiments.camera_ablation.posthoc_verify_targets import gt_step_paths
from experiments.finish_generalization.score_posthoc import export_step, metric_scores
from src.harnesses.neuralcad import EditTask
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT / "experiments/semantic_contract_hand/artifacts/"
    "milestone15_semantic_contract_hand_v1"
)
BATCH_MANIFEST = REPO_ROOT / "experiments/bottleneck_study/batches/requests.csv"


def _path(raw: str) -> Path:
    value = Path(raw)
    return value if value.is_absolute() else REPO_ROOT / value


def _stats(step_path: Path, request_id: str, instruction: str) -> dict[str, object]:
    snapshot = inspect_step(
        EditTask(
            request_id=request_id,
            instruction=instruction,
            step_path=step_path,
        )
    )
    return {
        "sha256": snapshot.source_sha256,
        "solids": snapshot.summary.solids,
        "faces": snapshot.summary.faces,
        "edges": snapshot.summary.edges,
        "volume_mm3": snapshot.summary.volume_mm3,
        "bbox_size_xyz_mm": list(snapshot.summary.bbox.size_xyz_mm),
    }


def main() -> None:
    output = ARTIFACT / "posthoc.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace post-hoc evidence: {output}")
    summary = json.loads((ARTIFACT / "summary.json").read_text(encoding="utf-8"))
    real_cases = [case for case in summary["cases"] if case["postdiagnosis_choice"]]
    with BATCH_MANIFEST.open(encoding="utf-8", newline="") as stream:
        batch_by_request = {
            row["request_id"]: row["batch"] for row in csv.DictReader(stream)
        }
    unknown = [
        case["request_id"]
        for case in real_cases
        if case["request_id"] not in batch_by_request
    ]
    if unknown:
        raise RuntimeError(
            "Requests are absent from the frozen batch manifest: " + ", ".join(unknown)
        )
    forbidden = [
        case["request_id"]
        for case in real_cases
        if batch_by_request[case["request_id"]] == "D"
    ]
    if forbidden:
        raise RuntimeError(
            "Post-hoc scoring refuses Batch D requests: " + ", ".join(forbidden)
        )
    references = gt_step_paths([case["request_id"] for case in real_cases])
    records = []
    for case in real_cases:
        source = _path(case["source_step"])
        candidate = _path(case["candidate_step"])
        reference = references[case["request_id"]]
        mesh_dir = ARTIFACT / "posthoc_meshes" / case["label"]
        source_stl = mesh_dir / "source.stl"
        candidate_stl = mesh_dir / "candidate.stl"
        reference_stl = mesh_dir / "human_reference.stl"
        export_step(source, source_stl)
        export_step(candidate, candidate_stl)
        export_step(reference, reference_stl)
        baseline = metric_scores(reference_stl, source_stl, source_stl)
        edited = metric_scores(reference_stl, candidate_stl, source_stl)
        records.append(
            {
                "label": case["label"],
                "request_id": case["request_id"],
                "batch": batch_by_request[case["request_id"]],
                "instruction": case["instruction"],
                "mapping_method": "requestor edit brep_end via local benchmark database",
                "reference_step": str(reference.relative_to(REPO_ROOT)),
                "reference_sha256": file_sha256(reference),
                "source_scores": baseline,
                "candidate_scores": edited,
                "score_delta": {
                    name: round(edited[name] - baseline[name], 6) for name in edited
                },
                "source_stats": _stats(
                    source,
                    case["request_id"],
                    case["instruction"],
                ),
                "candidate_stats": _stats(
                    candidate,
                    case["request_id"],
                    case["instruction"],
                ),
                "reference_stats": _stats(
                    reference,
                    case["request_id"],
                    case["instruction"],
                ),
            }
        )
    payload = {
        "phase": "posthoc_after_source_only_candidate_freeze",
        "source_only_summary_sha256": file_sha256(ARTIFACT / "summary.json"),
        "batch_manifest": str(BATCH_MANIFEST.relative_to(REPO_ROOT)),
        "batch_manifest_sha256": file_sha256(BATCH_MANIFEST),
        "batch_d_accessed": False,
        "case_count": len(records),
        "cases": records,
    }
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
