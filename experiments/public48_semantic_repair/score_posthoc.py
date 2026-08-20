#!/usr/bin/env python3
"""Open requestor edits only after replay freeze and score the four candidates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cadquery as cq
import numpy as np
import open3d as o3d

from src.harnesses.neuralcad.models import EditTask
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.trace import file_sha256
from src.utils.db import DatabaseManager
from src.utils.evals_diff import diff_f1, volumetric_f1
from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.process_config import load_config

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    ROOT / "experiments/public48_semantic_repair/artifacts/"
    "milestone27_public48_semantic_repair_v2"
)
CONFIG = ROOT / "src/config/edit_192_external.json"


def main() -> None:
    output = ARTIFACT / "posthoc.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace post-hoc evidence: {output}")
    summary_path = ARTIFACT / "summary.json"
    summary = _read(summary_path)
    cases = summary["cases"]
    references = _gt_step_paths([str(case["request_id"]) for case in cases])
    records = []
    for index, case in enumerate(cases, start=1):
        label = str(case["label"])
        request_id = str(case["request_id"])
        print(f"[{index}/{len(cases)}] {label}", flush=True)
        source = Path(str(case["source_step"]))
        candidate = Path(str(case["candidate_step"]))
        reference = references[request_id]
        mesh_dir = ARTIFACT / "posthoc_meshes" / label
        source_stl = mesh_dir / "source.stl"
        candidate_stl = mesh_dir / "candidate.stl"
        reference_stl = mesh_dir / "human_reference.stl"
        export_step(source, source_stl)
        export_step(candidate, candidate_stl)
        export_step(reference, reference_stl)
        source_scores = metric_scores(reference_stl, source_stl, source_stl)
        candidate_scores = metric_scores(reference_stl, candidate_stl, source_stl)
        records.append(
            {
                "label": label,
                "request_id": request_id,
                "instruction": case["instruction"],
                "source_step": str(source),
                "candidate_step": str(candidate),
                "candidate_sha256": file_sha256(candidate),
                "human_reference_step": str(reference),
                "human_reference_sha256": file_sha256(reference),
                "ground_truth_mapping": (
                    "request.user -> edits(request,user).brep_end -> breps.step"
                ),
                "source_scores": source_scores,
                "candidate_scores": candidate_scores,
                "score_delta": {
                    key: round(candidate_scores[key] - source_scores[key], 6)
                    for key in candidate_scores
                },
                "source_stats": _stats(source, request_id, str(case["instruction"])),
                "candidate_stats": _stats(
                    candidate,
                    request_id,
                    str(case["instruction"]),
                ),
                "reference_stats": _stats(
                    reference,
                    request_id,
                    str(case["instruction"]),
                ),
            }
        )
    payload = {
        "phase": "posthoc_after_candidate_freeze",
        "source_only_summary_sha256": file_sha256(summary_path),
        "case_count": len(records),
        "cases": records,
    }
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)


def _stats(path: Path, request_id: str, instruction: str) -> dict[str, Any]:
    snapshot = inspect_step(
        EditTask(
            request_id=f"{request_id}-posthoc-stats",
            instruction=instruction,
            step_path=path,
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


def export_step(step_path: Path, stl_path: Path) -> None:
    imported = cq.importers.importStep(str(step_path))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(root).__name__}")
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(root, str(stl_path))


def metric_scores(gt: Path, prediction: Path, source: Path) -> dict[str, float]:
    database = SimpleNamespace(root_dir="/")
    o3d.utility.random.seed(42)
    np.random.seed(42)
    return {
        "normalized_chamfer_similarity": round(
            float(chamfer_similarity_norm(str(gt), str(prediction), database)),
            6,
        ),
        "volumetric_f1": round(
            float(volumetric_f1(str(gt), str(prediction), database)),
            6,
        ),
        "diff_f1": round(
            float(
                diff_f1(
                    str(gt),
                    str(prediction),
                    database,
                    start_rel=str(source),
                )
            ),
            6,
        ),
    }


def _gt_step_paths(request_ids: list[str]) -> dict[str, Path]:
    database = DatabaseManager(load_config(str(CONFIG)))
    output = {}
    try:
        for request_id in request_ids:
            request = database.requests.find_one({"_id": request_id})
            edit = database.edits.find_one(
                {"request": request_id, "user": request["user"]}
            )
            brep = database.breps.find_one({"_id": edit["brep_end"]})
            raw = brep["step"]
            relative = raw[0] if isinstance(raw, list) else raw
            output[request_id] = ROOT / "data/edit_192_external" / str(relative)
    finally:
        database.close_connection()
    return output


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
