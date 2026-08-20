#!/usr/bin/env python3
"""Open requestor edits after freeze and score all generated breadth candidates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cadquery as cq
import numpy as np
import open3d as o3d

from src.harnesses.neuralcad.trace import file_sha256
from src.utils.db import DatabaseManager
from src.utils.evals_diff import diff_f1, volumetric_f1
from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.process_config import load_config

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "experiments/public48_breadth/artifacts/m28_all48_v1"
CONFIG = ROOT / "src/config/edit_192_external.json"


def main() -> None:
    output = ARTIFACT / "posthoc.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace post-hoc evidence: {output}")
    aggregate_path = ARTIFACT / "aggregate.json"
    aggregate = _read(aggregate_path)
    candidates = aggregate["candidates"]
    references = _gt_step_paths(
        [str(candidate["request_id"]) for candidate in candidates]
    )
    records = []
    for index, candidate in enumerate(candidates, start=1):
        request_id = str(candidate["request_id"])
        label = f"{candidate['batch']}-{_case_index(Path(candidate['trace_dir']))}-{_safe(request_id)}"
        print(f"[{index:02d}/{len(candidates):02d}] {label}", flush=True)
        source = Path(str(candidate["source_step"]))
        prediction = Path(str(candidate["candidate_step"]))
        reference = references[request_id]
        mesh_dir = ARTIFACT / "posthoc_meshes" / label
        source_stl = mesh_dir / "source.stl"
        candidate_stl = mesh_dir / "candidate.stl"
        reference_stl = mesh_dir / "human_reference.stl"
        _export_step(source, source_stl)
        _export_step(prediction, candidate_stl)
        _export_step(reference, reference_stl)
        source_scores = _metric_scores(reference_stl, source_stl, source_stl)
        candidate_scores = _metric_scores(
            reference_stl,
            candidate_stl,
            source_stl,
        )
        records.append(
            {
                "label": label,
                "batch": candidate["batch"],
                "request_id": request_id,
                "instruction": candidate["instruction"],
                "operations": candidate["plan_operations"],
                "source_step": str(source),
                "candidate_step": str(prediction),
                "candidate_sha256": file_sha256(prediction),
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
            }
        )
    payload = {
        "phase": "posthoc_after_source_only_candidate_freeze",
        "source_only_aggregate_sha256": file_sha256(aggregate_path),
        "case_count": len(records),
        "cases": records,
    }
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)


def _export_step(step_path: Path, stl_path: Path) -> None:
    if stl_path.is_file():
        return
    imported = cq.importers.importStep(str(step_path))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(root).__name__}")
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(root, str(stl_path))


def _metric_scores(gt: Path, prediction: Path, source: Path) -> dict[str, float]:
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
            if not request:
                raise LookupError(f"Missing request record: {request_id}")
            edit = database.edits.find_one(
                {"request": request_id, "user": request["user"]}
            )
            if not edit:
                raise LookupError(f"Missing requestor edit: {request_id}")
            brep = database.breps.find_one({"_id": edit["brep_end"]})
            if not brep:
                raise LookupError(f"Missing requestor BREP: {request_id}")
            raw = brep["step"]
            relative = raw[0] if isinstance(raw, list) else raw
            path = ROOT / "data/edit_192_external" / str(relative)
            if not path.is_file():
                raise FileNotFoundError(path)
            output[request_id] = path
    finally:
        database.close_connection()
    return output


def _case_index(trace: Path) -> str:
    prefix = trace.parent.name.split("-", 1)[0]
    return prefix if prefix.isdigit() else "00"


def _safe(value: object) -> str:
    return "".join(
        character if character.isalnum() else "-" for character in str(value)
    )


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
