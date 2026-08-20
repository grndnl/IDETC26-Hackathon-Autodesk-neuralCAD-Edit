"""Verify immutable Milestone 12 semantic-operation evidence."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cadquery as cq

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]
ARTIFACTS = ROOT / "artifacts" / "milestone12_semantic_operations_v1"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else REPOSITORY / path


def verify() -> None:
    summary = _load(ARTIFACTS / "summary.json")
    assert summary["experiment"] == "milestone12_semantic_operations_v1"
    assert summary["ground_truth_opened"] is False
    assert summary["model_calls"] == 0
    assert summary["case_count"] == 5
    assert summary["executed_count"] == 5
    assert summary["all_checks_passed_count"] == 5
    cases = {record["label"]: record for record in summary["cases"]}

    ring = cases["whistle-attached-rope-ring"]
    assert ring["output_solids"] == ring["source_solids"] == 1
    assert ring["volume_delta_mm3"] > 0.0
    assert ring["compiled_target_count"] == 1
    assert ring["applied_parameters"]["connected_host_solid"] is True
    assert ring["applied_parameters"]["attachment_overlap_volume_mm3"] > 0.0
    assert ring["applied_parameters"]["resolved_feature_center_xyz_mm"] == [
        -19.0,
        260.0,
        -380.0,
    ]
    assert ring["applied_parameters"]["resolved_axis_xyz"] == [0.0, 1.0, 0.0]

    removed = cases["whistle-remove-legacy-finishes"]
    assert removed["output_solids"] == removed["source_solids"] == 1
    assert removed["compiled_target_count"] == 19
    assert removed["applied_target_count"] == 19
    assert removed["applied_parameters"]["source_owner_face_count"] == 38
    assert removed["applied_parameters"]["output_owner_face_count"] == 18
    assert removed["applied_parameters"]["healed_valid"] is True

    synthetic_fillet = cases["synthetic-remove-fillet"]
    assert synthetic_fillet["compiled_target_count"] == 20
    assert synthetic_fillet["applied_parameters"]["seed_face_count"] == 1
    assert synthetic_fillet["applied_target_count"] == 20
    synthetic_chamfer = cases["synthetic-remove-chamfer"]
    assert synthetic_chamfer["compiled_target_count"] == 20

    for record in summary["cases"]:
        output = cq.importers.importStep(
            str(_resolve(record["output_step_path"]))
        ).val()
        assert isinstance(output, cq.Shape)
        assert output.isValid()
        assert len(output.Solids()) == record["output_solids"]
        assert math.isclose(
            float(output.Volume()),
            record["output_volume_mm3"],
            rel_tol=0.0,
            abs_tol=1e-5,
        )
        assert len(record["source_views"]) == 7
        assert len(record["candidate_views"]) == 7
        for raw_path in (*record["source_views"], *record["candidate_views"]):
            assert _resolve(raw_path).is_file()


if __name__ == "__main__":
    verify()
    print("Milestone 12 semantic-operation artifacts verified.")
