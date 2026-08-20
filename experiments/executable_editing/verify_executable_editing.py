#!/usr/bin/env python3
"""Verify the Milestone 6 evidence and visual report against its contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq
from PIL import Image

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "experiments/executable_editing/artifacts/run_v1"
REPORT_DIR = REPO_ROOT / "reports/executable-editing-v1"
FROZEN_HARNESS_CODE_SHA256 = (
    "5292dda1328955b7732329b3e0e9dc23495a00d5201dcbaabdff68c5f821dec1"
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def repo_path(relative: str) -> Path:
    path = Path(relative)
    assert not path.is_absolute(), relative
    absolute = REPO_ROOT / path
    assert absolute.exists(), absolute
    return absolute


def imported_shape(path: Path) -> cq.Shape:
    shape = cq.importers.importStep(str(path)).val()
    assert isinstance(shape, cq.Shape), path
    assert shape.isValid(), path
    return shape


def verify_task(row: dict[str, Any]) -> dict[str, Any]:
    result_path = repo_path(row["result_path"])
    trace_dir = result_path.parent
    result = read_json(result_path)
    execution = read_json(trace_dir / "execution.json")
    run = read_json(trace_dir / "run.json")
    compilation = read_json(trace_dir / "attempt_01_compilation.json")

    assert run["harness_code_sha256"] == FROZEN_HARNESS_CODE_SHA256
    assert result["status"] == row["status"]
    assert result["execution"]["complete"] is row["complete"]
    assert execution == result["execution"]
    assert (
        len(compilation["steps"][0]["target_handles"]) == row["compiled_target_count"]
    )
    assert compilation["steps"][0]["discarded_recipe_parameters"] == []

    candidate = repo_path(row["candidate_step"])
    assert file_sha256(candidate) == execution["output_step_sha256"]
    shape = imported_shape(candidate)
    assert len(shape.Solids()) == row["output_solids"]
    assert execution["volume_delta_mm3"] == row["volume_delta_mm3"]
    assert execution["valid"] is True

    stored_response = repo_path(row["stored_response"])
    assert file_sha256(stored_response) == row["stored_response_sha256"]
    assert repo_path(row["source_step"]).is_file()
    for key in (
        "source_contact_sheet",
        "candidate_contact_sheet",
        "target_contact_sheet",
        "change_board",
    ):
        visual = repo_path(row[key])
        with Image.open(visual) as image:
            assert image.width >= 1400, (key, image.size)
            assert image.height >= 1000, (key, image.size)

    step = execution["steps"][0]
    assert len(step["target_handles"]) == row["compiled_target_count"]
    assert len(step["applied_target_handles"]) == row["applied_target_count"]
    assert len(step["excluded_target_handles"]) == row["excluded_target_count"]
    assert (
        step["applied_parameters"]["radius_mm"]
        == step["requested_parameters"]["radius_mm"]
    )
    assert step["repair_applied"] is False
    if step["requested_parameters"]["execution_policy"] == "record_partial":
        requested_radius = step["requested_parameters"]["radius_mm"]
        assert all(
            attempt["parameters"].get("radius_mm", requested_radius) == requested_radius
            for attempt in step["kernel_attempts"]
        )

    return {
        "status": row["status"],
        "targets": row["compiled_target_count"],
        "applied": row["applied_target_count"],
        "excluded": row["excluded_target_count"],
        "valid_solids": len(shape.Solids()),
    }


def verify_report() -> None:
    index = REPORT_DIR / "index.html"
    assert index.is_file(), index
    page = index.read_text(encoding="utf-8")
    for phrase in (
        "Semantic plans now modify the CAD.",
        "12 / 12",
        "28 / 36",
        "candidate.partial.step",
        "ground truth unopened",
        "How closely this follows aiShapeGrammar",
    ):
        assert phrase in page, phrase
    for name in (
        "architecture.svg",
        "wheel-targets.png",
        "wheel-before-after.png",
        "all-edge-excluded.png",
        "all-edge-before-after.png",
    ):
        assert (REPORT_DIR / "assets" / name).is_file(), name


def main() -> None:
    manifest = read_json(RUN_DIR / "manifest.json")
    assert manifest["experiment"] == "executable-editing-vertical-slice-v1"
    assert manifest["model_calls_made"] == 0
    assert manifest["ground_truth_opened"] is False
    assert manifest["reference_edit_opened"] is False
    rows = {row["label"]: row for row in manifest["tasks"]}
    assert set(rows) == {"wheel-slot-fillet", "all-edge-rounds"}

    wheel = rows["wheel-slot-fillet"]
    assert wheel["status"] == "executed"
    assert wheel["complete"] is True
    assert (wheel["compiled_target_count"], wheel["applied_target_count"]) == (12, 12)
    assert wheel["excluded_target_count"] == 0
    assert wheel["source_solids"] == wheel["output_solids"] == 2

    all_edges = rows["all-edge-rounds"]
    assert all_edges["status"] == "partial"
    assert all_edges["complete"] is False
    assert (
        all_edges["compiled_target_count"],
        all_edges["applied_target_count"],
        all_edges["excluded_target_count"],
    ) == (36, 28, 8)
    assert all_edges["candidate_step"].endswith("candidate.partial.step")
    assert len(all_edges["unmet_requirements"]) == 1

    summary = {label: verify_task(row) for label, row in rows.items()}
    verify_report()
    print(json.dumps({"verified": True, "tasks": summary}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
