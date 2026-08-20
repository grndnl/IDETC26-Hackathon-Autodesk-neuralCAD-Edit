#!/usr/bin/env python3
"""Verify the frozen Milestone 17 construction and visibility evidence."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT / "experiments/feature_construction_generalization/artifacts/"
    "milestone17_feature_construction_v1"
)
REPORT = REPO_ROOT / "reports/feature-construction-generalization-v1"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    summary_path = ARTIFACT / "summary.json"
    summary = _load(summary_path)
    evidence = _load(REPORT / "evidence.json")
    document = (REPORT / "index.html").read_text(encoding="utf-8")

    assert summary["experiment"] == "milestone17_feature_construction_v1"
    assert summary["ground_truth_opened"] is False
    assert summary["batch_d_accessed"] is False

    coffee = summary["coffee"]
    visibility = coffee["back_visibility"]
    correct = visibility[coffee["correct_handle"]]
    wrong = visibility[coffee["wrong_handle"]]
    assert correct["in_frame"] is True
    assert correct["visible"] is True
    assert correct["visibility_status"] == "visible"
    assert wrong["in_frame"] is True
    assert wrong["visible"] is False
    assert wrong["visibility_status"] == "occluded"
    assert float(wrong["occlusion_distance_mm"]) > 1.0

    wrong_control = coffee["wrong_host_control"]
    assert wrong_control["accepted"] is False
    assert "faces the declared reference_view" in wrong_control["error"]

    applied = coffee["applied_parameters"]
    contract = applied["feature_contract"]
    assert contract["feature_kind"] == "opening"
    assert contract["placement"] == {
        "horizontal": "center",
        "margin_policy": "equal_side_and_vertical",
        "reference_view": "back",
        "vertical": "lower",
    }
    assert contract["profile"] == {
        "corner_radius_mm": 10.0,
        "height_mm": 100.0,
        "kind": "rounded_rectangle",
        "width_mm": 200.0,
    }
    assert contract["extent"] == {
        "affected_owner_scope": "host",
        "depth_mm": 30.0,
        "policy": "blind",
    }
    assert float(applied["host_reference_view_alignment_cosine"]) >= 0.8
    assert applied["profile_footprint_inside_host"] is True
    assert applied["semantic_postcondition_passed"] is True
    assert applied["affected_owner_count"] == 1
    assert float(applied["post_edit_tool_residual_volume_mm3"]) <= 1e-6
    assert coffee["source_solids"] == coffee["output_solids"] == 56
    assert float(coffee["volume_delta_mm3"]) < -590_000.0
    assert abs(float(coffee["roundtrip_volume_drift_mm3"])) < 0.1
    assert all(check["passed"] is True for check in coffee["deterministic_checks"])
    assert coffee["review_camera_policy"] == "request_relative_feature::back"

    candidate = _repo_path(coffee["candidate_step"])
    assert candidate.is_file()
    assert file_sha256(candidate) == coffee["candidate_sha256"]

    breadth = {item["feature_kind"]: item for item in summary["synthetic_breadth"]}
    assert set(breadth) == {"boss", "rib", "slot", "groove", "flange"}
    for item in breadth.values():
        assert item["checks_passed"] is True
        assert item["semantic_postcondition"] in {
            "declared_profile_is_connected_to_selected_host",
            "declared_profile_is_void_in_affected_owners",
        }
        path = _repo_path(item["candidate_step"])
        assert path.is_file()
        assert file_sha256(path) == item["candidate_sha256"]

    audits = summary["generalization_audit"]
    assert len(audits) == 4
    assert {item["stage"] for item in audits} == {
        "placement_reference",
        "request_contract",
        "planner_decomposition_and_hand",
    }
    assert all(item["source_only"] is True for item in audits)
    assert all(item["ground_truth_opened"] is False for item in audits)
    assert all(item["geometry_execution_attempted"] is False for item in audits)

    assert evidence["summary_sha256"] == file_sha256(summary_path)
    assert evidence["ground_truth_opened"] is False
    assert evidence["batch_d_accessed"] is False
    assert html.escape(coffee["instruction"]) in document
    assert "Eye evidence" in document
    assert "Next bottlenecks, in priority order" in document
    assert len(evidence["assets"]) == 9
    for name, digest in evidence["assets"].items():
        path = REPORT / "assets" / name
        assert path.is_file()
        assert file_sha256(path) == digest
        assert f"assets/{name}" in document

    print(
        json.dumps(
            {
                "status": "feature_construction_generalization_verified",
                "coffee_visible_host": coffee["correct_group_id"],
                "coffee_occluded_control": coffee["wrong_group_id"],
                "coffee_volume_delta_mm3": coffee["volume_delta_mm3"],
                "synthetic_feature_kinds": sorted(breadth),
                "fresh_source_only_audits": len(audits),
                "report_assets": len(evidence["assets"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
