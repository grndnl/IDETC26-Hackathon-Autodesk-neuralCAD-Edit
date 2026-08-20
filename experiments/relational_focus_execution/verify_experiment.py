#!/usr/bin/env python3
"""Verify the frozen v5 whistle and frozen v4 coffee without opening GT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.relational_focus_execution.protocol import (
    ARTIFACT_ROOT,
    EXPERIMENT_ID,
    REPORT_ROOT,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V4_SUMMARY = (
    REPO_ROOT / "experiments/relational_focus_execution/artifacts/"
    "milestone24_relational_focus_execution_v4/summary.json"
)


def main() -> None:
    artifact = (REPO_ROOT / ARTIFACT_ROOT).resolve()
    report = (REPO_ROOT / REPORT_ROOT).resolve()
    summary = _load(artifact / "summary.json")
    assert summary["experiment"] == EXPERIMENT_ID
    assert summary["ground_truth_opened"] is False
    assert summary["reference_edit_opened"] is False
    assert summary["case_count"] == 1
    whistle = _case(summary, "whistle-missing-radii")
    lever = _case(_load(V4_SUMMARY), "lever-extension")

    assert whistle["status"] == "observed"
    assert whistle["relation_axes"] == ["Y", "Z"]
    assert len(whistle["focus_views"]) == 3
    assert all(len(view["group_ids"]) == 1 for view in whistle["focus_views"])
    focus_packet = _load(
        REPO_ROOT
        / whistle["trace_dir"]
        / "active_perception/focus_views/target_fit/packet.json"
    )
    assert all(
        {"target", "reference"}.issubset(
            {
                role
                for marker in view["marker_visibility"]
                if marker["visible_in_parent"]
                for role in marker["roles"]
            }
        )
        for view in focus_packet["views"]
    )
    assert len(whistle["selected_group_ids"]) == 1
    assert whistle["selected_groups"][0]["reference_count"] > 0
    evidence = whistle["selected_groups"][0]["source_evidence"]
    assert evidence["semantic_region_axis"] == "X"
    assert evidence["semantic_region_min_mm"] == 0.0
    assert evidence["semantic_region_max_mm"] == 100.0

    assert lever["status"] == "executed"
    assert len(lever["selected_group_ids"]) == 1
    assert len(lever["focus_views"]) == 3
    assert all(len(view["group_ids"]) == 1 for view in lever["focus_views"])
    assert lever["execution"] is not None
    step = lever["execution"]["steps"][0]
    assert step["applied_parameters"]["extension_mm"] == 50.0
    assert step["applied_parameters"]["axis_extent_delta_mm"] == 50.0
    assert step["applied_target_handles"] == step["target_handles"]
    assert all(check["passed"] for check in lever["postconditions"])
    assert Path(REPO_ROOT / lever["candidate_step"]).is_file()

    assert (report / "index.html").is_file()
    report_evidence = _load(report / "evidence.json")
    assert report_evidence["ground_truth_opened"] is False
    assert report_evidence["lever_all_postconditions_passed"] is True
    for relative in report_evidence["assets"].values():
        assert (report / relative).is_file()
    print("relational focus execution v5: verified")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _case(summary: dict[str, Any], label: str) -> dict[str, Any]:
    return next(item for item in summary["results"] if item["label"] == label)


if __name__ == "__main__":
    main()
