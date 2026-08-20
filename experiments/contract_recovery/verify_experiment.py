#!/usr/bin/env python3
"""Verify Milestone 29 source-only, post-hoc, and report evidence."""

from __future__ import annotations

import html as html_lib
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
APPEARANCE = ROOT / "experiments/appearance_ablation/artifacts"
CONTRACT = ROOT / "experiments/contract_recovery/artifacts"
REPORT = ROOT / "reports/appearance-contract-recovery-v1"


def main() -> None:
    appearance = _read(APPEARANCE / "m29_appearance_ablation_v3/summary.json")
    assert appearance["ground_truth_opened"] is False
    assert appearance["human_reference_opened"] is False
    assert appearance["case_count"] == 1
    assert appearance["conditions"] == ["color", "dual"]
    appearance_score = _read(
        APPEARANCE / "m29_appearance_ablation_v3/posthoc_score.json"
    )
    assert all(
        result["selected_expected_target"] for result in appearance_score["results"]
    )
    lever = _read(
        APPEARANCE / "m29_appearance_ablation_v3/lever_execution_posthoc.json"
    )
    assert lever["selected_target_handles"] == ["face:0391:92d7755a43"]
    assert lever["applied_distance_mm"] == 50.0
    assert lever["candidate_scores"]["diff_f1"] == 0.995434
    assert lever["source_scores"]["diff_f1"] == 0.0
    assert Path(lever["candidate_step"]).is_file()
    assert file_sha256(Path(lever["candidate_step"])) == lever["candidate_sha256"]

    recovery = _read(CONTRACT / "m29_contract_recovery_v3/summary.json")
    assert recovery["ground_truth_opened"] is False
    assert recovery["human_reference_opened"] is False
    assert recovery["request_count"] == 12
    assert recovery["original_contract_gate_cleared_count"] == 9
    assert recovery["candidate_count"] == 1
    assert recovery["best_cause_counts"]["host_view_alignment"] == 4
    covers = _read(CONTRACT / "m29_contract_recovery_v2/posthoc.json")
    assert covers["case_count"] == 1
    cover = covers["cases"][0]
    assert cover["candidate_scores"]["diff_f1"] == 0.0
    assert (
        cover["candidate_scores"]["volumetric_f1"]
        < cover["source_scores"]["volumetric_f1"]
    )
    switch = _read(CONTRACT / "m29_contract_recovery_v2/switch_margin_replay.json")
    switch_sha = switch.pop("summary_sha256")
    assert canonical_sha256(switch) == switch_sha
    assert switch["model_calls"] == 0
    assert switch["canonical_margin_policy"] == "none"
    assert switch["failure_stage"] == "execution"

    report = _read(REPORT / "summary.json")
    report_sha = report.pop("summary_sha256")
    assert canonical_sha256(report) == report_sha
    assert report["lever_diff_f1"] == 0.995434
    assert report["contract_gate_cleared_count"] == 9
    assert report["contract_candidate_count"] == 1
    assert report["contract_visual_accept_count"] == 0
    html_text = (REPORT / "index.html").read_text(encoding="utf-8")
    for relative, digest in report["assets"].items():
        path = REPORT / relative
        assert path.is_file()
        assert file_sha256(path) == digest
        assert relative in html_text
    for record in recovery["records"]:
        assert html_lib.escape(record["instruction"]) in html_text
    assert html_lib.escape(lever["instruction"]) in html_text
    assert "Color helps the eye" in html_text
    assert "The valid Covers STEP is still wrong" in html_text
    print(
        json.dumps(
            {
                "verified": True,
                "lever_diff_f1": 0.995434,
                "contract_gates_cleared": 9,
                "report_assets": len(report["assets"]),
                "report": str(REPORT / "index.html"),
            },
            indent=2,
        )
    )


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
