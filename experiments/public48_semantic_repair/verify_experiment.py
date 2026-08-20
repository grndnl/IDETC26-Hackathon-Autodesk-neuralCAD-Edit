#!/usr/bin/env python3
"""Verify Milestone 27 replay, post-hoc evidence, and report integrity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    ROOT / "experiments/public48_semantic_repair/artifacts/"
    "milestone27_public48_semantic_repair_v2"
)
REPORT = ROOT / "reports/public48-semantic-repair-v1"
EXPECTED_OPERATIONS = {
    "front-center-finish": "replace_edge_finish",
    "flower-to-hex": "replace_profile",
    "perimeter-flange": "construct_perimeter_flange",
    "cyclops-four-point": "replace_hole_pattern",
}


def main() -> None:
    replay = _read(ARTIFACT / "summary.json")
    posthoc = _read(ARTIFACT / "posthoc.json")
    report = _read(REPORT / "summary.json")
    html = (REPORT / "index.html").read_text(encoding="utf-8")
    assert replay["case_count"] == 4
    assert replay["model_calls"] == 0
    assert replay["ground_truth_opened"] is False
    cases = {case["label"]: case for case in replay["cases"]}
    assert set(cases) == set(EXPECTED_OPERATIONS)
    for label, operation in EXPECTED_OPERATIONS.items():
        case = cases[label]
        assert case["operation"] == operation
        assert case["valid"] is True
        assert case["complete"] is True
        assert case["all_deterministic_checks_passed"] is True
        assert all(check["passed"] for check in case["deterministic_checks"])
        assert Path(case["candidate_step"]).is_file()
        assert file_sha256(Path(case["candidate_step"])) == case["candidate_sha256"]
        assert str(case["instruction"]) in html
    assert (
        cases["front-center-finish"]["applied_parameters"][
            "selected_finish_surface_type"
        ]
        == "TORUS"
    )
    flower = cases["flower-to-hex"]["applied_parameters"]
    assert flower["matching_socket_replaced"] is True
    assert flower["created_wrench_flat_count"] == 6
    flange = cases["perimeter-flange"]["applied_parameters"]
    assert flange["support_bbox_preserved"] is True
    assert flange["output_mounting_hole_count"] == 4
    cyclops = cases["cyclops-four-point"]["applied_parameters"]
    assert cyclops["copied_hole_profile"] is True
    assert cyclops["output_target_hole_count"] == 4

    assert posthoc["case_count"] == 4
    scores = {case["label"]: case for case in posthoc["cases"]}
    assert set(scores) == set(cases)
    assert scores["perimeter-flange"]["candidate_scores"]["diff_f1"] == 1.0
    assert scores["perimeter-flange"]["candidate_scores"]["volumetric_f1"] == 1.0
    assert (
        scores["perimeter-flange"]["candidate_stats"]["volume_mm3"]
        == scores["perimeter-flange"]["reference_stats"]["volume_mm3"]
    )
    assert scores["flower-to-hex"]["candidate_scores"]["diff_f1"] == 1.0
    assert scores["front-center-finish"]["source_scores"]["diff_f1"] == 1.0
    assert scores["front-center-finish"]["candidate_scores"]["diff_f1"] == 0.0
    assert scores["cyclops-four-point"]["candidate_scores"]["diff_f1"] > 0.3

    assert report["case_count"] == 4
    assert report["all_replay_cases_valid_complete"] is True
    assert report["all_execution_contract_checks_passed"] is True
    expected_summary_sha = report.pop("summary_sha256")
    assert canonical_sha256(report) == expected_summary_sha
    for relative, digest in report["assets"].items():
        path = REPORT / relative
        assert path.is_file()
        assert file_sha256(path) == digest
        assert relative in html
    assert "geometry is absent" not in html
    assert "human reference" in html.casefold()
    print(
        json.dumps(
            {
                "verified": True,
                "cases": 4,
                "report": str(REPORT / "index.html"),
                "assets": len(report["assets"]),
            },
            indent=2,
        )
    )


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
