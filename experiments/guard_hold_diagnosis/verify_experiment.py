"""Verify the human-readable hold split and fresh fillet evidence."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import harness_code_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT
    / "experiments/guard_hold_diagnosis/artifacts"
    / "milestone20b_guard_hold_fillet_diagnosis_v1"
)
REPORT = REPO_ROOT / "reports/guard-hold-fillet-diagnosis-v1"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected object in {path}")
    return value


def main() -> None:
    summary_path = ARTIFACT / "summary.json"
    summary = _read(summary_path)
    assert summary["experiment"] == "milestone20b-guard-hold-fillet-diagnosis-v1"
    assert summary["ground_truth_opened"] is False
    assert summary["model_calls_made"] == 0
    assert summary["harness_code_sha256"] == harness_code_sha256()
    assert summary["hold_count"] == 11
    assert summary["hold_group_counts"] == {
        "design_choice": 4,
        "missing_hand": 1,
        "semantic_grounding": 6,
    }

    holds = summary["holds"]
    assert len(holds) == len({item["label"] for item in holds}) == 11
    for item in holds:
        assert item["group"] in {
            "design_choice",
            "semantic_grounding",
            "missing_hand",
        }
        assert item["instruction"]
        assert item["system_knows"]
        assert item["specific_blocker"]
        assert item["unlock"]
        assert item["image_source"]

    fillet = summary["fillet_diagnostic"]
    assert fillet["fresh_harness_status"] == "failed"
    assert fillet["failure_stage"] == "execution"
    attempts = fillet["kernel_attempts"]
    expected_radii = [0.2, 0.199998, 0.19998, 0.1998, 0.198]
    assert len(attempts) == len(expected_radii)
    for attempt, expected in zip(attempts, expected_radii, strict=True):
        assert math.isclose(
            attempt["parameters"]["radius_mm"],
            expected,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        assert attempt["passed"] is False

    sweep = {round(item["radius_mm"], 6): item for item in fillet["radius_sweep"]}
    for radius in (
        0.2001,
        0.20001,
        0.200001,
        0.2,
        0.199999,
        0.19999,
        0.1999,
        0.199,
        0.198,
    ):
        assert sweep[round(radius, 6)]["valid"] is False
    assert sweep[0.075]["valid"] is True
    assert sweep[0.05]["valid"] is True
    assert fillet["individually_failed_at_requested_radius"] == 8
    assert fillet["source_edge_count"] == 36

    report = REPORT / "index.html"
    evidence = REPORT / "evidence.json"
    assert report.is_file() and evidence.is_file()
    assert evidence.read_bytes() == summary_path.read_bytes()
    document = report.read_text(encoding="utf-8")
    for item in holds:
        assert html.escape(item["instruction"]) in document
        assert html.escape(item["specific_blocker"]) in document
    assert html.escape(fillet["instruction"]) in document
    for name in (
        "all-edge-source.png",
        "all-edge-failures.png",
        "platform.png",
        "spanner.png",
        "bearing.png",
        "blade.png",
        "covers.png",
        "nozzle.png",
        "whistle.png",
        "bracket.png",
        "lever.png",
        "buttons.png",
        "coffee.png",
    ):
        assert (REPORT / "assets" / name).is_file()

    print(
        json.dumps(
            {
                "holds": len(holds),
                "groups": summary["hold_group_counts"],
                "fillet_retries": len(attempts),
                "report": str(report.relative_to(REPO_ROOT)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
