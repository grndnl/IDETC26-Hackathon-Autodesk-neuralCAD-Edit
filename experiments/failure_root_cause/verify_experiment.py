#!/usr/bin/env python3
"""Verify Milestone 16 causal evidence and report integrity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT / "experiments/failure_root_cause/artifacts/"
    "milestone16_failure_root_cause_v1"
)
REPORT = REPO_ROOT / "reports/edit-failure-root-cause-v1"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    summary_path = ARTIFACT / "summary.json"
    posthoc_path = ARTIFACT / "posthoc.json"
    summary = _load(summary_path)
    posthoc = _load(posthoc_path)
    evidence = _load(REPORT / "evidence.json")
    document = (REPORT / "index.html").read_text(encoding="utf-8")
    assert summary["candidate_freeze_precedes_reference_access"] is True
    assert summary["marker_projection_visibility_gate_present"] is False
    variants = {item["label"]: item for item in summary["variants"]}
    wrong = variants["wrong-target-tg09"]
    corrected = variants["rear-target-framed-placement"]
    assert wrong["checks_passed"] is True
    assert corrected["checks_passed"] is True
    assert wrong["applied_parameters"]["normal_xyz"][2] > 0.99
    assert corrected["applied_parameters"]["normal_xyz"][2] < -0.99
    assert abs(float(wrong["volume_delta_mm3"])) < 50_000.0
    assert abs(float(corrected["volume_delta_mm3"])) > 590_000.0
    corrected_x = corrected["applied_parameters"]["x_direction_xyz"]
    corrected_y = corrected["applied_parameters"]["y_direction_xyz"]
    assert corrected_x[0] > 0.99
    assert corrected_y[1] < -0.99
    assert posthoc["corrected_fraction_of_reference_removal"] > 0.88
    assert evidence["summary_sha256"] == file_sha256(summary_path)
    assert evidence["posthoc_sha256"] == file_sha256(posthoc_path)
    assert "TG09 was the wrong physical face" in document
    assert "Full request" in document
    assert "opposite, face-on camera" in document
    assert "Occlusion-aware target evidence" in document
    assert len(evidence["asset_sha256"]) == 10
    for relative, digest in evidence["asset_sha256"].items():
        path = REPORT / relative
        assert path.is_file()
        assert file_sha256(path) == digest
        assert relative in document
    print(
        json.dumps(
            {
                "status": "causal_diagnosis_verified",
                "wrong_target_group": wrong["target_group_id"],
                "corrected_target_group": corrected["target_group_id"],
                "wrong_cut_volume_mm3": abs(float(wrong["volume_delta_mm3"])),
                "corrected_cut_volume_mm3": abs(float(corrected["volume_delta_mm3"])),
                "corrected_fraction_of_human_removal": posthoc[
                    "corrected_fraction_of_reference_removal"
                ],
                "assets": len(evidence["asset_sha256"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
