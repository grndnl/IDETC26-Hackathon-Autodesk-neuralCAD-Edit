#!/usr/bin/env python3
"""Verify Milestone 30 replays, post-hoc evidence, and report integrity."""

from __future__ import annotations

import html as html_lib
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "experiments/host_frame_recovery/artifacts/m30_host_frame_recovery_v1"
PLURAL = (
    ROOT
    / "experiments/plural_feature_recovery/artifacts/m30_plural_feature_recovery_v1"
)
EVAL = ROOT / "experiments/frame_plural_evaluation/artifacts/m30_frame_plural_v1"
REPORT = ROOT / "reports/frame-plural-recovery-v1"


def main() -> None:
    host = _verified(HOST / "summary.json")
    assert host["ground_truth_opened"] is False
    assert host["human_reference_opened"] is False
    assert host["model_calls"] == 0
    assert host["case_count"] == 4
    assert host["candidate_count"] == 1
    host_by_label = {record["label"]: record for record in host["records"]}
    rope = host_by_label["rope-ring"]
    assert rope["execution_valid"] is True
    assert rope["execution_complete"] is True
    applied = rope["applied_steps"][0]["applied_parameters"]
    assert applied["declared_reference_view"] == "front"
    assert applied["resolved_reference_view"] == "top"
    assert applied["host_frame_rebound"] is True
    assert applied["ring_opening_preserved_geometrically"] is True
    assert applied["connected_host_solid"] is True
    assert "does not fit" in host_by_label["button-pair"]["error"]
    assert "does not fit" in host_by_label["sliding-switch"]["error"]
    assert "connected host solid" in host_by_label["radiator-ports"]["error"]

    plural = _verified(PLURAL / "summary.json")
    assert plural["ground_truth_opened"] is False
    assert plural["human_reference_opened"] is False
    assert plural["model_calls"] == 0
    assert plural["selected_variant_id"] == "V1_four_holes_per_platform"
    assert plural["compiled_step_count"] == 8
    assert plural["execution_valid"] is True
    assert plural["execution_complete"] is True
    assert len(plural["applied_steps"]) == 8
    assert all("__host_" in step["step_id"] for step in plural["applied_steps"])
    assert (
        len(
            {
                step["applied_parameters"]["selected_host_owner_handle"]
                for step in plural["applied_steps"]
            }
        )
        == 2
    )
    assert all(
        step["applied_parameters"]["host_frame_rebound"] is True
        for step in plural["applied_steps"]
    )

    posthoc = _read(EVAL / "posthoc.json")
    assert posthoc["case_count"] == 2
    for case in posthoc["cases"]:
        candidate = Path(case["candidate_step"])
        reference = Path(case["human_reference_step"])
        assert candidate.is_file()
        assert reference.is_file()
        assert file_sha256(candidate) == case["candidate_sha256"]
        assert file_sha256(reference) == case["human_reference_sha256"]

    report = _verified(REPORT / "summary.json")
    assert report["host_candidate_count"] == 1
    assert report["plural_candidate_valid"] is True
    assert report["plural_compiled_step_count"] == 8
    assert report["compiler_lines"] == 1886
    html_text = (REPORT / "index.html").read_text(encoding="utf-8")
    for relative, digest in report["assets"].items():
        path = REPORT / relative
        assert path.is_file()
        assert file_sha256(path) == digest
        assert relative in html_text
    for record in host["records"]:
        assert html_lib.escape(record["instruction"]) in html_text
    assert html_lib.escape(plural["instruction"]) in html_text
    assert "One semantic host" in html_text
    print(
        json.dumps(
            {
                "verified": True,
                "host_candidates": 1,
                "plural_steps": 8,
                "compiler_lines": 1886,
                "report_assets": len(report["assets"]),
                "report": str(REPORT / "index.html"),
            },
            indent=2,
        )
    )


def _verified(path: Path) -> dict[str, Any]:
    value = _read(path)
    expected = value.pop("summary_sha256")
    assert canonical_sha256(value) == expected
    return value


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
