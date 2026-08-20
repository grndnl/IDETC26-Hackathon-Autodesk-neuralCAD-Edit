#!/usr/bin/env python3
"""Verify frozen Milestone 22 artifacts and report claims."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.semantic_first_eye.protocol import ARTIFACT_ROOT, REPORT_ROOT

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    artifact_root = REPO_ROOT / ARTIFACT_ROOT
    report_root = REPO_ROOT / REPORT_ROOT
    summary = json.loads((artifact_root / "summary.json").read_text())
    results = summary["results"]
    assert summary["ground_truth_opened"] is False
    assert summary["case_count"] == 6 == len(results)
    assert (
        sum(
            item["deterministic_first"]["candidate_generation"] == "succeeded"
            for item in results
        )
        == 1
    )
    assert all(
        item["semantic_first"]["query_matches_preregistered_rubric"] for item in results
    )
    assert all(item["execution_attempted"] is False for item in results)
    outcomes = [item["semantic_first_focus"]["outcome"] for item in results]
    assert outcomes.count("focused") == 4
    assert outcomes.count("ambiguous") == 1
    assert outcomes.count("unavailable") == 1
    assert len(list(artifact_root.glob("cases/**/*model_call_*.json"))) == 17
    assert (report_root / "index.html").is_file()
    assert (report_root / "evidence.json").is_file()
    assert len(list((report_root / "assets").glob("*.png"))) == 17
    print("semantic-first eye artifacts verified")


if __name__ == "__main__":
    main()
