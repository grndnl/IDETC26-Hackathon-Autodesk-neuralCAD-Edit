#!/usr/bin/env python3
"""Verify the frozen architecture A/B evidence and report."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT = Path(__file__).parent / "results" / "summary.json"
REPORT = ROOT / "reports" / "architecture-ablation-v1" / "index.html"


def main() -> None:
    payload = json.loads(RESULT.read_text())
    claimed = payload.pop("summary_sha256")
    observed = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert claimed == observed
    assert payload["case_count"] == 6
    assert payload["query_match_before"] == 6
    assert payload["query_match_after"] == 6
    assert payload["same_terminal_outcome_count"] == 6
    assert payload["execution_complete_before"] == 2
    assert payload["execution_complete_after"] == 2
    assert payload["scout_request_pair_count"] == 5
    assert payload["identical_scout_request_count"] == 5
    assert payload["possible_regressions"] == []
    assert set(payload["model_variance_cases"]) == {
        "whistle-missing-radii",
        "lever-extension",
    }
    report = REPORT.read_text()
    assert "No architecture regression was observed" in report
    for row in payload["rows"]:
        assert html.escape(row["instruction"]) in report
    print("architecture ablation v1: verified")


if __name__ == "__main__":
    main()
