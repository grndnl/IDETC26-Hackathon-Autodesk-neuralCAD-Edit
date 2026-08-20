#!/usr/bin/env python3
"""Verify the frozen Public-48 status ledger and generated dashboard."""

from __future__ import annotations

import html
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "experiments/public48_strategy/status_ledger.json"
REPORT = ROOT / "reports/public48-current-status-v1"


def main() -> None:
    ledger = _read(LEDGER)
    summary = _read(REPORT / "summary.json")
    document = (REPORT / "index.html").read_text(encoding="utf-8")
    records = ledger["records"]

    assert ledger["request_count"] == 48
    assert len(records) == 48
    assert len({record["request_id"] for record in records}) == 48
    assert Counter(record["batch"] for record in records) == Counter(
        {"A": 12, "B": 12, "C": 12, "D": 12}
    )
    assert Counter(record["current_layer"] for record in records) == Counter(
        {"completed": 12, "eye": 12, "hand": 14, "intent": 8, "compiler": 2}
    )
    assert sum(record["candidate_available"] for record in records) == 14
    assert sum(record["acceptable_candidate"] for record in records) == 12
    assert Counter(record["quality"] for record in records) == Counter(
        {
            "strong": 8,
            "plausible": 2,
            "alternate": 2,
            "unresolved": 1,
            "reject": 1,
            "none": 34,
        }
    )
    assert all(html.escape(record["instruction"]) in document for record in records)
    assert document.count("<tr data-layer=") == 48
    assert document.count('<article class="casecard">') == 14
    assert (
        "This overlay is useful for strategy; it is not a latest-version 12/48 benchmark score."
        in document
    )
    assert (
        "M30 therefore validates host-frame execution, not target understanding."
        in document
    )

    assert summary["request_count"] == 48
    assert summary["candidate_available_count"] == 14
    assert summary["acceptable_candidate_count"] == 12
    assert summary["layer_counts"] == ledger["layer_counts"]
    assert summary["ledger_sha256"] == _file_sha256(LEDGER)
    assert summary["report_sha256"] == _file_sha256(REPORT / "index.html")
    for relative_path, expected_sha in summary["assets"].items():
        assert _file_sha256(REPORT / relative_path) == expected_sha
    assert summary["summary_sha256"] == _canonical_sha256(
        {key: value for key, value in summary.items() if key != "summary_sha256"}
    )
    print(
        "Public-48 current-status report verified: 48 cases, 14 STEP traces, 12 credible results."
    )


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return sha256(payload.encode()).hexdigest()


if __name__ == "__main__":
    main()
