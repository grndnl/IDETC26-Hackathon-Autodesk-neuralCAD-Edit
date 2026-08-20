#!/usr/bin/env python3
"""Verify the frozen Milestone 18 audit and visual report."""

from __future__ import annotations

import hashlib
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree

from experiments.semantic_coverage.catalog import CoverageStatus, readiness_for

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = (
    REPO_ROOT
    / "experiments"
    / "semantic_coverage"
    / "artifacts"
    / "milestone18_semantic_coverage_v1"
)
REPORT_DIR = REPO_ROOT / "reports" / "semantic-coverage-matrix-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AssertionError(f"{name} must be an object")
    return cast(dict[str, Any], value)


def _require_list(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise AssertionError(f"{name} must be a list")
    return value


def main() -> None:
    coverage_path = ARTIFACT_DIR / "coverage.json"
    summary_path = ARTIFACT_DIR / "summary.json"
    coverage = _require_object(json.loads(coverage_path.read_text()), "coverage")
    summary = _require_object(json.loads(summary_path.read_text()), "summary")
    records = _require_list(coverage.get("records"), "records")

    assert coverage["request_count"] == 48
    assert summary["request_count"] == 48
    assert coverage["obligation_count"] == 70
    assert coverage["ground_truth_opened"] is False
    assert coverage["source_geometry_opened_for_batch_d"] is False
    assert coverage["batch_d_request_text_opened"] is True
    assert len(records) == 48

    request_ids = [
        str(_require_object(record, "record")["request_id"]) for record in records
    ]
    assert len(set(request_ids)) == 48
    batch_counts = Counter(
        str(_require_object(record, "record")["batch"]) for record in records
    )
    assert batch_counts == Counter({"A": 12, "B": 12, "C": 12, "D": 12})
    difficulty_counts: dict[str, Counter[str]] = {batch: Counter() for batch in "ABCD"}
    readiness_counts: Counter[str] = Counter()
    obligation_count = 0
    regression_count = 0
    for raw_record in records:
        record = _require_object(raw_record, "record")
        batch = str(record["batch"])
        difficulty_counts[batch][str(record["difficulty"])] += 1
        readiness_counts[str(record["catalog_readiness"])] += 1
        if record["regression_guard"] is True:
            regression_count += 1
        assert str(record["instruction"]).strip()
        obligations = _require_list(record["obligations"], "obligations")
        assert obligations
        obligation_count += len(obligations)
        ids = [
            str(_require_object(item, "obligation")["obligation_id"])
            for item in obligations
        ]
        assert len(ids) == len(set(ids))
        grounding = [
            cast(
                CoverageStatus,
                str(_require_object(item, "obligation")["grounding_status"]),
            )
            for item in obligations
        ]
        hand = [
            cast(
                CoverageStatus,
                str(_require_object(item, "obligation")["hand_status"]),
            )
            for item in obligations
        ]
        predicates = [
            cast(
                CoverageStatus,
                str(_require_object(item, "obligation")["predicate_status"]),
            )
            for item in obligations
        ]
        assert record["catalog_readiness"] == readiness_for(
            grounding,
            hand,
            predicates,
        )
        evidence_path = record.get("evidence_path")
        if evidence_path is not None:
            assert (REPO_ROOT / str(evidence_path)).is_file(), evidence_path

    assert obligation_count == 70
    assert regression_count == 16
    assert dict(sorted(readiness_counts.items())) == coverage["readiness_counts"]
    for counts in difficulty_counts.values():
        assert counts == Counter({"easy": 4, "medium": 4, "hard": 4})

    report_html = (REPORT_DIR / "index.html").read_text(encoding="utf-8")
    evidence = _require_object(
        json.loads((REPORT_DIR / "evidence.json").read_text()), "report evidence"
    )
    assert evidence["coverage_sha256"] == _sha256(coverage_path)
    assert evidence["request_count"] == 48
    assert evidence["obligation_count"] == 70
    assert evidence["ground_truth_opened"] is False
    assert evidence["source_geometry_opened_for_batch_d"] is False
    for record in records:
        item = _require_object(record, "record")
        assert html.escape(str(item["instruction"])) in report_html
        assert html.escape(str(item["label"])) in report_html
    for asset_name, expected_hash in _require_object(
        evidence["asset_sha256"], "asset hashes"
    ).items():
        asset_path = REPORT_DIR / str(asset_name)
        assert asset_path.is_file()
        assert _sha256(asset_path) == expected_hash
        ElementTree.parse(asset_path)
    assert "The hand is broad. Certification is not." in report_html
    assert "Human request" in report_html
    assert "CertificationEngine" in report_html
    print("Milestone 18 semantic coverage audit verified: 48 requests, 70 obligations.")


if __name__ == "__main__":
    main()
