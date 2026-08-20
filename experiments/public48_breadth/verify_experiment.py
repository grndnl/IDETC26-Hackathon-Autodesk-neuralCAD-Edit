#!/usr/bin/env python3
"""Verify Milestone 28 source-only, post-hoc, and report evidence."""

from __future__ import annotations

import json
import html as html_lib
from collections import Counter
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "experiments/public48_breadth/artifacts/m28_all48_v1"
REPORT = ROOT / "reports/public48-breadth-v1"
BATCH_SUMMARIES = {
    batch: ROOT
    / f"experiments/public48_breadth/artifacts/m28_batch_{batch}_v1/summary.json"
    for batch in "ABCD"
}
EXPECTED_CAUSES = {
    "candidate_produced_uncertified": 11,
    "design_choice_or_missing_request_detail": 8,
    "execution_safety_guard": 1,
    "geometric_precondition": 6,
    "kernel_feasibility": 1,
    "planner_feature_contract": 3,
    "planner_schema_or_parameter_contract": 5,
    "planner_target_lock_mismatch": 3,
    "planner_target_operation_mismatch": 1,
    "semantic_candidate_recall": 6,
    "semantic_target_coverage": 3,
}


def main() -> None:
    aggregate_path = ARTIFACT / "aggregate.json"
    aggregate = _read(aggregate_path)
    aggregate_sha = aggregate.pop("summary_sha256")
    assert canonical_sha256(aggregate) == aggregate_sha
    assert aggregate["request_count"] == 48
    assert aggregate["candidate_count"] == 11
    assert aggregate["ground_truth_opened"] is False
    assert aggregate["reference_edit_opened"] is False
    assert aggregate["causal_counts"] == EXPECTED_CAUSES
    assert len(aggregate["records"]) == 48
    assert len({record["request_id"] for record in aggregate["records"]}) == 48
    assert sum(EXPECTED_CAUSES.values()) == 48
    assert aggregate["batch_summaries"]["A"]["candidate_count"] == 0
    assert aggregate["batch_summaries"]["B"]["candidate_count"] == 5
    assert aggregate["batch_summaries"]["C"]["candidate_count"] == 5
    assert aggregate["batch_summaries"]["D"]["candidate_count"] == 1
    for batch, path in BATCH_SUMMARIES.items():
        assert path.is_file()
        assert aggregate["batch_summary_sha256"][batch] == file_sha256(path)
        summary = _read(path)
        assert summary["case_count"] == 12
        assert summary["source_only"] is True
        assert summary["ground_truth_opened"] is False

    posthoc_path = ARTIFACT / "posthoc.json"
    posthoc = _read(posthoc_path)
    assert posthoc["phase"] == "posthoc_after_source_only_candidate_freeze"
    assert posthoc["case_count"] == 11
    assert posthoc["source_only_aggregate_sha256"] == file_sha256(aggregate_path)
    candidate_ids = {record["request_id"] for record in aggregate["candidates"]}
    assert {case["request_id"] for case in posthoc["cases"]} == candidate_ids
    for case in posthoc["cases"]:
        candidate = Path(str(case["candidate_step"]))
        reference = Path(str(case["human_reference_step"]))
        assert candidate.is_file()
        assert reference.is_file()
        assert file_sha256(candidate) == case["candidate_sha256"]
        assert file_sha256(reference) == case["human_reference_sha256"]
        assert set(case["candidate_scores"]) == {
            "diff_f1",
            "normalized_chamfer_similarity",
            "volumetric_f1",
        }

    quickviews_path = ARTIFACT / "quickviews_v4.json"
    quickviews = _read(quickviews_path)
    quickviews_sha = quickviews.pop("manifest_sha256")
    assert canonical_sha256(quickviews) == quickviews_sha
    assert quickviews["case_count"] == 11
    assert quickviews["posthoc_sha256"] == file_sha256(posthoc_path)
    assert {case["request_id"] for case in quickviews["cases"]} == candidate_ids
    for case in quickviews["cases"]:
        for role in ("source", "candidate", "reference"):
            path = Path(str(case[f"{role}_view"]))
            assert path.is_file()
            assert file_sha256(path) == case[f"{role}_view_sha256"]

    report = _read(REPORT / "summary.json")
    report_sha = report.pop("summary_sha256")
    assert canonical_sha256(report) == report_sha
    assert report["request_count"] == 48
    assert report["valid_step_count"] == 11
    assert report["qualitative_audit_counts"] == {
        "alternate": 1,
        "plausible_small": 2,
        "reject": 1,
        "strong": 7,
    }
    assert report["source_only_aggregate_sha256"] == file_sha256(aggregate_path)
    assert report["posthoc_sha256"] == file_sha256(posthoc_path)
    assert report["quickviews_sha256"] == file_sha256(quickviews_path)
    html_text = (REPORT / "index.html").read_text(encoding="utf-8")
    for relative, digest in report["assets"].items():
        path = REPORT / relative
        assert path.is_file()
        assert file_sha256(path) == digest
        assert relative in html_text
    for record in aggregate["records"]:
        assert html_lib.escape(str(record["instruction"])) in html_text
    assert html_text.count('<article class="panel case') == 11
    assert html_text.count('<article class="failure-card') == 7
    assert "Reject · wrong target" in html_text
    assert "only pure kernel-feasibility" in html_text
    verdict_count = Counter(
        audit
        for audit, count in report["qualitative_audit_counts"].items()
        for _ in range(count)
    )
    assert sum(verdict_count.values()) == 11
    print(
        json.dumps(
            {
                "verified": True,
                "requests": 48,
                "valid_steps": 11,
                "report_assets": len(report["assets"]),
                "report": str(REPORT / "index.html"),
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
