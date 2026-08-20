#!/usr/bin/env python3
"""Verify frozen Milestone 19 evidence and report integrity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPO_ROOT / "experiments/semantic_certification/artifacts/"
    "milestone19_semantic_certification_v1"
)
SUMMARY = OUTPUT / "summary.json"
REPORT = REPO_ROOT / "reports/semantic-certification-v1"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected an object in {path}")
    return value


def _cases(summary: dict[str, Any]) -> list[dict[str, Any]]:
    coffee = summary["coffee"]
    controls = summary["controls"]
    if not isinstance(coffee, dict) or not isinstance(controls, list):
        raise TypeError("Malformed case collection")
    return [coffee, *controls]


def main() -> None:
    summary = _load(SUMMARY)
    assert summary["experiment"] == "milestone19_semantic_certification_v1"
    assert summary["ground_truth_opened"] is False
    assert summary["candidate_freeze_precedes_any_reference_access"] is True
    assert summary["predicate_families"] == [
        "feature_exists_in_region",
        "reference_relation",
        "bounded_semantic_diff",
        "component_identity",
    ]

    cases = _cases(summary)
    assert len(cases) == 5
    complete = [bool(case["certification"]["request_complete"]) for case in cases]
    assert complete == [True, True, True, True, False]
    assert all(case["harness_status"] == "executed" for case in cases)
    assert all(case["execution_complete"] is True for case in cases)
    assert all(abs(float(case["roundtrip_volume_drift_mm3"])) < 0.1 for case in cases)

    observed_predicates: set[str] = set()
    for case in cases:
        candidate = REPO_ROOT / str(case["candidate_step"])
        assert candidate.is_file()
        assert file_sha256(candidate) == case["candidate_sha256"]
        certification = case["certification"]
        assert certification["candidate_sha256"] == case["candidate_sha256"]
        assert certification["candidate_snapshot_sha256"] == case["candidate_sha256"]
        assert all(
            check["passed"] is True for check in certification["deterministic_checks"]
        )
        assert len(certification["obligations"]) == 1
        obligation = certification["obligations"][0]
        assert obligation["mapped_step_ids"] == obligation["executed_step_ids"]
        assert obligation["mapped_step_ids"]
        for evidence in obligation["predicate_evidence"]:
            observed_predicates.add(str(evidence["predicate"]))
            assert evidence["candidate_sha256"] == case["candidate_sha256"]
    assert observed_predicates == set(summary["predicate_families"])

    negative = cases[-1]
    assert negative["negative_control"] is True
    certification = negative["certification"]
    assert certification["status"] == "uncertified"
    evidence = certification["obligations"][0]["predicate_evidence"][0]
    assert evidence["predicate"] == "component_identity"
    assert evidence["outcome"] == "fail"
    assert evidence["expected"]["expected_count"] == 2
    assert evidence["observed"]["observed_count_delta"] == 1
    assert [issue["code"] for issue in certification["issues"]] == ["predicate_failed"]

    coffee = cases[0]
    assert coffee["ground_truth_opened"] is False
    assert float(coffee["volume_delta_mm3"]) < -500_000.0
    assert "postdiagnosis" in coffee["protocol"]

    document = (REPORT / "index.html").read_text(encoding="utf-8")
    for case in cases:
        assert str(case["instruction"]) in document
    assert "Execution is not completion" in document
    assert "ONE PUBLICATION GATE" in document
    assert "UNCERTIFIED — HOLD" in document
    assert document.count('class="image-grid"') >= 4
    assert document.count("<svg") >= 1
    assert (REPORT / "evidence.json").read_bytes() == SUMMARY.read_bytes()
    assets = sorted((REPORT / "assets").glob("*.png"))
    assert len(assets) == 8
    assert all(path.stat().st_size > 2_000 for path in assets)

    print(
        json.dumps(
            {
                "cases": len(cases),
                "certified": sum(complete),
                "uncertified": len(cases) - sum(complete),
                "predicate_families": len(observed_predicates),
                "report": str((REPORT / "index.html").relative_to(REPO_ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
