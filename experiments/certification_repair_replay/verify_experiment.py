"""Fail closed on stale or overstated Milestone 20 evidence."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import file_sha256, harness_code_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT
    / "experiments/certification_repair_replay/artifacts"
    / "milestone20_certification_repair_replay_v1"
)
REPORT = REPO_ROOT / "reports/certification-repair-regression-v1"
GUARDS = (
    REPO_ROOT
    / "experiments/semantic_coverage/artifacts"
    / "milestone18_semantic_coverage_v1/regression_guard_manifest.json"
)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected object in {path}")
    return value


def main() -> None:
    summary_path = ARTIFACT / "summary.json"
    summary = _read(summary_path)
    serialized_summary = json.dumps(summary, sort_keys=True)
    assert str(REPO_ROOT) not in serialized_summary
    assert ".worktrees/" not in serialized_summary
    manifest = _read(GUARDS)
    assert summary["experiment"] == "milestone20-certification-repair-replay-v1"
    assert summary["ground_truth_opened"] is False
    assert summary["model_calls_made"] == 0
    assert summary["harness_code_sha256"] == harness_code_sha256()
    assert summary["guard_count"] == 16
    assert summary["category_counts"] == {
        "certified_completion": 1,
        "kernel_failure": 1,
        "planner_grounding": 11,
        "predicate_hold": 3,
    }

    guards = summary["guards"]
    expected_ids = {item["request_id"] for item in manifest["cases"]}
    actual_ids = {item["request_id"] for item in guards}
    assert len(guards) == len(actual_ids) == 16
    assert actual_ids == expected_ids
    for guard in guards:
        evidence = REPO_ROOT / guard["evidence_path"]
        assert guard["evidence_exists"] is True
        assert evidence.is_file()
        assert guard["evidence_sha256"] == file_sha256(evidence)
        assert guard["instruction"]
        assert guard["current_terminal_category"] in {
            "planner_grounding",
            "predicate_hold",
            "kernel_failure",
            "certified_completion",
        }
        if guard["evidence_mode"] == "fresh_current_harness_execution":
            assert guard["current_terminal_category"] == "certified_completion"

    repair = summary["repair_control"]
    assert repair["planner_calls"] == 2
    assert repair["first"]["certification"]["status"] == "uncertified"
    assert repair["first"]["repair_requested"] is True
    assert repair["second"]["certification"]["status"] == "certified"
    assert repair["second"]["repair_requested"] is False
    assert repair["first"]["candidate_sha256"] != repair["second"]["candidate_sha256"]
    for name in ("first", "second"):
        candidate = REPO_ROOT / repair[name]["candidate_step_path"]
        assert candidate.is_file()
        assert file_sha256(candidate) == repair[name]["candidate_sha256"]
    details = repair["feedback"]["details"]
    assert details["expected"]["expected_count"] == 2
    assert details["observed"]["observed_count_delta"] == 1
    assert not (ARTIFACT / "repair-control/run/attempt_03_raw.json").exists()

    rope = summary["rope_ring_fresh_guard"]
    assert rope["ground_truth_opened"] is False
    assert rope["target_policy"] == "prior_analyst_frozen_postdiagnosis"
    assert rope["certification"]["status"] == "certified"
    assert rope["certification"]["request_complete"] is True
    assert all(item["passed"] for item in rope["certification"]["deterministic_checks"])
    rope_candidate = REPO_ROOT / rope["execution"]["output_step_path"]
    assert rope_candidate.is_file()
    assert file_sha256(rope_candidate) == rope["execution"]["output_step_sha256"]

    report = REPORT / "index.html"
    evidence_copy = REPORT / "evidence.json"
    assert report.is_file() and evidence_copy.is_file()
    assert evidence_copy.read_bytes() == summary_path.read_bytes()
    document = report.read_text(encoding="utf-8")
    for guard in guards:
        assert html.escape(guard["instruction"]) in document
    for name in (
        "repair-source.png",
        "repair-first.png",
        "repair-second.png",
        "rope-source-top.png",
        "rope-candidate-top.png",
    ):
        assert (REPORT / "assets" / name).is_file()

    print(
        json.dumps(
            {
                "guards": len(guards),
                "categories": summary["category_counts"],
                "repair_attempts": 2,
                "fresh_certified_guards": 1,
                "report": str(report.relative_to(REPO_ROOT)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
