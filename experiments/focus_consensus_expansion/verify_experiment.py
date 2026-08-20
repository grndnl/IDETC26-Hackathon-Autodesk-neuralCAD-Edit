#!/usr/bin/env python3
"""Verify the frozen Batch C evidence and generated technical report."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

from experiments.focus_consensus_expansion.run_batch import _batch_cases

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "focus_consensus_expansion"
REPORT = ROOT / "reports" / "focus-consensus-expansion-v1"
FROZEN_COMMIT = "8eff89a41582b633e6ecf9ae2362eaf88d2845aa"


def main() -> None:
    results = _read_json(EXPERIMENT / "results_v1.json")
    report_summary = _read_json(REPORT / "summary.json")
    if results != report_summary:
        raise ValueError("Experiment and report summaries differ")
    claimed_sha = results.get("summary_sha256")
    unhashed = dict(results)
    unhashed.pop("summary_sha256", None)
    if claimed_sha != canonical_sha256(unhashed):
        raise ValueError("Combined summary hash is stale")
    if results.get("frozen_commit") != FROZEN_COMMIT:
        raise ValueError("Unexpected frozen commit")
    if results.get("source_only") is not True:
        raise ValueError("Experiment is not marked source-only")
    if results.get("ground_truth_opened") is not False:
        raise ValueError("Ground truth access must remain false")
    if results.get("reference_edit_opened") is not False:
        raise ValueError("Reference-edit access must remain false")

    cases = results.get("cases")
    if not isinstance(cases, list) or len(cases) != 12:
        raise ValueError("Combined Batch C summary must contain twelve cases")
    expected = _batch_cases("C")
    if [case["request_id"] for case in cases] != [
        case["request_id"] for case in expected
    ]:
        raise ValueError("Batch C request order changed")
    if any(case.get("status") != "failed" for case in cases):
        raise ValueError("Frozen Batch C contains an unexpected non-failure")
    stages = Counter(str(case.get("failure_stage")) for case in cases)
    expected_stages = {
        "execution": 2,
        "perception": 3,
        "perception_renderer_hang": 1,
        "planner": 5,
        "semantic_discovery": 1,
    }
    if dict(sorted(stages.items())) != expected_stages:
        raise ValueError("Frozen failure-stage counts changed")
    batch_c = results.get("batch_c")
    if not isinstance(batch_c, dict):
        raise ValueError("Missing Batch C aggregate")
    if batch_c.get("executed_count") != 0:
        raise ValueError("Frozen executed count changed")
    if batch_c.get("pre_execution_stop_count") != 10:
        raise ValueError("Frozen pre-execution count changed")
    if batch_c.get("reached_execution_count") != 2:
        raise ValueError("Frozen execution-stage count changed")

    resume_path = EXPERIMENT / "artifacts" / "m25_batch_c_v1_resume" / "summary.json"
    raw_artifacts_verified = resume_path.is_file()
    if raw_artifacts_verified:
        resume = _read_json(resume_path)
        if resume.get("git") != {"commit": FROZEN_COMMIT, "dirty": False}:
            raise ValueError("Resume run did not use the clean frozen commit")
        if resume.get("ground_truth_opened") is not False:
            raise ValueError("Resume run accessed ground truth")
        if resume.get("reference_edit_opened") is not False:
            raise ValueError("Resume run accessed a requestor edit")

    hung = cases[6]
    if hung.get("failure_stage") != "perception_renderer_hang":
        raise ValueError("Mirror case no longer records the renderer hang")
    if "focused_views.py:796" not in str(hung.get("error")):
        raise ValueError("Mirror-case stack evidence is absent")

    html_path = REPORT / "index.html"
    html_text = html_path.read_text(encoding="utf-8")
    if "/home/" in html_text:
        raise ValueError("Report leaked an absolute local path")
    for case in expected:
        if case["instruction"] not in html_text:
            raise ValueError(f"Report omitted request {case['request_id']}")
    if "0 / 12 complete executions" not in html_text:
        raise ValueError("Report does not lead with the frozen result")

    assets = results.get("assets")
    if not isinstance(assets, list) or len(assets) < 12:
        raise ValueError("Report has insufficient visual assets")
    for item in assets:
        if not isinstance(item, dict):
            raise ValueError("Invalid asset record")
        path = REPORT / str(item.get("path"))
        if not path.is_file():
            raise FileNotFoundError(path)
        if file_sha256(path) != item.get("sha256"):
            raise ValueError(f"Report asset changed: {path.name}")
        if str(item.get("path")) not in html_text:
            raise ValueError(f"Report does not use asset: {path.name}")

    print(
        json.dumps(
            {
                "cases": len(cases),
                "executed": batch_c["executed_count"],
                "pre_execution_stops": batch_c["pre_execution_stop_count"],
                "execution_stops": batch_c["reached_execution_count"],
                "assets": len(assets),
                "raw_artifacts_verified": raw_artifacts_verified,
                "summary_sha256": claimed_sha,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
