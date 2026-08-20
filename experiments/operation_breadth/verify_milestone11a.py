#!/usr/bin/env python3
"""Verify the frozen Milestone 11A offline replay and visual report."""

from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path
from typing import Any

from experiments.operation_breadth.offline_replay_cases import OBLIGATIONS

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLAY = REPO_ROOT / (
    "experiments/operation_breadth/artifacts/milestone11a_offline_replay_v1/"
    "manifest.json"
)
BUTTON_REPLAY = REPO_ROOT / (
    "experiments/operation_breadth/artifacts/milestone11a_button_rebind_v2/"
    "manifest.json"
)
BATCH_B = REPO_ROOT / "experiments/bottleneck_study/batches/batch_B.csv"
REPORT = REPO_ROOT / "reports/milestone11a-offline-replay/index.html"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _relocate(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        return REPO_ROOT / path
    if path.exists():
        return path
    for anchor in ("experiments", "reports", "data"):
        indices = [index for index, part in enumerate(path.parts) if part == anchor]
        if indices:
            candidate = REPO_ROOT.joinpath(*path.parts[indices[-1] :])
            if candidate.exists():
                return candidate
    return path


def _record(
    manifest: dict[str, Any],
    label: str,
    condition: str = "obligation_execute",
) -> dict[str, Any]:
    matches = [
        record
        for record in manifest["records"]
        if record["label"] == label and record["condition"] == condition
    ]
    assert len(matches) == 1, (label, condition)
    return matches[0]


def _verify_closed_source_only(manifest: dict[str, Any]) -> None:
    assert manifest["model_calls_made"] == 0
    assert manifest["ground_truth_opened"] is False
    assert manifest["reference_edit_opened"] is False
    assert manifest["batch_d_opened"] is False
    assert manifest["analyst_authored_obligation_audit"] is True


def _verify_target_audit(record: dict[str, Any]) -> None:
    audit_path = _relocate(record["target_audit"])
    trace_dir = _relocate(record["trace_dir"])
    audit = _json(audit_path)
    plan = _json(trace_dir / "attempt_01_plan.json")
    assert audit["audit_stage"] == "post_compilation_pre_execution"
    assert len(audit["steps"]) == len(plan["steps"])
    for audit_step, plan_step in zip(audit["steps"], plan["steps"], strict=True):
        assert audit_step["step_id"] == plan_step["step_id"]
        assert audit_step["target_handles"] == plan_step["target_handles"]
        for view in audit_step["views"]:
            assert _relocate(view).is_file(), view


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")

    replay = _json(REPLAY)
    button = _json(BUTTON_REPLAY)
    _verify_closed_source_only(replay)
    _verify_closed_source_only(button)
    assert replay["task_count"] == 12
    assert replay["condition_count"] == 2
    assert len(replay["records"]) == 24
    assert {record["label"] for record in replay["records"]} == set(OBLIGATIONS)
    assert replay["status_counts"] == {
        "obligation_execute": {
            "clarification_required": 1,
            "executed": 4,
            "failed": 7,
        },
        "raw_compile": {"failed": 2, "plan_ready": 10},
    }
    assert replay["stage_counts"]["raw_compile"] == {
        "complete": 10,
        "feature_binding": 1,
        "parameter_binding": 1,
    }

    assert _record(replay, "heatbreak-chamfer")["failure_stage"] == "feature_binding"
    mounting = _record(replay, "mounting-redesign")
    assert mounting["failure_stage"] == "obligation"
    assert set(mounting["issue_codes"]) == {
        "blocked_obligation",
        "uncovered_obligation",
    }
    rebuild = _record(replay, "whistle-rebuild")
    assert rebuild["failure_stage"] == "obligation"
    assert rebuild["issue_codes"].count("uncovered_obligation") == 3
    assert _record(replay, "bracket-rib")["status"] == "clarification_required"
    assert _record(replay, "coffee-opening")["error"].endswith(
        "Boolean cut removed no material."
    )

    lever = _record(replay, "lever-extension")
    ring = _record(replay, "whistle-rope-ring")
    assert lever["status"] == "executed"
    assert ring["status"] == "executed"
    assert "'signed distance_mm' -> 'distance_mm'" in str(
        lever["parameter_normalizations"]
    )
    assert "'tool_primitive' -> 'tool'" in str(ring["parameter_normalizations"])

    assert button["task_count"] == 1
    button_result = _record(button, "button-pair")
    assert button_result["status"] == "executed"
    final_executed = {
        record["label"]
        for record in replay["records"]
        if record["condition"] == "obligation_execute"
        and record["status"] == "executed"
    }
    final_executed.add(button_result["label"])
    assert final_executed == {
        "nozzle-shorten",
        "whistle-rounding",
        "whistle-rope-ring",
        "lever-extension",
        "button-pair",
    }
    for label in final_executed:
        result = button_result if label == "button-pair" else _record(replay, label)
        assert result["execution"]["valid"] is True
        assert _relocate(result["execution"]["output_step_path"]).is_file()

    audited = [
        record
        for record in replay["records"]
        if record["condition"] == "obligation_execute"
        and record["target_audit"] is not None
    ]
    audited.append(button_result)
    assert {record["label"] for record in audited} == {
        "whistle-rounding",
        "whistle-rope-ring",
        "bracket-hole-chamfer",
        "lever-extension",
        "button-pair",
        "coffee-opening",
    }
    for record in audited:
        _verify_target_audit(record)

    report_text = REPORT.read_text(encoding="utf-8")
    visible_report = html.unescape(report_text)
    with BATCH_B.open(newline="", encoding="utf-8") as handle:
        requests = [row["text"] for row in csv.DictReader(handle)]
    assert len(requests) == 12
    assert all(request in visible_report for request in requests)
    assert report_text.count('class="case"') == 7
    assert report_text.count("Verbatim edit request") == 7
    sources = re.findall(r'src="([^"]+)"', report_text)
    assert len(sources) == 20
    for source in sources:
        assert not source.startswith(("http://", "https://")), source
        assert (REPORT.parent / source).is_file(), source
    diagram = (REPORT.parent / "assets/pipeline-boundaries.svg").read_text(
        encoding="utf-8"
    )
    assert 'width="1470"' in diagram
    assert "svgkit-arrowhead" in diagram

    print(
        json.dumps(
            {
                "stored_plans_compiled": 10,
                "final_candidates_executed": len(final_executed),
                "target_audits": len(audited),
                "report_assets": len(sources),
                "requests_visible": len(requests),
                "model_calls": 0,
                "verified": True,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
