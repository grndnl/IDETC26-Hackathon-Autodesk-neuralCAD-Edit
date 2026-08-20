#!/usr/bin/env python3
"""Verify frozen Milestone 14 results and the three report contracts."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

from experiments.active_perception.protocol import ROUND_SPECS, Round, artifact_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIRS = {
    round_id: REPO_ROOT / spec.report_target for round_id, spec in ROUND_SPECS.items()
}
CASES = ROUND_SPECS[Round.SCOUT].cases
EXPECTED_LABELS = {case.label for case in CASES}


def _manifest(round_id: Round) -> dict[str, Any]:
    path = artifact_dir(REPO_ROOT, ROUND_SPECS[round_id]) / "manifest.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    evidence_path = REPORT_DIRS[round_id] / "evidence.json"
    return json.loads(evidence_path.read_text(encoding="utf-8"))["manifest"]


def _case_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cases = {case["label"]: case for case in manifest["cases"]}
    assert set(cases) == EXPECTED_LABELS
    return cases


def _verify_rounds() -> None:
    scout = _manifest(Round.SCOUT)
    confirm = _manifest(Round.FOCUS_CONFIRMATION)
    execute = _manifest(Round.GROUNDED_PLANNING)

    for round_id, manifest in (
        (Round.SCOUT, scout),
        (Round.FOCUS_CONFIRMATION, confirm),
        (Round.GROUNDED_PLANNING, execute),
    ):
        assert manifest["round"] == round_id.value
        assert manifest["call_count"] <= manifest["call_budget"]

    scout_cases = _case_map(scout)
    assert all(case["contains_oracle"] for case in scout_cases.values())
    assert scout["status_counts"] == {"ambiguous": 3, "focused": 2}

    confirm_cases = _case_map(confirm)
    assert confirm["status_counts"] == {"ambiguous": 2, "focused": 3}
    assert confirm_cases["fillet-to-chamfer"]["selected_group_ids"] == ["TG01"]
    assert not confirm_cases["fillet-to-chamfer"]["exact_oracle"]
    assert confirm_cases["coffee-opening"]["outcome"] == "ambiguous"
    assert confirm_cases["bracket-hole-chamfer"]["outcome"] == "ambiguous"

    execute_cases = _case_map(execute)
    assert execute["status_counts"] == {
        "executed": 1,
        "failed": 1,
        "localization_ambiguous": 3,
    }
    assert all(
        execute_cases[label]["status"] == "localization_ambiguous"
        for label in ("fillet-to-chamfer", "coffee-opening", "bracket-hole-chamfer")
    )
    wheel = execute_cases["wheel-slot-fillet"]
    assert wheel["status"] == "executed"
    assert wheel["execution_complete"]
    candidate = REPO_ROOT / wheel["output_step"]
    if not candidate.is_file():
        candidate = (
            REPORT_DIRS[Round.GROUNDED_PLANNING]
            / "assets/wheel-slot-executed-candidate.step"
        )
    assert candidate.is_file()
    assert file_sha256(candidate) == wheel["output_step_sha256"]
    all_edges = execute_cases["all-edge-rounds"]
    assert all_edges["status"] == "failed"
    assert all_edges["failure_stage"] == "execution"


def _verify_report(round_id: Round) -> None:
    report_dir = REPORT_DIRS[round_id]
    report_path = report_dir / "index.html"
    evidence_path = report_dir / "evidence.json"
    assert report_path.is_file()
    assert evidence_path.is_file()
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    manifest_path = REPO_ROOT / evidence["manifest_path"]
    if manifest_path.is_file():
        assert file_sha256(manifest_path) == evidence["manifest_file_sha256"]
    else:
        assert (
            canonical_sha256(evidence["manifest"])
            == evidence["manifest_canonical_sha256"]
        )
    assert evidence["manifest"]["round"] == round_id.value
    expected_input_counts = {
        Round.SCOUT: dict.fromkeys(EXPECTED_LABELS, 7),
        Round.FOCUS_CONFIRMATION: {
            "fillet-to-chamfer": 2,
            "coffee-opening": 2,
            "bracket-hole-chamfer": 2,
            "wheel-slot-fillet": 0,
            "all-edge-rounds": 0,
        },
        Round.GROUNDED_PLANNING: {
            "fillet-to-chamfer": 0,
            "coffee-opening": 0,
            "bracket-hole-chamfer": 0,
            "wheel-slot-fillet": 9,
            "all-edge-rounds": 9,
        },
    }
    assert (
        evidence["observed_model_input_count_by_case"]
        == expected_input_counts[round_id]
    )
    call_records = evidence["model_call_records_by_case"]
    assert (
        sum(len(records) for records in call_records.values())
        == evidence["manifest"]["call_count"]
    )
    for label, records in call_records.items():
        if records:
            assert (
                len(records[0]["image_sha256"])
                == expected_input_counts[round_id][label]
            )
    for relative, expected_sha in evidence["asset_sha256"].items():
        assert file_sha256(report_dir / relative) == expected_sha
    if round_id == Round.GROUNDED_PLANNING:
        assert set(evidence["upstream_manifests"]) == {
            Round.SCOUT.value,
            Round.FOCUS_CONFIRMATION.value,
        }
        for item in evidence["upstream_manifests"].values():
            path = REPO_ROOT / item["path"]
            if path.is_file():
                assert file_sha256(path) == item["file_sha256"]
            else:
                upstream_round = Round(path.parent.name)
                upstream = json.loads(
                    (REPORT_DIRS[upstream_round] / "evidence.json").read_text(
                        encoding="utf-8"
                    )
                )
                assert upstream["manifest_file_sha256"] == item["file_sha256"]
    source = report_path.read_text(encoding="utf-8")
    assert source.count('class="request"') == len(CASES)
    assert source.count('class="visual-grid"') == len(CASES)
    assert "minmax(min(520px,100%),1fr)" in source

    articles = re.findall(r"<article>(.*?)</article>", source, flags=re.DOTALL)
    assert len(articles) == len(CASES)
    for case, article in zip(CASES, articles, strict=True):
        assert html.escape(case.instruction) in article
        assert article.index('class="request"') < article.index('class="visual-grid"')

    image_paths = re.findall(r'<img[^>]+src="([^"]+)"', source)
    assert len(image_paths) >= len(CASES)
    for relative in image_paths:
        assert not relative.startswith(("http:", "https:", "/"))
        assert (report_dir / html.unescape(relative)).is_file()


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    _verify_rounds()
    for round_id in Round:
        _verify_report(round_id)
    print("Milestone 14 artifacts and three report contracts verified.")


if __name__ == "__main__":
    main()
