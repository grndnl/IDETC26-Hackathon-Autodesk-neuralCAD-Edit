"""Verify the interaction controls, 4+6 replay, and report integrity."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT
    / "experiments/interaction_policy/artifacts"
    / "milestone21_interaction_policy_v1"
)
REPORT = REPO_ROOT / "reports/interaction-policy-v1"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected object in {path}")
    return value


def main() -> None:
    summary_path = ARTIFACT / "summary.json"
    summary = _read(summary_path)
    assert summary["experiment"] == "milestone21-interaction-policy-v1"
    assert summary["ground_truth_opened"] is False
    assert summary["model_calls_made"] == 0
    recorded_harness_sha = summary["harness_code_sha256"]
    assert isinstance(recorded_harness_sha, str)
    assert len(recorded_harness_sha) == 64
    assert all(character in "0123456789abcdef" for character in recorded_harness_sha)
    assert summary["policy"] == {
        "enabled": False,
        "max_questions_per_round": 3,
        "max_rounds": 3,
        "max_variants": 3,
    }
    assert summary["priority_order"] == [
        "hard_constraints",
        "deterministic_geometry",
        "semantic_postconditions",
        "visual_review",
        "minimal_edit",
    ]
    assert summary["case_count"] == 10
    assert summary["design_choice_count"] == 4
    assert summary["semantic_grounding_count"] == 6

    design = summary["controls"]["design"]
    assert design["autonomous"]["status"] == "executed"
    assert design["autonomous"]["interaction_state"] == "autonomous"
    assert design["autonomous"]["selected_variant_id"] == "two-copies"
    assert design["autonomous"]["candidate_disposition"] == "certified"
    design_trials = design["autonomous"]["variant_trials"]
    assert len(design_trials) == 2
    assert [item["deterministic_geometry_passed"] for item in design_trials] == [
        True,
        True,
    ]
    assert [item["semantic_postconditions_passed"] for item in design_trials] == [
        False,
        True,
    ]
    assert design["interactive"]["status"] == "clarification_required"
    assert design["interactive"]["interaction_state"] == "awaiting_response"
    assert design["interactive"]["ticket"]["reason"] == "design_choice"
    assert design["resumed"]["status"] == "executed"
    assert design["resumed"]["interaction_state"] == "resumed"
    assert design["resumed"]["request_complete"] is True
    assert (
        design["resumed"]["clarification_contract"]["constraints"][0]["provenance"]
        == "requester"
    )

    target = summary["controls"]["target"]
    assert target["autonomous"]["status"] == "executed"
    assert target["autonomous"]["candidate_disposition"] == "best_effort"
    assert target["autonomous"]["request_complete"] is False
    assert len(target["autonomous"]["variant_trials"]) == 2
    assert not any(
        item["semantic_postconditions_passed"]
        for item in target["autonomous"]["variant_trials"]
    )
    ticket = target["interactive"]["ticket"]
    assert ticket["reason"] == "target_grounding"
    assert [item["option_id"] for item in ticket["questions"][0]["options"]] == [
        "TG01",
        "TG02",
    ]
    assert target["resumed"]["status"] == "executed"
    assert target["resumed"]["interaction_state"] == "resumed"
    assert (
        target["resumed"]["clarification_contract"]["constraints"][0][
            "selected_option_id"
        ]
        == "TG02"
    )

    for case in summary["cases"]:
        source = REPO_ROOT / case["source_step"]
        assert source.is_file()
        assert file_sha256(source) == case["source_sha256"]
        assert case["source_solids"] >= 1
        assert case["source_faces"] >= 1
        assert case["instruction"]
        assert case["interaction_on"] and case["interaction_off"]

    report = REPORT / "index.html"
    evidence = REPORT / "evidence.json"
    assert report.is_file() and evidence.is_file()
    assert evidence.read_bytes() == summary_path.read_bytes()
    document = report.read_text(encoding="utf-8")
    for case in summary["cases"]:
        assert html.escape(case["instruction"]) in document
        assert html.escape(case["specific_blocker"]) in document
    for name in (
        "control-design-source.png",
        "control-design-one.png",
        "control-design-two.png",
        "control-target-board.png",
        *(f"case-{index:02d}.png" for index in range(1, 11)),
    ):
        assert (REPORT / "assets" / name).is_file(), name

    print(
        json.dumps(
            {
                "controls": 2,
                "cases": summary["case_count"],
                "design": summary["design_choice_count"],
                "grounding": summary["semantic_grounding_count"],
                "report": str(report.relative_to(REPO_ROOT)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
