#!/usr/bin/env python3
"""Verify the frozen closed-loop replay and its post-hoc score linkage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad import HarnessResult
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = Path(
    "experiments/closed_loop/artifacts/run_v1/source_only_manifest.json"
)
SCORES = Path("experiments/closed_loop/artifacts/run_v1/posthoc/scores.json")
METRIC_KEYS = {
    "normalized_chamfer_similarity",
    "volumetric_f1",
    "diff_f1",
}
FROZEN_HARNESS_CODE_SHA256 = (
    "5292dda1328955b7732329b3e0e9dc23495a00d5201dcbaabdff68c5f821dec1"
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_view_packet(path: Path) -> None:
    packet = read_json(path)
    for group in ("source_views", "candidate_views"):
        views = packet[group]["views"]
        assert len(views) == 7
        for view in views:
            image_path = Path(view["plain_path"])
            assert image_path.is_file()
            assert file_sha256(image_path) == view["plain_sha256"]


def verify_candidate(path: Path, expected_hash: str) -> None:
    assert path.is_file()
    assert file_sha256(path) == expected_hash
    imported = cq.importers.importStep(str(path))
    root = imported.val()
    assert isinstance(root, cq.Shape)
    assert root.isValid()
    assert len(root.Solids()) >= 1


def verify_package(record: dict[str, Any]) -> None:
    package_dir = Path(record["benchmark_package"])
    expected = {
        "tmp.step",
        "tmp.stl",
        "tmp_toprightiso.png",
        "tmp_front.png",
        "tmp_back.png",
        "tmp_top.png",
        "tmp_bottom.png",
        "tmp_left.png",
        "tmp_right.png",
        "settings.json",
    }
    assert expected <= {path.name for path in package_dir.iterdir()}
    settings = read_json(package_dir / "settings.json")
    assert settings["edit_request_id"] == record["request_id"]
    assert settings["failed_run"] is False
    assert file_sha256(package_dir / "tmp.step") == record["candidate_step_sha256"]


def verify_score(score: dict[str, Any]) -> None:
    assert set(score) == METRIC_KEYS
    assert all(0.0 <= float(value) <= 1.0 for value in score.values())


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    source = read_json(SOURCE_MANIFEST)
    scores = read_json(SCORES)

    assert source["ground_truth_opened"] is False
    assert source["reference_edit_opened"] is False
    assert source["model_calls_made"] == 0
    assert source["candidate_policy_frozen_before_posthoc"] is True
    assert file_sha256(SOURCE_MANIFEST) == scores["source_manifest_sha256"]
    assert scores["ground_truth_exposed_during_candidate_generation"] is False
    assert len(source["tasks"]) == len(scores["tasks"]) == 2

    scores_by_id = {record["request_id"]: record for record in scores["tasks"]}
    for record in source["tasks"]:
        assert file_sha256(Path(record["source_step"])) == record["source_step_sha256"]
        assert (
            file_sha256(Path(record["stored_response"]))
            == record["stored_response_sha256"]
        )
        trace_dir = Path(record["trace_dir"])
        run = read_json(trace_dir / "run.json")
        assert run["harness_code_sha256"] == FROZEN_HARNESS_CODE_SHA256
        result = HarnessResult.model_validate_json(
            (trace_dir / "result.json").read_text(encoding="utf-8")
        )
        assert result.status.value == record["status"]
        assert result.failure_stage == record["failure_stage"]
        verify_view_packet(Path(record["review_packet"]))
        assert record["candidate_step"] is not None
        verify_candidate(
            Path(record["candidate_step"]),
            record["candidate_step_sha256"],
        )

        score_record = scores_by_id[record["request_id"]]
        verify_score(score_record["scores"]["no_edit_baseline"])
        verify_score(score_record["scores"]["official_loop_output"])
        if record["official_submission_eligible"]:
            assert record["status"] == "executed"
            assert record["review_decisions"][-1] == "accept"
            verify_package(record)
            assert score_record["scores"]["rejected_candidate_diagnostic"] is None
        else:
            assert record["failure_stage"] == "verification"
            assert record["review_decisions"][-1] == "reject"
            assert record["benchmark_package"] is None
            assert score_record["scores"]["official_loop_output"] == {
                key: 0.0 for key in METRIC_KEYS
            }
            verify_score(score_record["scores"]["rejected_candidate_diagnostic"])

    print("closed-loop replay artifacts verified")


if __name__ == "__main__":
    main()
