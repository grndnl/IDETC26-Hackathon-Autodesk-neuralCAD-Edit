"""Verify the frozen Milestone 12D v6 evidence and report contract."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import file_sha256

REPOSITORY = Path(__file__).resolve().parents[2]
ARTIFACTS = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "milestone12d_finish_obligation_pipeline_v6"
)
REPORT = REPOSITORY / "reports" / "finish-obligation-pipeline-v6" / "index.html"
REQUEST_ID = "F332D3FXML85WLR2_1770208398.300075"
REFERENCE_SUFFIX = "F332D3FXML85WLR2_1770211006.30196.step"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPOSITORY / candidate


def _radius_count(facts: dict[str, Any], radius: float) -> int:
    return sum(
        item["count"]
        for item in facts["radius_surfaces"]
        if math.isclose(item["radius_mm"], radius, rel_tol=0.0, abs_tol=1e-3)
    )


def main() -> None:
    summary = _load(ARTIFACTS / "summary.json")
    posthoc = _load(ARTIFACTS / "posthoc" / "scores.json")
    assert summary["request_id"] == REQUEST_ID
    assert summary["model_calls"] == 0
    assert summary["ground_truth_read_by_run_script"] is False
    assert summary["source_only_request_complete"] is True
    assert all(item["passed"] for item in summary["obligations"])

    stages = summary["stages"]
    for name in ("remove", "level", "r20", "staged_r5"):
        assert stages[name]["status"] == "executed"
        assert stages[name]["complete"] is True
        assert stages[name]["all_checks_passed"] is True
    assert stages["naive_r5_control"]["status"] == "failed"
    assert stages["naive_r5_control"]["failure_stage"] == "execution"

    remove_step = stages["remove"]["executed_steps"][0]
    remove_applied = remove_step["applied_parameters"]
    bridge_deltas = remove_applied["planar_bridge_volume_deltas_mm3"]
    assert remove_applied["planar_bridge_planes_verified"] == 2
    assert remove_applied["planar_bridge_planes_created"] == sum(
        abs(float(delta)) > 1e-6 for delta in bridge_deltas
    )
    assert remove_applied["planar_bridge_planes_created"] == 1
    remove_compilation = _load(
        ARTIFACTS / "runs/remove-legacy-finishes/attempt_01_compilation.json"
    )
    remove_evidence = remove_compilation["steps"][0]
    field_provenance = remove_evidence["parameter_field_provenance"][
        "reference_rail_relations"
    ]
    assert field_provenance["selector_choice"] == "explicit"
    assert field_provenance["resolved_face_handles"] == "geometry_derived"
    assert field_provenance["overlap_mm"] == [
        "design_policy_default",
        "design_policy_default",
    ]
    assert (
        remove_compilation["plan"]["steps"][0]["parameter_provenance"][
            "reference_rail_relations"
        ]
        == "geometry_derived"
    )

    frozen = summary["frozen_candidate"]
    frozen_path = _resolve(frozen["step_path"])
    assert frozen_path.is_file()
    assert file_sha256(frozen_path) == frozen["sha256"]

    sharp = summary["facts"]["sharp"]
    final = summary["facts"]["final"]
    assert _radius_count(sharp, 10.0) == 0
    assert _radius_count(sharp, 30.0) == 0
    assert _radius_count(sharp, 35.0) == 0
    assert _radius_count(sharp, 14.1421) == 1
    assert _radius_count(final, 20.0) == 2
    assert not any(
        final["exterior_planar_line_corner_counts"].get(kind, 0)
        for kind in ("convex", "concave")
    )

    for step_index, step in enumerate(
        stages["staged_r5"]["executed_steps"],
        start=1,
    ):
        assert step["complete"] is True
        assert step["repair_applied"] is False
        assert step["excluded_target_handles"] == []
        direct = set(step["applied_target_handles"])
        induced = set(step["induced_resolved_target_handles"])
        targets = set(step["target_handles"])
        assert direct.isdisjoint(induced)
        assert direct | induced == targets
        assert step["requested_parameters"]["radius_mm"] == 5.0
        assert step["applied_parameters"]["radius_mm"] == 5.0
        if step_index == 2:
            assert len(step["target_handles"]) == 27
            assert len(direct) == 26
            assert len(induced) == 1
            assert step["applied_parameters"]["topology_completion_verified"] is True
            assert step["applied_parameters"]["remaining_eligible_edge_count"] == 0
            checkpoint = ARTIFACTS / "runs/staged-r5/checkpoints/step_02.step"
            assert file_sha256(checkpoint) == step["postcondition_observation_sha256"]

    assert posthoc["candidate_frozen_before_reference_access"] is True
    assert posthoc["fair_holdout_evaluation"] is False
    assert posthoc["correct_human_reference_path"].endswith(REFERENCE_SUFFIX)
    assert posthoc["human_reference_mapping"]["brep_end_file"] == REFERENCE_SUFFIX
    scores = posthoc["scores"]
    assert scores["final"]["diff_f1"] > scores["r20"]["diff_f1"]
    assert scores["final"]["diff_f1"] > 0.95
    assert scores["final"]["volumetric_f1"] > scores["source"]["volumetric_f1"]

    assert REPORT.is_file()
    report_text = REPORT.read_text(encoding="utf-8")
    assert "VERBATIM EDIT REQUEST" in report_text
    assert "radius R=20mm" in report_text
    assert "Why M12C was wrong" in report_text
    assert html.escape(summary["instruction"]) in report_text
    assert "Why v1–v5 are not final" in report_text
    assert "Replay 19 analyst-reviewed seeds" in report_text
    assert "26 directly" in report_text
    assert frozen["sha256"] in report_text
    print("Milestone 12D v6 verification passed")


if __name__ == "__main__":
    main()
