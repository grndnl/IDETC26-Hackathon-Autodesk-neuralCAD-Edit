"""Verify immutable Milestone 12C finish-transition evidence."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

import cadquery as cq

REPOSITORY = Path(__file__).resolve().parents[2]
ARTIFACTS = (
    Path(__file__).resolve().parent / "artifacts" / "milestone12c_finish_transition_v1"
)
REPORT = REPOSITORY / "reports" / "finish-transition-reconstruction-v1" / "index.html"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPOSITORY / candidate


def verify() -> None:
    summary = _load(ARTIFACTS / "summary.json")
    assert summary["experiment"] == "milestone12c_finish_transition_v1"
    assert summary["model_calls"] == 0
    assert summary["ground_truth_read_by_run_script"] is False
    assert summary["rounding_policy_devised_after_reference_diagnosis"] is True
    assert summary["fair_holdout_evaluation"] is False
    cases = {record["label"]: record for record in summary["cases"]}

    transition = cases["whistle-transition-reconstruction"]
    assert transition["status"] == "executed"
    assert transition["failure_stage"] is None
    assert transition["error"] is None
    assert transition["compiled_target_count"] == 19
    assert transition["all_deterministic_checks_passed"] is True
    assert all(check["passed"] for check in transition["deterministic_checks"])
    assert transition["output_solids"] == transition["source_solids"] == 1
    applied_transition = transition["applied_parameters"]
    assert applied_transition["transition_class_counts"] == {
        "corner_sharpen": 9,
        "planar_bridge": 2,
        "chain_member": 8,
        "ambiguous": 0,
    }
    assert applied_transition["planar_bridge_actions"] == ["cut", "cut"]
    assert applied_transition["planar_bridge_planes_created"] == 2
    assert applied_transition["support_planes_preserved"] is True
    assert len(applied_transition["transition_analysis"]) == 19
    output = cq.importers.importStep(
        str(_resolve(transition["output_step_path"]))
    ).val()
    assert isinstance(output, cq.Shape)
    assert output.isValid()
    assert len(output.Solids()) == 1
    for family in ("source_views", "candidate_views"):
        assert len(transition[family]["plain_views"]) == 7
        assert all(
            _resolve(path).is_file() for path in transition[family]["plain_views"]
        )

    trap = transition["support_trap"]
    assert trap["support_planes_intersect"] is False
    assert trap["source_derived_bridge_exists"] is True
    assert trap["required_policy"] == "planar_bridge_reconstruction"
    assert math.isclose(
        trap["support_plane_separation_mm"],
        20.211192,
        rel_tol=0.0,
        abs_tol=1e-6,
    )
    assert trap["review_labels"]["C10"]["radius_mm"] == 35.0

    synthetic = cases["synthetic-copy-edge-finish"]
    rounding = cases["whistle-rounding-symmetry-copy"]
    for record in (synthetic, rounding):
        assert record["status"] == "executed"
        assert record["all_deterministic_checks_passed"] is True
        assert all(check["passed"] for check in record["deterministic_checks"])
        assert record["output_solids"] == record["source_solids"] == 1
        applied = record["applied_parameters"]
        assert applied["reference_side_preserved"] is True
        assert applied["target_matches_mirrored_reference"] is True
        assert applied["mirrored_reference_removal_volume_mm3"] > 0.0
        output = cq.importers.importStep(
            str(_resolve(record["output_step_path"]))
        ).val()
        assert isinstance(output, cq.Shape)
        assert output.isValid()
        assert len(output.Solids()) == 1
        for family in ("source_views", "candidate_views"):
            assert len(record[family]["plain_views"]) == 7
            assert all(
                _resolve(path).is_file() for path in record[family]["plain_views"]
            )

    assert rounding["candidate_policy_devised_after_reference_diagnosis"] is True
    assert rounding["applied_parameters"]["base_point_xyz_mm"] == [0.0, 0.0, -395.0]
    assert rounding["applied_parameters"]["target_region"] == {
        "min_xyz_mm": [0.0, 200.0, -395.0],
        "max_xyz_mm": [100.0, 320.0, -340.0],
    }

    posthoc = _load(ARTIFACTS / "posthoc/scores.json")
    assert posthoc["candidate_policy_devised_after_reference_diagnosis"] is True
    assert posthoc["fair_holdout_evaluation"] is False
    scores = posthoc["scores"]
    assert scores["no_edit"]["diff_f1"] == 0.0
    assert scores["legacy_5mm_candidate"]["diff_f1"] == 0.0
    assert scores["symmetry_copy_candidate"]["diff_f1"] > 0.98
    assert scores["symmetry_copy_candidate"]["volumetric_f1"] > 0.998
    assert len(posthoc["human_reference_views"]) == 7
    assert all(_resolve(path).is_file() for path in posthoc["human_reference_views"])

    assert REPORT.is_file()
    report_text = REPORT.read_text(encoding="utf-8")
    assert html.escape(transition["instruction"]) in report_text
    assert html.escape(rounding["instruction"]) in report_text
    assert "not an unbiased competition result" in report_text
    assert "Retired output — collapsed support" in report_text
    assert "PLANAR_BRIDGE" in report_text


if __name__ == "__main__":
    verify()
    print("Milestone 12C finish-transition artifacts verified.")
