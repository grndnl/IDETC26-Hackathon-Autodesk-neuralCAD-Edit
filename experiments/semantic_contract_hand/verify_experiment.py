#!/usr/bin/env python3
"""Verify frozen Milestone 15 execution, scoring, and report evidence."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT / "experiments/semantic_contract_hand/artifacts/"
    "milestone15_semantic_contract_hand_v1"
)
REPORT = REPO_ROOT / "reports/semantic-contract-hand-v1"


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AssertionError(f"Expected a JSON object: {path}")
    return payload


def _by_label(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise AssertionError("Evidence must contain a cases list")
    result: dict[str, dict[str, Any]] = {}
    for value in cases:
        if not isinstance(value, dict) or not isinstance(value.get("label"), str):
            raise AssertionError("Every case must be a labeled object")
        result[value["label"]] = value
    return result


def _assert_source_only(summary: dict[str, Any]) -> None:
    assert summary["experiment"] == "milestone15_semantic_contract_hand_v1"
    assert summary["source_only_execution"] is True
    assert summary["development_evidence_not_blind_generalization"] is True
    assert summary["case_count"] == 3
    assert summary["executed_count"] == 3
    encoded = json.dumps(summary, sort_keys=True).lower()
    assert "reference_step" not in encoded
    assert "batch d" not in encoded


def _assert_execution_cases(cases: dict[str, dict[str, Any]]) -> None:
    assert set(cases) == {
        "front-center-finish",
        "coffee-lower-back-opening",
        "curved-edge-sweep-control",
    }
    for case in cases.values():
        assert case["all_deterministic_checks_passed"] is True
        assert all(check["passed"] is True for check in case["deterministic_checks"])
        assert case["source_solids"] == case["output_solids"]
        assert case["roundtrip_volume_drift_mm3"] is not None
        drift_check = next(
            check
            for check in case["deterministic_checks"]
            if check["code"] == "roundtrip_volume_drift_bound"
        )
        assert drift_check["passed"] is True
        candidate = REPO_ROOT / case["candidate_step"]
        assert candidate.is_file()
        assert file_sha256(candidate) == case["candidate_sha256"]

    front = cases["front-center-finish"]
    assert front["postdiagnosis_choice"] is True
    assert front["initial_selected_group_ids"] == ["TG01"]
    assert [choice["group_id"] for choice in front["clarification_candidates"]] == [
        "TG01",
        "TG03",
        "TG02",
    ]
    assert front["chosen_group_id"] == "TG03"
    assert front["operation"] == "replace_edge_finish"
    front_applied = front["applied_parameters"]
    assert front_applied["selected_finish_surface_type"] == "TORUS"
    assert front_applied["support_case"] == "plane_cone"
    assert front_applied["replacement_surface_verified"] is True
    assert front_applied["replacement_surface_distance_mm"] == [1.0]

    coffee = cases["coffee-lower-back-opening"]
    assert coffee["postdiagnosis_choice"] is True
    assert coffee["initial_selected_group_ids"] == ["TG09", "TG11"]
    assert [choice["group_id"] for choice in coffee["clarification_candidates"]] == [
        "TG09",
        "TG11",
        "TG10",
    ]
    assert coffee["chosen_group_id"] == "TG09"
    assert coffee["operation"] == "extrude_profile"
    coffee_applied = coffee["applied_parameters"]
    assert coffee_applied["host_surface_type"] == "BSPLINE"
    assert coffee_applied["anchor_kind"] == "uv_fraction"
    assert coffee_applied["mode"] == "cut"
    assert [
        coffee_applied["width_mm"],
        coffee_applied["height_mm"],
        coffee_applied["depth_mm"],
        coffee_applied["corner_radius_mm"],
    ] == [200.0, 100.0, 30.0, 10.0]
    assert coffee_applied["tool_intersection_volume_mm3"] > 0.0
    assert coffee_applied["operation_volume_delta_mm3"] < 0.0

    sweep = cases["curved-edge-sweep-control"]
    assert sweep["hand_only_control"] is True
    assert sweep["postdiagnosis_choice"] is False
    assert sweep["operation"] == "sweep_profile"
    sweep_applied = sweep["applied_parameters"]
    assert sweep_applied["profile_kind"] == "circle"
    assert sweep_applied["path_policy"] == "single_edge"
    assert sweep_applied["path_closed"] is True
    assert math.isclose(sweep_applied["radius_mm"], 0.75)
    assert math.isclose(sweep_applied["path_length_mm"], 20.0 * math.pi, abs_tol=1e-5)
    assert sweep_applied["operation_volume_delta_mm3"] > 0.0


def _assert_posthoc(
    execution: dict[str, dict[str, Any]],
    posthoc: dict[str, Any],
) -> None:
    assert posthoc["phase"] == "posthoc_after_source_only_candidate_freeze"
    assert posthoc["case_count"] == 2
    cases = _by_label(posthoc)
    assert set(cases) == {"front-center-finish", "coffee-lower-back-opening"}
    for label, case in cases.items():
        assert case["request_id"] == execution[label]["request_id"]
        reference = REPO_ROOT / case["reference_step"]
        assert reference.is_file()
        assert file_sha256(reference) == case["reference_sha256"]

    front = cases["front-center-finish"]
    assert front["source_scores"]["diff_f1"] == 1.0
    assert front["candidate_scores"]["diff_f1"] == 0.0
    assert (
        front["candidate_scores"]["normalized_chamfer_similarity"]
        > front["source_scores"]["normalized_chamfer_similarity"]
    )
    for key in ("solids", "faces", "edges"):
        assert front["candidate_stats"][key] == front["reference_stats"][key]
    assert (
        abs(
            front["candidate_stats"]["volume_mm3"]
            - front["reference_stats"]["volume_mm3"]
        )
        < 0.1
    )

    coffee = cases["coffee-lower-back-opening"]
    assert coffee["source_scores"]["diff_f1"] == 0.0
    assert coffee["candidate_scores"]["diff_f1"] == 0.0
    applied = execution["coffee-lower-back-opening"]["applied_parameters"]
    nominal = (
        applied["width_mm"] * applied["height_mm"]
        - (4.0 - math.pi) * applied["corner_radius_mm"] ** 2
    ) * applied["depth_mm"]
    candidate_removed = abs(applied["operation_volume_delta_mm3"])
    reference_removed = (
        coffee["source_stats"]["volume_mm3"] - coffee["reference_stats"]["volume_mm3"]
    )
    assert candidate_removed / nominal < 0.1
    assert reference_removed > candidate_removed * 10.0


def _assert_report(
    execution: dict[str, dict[str, Any]],
    summary_path: Path,
    posthoc_path: Path,
) -> bool:
    evidence_path = REPORT / "evidence.json"
    index_path = REPORT / "index.html"
    evidence = _load(evidence_path)
    document = index_path.read_text(encoding="utf-8")
    assert evidence["summary_sha256"] == file_sha256(summary_path)
    assert evidence["posthoc_sha256"] == file_sha256(posthoc_path)
    assert evidence["real_request_match"] == {
        "front-center-finish": True,
        "coffee-lower-back-opening": False,
    }
    assert "REAL POST-DIAGNOSIS CASE" in document
    assert "HAND-ONLY CONTROL" in document
    assert "profile-cut extent contract" in document
    assert "Diff F1 is not trustworthy" in document
    assert "Local-check false green" in document
    assert "known target choices replayed through finite tickets" in document
    for case in execution.values():
        section_start = document.index(f'id="{case["label"]}"')
        request_at = document.index(html.escape(case["instruction"]), section_start)
        image_at = document.index('<img class="hero"', section_start)
        assert request_at < image_at
    asset_hashes = evidence["asset_sha256"]
    assert len(asset_hashes) == 7
    for relative, expected_hash in asset_hashes.items():
        asset = REPORT / relative
        assert asset.is_file()
        assert file_sha256(asset) == expected_hash
        assert relative in document
    provenance = evidence["development_provenance"]
    batch_manifest = REPO_ROOT / provenance["batch_manifest"]
    assert file_sha256(batch_manifest) == provenance["batch_manifest_sha256"]
    upstream = REPO_ROOT / provenance["upstream_active_perception_evidence"]
    assert (
        file_sha256(upstream)
        == provenance["upstream_active_perception_evidence_sha256"]
    )
    provenance_cases = provenance["cases"]
    assert set(provenance_cases) == {
        "front-center-finish",
        "coffee-lower-back-opening",
    }
    assert provenance_cases["front-center-finish"]["batch"] == "C"
    assert provenance_cases["coffee-lower-back-opening"]["batch"] == "B"
    for label, record in provenance_cases.items():
        assert record["request_id"] == execution[label]["request_id"]
        assert record["batch"] in {"A", "B", "C"}
        assert record["choice_provenance"] == (
            "known_postdiagnosis_choice_injected_for_mechanism_test"
        )
        assert record["chosen_group_id"] == execution[label]["chosen_group_id"]
        for focus in record["focus_context"]:
            focus_path = REPO_ROOT / focus["path"]
            assert focus_path.is_file()
            assert file_sha256(focus_path) == focus["sha256"]
    batch_d_accessed = any(
        record["batch"] == "D" for record in provenance_cases.values()
    )
    assert provenance["batch_d_accessed"] is batch_d_accessed
    return batch_d_accessed


def main() -> None:
    summary_path = ARTIFACT / "summary.json"
    posthoc_path = ARTIFACT / "posthoc.json"
    summary = _load(summary_path)
    posthoc = _load(posthoc_path)
    _assert_source_only(summary)
    execution = _by_label(summary)
    _assert_execution_cases(execution)
    _assert_posthoc(execution, posthoc)
    batch_d_accessed = _assert_report(execution, summary_path, posthoc_path)
    print(
        json.dumps(
            {
                "status": "evidence_verified_with_known_coffee_semantic_failure",
                "execution_cases": len(execution),
                "posthoc_cases": posthoc["case_count"],
                "report_assets": 7,
                "real_request_match": {
                    "front-center-finish": True,
                    "coffee-lower-back-opening": False,
                },
                "batch_d_accessed": batch_d_accessed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
