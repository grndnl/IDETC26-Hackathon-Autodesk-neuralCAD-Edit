#!/usr/bin/env python3
"""Run Milestone 17 source-only construction and grounding controls."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from experiments.failure_root_cause.run_experiment import COFFEE_CASE
from experiments.semantic_contract_hand.run_experiment import (
    _LockedDraftPlanner,
    _task_and_groups,
)
from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessStatus,
    Operation,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.candidate_review import (
    build_candidate_review_packet,
    verify_execution_contract,
)
from src.harnesses.neuralcad.feature_construction import (
    FeatureConstructionError,
    resolve_feature_construction,
)
from src.harnesses.neuralcad.models import EditStep, JsonValue
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPO_ROOT / "experiments/feature_construction_generalization/artifacts/"
    "milestone17_feature_construction_v1"
)


class _FeaturePlanner:
    name = "milestone17-deterministic-feature-planner"
    metadata = PlannerMetadata(model="deterministic-milestone17")

    def __init__(
        self,
        contract: dict[str, Any],
        *,
        rank_by: str,
    ) -> None:
        self.contract = contract
        self.rank_by = rank_by

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": task.instruction,
            "steps": [
                {
                    "step_id": "construct-feature",
                    "operation": "construct_feature",
                    "target_description": "The declared request-facing host.",
                    "target_selector": {
                        "kind": "face",
                        "scope": "single",
                        "geometry_type": "PLANE",
                        "rank_by": self.rank_by,
                    },
                    "parameters": {"feature_contract": self.contract},
                    "rationale": "Exercise the request-relative feature contract.",
                }
            ],
            "constraints": ["Preserve every unrelated assembly owner."],
            "success_criteria": ["The request-level semantic predicate passes."],
            "assumptions": [],
            "uncertainties": [],
        }


AUDIT_CASES = (
    {
        "label": "a5-hole-to-hex-datum",
        "batch": "A",
        "request_id": "B7A2N74ZJBF9MZHU_1770166901.871316",
        "instruction": (
            "Use geometry of cylindrical hole defined in Sketch4 for creating "
            "inscribed hexagonal polygonal to the original hole and make it through "
            "all cutout instead."
        ),
        "source": (
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770166985.8713312.step"
        ),
        "stage": "placement_reference",
        "disposition": "blocked_missing_reference_datum_contract",
        "reason": (
            "The polygon and through-all hand exist, but the new profile must inherit "
            "center and size from an existing cylindrical hole. The current feature "
            "contract has one host and no separate datum selector."
        ),
        "needed": "Add host_selector + datum_selector + inherit=center_and_inscribed_size.",
        "review_view": "toprightiso",
    },
    {
        "label": "c2-mouse-button-pair",
        "batch": "C",
        "request_id": "4S7JQK6ZQMAD25GL_1758863286.214549",
        "instruction": (
            "Add two click buttons with the height of 2 millimetre to provide a "
            "comfortable and responsive feel for the user"
        ),
        "source": (
            "data/edit_192_external/breps/4S7JQK6ZQMAD25GL_1758863329.0408635.step"
        ),
        "stage": "request_contract",
        "disposition": "clarification_required",
        "reason": (
            "Height is explicit, but button profile, diameter, front/top host, spacing, "
            "and ergonomic placement are not specified by source geometry."
        ),
        "needed": "Route 2–3 bounded button concepts or ask for profile and placement.",
        "review_view": "toprightiso",
    },
    {
        "label": "c3-bottom-sliding-switch",
        "batch": "C",
        "request_id": "4S7JQK6ZQMAD25GL_1758863403.376244",
        "instruction": (
            "Add a sliding switch on the bottom to provide a convenient on and off "
            "function"
        ),
        "source": (
            "data/edit_192_external/breps/4S7JQK6ZQMAD25GL_1758863449.911907.step"
        ),
        "stage": "request_contract",
        "disposition": "concept_branch_required",
        "reason": (
            "Bottom is a usable reference view, but switch envelope, travel slot, "
            "actuator geometry, clearance, and exact bottom region are design choices."
        ),
        "needed": "Represent switch body + travel slot as a multi-feature concept branch.",
        "review_view": "bottom",
    },
    {
        "label": "c11-flange-and-four-holes",
        "batch": "C",
        "request_id": "F332D3FXML85WLR2_1770205912.1187751",
        "instruction": (
            "Add flange with thickness of 0,5mm and width of 2mm that starts on the "
            "flat bottom surface. Do not fill the central part. Add four mounting "
            "holes with D=0,5mm which are spaced 0,6mm from outer edges of the flange"
        ),
        "source": (
            "data/edit_192_external/breps/F332D3FXML85WLR2_1770205919.6615195.step"
        ),
        "stage": "planner_decomposition_and_hand",
        "disposition": "blocked_compound_contour_pattern",
        "reason": (
            "The flange thickness, width, hole diameter, and edge offset are explicit. "
            "The remaining hand gap is an outer-contour offset flange followed by a "
            "freshly grounded four-hole pattern on geometry created in step one."
        ),
        "needed": "Add contour-offset profile + deferred relation-aware hole pattern.",
        "review_view": "bottom",
    },
)


SYNTHETIC_FEATURES = {
    "boss": {"kind": "circle", "radius_mm": 5.0},
    "rib": {"kind": "rectangle", "width_mm": 30.0, "height_mm": 4.0},
    "slot": {"kind": "slot", "length_mm": 24.0, "width_mm": 6.0},
    "groove": {
        "kind": "rounded_rectangle",
        "width_mm": 30.0,
        "height_mm": 6.0,
        "corner_radius_mm": 2.0,
    },
    "flange": {
        "kind": "ring",
        "outer_radius_mm": 12.0,
        "inner_radius_mm": 8.0,
    },
}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _relative(path: Path | str) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _coffee_control() -> dict[str, Any]:
    task, snapshot, groups = _task_and_groups(COFFEE_CASE)
    groups_by_id = {group.group_id: group for group in groups}
    correct_group = groups_by_id["TG01"]
    wrong_group = groups_by_id["TG09"]
    contract = cast(
        dict[str, JsonValue],
        correct_group.bound_parameters_by_operation[Operation.CONSTRUCT_FEATURE.value][
            "feature_contract"
        ],
    )
    imported = cq.importers.importStep(str(task.step_path)).val()
    if not isinstance(imported, cq.Shape):
        raise TypeError("Expected Coffee source shape")
    wrong_step = EditStep(
        step_id="wrong-host-control",
        operation=Operation.CONSTRUCT_FEATURE,
        target_handles=wrong_group.member_handles,
        parameters={"feature_contract": contract},
    )
    wrong_started = time.monotonic()
    try:
        resolve_feature_construction(imported, wrong_step)
    except FeatureConstructionError as exc:
        wrong_record = {
            "accepted": False,
            "elapsed_seconds": round(time.monotonic() - wrong_started, 3),
            "error": str(exc),
        }
    else:
        raise RuntimeError("Wrong Coffee host unexpectedly passed view grounding")

    run_dir = OUTPUT / "coffee" / "correct_host_run"
    started = time.monotonic()
    result = Harness(
        planner=_LockedDraftPlanner(correct_group, Operation.CONSTRUCT_FEATURE),
        execute=True,
    ).run(task, run_dir)
    elapsed = time.monotonic() - started
    if result.status != HarnessStatus.EXECUTED:
        raise RuntimeError(result.error or "Coffee feature contract did not execute")
    assert result.plan is not None and result.execution is not None
    checks = verify_execution_contract(result.plan, result.execution)
    if not all(check.passed for check in checks):
        raise RuntimeError("Coffee deterministic feature checks failed")

    visibility = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        OUTPUT / "coffee" / "visibility",
        marker_mode="handles",
        candidate_handles=(
            correct_group.member_handles[0],
            wrong_group.member_handles[0],
        ),
        width=768,
        height=768,
    )
    back = next(view for view in visibility.views if view.camera.spec.name == "back")
    visibility_by_handle = {
        marker.handle: marker.model_dump(mode="json")
        for marker in back.projected_markers
    }
    if not visibility_by_handle[correct_group.member_handles[0]]["visible"]:
        raise RuntimeError("Correct Coffee host is not visible from the back")
    if visibility_by_handle[wrong_group.member_handles[0]]["visible"]:
        raise RuntimeError("Wrong Coffee host remained visible through occlusion")

    review = build_candidate_review_packet(
        task,
        snapshot,
        result.plan,
        result.execution,
        OUTPUT / "coffee" / "review",
    )
    if review.camera_policy != "request_relative_feature::back":
        raise RuntimeError("Coffee review did not use request-relative cameras")
    applied = result.execution.steps[0].applied_parameters
    return {
        "request_id": task.request_id,
        "instruction": task.instruction,
        "source_step": _relative(task.step_path),
        "source_sha256": snapshot.source_sha256,
        "correct_group_id": "TG01",
        "correct_handle": correct_group.member_handles[0],
        "wrong_group_id": "TG09",
        "wrong_handle": wrong_group.member_handles[0],
        "wrong_host_control": wrong_record,
        "back_visibility": visibility_by_handle,
        "back_visibility_image": _relative(back.grounded_path or back.plain_path),
        "execution_elapsed_seconds": round(elapsed, 3),
        "candidate_step": _relative(result.execution.output_step_path),
        "candidate_sha256": result.execution.output_step_sha256,
        "source_solids": result.execution.source_solids,
        "output_solids": result.execution.output_solids,
        "volume_delta_mm3": result.execution.volume_delta_mm3,
        "roundtrip_volume_drift_mm3": result.execution.roundtrip_volume_drift_mm3,
        "applied_parameters": applied,
        "deterministic_checks": [check.model_dump(mode="json") for check in checks],
        "review_camera_policy": review.camera_policy,
        "source_review_image": _relative(review.source_views.views[0].plain_path),
        "candidate_review_image": _relative(review.candidate_views.views[0].plain_path),
    }


def _synthetic_breadth() -> list[dict[str, Any]]:
    source = OUTPUT / "synthetic" / "source.step"
    source.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(cq.Workplane("XY").box(100, 80, 20), str(source))
    records: list[dict[str, Any]] = []
    for feature_kind, profile in SYNTHETIC_FEATURES.items():
        contract = {
            "feature_kind": feature_kind,
            "profile": profile,
            "placement": {
                "reference_view": "front",
                "horizontal": "center",
                "vertical": "center",
                "margin_policy": "none",
            },
            "extent": {
                "policy": "blind",
                "affected_owner_scope": "host",
                "depth_mm": 2.0,
            },
        }
        task = EditTask(
            request_id=f"synthetic-{feature_kind}",
            instruction=f"Construct one explicit {feature_kind} control.",
            step_path=source,
        )
        run_dir = OUTPUT / "synthetic" / feature_kind / "run"
        result = Harness(
            planner=_FeaturePlanner(contract, rank_by="max_z"),
            execute=True,
        ).run(task, run_dir)
        if result.status != HarnessStatus.EXECUTED:
            raise RuntimeError(result.error or f"Synthetic {feature_kind} failed")
        assert result.execution is not None and result.plan is not None
        checks = verify_execution_contract(result.plan, result.execution)
        if not all(check.passed for check in checks):
            raise RuntimeError(f"Synthetic {feature_kind} review failed")
        candidate_task = task.model_copy(
            update={"step_path": Path(result.execution.output_step_path)}
        )
        views = build_grounded_view_packet(
            candidate_task,
            canonical_camera_set(),
            OUTPUT / "synthetic" / feature_kind / "views",
            marker_mode="none",
            width=512,
            height=512,
        )
        front = next(view for view in views.views if view.camera.spec.name == "front")
        records.append(
            {
                "feature_kind": feature_kind,
                "profile": profile,
                "candidate_step": _relative(result.execution.output_step_path),
                "candidate_sha256": result.execution.output_step_sha256,
                "candidate_image": _relative(front.plain_path),
                "volume_delta_mm3": result.execution.volume_delta_mm3,
                "semantic_postcondition": result.execution.steps[0].applied_parameters[
                    "semantic_postcondition"
                ],
                "checks_passed": True,
            }
        )
    return records


def _audit_generalization_cases() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw in AUDIT_CASES:
        record: dict[str, Any] = dict(raw)
        source = REPO_ROOT / str(record["source"])
        if not source.is_file():
            raise FileNotFoundError(source)
        task = EditTask(
            request_id=str(record["request_id"]),
            instruction=str(record["instruction"]),
            step_path=source,
        )
        views = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            OUTPUT / "generalization_audit" / str(record["label"]) / "views",
            marker_mode="none",
            width=512,
            height=512,
        )
        requested_view = str(record.pop("review_view"))
        view = next(
            item for item in views.views if item.camera.spec.name == requested_view
        )
        record.update(
            {
                "source_sha256": file_sha256(source),
                "source_image": _relative(view.plain_path),
                "source_only": True,
                "ground_truth_opened": False,
                "geometry_execution_attempted": False,
            }
        )
        records.append(record)
    return records


def main() -> None:
    summary_path = OUTPUT / "summary.json"
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to replace experiment output: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    payload = {
        "experiment": "milestone17_feature_construction_v1",
        "protocol": "source-only construction contract and fresh-case capability audit",
        "ground_truth_opened": False,
        "batch_d_accessed": False,
        "coffee": _coffee_control(),
        "synthetic_breadth": _synthetic_breadth(),
        "generalization_audit": _audit_generalization_cases(),
    }
    _write_json(summary_path, payload)
    print(summary_path)


if __name__ == "__main__":
    main()
