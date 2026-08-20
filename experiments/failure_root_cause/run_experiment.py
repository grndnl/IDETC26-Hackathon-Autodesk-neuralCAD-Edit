#!/usr/bin/env python3
"""Run source-only Coffee target/frame causal ablations."""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from experiments.semantic_contract_hand.run_experiment import (
    REAL_CASES,
    _LockedDraftPlanner,
    _task_and_groups,
)
from src.harnesses.neuralcad import (
    CandidateTargetGroup,
    Harness,
    HarnessResult,
    HarnessStatus,
    Operation,
)
from src.harnesses.neuralcad.candidate_review import verify_execution_contract
from src.harnesses.neuralcad.models import EditTask, JsonValue
from src.harnesses.neuralcad.observer import _shape_records, inspect_step
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPO_ROOT / "experiments/failure_root_cause/artifacts/"
    "milestone16_failure_root_cause_v1"
)
COFFEE_CASE = next(
    item for item in REAL_CASES if item.label == "coffee-lower-back-opening"
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _face_for_handle(step_path: Path, handle: str) -> cq.Face:
    root = cq.importers.importStep(str(step_path)).val()
    if not isinstance(root, cq.Shape):
        raise TypeError("Expected a CadQuery shape")
    faces = {
        record_handle: cast(cq.Face, shape)
        for record_handle, _, shape in _shape_records("face", root.Faces())
    }
    return faces[handle]


def _lower_equal_margin_anchor(
    face: cq.Face,
    *,
    width_mm: float,
    height_mm: float,
) -> tuple[list[float], dict[str, float]]:
    box = face.BoundingBox()
    side_margin = (float(box.xlen) - width_mm) / 2.0
    target_y = float(box.ymin) + side_margin + height_mm / 2.0
    u_min, u_max, v_min, v_max = face.uvBounds()
    v_mid = (v_min + v_max) / 2.0
    candidates: list[tuple[float, float]] = []
    for index in range(2001):
        fraction = index / 2000.0
        point = face.positionAt(u_min + (u_max - u_min) * fraction, v_mid)
        candidates.append((abs(float(point.y) - target_y), fraction))
    _, u_fraction = min(candidates)
    point = face.positionAt(u_min + (u_max - u_min) * u_fraction, v_mid)
    if not math.isclose(float(point.y), target_y, abs_tol=0.15):
        raise RuntimeError("Could not derive the lower equal-margin surface anchor")
    return [u_fraction, 0.5], {
        "source_face_width_mm": round(float(box.xlen), 6),
        "source_face_height_mm": round(float(box.ylen), 6),
        "side_margin_mm": round(side_margin, 6),
        "requested_bottom_margin_mm": round(side_margin, 6),
        "target_center_y_mm": round(target_y, 6),
        "realized_center_y_mm": round(float(point.y), 6),
    }


def _corrected_group(
    group: CandidateTargetGroup,
    source_path: Path,
) -> tuple[CandidateTargetGroup, dict[str, float]]:
    raw = group.model_dump(mode="json")
    operation = Operation.EXTRUDE_PROFILE.value
    parameters = cast(dict[str, JsonValue], raw["bound_parameters_by_operation"])[
        operation
    ]
    if not isinstance(parameters, dict):
        raise TypeError("Expected bound profile parameters")
    face = _face_for_handle(source_path, group.member_handles[0])
    anchor, placement = _lower_equal_margin_anchor(
        face,
        width_mm=float(parameters["width_mm"]),
        height_mm=float(parameters["height_mm"]),
    )
    parameters["anchor_uv_fraction"] = anchor
    parameters["profile_axes_global"] = ["x", "y"]
    sources = cast(dict[str, Any], raw["bound_parameter_sources_by_operation"])[
        operation
    ]
    sources["anchor_uv_fraction"] = "geometry_derived"
    sources["profile_axes_global"] = "geometry_derived"
    return CandidateTargetGroup.model_validate(raw), placement


def _run_variant(
    label: str,
    group: CandidateTargetGroup,
    task: EditTask,
) -> dict[str, Any]:
    output_dir = OUTPUT / label
    result_path = output_dir / "run/result.json"
    candidate = output_dir / "candidate.step"
    resumed = result_path.is_file() and candidate.is_file()
    if resumed:
        result = HarnessResult.model_validate_json(
            result_path.read_text(encoding="utf-8")
        )
        elapsed: float | None = None
    else:
        started = time.monotonic()
        result = Harness(
            planner=_LockedDraftPlanner(group, Operation.EXTRUDE_PROFILE),
            execute=True,
        ).run(task, output_dir / "run")
        elapsed = time.monotonic() - started
    if result.status != HarnessStatus.EXECUTED:
        raise RuntimeError(result.error or f"{label} did not execute")
    assert result.plan is not None and result.execution is not None
    checks = verify_execution_contract(result.plan, result.execution)
    if not all(check.passed for check in checks):
        raise RuntimeError(f"{label} deterministic review failed")
    if not resumed:
        shutil.copy2(result.execution.output_step_path, candidate)
    step = result.execution.steps[0]
    return {
        "label": label,
        "target_group_id": group.group_id,
        "target_surface_type": group.source_evidence.get("surface_type"),
        "candidate_step": str(candidate.relative_to(REPO_ROOT)),
        "candidate_sha256": file_sha256(candidate),
        "elapsed_seconds": None if elapsed is None else round(elapsed, 3),
        "resumed_from_frozen_execution": resumed,
        "volume_delta_mm3": result.execution.volume_delta_mm3,
        "source_solids": result.execution.source_solids,
        "output_solids": result.execution.output_solids,
        "applied_parameters": step.applied_parameters,
        "checks_passed": all(check.passed for check in checks),
    }


def main() -> None:
    summary_path = OUTPUT / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to replace frozen summary: {summary_path}")
    task, snapshot, groups = _task_and_groups(COFFEE_CASE)
    groups_by_id = {group.group_id: group for group in groups}
    wrong_group = groups_by_id["TG09"]
    corrected_group, placement = _corrected_group(
        groups_by_id["TG01"],
        task.step_path,
    )
    raw_groups = [group.model_dump(mode="json") for group in groups]
    corrected_payload = corrected_group.model_dump(mode="json")
    corrected_groups = [
        corrected_payload if group["group_id"] == "TG01" else group
        for group in raw_groups
    ]
    corrected_task = task.model_copy(
        update={
            "metadata": {
                **task.metadata,
                "candidate_target_groups": corrected_groups,
            }
        }
    )
    wrong = _run_variant("wrong-target-tg09", wrong_group, task)
    corrected = _run_variant(
        "rear-target-framed-placement",
        corrected_group,
        corrected_task,
    )
    source_task = EditTask(
        request_id=COFFEE_CASE.request_id,
        instruction=COFFEE_CASE.instruction,
        step_path=task.step_path,
    )
    source_stats = inspect_step(source_task).summary
    payload = {
        "experiment": "milestone16_failure_root_cause_v1",
        "protocol": "postdiagnosis causal ablation; source-only execution",
        "instruction": COFFEE_CASE.instruction,
        "request_id": COFFEE_CASE.request_id,
        "source_step": str(task.step_path.relative_to(REPO_ROOT)),
        "source_sha256": snapshot.source_sha256,
        "source_summary": source_stats.model_dump(mode="json"),
        "candidate_freeze_precedes_reference_access": True,
        "marker_projection_visibility_gate_present": False,
        "marker_projection_code_evidence": (
            "grounded_views._project_marker checks only 2D in_frame bounds"
        ),
        "placement_derivation": placement,
        "variants": [wrong, corrected],
    }
    _write_json(summary_path, payload)
    print(summary_path)


if __name__ == "__main__":
    main()
