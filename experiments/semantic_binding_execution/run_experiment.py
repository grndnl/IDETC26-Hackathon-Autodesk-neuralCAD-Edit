#!/usr/bin/env python3
"""Run semantic-first target binding and controlled typed execution."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from experiments.semantic_binding_execution.protocol import (
    ARTIFACT_ROOT,
    CASES,
    EXECUTION_LABELS,
    EXPERIMENT_ID,
)
from experiments.semantic_first_eye.protocol import Case
from src.harnesses.neuralcad import (
    ActivePerception,
    EditTask,
    Harness,
    InteractionPolicy,
    OpenAIFocusJudge,
    PlannerMetadata,
    TargetFitFocusRenderer,
    build_grounded_view_packet,
    canonical_camera_set,
    load_env_value,
)
from src.harnesses.neuralcad.active_perception import PerceptionPacket
from src.harnesses.neuralcad.live_models import OpenAIModel
from src.harnesses.neuralcad.models import GeometricFeature, HarnessResult
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
    SemanticTargetDiscovery,
)
from src.harnesses.neuralcad.semantic_interpretation import SemanticInterpretation
from src.harnesses.neuralcad.semantic_interpretation_models import (
    OpenAISemanticInterpreter,
)
from src.harnesses.neuralcad.trace import canonical_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]


class BoundActionPlanner:
    """Bind one VLM-selected semantic group to request-explicit CAD action."""

    metadata = PlannerMetadata(model="deterministic-semantic-action-adapter-v1")

    def __init__(self, label: str) -> None:
        self.label = label
        self.name = f"semantic-action-adapter:{label}"

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError(
                "The frozen action adapter does not repair a failed plan"
            )
        active = task.metadata.get("active_perception")
        selected = (
            active.get("selected_group_ids") if isinstance(active, dict) else None
        )
        if not isinstance(selected, list) or len(selected) != 1:
            raise RuntimeError(
                "This request is singular and requires exactly one VLM-selected group"
            )
        selector_kind = "edge" if self.label == "blade-long-edge" else "face"
        selector = {
            "kind": selector_kind,
            "candidate_group_ids": selected,
        }
        shared = {
            "constraints": ["Preserve every unrelated source feature."],
            "assumptions": [],
            "uncertainties": [],
        }
        if self.label == "spanner-cutout":
            return {
                "task_summary": "Shallow the selected main open-jaw cutout.",
                "steps": [
                    {
                        "step_id": "fill-selected-slot-terminal",
                        "operation": "boolean_add",
                        "target_description": (
                            "VLM-selected terminal face of the main open-jaw cutout"
                        ),
                        "target_selector": selector,
                        "parameters": {
                            "primitive": "slot_depth_fill",
                            "depth_reduction_mm": 10.0,
                            "preserve_parallel_gap_mm": 20.0,
                        },
                        "rationale": (
                            "The target is visual-semantic; both dimensions are explicit."
                        ),
                    }
                ],
                "success_criteria": [
                    "The open-jaw depth decreases by 10 mm while its gap stays 20 mm."
                ],
                **shared,
            }
        if self.label == "blade-long-edge":
            return {
                "task_summary": "Round the selected unmatched long blade edge.",
                "steps": [
                    {
                        "step_id": "round-selected-blade-edge",
                        "operation": "fillet_edges",
                        "target_description": "VLM-selected unmatched long blade edge",
                        "target_selector": selector,
                        "parameters": {"radius_mm": 6.35},
                        "rationale": "The request explicitly gives R=0.635 cm.",
                    }
                ],
                "success_criteria": [
                    "The selected edge receives an exact 6.35 mm radius."
                ],
                **shared,
            }
        if self.label == "volcano-nozzle":
            return {
                "task_summary": "Trim the selected threaded nozzle component end.",
                "steps": [
                    {
                        "step_id": "shorten-selected-threaded-terminal",
                        "operation": "trim_component_end",
                        "target_description": (
                            "VLM-selected axial terminal of the Volcano nozzle"
                        ),
                        "target_selector": selector,
                        "parameters": {"distance_mm": 1.0},
                        "rationale": "The request explicitly asks for a 1 mm reduction.",
                    }
                ],
                "success_criteria": [
                    "Only the selected component loses 1 mm along its dominant axis."
                ],
                **shared,
            }
        raise ValueError(f"No controlled action is registered for {self.label!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-terra",
    )
    parser.add_argument("--allow-live-models", action="store_true")
    parser.add_argument("--task", action="append")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.allow_live_models:
        raise RuntimeError("Live model calls require --allow-live-models")
    output_dir = (REPO_ROOT / args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Immutable artifact root already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    env_file = args.env_file
    if not env_file.is_absolute():
        env_file = (REPO_ROOT / env_file).resolve()
    api_key = load_env_value(env_file, "GPT_API_KEY", "OPENAI_API_KEY")
    selected = set(args.task or ())
    known = {case.label for case in CASES}
    if selected - known:
        raise ValueError("Unknown tasks: " + ", ".join(sorted(selected - known)))
    cases = tuple(case for case in CASES if not selected or case.label in selected)
    results = [
        _run_case(case, output_dir / "cases" / case.label, api_key, args.model)
        for case in cases
    ]
    payload = {
        "experiment": EXPERIMENT_ID,
        "created_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "case_count": len(results),
        "execution_case_count": sum(
            result["execution_attempted"] for result in results
        ),
        "git": _git_state(),
        "results": results,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    _write_json(output_dir / "summary.json", payload)
    print(json.dumps({"output": str(output_dir), "cases": len(results)}, indent=2))


def _run_case(
    case: Case,
    case_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True)
    source = (REPO_ROOT / case.source_step).resolve()
    task = EditTask(
        request_id=case.request_id,
        instruction=case.instruction,
        step_path=source,
        metadata={
            "experiment": EXPERIMENT_ID,
            "experiment_case": case.label,
            "source_only": True,
        },
    )
    planner = BoundActionPlanner(case.label) if case.label in EXECUTION_LABELS else None
    interpreter = OpenAISemanticInterpreter(
        api_key,
        model=model,
        reasoning_effort="medium",
    )
    harness = Harness(
        planner=planner,
        max_attempts=1,
        execute=planner is not None,
        semantic_discovery=SemanticTargetDiscovery(
            interpreter,
            GenericSemanticCandidateExpander(),
            render_width_px=1100,
            render_height_px=1100,
        ),
        perception=ActivePerception(
            OpenAIFocusJudge(
                api_key,
                model=model,
                reasoning_effort="medium",
                stage="scout",
            ),
            TargetFitFocusRenderer(max_views=2),
            confirmation_judge=OpenAIFocusJudge(
                api_key,
                model=model,
                reasoning_effort="medium",
                stage="confirmation",
            ),
            max_hypotheses=3,
            max_focus_views=2,
        ),
        interaction_policy=InteractionPolicy(enabled=False),
    )
    result = harness.run(task, case_dir / "run")
    record = _case_record(case, case_dir, task, result)
    if result.execution is not None:
        candidate = Path(result.execution.output_step_path)
        candidate_task = task.model_copy(update={"step_path": candidate})
        build_grounded_view_packet(
            candidate_task,
            canonical_camera_set(),
            case_dir / "candidate_views",
            marker_mode="none",
            width=1100,
            height=1100,
        )
        record["postconditions"] = _postconditions(case, case_dir, task, result)
        record["candidate_step"] = _relative(candidate)
        record["candidate_view_packet"] = _relative(
            case_dir / "candidate_views" / "packet.json"
        )
    else:
        record["postconditions"] = []
        record["candidate_step"] = None
        record["candidate_view_packet"] = None
    _write_json(case_dir / "case_summary.json", record)
    return record


def _case_record(
    case: Case,
    case_dir: Path,
    task: EditTask,
    result: HarnessResult,
) -> dict[str, Any]:
    run_dir = case_dir / "run"
    interpretation_path = run_dir / "semantic_discovery" / "02_interpretation.json"
    interpretation = (
        SemanticInterpretation.model_validate_json(interpretation_path.read_text())
        if interpretation_path.is_file()
        else None
    )
    selected_hypothesis = (
        max(
            interpretation.hypotheses,
            key=lambda item: (item.confidence, item.hypothesis_id),
        )
        if interpretation is not None
        else None
    )
    packet_path = run_dir / "active_perception" / "04_perception_packet.json"
    packet = (
        PerceptionPacket.model_validate_json(packet_path.read_text())
        if packet_path.is_file()
        else None
    )
    semantic_task_path = run_dir / "semantic_discovery_task.json"
    semantic_task = (
        EditTask.model_validate_json(semantic_task_path.read_text())
        if semantic_task_path.is_file()
        else task
    )
    raw_groups = semantic_task.metadata.get("candidate_target_groups")
    groups = raw_groups if isinstance(raw_groups, list) else []
    selected_ids = list(packet.selected_group_ids) if packet is not None else []
    selected_groups = [
        group
        for group in groups
        if isinstance(group, dict) and group.get("group_id") in selected_ids
    ]
    return {
        "label": case.label,
        "title": case.title,
        "request_id": case.request_id,
        "instruction": case.instruction,
        "source_step": case.source_step,
        "source_sha256": inspect_step(task).source_sha256,
        "expected_query": case.expected_query.value,
        "selected_query": (
            selected_hypothesis.geometry_query.value
            if selected_hypothesis is not None
            else None
        ),
        "query_matches_rubric": (
            selected_hypothesis.geometry_query == case.expected_query
            if selected_hypothesis is not None
            else False
        ),
        "candidate_group_count": len(groups),
        "perception_outcome": packet.outcome.value if packet is not None else None,
        "selected_group_ids": selected_ids,
        "selected_groups": selected_groups,
        "focus_rationale": _focus_rationale(run_dir),
        "focus_views": [
            {
                "name": view.name,
                "path": _relative(Path(view.image_path)),
                "group_ids": list(view.group_ids),
            }
            for view in (packet.focus_views if packet is not None else ())
        ],
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "execution_attempted": case.label in EXECUTION_LABELS,
        "execution_succeeded": result.execution is not None,
        "execution": (
            result.execution.model_dump(mode="json")
            if result.execution is not None
            else None
        ),
        "trace_dir": _relative(run_dir),
        "semantic_view_packet": _relative(
            run_dir / "semantic_discovery" / "04_candidate_view_packet.json"
        ),
    }


def _postconditions(
    case: Case,
    case_dir: Path,
    task: EditTask,
    result: HarnessResult,
) -> list[dict[str, Any]]:
    assert result.execution is not None
    candidate = Path(result.execution.output_step_path)
    source_snapshot = inspect_step(task)
    candidate_task = task.model_copy(update={"step_path": candidate})
    candidate_snapshot = inspect_step(candidate_task)
    common = [
        _check(
            "valid_brep",
            candidate_snapshot.summary.valid,
            True,
            candidate_snapshot.summary.valid,
        ),
        _check(
            "solid_count_preserved",
            source_snapshot.summary.solids == candidate_snapshot.summary.solids,
            source_snapshot.summary.solids,
            candidate_snapshot.summary.solids,
        ),
        _check(
            "roundtrip_stable",
            abs(result.execution.roundtrip_volume_drift_mm3 or 0.0) <= 1e-2,
            "|drift| <= 1e-2 mm3",
            result.execution.roundtrip_volume_drift_mm3,
        ),
    ]
    selected = _selected_features(case_dir, source_snapshot)
    if case.label == "spanner-cutout":
        source_depth, source_gap = _spanner_opening(task.step_path)
        output_depth, output_gap = _spanner_opening(candidate)
        step = result.execution.steps[0]
        return common + [
            _check(
                "semantic_lock_matches_compiler",
                len(selected) == 1 and step.target_handles == (selected[0].handle,),
                [feature.handle for feature in selected],
                list(step.target_handles),
            ),
            _check(
                "cutout_depth_reduced_10mm",
                math.isclose(source_depth - output_depth, 10.0, abs_tol=1e-5),
                10.0,
                round(source_depth - output_depth, 6),
            ),
            _check(
                "parallel_gap_preserved_20mm",
                math.isclose(source_gap, 20.0, abs_tol=1e-5)
                and math.isclose(output_gap, 20.0, abs_tol=1e-5),
                [20.0, 20.0],
                [round(source_gap, 6), round(output_gap, 6)],
            ),
            _check(
                "volume_only_added",
                result.execution.volume_delta_mm3 > 0.0,
                "positive",
                round(result.execution.volume_delta_mm3, 6),
            ),
        ]
    if case.label == "blade-long-edge":
        longest = max(
            feature.length_mm or 0.0
            for feature in source_snapshot.features
            if feature.kind == "edge" and feature.geometry_type == "LINE"
        )
        selected_length = selected[0].length_mm if len(selected) == 1 else None
        applied_radius = result.execution.steps[0].applied_parameters.get("radius_mm")
        return common + [
            _check(
                "selected_global_longest_edge",
                selected_length is not None
                and math.isclose(selected_length, longest, abs_tol=1e-6),
                round(longest, 6),
                round(selected_length, 6) if selected_length is not None else None,
            ),
            _check(
                "applied_radius_within_kernel_tolerance",
                isinstance(applied_radius, (int, float))
                and not isinstance(applied_radius, bool)
                and math.isclose(float(applied_radius), 6.35, abs_tol=1e-4),
                6.35,
                applied_radius,
            ),
            _check(
                "fillet_removes_material",
                result.execution.volume_delta_mm3 < 0.0,
                "negative",
                round(result.execution.volume_delta_mm3, 6),
            ),
            _check(
                "bounded_kernel_retry_recorded",
                len(result.execution.steps[0].kernel_attempts) <= 3,
                "at most 3 attempts",
                len(result.execution.steps[0].kernel_attempts),
            ),
        ]
    if case.label == "volcano-nozzle":
        target_ok = _volcano_selected_axial_top(selected, source_snapshot)
        source_boxes = _solid_boxes(task.step_path)
        output_boxes = _solid_boxes(candidate)
        unmatched_source, unmatched_output = _unmatched_boxes(
            source_boxes, output_boxes
        )
        dimensional_change = False
        if len(unmatched_source) == len(unmatched_output) == 1:
            old = unmatched_source[0]
            new = unmatched_output[0]
            dimensional_change = (
                math.isclose(old["size"][0], 7.0, abs_tol=1e-4)
                and math.isclose(old["size"][1], 8.082904, abs_tol=1e-4)
                and math.isclose(old["size"][2] - new["size"][2], 1.0, abs_tol=1e-4)
                and math.isclose(old["size"][0], new["size"][0], abs_tol=1e-4)
                and math.isclose(old["size"][1], new["size"][1], abs_tol=1e-4)
            )
        return common + [
            _check(
                "selected_volcano_axial_top",
                target_ok,
                "7 x 8.082904 x 21 mm owner; dominant-axis maximum terminal",
                _selected_geometry(selected, source_snapshot),
            ),
            _check(
                "only_one_component_changed",
                len(unmatched_source) == len(unmatched_output) == 1,
                [1, 1],
                [len(unmatched_source), len(unmatched_output)],
            ),
            _check(
                "volcano_height_reduced_1mm",
                dimensional_change,
                "only Z size: 21 -> 20 mm",
                {
                    "source": unmatched_source,
                    "output": unmatched_output,
                },
            ),
            _check(
                "exact_terminal_trim",
                result.execution.steps[0].applied_parameters.get("distance_mm") == 1.0
                and result.execution.steps[0].applied_parameters.get(
                    "observed_extent_reduction_mm"
                )
                == 1.0,
                {
                    "distance_mm": 1.0,
                    "observed_extent_reduction_mm": 1.0,
                },
                {
                    "distance_mm": result.execution.steps[0].applied_parameters.get(
                        "distance_mm"
                    ),
                    "observed_extent_reduction_mm": result.execution.steps[
                        0
                    ].applied_parameters.get("observed_extent_reduction_mm"),
                },
            ),
        ]
    return common


def _selected_features(
    case_dir: Path,
    snapshot,
) -> list[GeometricFeature]:
    packet = PerceptionPacket.model_validate_json(
        (
            case_dir / "run" / "active_perception" / "04_perception_packet.json"
        ).read_text()
    )
    semantic_task = EditTask.model_validate_json(
        (case_dir / "run" / "semantic_discovery_task.json").read_text()
    )
    raw_groups = semantic_task.metadata.get("candidate_target_groups")
    groups = raw_groups if isinstance(raw_groups, list) else []
    handles = {
        handle
        for group in groups
        if isinstance(group, dict)
        and group.get("group_id") in packet.selected_group_ids
        for handle in group.get("member_handles", [])
        if isinstance(handle, str)
    }
    return [feature for feature in snapshot.features if feature.handle in handles]


def _spanner_opening(path: Path) -> tuple[float, float]:
    shape = _solids(path)[0]
    root_box = shape.BoundingBox()
    inward = []
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        normal = face.normalAt()
        center = face.Center()
        box = face.BoundingBox()
        if (
            abs(float(normal.x)) > 0.999
            and float(normal.x) * float(center.x) < 0.0
            and math.isclose(box.ylen, root_box.ylen, abs_tol=1e-5)
        ):
            inward.append((float(center.x), face))
    inward.sort(key=lambda item: item[0])
    gap = inward[-1][0] - inward[0][0]
    side_box = inward[0][1].BoundingBox()
    opening_at_min = abs(side_box.zmin - root_box.zmin) < abs(
        side_box.zmax - root_box.zmax
    )
    opening = root_box.zmin if opening_at_min else root_box.zmax
    terminal_coordinates = []
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        normal = face.normalAt()
        box = face.BoundingBox()
        if (
            abs(float(normal.z)) > 0.999
            and math.isclose(box.ylen, root_box.ylen, abs_tol=1e-5)
            and box.xlen <= gap + 1e-4
        ):
            terminal_coordinates.append(float(face.Center().z))
    terminal = min(
        terminal_coordinates,
        key=lambda coordinate: abs(coordinate - opening),
    )
    return abs(terminal - opening), gap


def _volcano_selected_axial_top(
    selected: list[GeometricFeature],
    snapshot,
) -> bool:
    if len(selected) != 1:
        return False
    face = selected[0]
    if not face.owner_solid_handles or face.direction_xyz is None:
        return False
    features = {feature.handle: feature for feature in snapshot.features}
    owner = features[face.owner_solid_handles[0]]
    if any(
        not math.isclose(actual, expected, abs_tol=1e-3)
        for actual, expected in zip(
            owner.bbox_size_xyz_mm,
            (7.0, 8.082904, 21.0),
            strict=True,
        )
    ):
        return False
    axis = max(range(3), key=lambda index: owner.bbox_size_xyz_mm[index])
    axial = [
        item
        for item in snapshot.features
        if item.kind == "face"
        and owner.handle in item.owner_solid_handles
        and item.geometry_type == "PLANE"
        and item.direction_xyz is not None
        and abs(item.direction_xyz[axis]) >= 0.95
    ]
    return face.center_xyz_mm[axis] == max(item.center_xyz_mm[axis] for item in axial)


def _selected_geometry(
    selected: list[GeometricFeature],
    snapshot,
) -> dict[str, Any]:
    if len(selected) != 1:
        return {"selected_count": len(selected)}
    face = selected[0]
    owners = {feature.handle: feature for feature in snapshot.features}
    owner = (
        owners.get(face.owner_solid_handles[0]) if face.owner_solid_handles else None
    )
    return {
        "face_center_xyz_mm": list(face.center_xyz_mm),
        "face_normal_xyz": list(face.direction_xyz) if face.direction_xyz else None,
        "owner_bbox_size_xyz_mm": list(owner.bbox_size_xyz_mm) if owner else None,
    }


def _solid_boxes(path: Path) -> list[dict[str, Any]]:
    boxes = []
    for solid in _solids(path):
        box = solid.BoundingBox()
        boxes.append(
            {
                "min": [float(box.xmin), float(box.ymin), float(box.zmin)],
                "max": [float(box.xmax), float(box.ymax), float(box.zmax)],
                "size": [float(box.xlen), float(box.ylen), float(box.zlen)],
                "volume": float(solid.Volume()),
            }
        )
    return sorted(boxes, key=lambda item: (*item["min"], *item["size"]))


def _unmatched_boxes(
    source: list[dict[str, Any]],
    output: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    remaining = list(output)
    unmatched_source = []
    for old in source:
        match = next(
            (
                index
                for index, new in enumerate(remaining)
                if all(
                    math.isclose(a, b, abs_tol=1e-4)
                    for a, b in zip(
                        (*old["min"], *old["max"]),
                        (*new["min"], *new["max"]),
                        strict=True,
                    )
                )
            ),
            None,
        )
        if match is None:
            unmatched_source.append(old)
        else:
            remaining.pop(match)
    return unmatched_source, remaining


def _solids(path: Path) -> list[cq.Shape]:
    return [
        cast(cq.Shape, value)
        for value in cq.importers.importStep(str(path)).solids().vals()
    ]


def _check(code: str, passed: bool, expected: Any, observed: Any) -> dict[str, Any]:
    return {
        "code": code,
        "passed": bool(passed),
        "expected": expected,
        "observed": observed,
    }


def _focus_rationale(run_dir: Path) -> str | None:
    for name in ("04_confirmation_decision.json", "02_focus_decision.json"):
        path = run_dir / "active_perception" / name
        if not path.is_file():
            continue
        value = json.loads(path.read_text()).get("rationale")
        if isinstance(value, str):
            return value
    return None


def _git_state() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "commit": commit,
        "dirty": bool(diff),
        "working_diff_sha256": canonical_sha256({"diff": diff}),
    }


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
