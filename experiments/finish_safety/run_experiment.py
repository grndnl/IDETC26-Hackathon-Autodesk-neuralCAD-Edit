"""Run the Milestone 12C finish reconstruction and symmetry diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from experiments.semantic_operations.run_experiment import (
    REBUILD_REQUEST,
    WHISTLE_FINISH_FACE_NUMBERS,
    _finish_markers,
)
from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessResult,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
    verify_execution_contract,
)
from src.harnesses.neuralcad.semantic_operations import (
    _plane_equation,
    _shape_records,
    _share_edge,
    _surface_radius,
)

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent / "artifacts" / "milestone12c_finish_transition_v1"
)
DATA_ROOT = REPOSITORY / "data" / "edit_192_external"

ROUNDING_REQUEST = (
    "Left side of the whistle is missing radii. Add radii to the edges of the "
    "bigger part of the whistle. Radii must be same as the ones on the other side"
)
ROUNDING_REQUEST_ID = "F332D3FXML85WLR2_1770208282.204381"
ROUNDING_SOURCE = "F332D3FXML85WLR2_1770208308.4968238.step"
REBUILD_SOURCE = "F332D3FXML85WLR2_1770208405.1848786.step"


class FrozenPlanner:
    """Return one analyst-authored plan without making a model call."""

    name = "milestone12b-frozen-planner"
    metadata = PlannerMetadata(model="deterministic-milestone12b")

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def propose(self, task, snapshot, feedback):
        return self.payload


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _portable(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPOSITORY))
    except ValueError:
        return str(resolved)


def _draft(
    summary: str,
    step: dict[str, Any],
    *,
    constraints: list[str],
    success: list[str],
    assumptions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "task_summary": summary,
        "steps": [step],
        "constraints": constraints,
        "success_criteria": success,
        "assumptions": assumptions or [],
        "uncertainties": [],
    }


def _step(
    step_id: str,
    operation: str,
    target_description: str,
    selector: dict[str, Any],
    parameters: dict[str, Any],
    rationale: str,
) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "operation": operation,
        "target_description": target_description,
        "target_selector": selector,
        "parameters": parameters,
        "rationale": rationale,
    }


def _record_result(result: HarnessResult) -> dict[str, Any]:
    checks = (
        verify_execution_contract(result.plan, result.execution)
        if result.plan is not None and result.execution is not None
        else ()
    )
    record: dict[str, Any] = {
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "deterministic_checks": [check.model_dump(mode="json") for check in checks],
        "all_deterministic_checks_passed": bool(checks)
        and all(check.passed for check in checks),
    }
    if result.plan is not None:
        record["compiled_target_count"] = len(result.plan.steps[0].target_handles)
        record["compiled_target_handles"] = list(result.plan.steps[0].target_handles)
    if result.execution is not None:
        executed = result.execution.steps[0]
        record.update(
            {
                "source_volume_mm3": result.execution.source_volume_mm3,
                "output_volume_mm3": result.execution.output_volume_mm3,
                "volume_delta_mm3": result.execution.volume_delta_mm3,
                "source_solids": result.execution.source_solids,
                "output_solids": result.execution.output_solids,
                "output_step_path": _portable(result.execution.output_step_path),
                "applied_parameters": executed.applied_parameters,
            }
        )
    return record


def _render_source(
    task: EditTask,
    output: Path,
    *,
    candidate_handles: list[str] | None = None,
) -> dict[str, Any]:
    packet = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        output,
        marker_mode="handles" if candidate_handles else "none",
        candidate_handles=candidate_handles,
        width=1100,
        height=1100,
    )
    _write_json(output / "packet.json", packet.model_dump(mode="json"))
    return {
        "plain_views": [_portable(view.plain_path) for view in packet.views],
        "grounded_views": [
            _portable(view.grounded_path)
            for view in packet.views
            if view.grounded_path is not None
        ],
    }


def _render_candidate(
    task: EditTask,
    result: HarnessResult,
    output: Path,
) -> dict[str, Any]:
    if result.execution is None:
        return {}
    candidate = EditTask(
        request_id=f"{task.request_id}:candidate",
        instruction=task.instruction,
        step_path=Path(result.execution.output_step_path),
    )
    return _render_source(candidate, output)


def _support_trap_evidence(source: Path) -> dict[str, Any]:
    root = cq.importers.importStep(str(source)).val()
    if not isinstance(root, cq.Shape):
        raise TypeError("Expected one imported whistle shape")
    records = _shape_records("face", list(root.Faces()))
    by_number = {
        int(handle.split(":")[1]): (handle, cast(cq.Face, raw_face))
        for handle, _, raw_face in records
    }
    labels = {"C10": 24, "C11": 25, "C12": 26}
    features: dict[str, Any] = {}
    for label, number in labels.items():
        handle, face = by_number[number]
        features[label] = {
            "handle": handle,
            "geometry_type": face.geomType(),
            "radius_mm": _surface_radius(face),
            "center_xyz_mm": [round(value, 6) for value in face.Center().toTuple()],
        }

    c10 = by_number[24][1]
    supports: list[dict[str, Any]] = []
    support_equations: list[tuple[tuple[float, float, float], float]] = []
    for handle, metadata, raw_face in records:
        face = cast(cq.Face, raw_face)
        if metadata.get("geometry_type") != "PLANE" or not _share_edge(c10, face):
            continue
        normal, offset = _plane_equation(face)
        support_equations.append((normal, offset))
        supports.append(
            {
                "handle": handle,
                "normal_xyz": [round(value, 6) for value in normal],
                "plane_offset_mm": round(offset, 6),
                "area_mm2": round(float(face.Area()), 6),
            }
        )
    if len(supports) != 2:
        raise RuntimeError(f"Expected two C10 planar supports, found {len(supports)}")
    left_normal, left_offset = support_equations[0]
    right_normal, right_offset = support_equations[1]
    alignment = sum(
        left * right
        for left, right in zip(
            left_normal,
            right_normal,
            strict=True,
        )
    )
    if alignment < 0.0:
        right_offset *= -1.0
    return {
        "review_labels": features,
        "c10_planar_supports": supports,
        "support_plane_separation_mm": round(
            abs(left_offset - right_offset),
            6,
        ),
        "support_planes_intersect": False,
        "source_derived_bridge_exists": True,
        "classification_rule": "local_support_half_spaces_about_boundary_rail_plane",
        "required_policy": "planar_bridge_reconstruction",
    }


def _transition_case(output: Path, data_root: Path) -> dict[str, Any]:
    source = data_root / "breps" / REBUILD_SOURCE
    markers, marker_ids = _finish_markers(source)
    task = EditTask(
        request_id="whistle-transition-reconstruction",
        instruction=REBUILD_REQUEST,
        step_path=source,
        metadata={
            "batch": "B",
            "planner_markers": markers,
            "render_target_audit": True,
            "target_audit_width_px": 900,
        },
    )
    payload = _draft(
        "Classify and reconstruct the previously selected mixed finish group.",
        _step(
            "remove_legacy_finishes",
            "remove_edge_finish",
            "The same 19 analyst-marked outer finish faces used in Milestone 12.",
            {
                "kind": "face",
                "scope": "all",
                "view_markers": marker_ids,
            },
            {"finish_kind": "mixed", "group_policy": "exact"},
            "Replay the old target set so the transition classifier is isolated.",
        ),
        constraints=["Never erase or move a surviving support plane."],
        success=[
            "Corner finishes sharpen and opposite-side transitions receive planar bridges."
        ],
    )
    case_dir = output / "runs" / "whistle-transition-reconstruction"
    result = Harness(planner=FrozenPlanner(payload), execute=True).run(task, case_dir)
    record = _record_result(result)
    record.update(
        {
            "label": "whistle-transition-reconstruction",
            "instruction": task.instruction,
            "source_path": _portable(source),
            "support_trap": _support_trap_evidence(source),
            "source_views": _render_source(task, case_dir / "source_views"),
        }
    )
    focus_handles = [
        marker["handle"]
        for marker in markers
        if marker["marker_id"] in {"F10", "F11", "F12"}
    ]
    record["c10_c12_focus_views"] = _render_source(
        task,
        case_dir / "c10_c12_focus_views",
        candidate_handles=focus_handles,
    )
    record["candidate_views"] = _render_candidate(
        task,
        result,
        case_dir / "candidate_views",
    )
    return record


def _synthetic_copy_case(output: Path) -> dict[str, Any]:
    source = output / "sources" / "one-sided-fillet-box.step"
    source.parent.mkdir(parents=True, exist_ok=True)
    base = cq.Workplane("XY").box(20, 30, 40).val()
    if not isinstance(base, cq.Solid):
        raise TypeError("Synthetic box did not produce a solid")
    bottom_edges = [
        edge
        for edge in base.Edges()
        if all(vertex.Center().z < -19.999 for vertex in edge.Vertices())
    ]
    cq.exporters.export(base.fillet(2.0, bottom_edges), str(source))
    task = EditTask(
        request_id="synthetic-copy-edge-finish",
        instruction="Copy the 2 mm bottom edge-finish family to the symmetric top side.",
        step_path=source,
    )
    payload = _draft(
        "Copy the complete lower fillet family to the upper half of a symmetric box.",
        _step(
            "copy_bottom_fillets_to_top",
            "copy_edge_finish",
            "The one source solid and its positive-z target half.",
            {"kind": "solid", "scope": "single", "rank_by": "largest_volume"},
            {
                "plane": "XY",
                "base_point_xyz_mm": [0.0, 0.0, 0.0],
                "reference_side": "negative",
                "target_region": {
                    "min_xyz_mm": [-10.1, -15.1, 0.0],
                    "max_xyz_mm": [10.1, 15.1, 20.1],
                },
            },
            "Use the existing lower B-rep as the finish template.",
        ),
        constraints=["Preserve the complete negative-z reference half."],
        success=["The target half matches the mirrored reference within the region."],
    )
    case_dir = output / "runs" / "synthetic-copy-edge-finish"
    result = Harness(planner=FrozenPlanner(payload), execute=True).run(task, case_dir)
    record = _record_result(result)
    record.update(
        {
            "label": "synthetic-copy-edge-finish",
            "instruction": task.instruction,
            "source_path": _portable(source),
            "source_views": _render_source(task, case_dir / "source_views"),
            "candidate_views": _render_candidate(
                task, result, case_dir / "candidate_views"
            ),
        }
    )
    return record


def _rounding_case(output: Path, data_root: Path) -> dict[str, Any]:
    source = data_root / "breps" / ROUNDING_SOURCE
    task = EditTask(
        request_id=ROUNDING_REQUEST_ID,
        instruction=ROUNDING_REQUEST,
        step_path=source,
    )
    payload = _draft(
        "Copy the large head's existing lower finish family onto its sharp upper side.",
        _step(
            "copy_large_head_bottom_finishes_to_top",
            "copy_edge_finish",
            "The large whistle head bounded by x=0..100, y=200..320, z=-450..-340.",
            {"kind": "solid", "scope": "single", "rank_by": "largest_volume"},
            {
                "plane": "XY",
                "base_point_xyz_mm": [0.0, 0.0, -395.0],
                "reference_side": "negative",
                "target_region": {
                    "min_xyz_mm": [0.0, 200.0, -395.0],
                    "max_xyz_mm": [100.0, 320.0, -340.0],
                },
            },
            "Treat 'same as the other side' as a bounded B-rep correspondence, not a guessed scalar radius.",
        ),
        constraints=[
            "Preserve the lower reference side.",
            "Preserve geometry outside the large-head target region.",
        ],
        success=["The upper target region matches the mirrored lower finish family."],
        assumptions=[
            "The large head's missing side is related to the finished side by z symmetry about -395 mm."
        ],
    )
    case_dir = output / "runs" / "whistle-rounding-symmetry-copy"
    result = Harness(planner=FrozenPlanner(payload), execute=True).run(task, case_dir)
    record = _record_result(result)
    record.update(
        {
            "label": "whistle-rounding-symmetry-copy",
            "instruction": task.instruction,
            "request_id": task.request_id,
            "source_path": _portable(source),
            "source_views": _render_source(task, case_dir / "source_views"),
            "candidate_views": _render_candidate(
                task, result, case_dir / "candidate_views"
            ),
            "candidate_policy_devised_after_reference_diagnosis": True,
        }
    )
    return record


def run_experiment(data_root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Experiment output must be new: {output}")
    output.mkdir(parents=True)
    records = [
        _transition_case(output, data_root),
        _synthetic_copy_case(output),
        _rounding_case(output, data_root),
    ]
    summary = {
        "experiment": "milestone12c_finish_transition_v1",
        "model_calls": 0,
        "ground_truth_read_by_run_script": False,
        "rounding_policy_devised_after_reference_diagnosis": True,
        "fair_holdout_evaluation": False,
        "selected_finish_face_count_replayed": len(WHISTLE_FINISH_FACE_NUMBERS),
        "cases": records,
    }
    _write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = run_experiment(args.data_root.resolve(), args.output.resolve())
    print(json.dumps(summary, indent=2, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
