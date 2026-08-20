"""Run the focused construct/attach and edge-finish removal experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessResult,
    HarnessStatus,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
    verify_execution_contract,
)
from src.harnesses.neuralcad.observer import inspect_step

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent / "artifacts" / "milestone12_semantic_operations_v1"
)

ROPE_REQUEST = (
    "Add circular feature that will act as a attachment for hanging rope. "
    "Outer D=4cm and feature has a concentric hole D=2cm. Thickness is 3cm. "
    "Feature is touching tangentially vertical surface of the bigger feature "
    "of the whistle with its hole and axis is parallel to this surface. Try "
    "to centre the feature to the aforementioned surface"
)
REBUILD_REQUEST = (
    "Let's make this part symmetric. There is a step on one of the sides of "
    "the whistle. Move the protruding surface so that it is level with the "
    "surface next to it. Delete all chamfers and radii and new ones following "
    "rules: Horizontal edges in the area where the narrow and bigger part of "
    "the whistle meet have a radius R=20mm. Other edges have R=5mm applied to them"
)

WHISTLE_ROPE_SOURCE = "F332D3FXML85WLR2_1770208378.8323517.step"
WHISTLE_REBUILD_SOURCE = "F332D3FXML85WLR2_1770208405.1848786.step"
WHISTLE_FINISH_FACE_NUMBERS = frozenset(
    {6, 13, 14, 16, 17, 18, 19, 22, 23, 24, 25, 26, 27, 28, 30, 33, 36, 37, 38}
)


class FrozenPlanner:
    """Deterministic source-only planner for one experiment case."""

    name = "milestone12-frozen-planner"
    metadata = PlannerMetadata(model="deterministic-milestone12")

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def propose(self, task, snapshot, feedback):
        return self.payload


def _selector(kind: str, rank_by: str, **extra: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "scope": "single",
        "rank_by": rank_by,
        **extra,
    }


def _draft(
    task_summary: str,
    step: dict[str, Any],
    *,
    constraints: list[str],
    success_criteria: list[str],
    assumptions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "task_summary": task_summary,
        "steps": [step],
        "constraints": constraints,
        "success_criteria": success_criteria,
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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _portable_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _make_synthetic_sources(output: Path) -> dict[str, Path]:
    sources = output / "sources"
    sources.mkdir(parents=True, exist_ok=False)
    box = cq.Workplane("XY").box(10, 20, 30).val()
    base = cq.Workplane("XY").box(20, 30, 40).val()
    if not isinstance(box, cq.Solid) or not isinstance(base, cq.Solid):
        raise TypeError("Synthetic workplanes did not produce solids")
    paths = {
        "attached_ring": sources / "attachment-box.step",
        "remove_fillet": sources / "fully-filleted-box.step",
        "remove_chamfer": sources / "fully-chamfered-box.step",
    }
    cq.exporters.export(box, str(paths["attached_ring"]))
    cq.exporters.export(base.fillet(2.0, base.Edges()), str(paths["remove_fillet"]))
    cq.exporters.export(
        base.chamfer(2.0, None, base.Edges()),
        str(paths["remove_chamfer"]),
    )
    return paths


def _finish_markers(source: Path) -> tuple[list[dict[str, Any]], list[str]]:
    snapshot = inspect_step(
        EditTask(
            request_id="whistle-finish-marker-inventory",
            instruction=REBUILD_REQUEST,
            step_path=source,
        )
    )
    selected = [
        feature
        for feature in snapshot.features
        if feature.kind == "face"
        and int(feature.handle.split(":")[1]) in WHISTLE_FINISH_FACE_NUMBERS
    ]
    if len(selected) != len(WHISTLE_FINISH_FACE_NUMBERS):
        raise RuntimeError("Whistle finish handle inventory drifted")
    markers: list[dict[str, Any]] = []
    marker_ids: list[str] = []
    for index, feature in enumerate(selected, start=1):
        marker_id = f"F{index:02d}"
        marker_ids.append(marker_id)
        markers.append(
            {
                "marker_id": marker_id,
                "handle": feature.handle,
                "kind": feature.kind,
                "geometry_type": feature.geometry_type,
                "center_xyz_mm": list(feature.center_xyz_mm),
                "area_mm2": feature.area_mm2,
                "selection_provenance": "analyst_source_only_visual_and_topology_review",
            }
        )
    return markers, marker_ids


def _case_definitions(
    synthetic: dict[str, Path],
    data_root: Path,
) -> list[tuple[str, EditTask, dict[str, Any]]]:
    whistle_rope = data_root / "breps" / WHISTLE_ROPE_SOURCE
    whistle_rebuild = data_root / "breps" / WHISTLE_REBUILD_SOURCE
    for source in (whistle_rope, whistle_rebuild):
        if not source.is_file():
            raise FileNotFoundError(f"Missing external dataset source: {source}")
    finish_markers, finish_marker_ids = _finish_markers(whistle_rebuild)

    ring_parameters = {
        "feature": {
            "kind": "ring",
            "outer_diameter_mm": 8.0,
            "inner_diameter_mm": 4.0,
            "thickness_mm": 6.0,
        },
        "placement": {
            "anchor": "face_center",
            "axis": "face_u",
            "side": "outward",
            "contact": "embedded",
            "embed_depth_mm": 0.5,
            "offset_uv_mm": [0.0, 0.0],
        },
    }
    actual_ring_parameters = {
        "feature": {
            "kind": "ring",
            "outer_diameter_mm": 40.0,
            "inner_diameter_mm": 20.0,
            "thickness_mm": 30.0,
        },
        "placement": {
            "anchor": "face_center",
            "axis": "global_y",
            "side": "outward",
            "contact": "embedded",
            "embed_depth_mm": 1.0,
            "offset_uv_mm": [0.0, 0.0],
        },
    }
    cases: list[tuple[str, EditTask, dict[str, Any]]] = []
    cases.append(
        (
            "synthetic-attached-ring",
            EditTask(
                request_id="synthetic-attached-ring",
                instruction="Attach a new ring to the center of the right box face.",
                step_path=synthetic["attached_ring"],
                metadata={"render_target_audit": True},
            ),
            _draft(
                "Construct a face-relative ring and join it to the box.",
                _step(
                    "attach_ring",
                    "construct_and_attach",
                    "Largest-x planar host face.",
                    _selector("face", "max_x", geometry_type="PLANE"),
                    ring_parameters,
                    "Resolve placement from the host face rather than world coordinates.",
                ),
                constraints=["Keep the ring opening unblocked."],
                success_criteria=["The ring and box form one valid solid."],
            ),
        )
    )
    cases.append(
        (
            "synthetic-remove-fillet",
            EditTask(
                request_id="synthetic-remove-fillet",
                instruction="Remove every 2 mm edge fillet from this box.",
                step_path=synthetic["remove_fillet"],
                metadata={"render_target_audit": True},
            ),
            _draft(
                "Remove one connected constant-radius fillet group.",
                _step(
                    "remove_fillet",
                    "remove_edge_finish",
                    "One cylindrical seed from the connected 2 mm fillet chain.",
                    _selector("face", "largest_area", geometry_type="CYLINDER"),
                    {
                        "finish_kind": "fillet",
                        "group_policy": "same_radius_chain",
                        "radius_tolerance_mm": 0.01,
                    },
                    "Expand one seed through adjacent equal-radius blend faces.",
                ),
                constraints=["Restore the six original support planes."],
                success_criteria=["The output is a valid six-face box."],
            ),
        )
    )
    chamfer_selector = {
        "kind": "face",
        "scope": "multiple",
        "count": 20,
        "rank_by": "smallest_area",
        "geometry_type": "PLANE",
    }
    cases.append(
        (
            "synthetic-remove-chamfer",
            EditTask(
                request_id="synthetic-remove-chamfer",
                instruction="Remove every 2 mm edge chamfer from this box.",
                step_path=synthetic["remove_chamfer"],
                metadata={"render_target_audit": True},
            ),
            _draft(
                "Remove an exact planar chamfer face group.",
                _step(
                    "remove_chamfer",
                    "remove_edge_finish",
                    "Twenty small planar chamfer faces, excluding six support faces.",
                    chamfer_selector,
                    {"finish_kind": "chamfer", "group_policy": "exact"},
                    "Planar chamfers require an exact group rather than radius expansion.",
                ),
                constraints=["Do not remove the six large support planes."],
                success_criteria=["The output is a valid six-face box."],
            ),
        )
    )
    cases.append(
        (
            "whistle-attached-rope-ring",
            EditTask(
                request_id="whistle-attached-rope-ring",
                instruction=ROPE_REQUEST,
                step_path=whistle_rope,
                metadata={
                    "batch": "B",
                    "render_target_audit": True,
                    "target_audit_width_px": 900,
                },
            ),
            _draft(
                "Attach a new hanging ring to the whistle's rear end face.",
                _step(
                    "attach_rope_ring",
                    "construct_and_attach",
                    "Rear planar end face of the larger whistle body.",
                    {
                        "kind": "face",
                        "scope": "single",
                        "geometry_type": "PLANE",
                        "center_near_xyz_mm": [0.0, 260.0, -380.0],
                        "center_tolerance_mm": 0.1,
                    },
                    actual_ring_parameters,
                    "Construct a new external ring instead of reusing an existing opening.",
                ),
                constraints=[
                    "Preserve the 40/20/30 mm request dimensions.",
                    "Preserve all whistle geometry outside the attachment overlap.",
                ],
                success_criteria=[
                    "One open ring is fused to the rear face of the whistle body."
                ],
                assumptions=[
                    "A declared 1 mm embed realizes robust attachment instead of "
                    "zero-volume mathematical tangency."
                ],
            ),
        )
    )
    cases.append(
        (
            "whistle-remove-legacy-finishes",
            EditTask(
                request_id="whistle-remove-legacy-finishes",
                instruction=REBUILD_REQUEST,
                step_path=whistle_rebuild,
                metadata={
                    "batch": "B",
                    "planner_markers": finish_markers,
                    "render_target_audit": True,
                    "target_audit_width_px": 900,
                },
            ),
            _draft(
                "Remove the complete source-only legacy edge-finish face group.",
                _step(
                    "remove_legacy_finishes",
                    "remove_edge_finish",
                    (
                        "All analyst-marked outer fillet, chamfer, and corner-blend "
                        "faces; preserve functional openings."
                    ),
                    {
                        "kind": "face",
                        "scope": "all",
                        "view_markers": finish_marker_ids,
                    },
                    {"finish_kind": "mixed", "group_policy": "exact"},
                    "Mixed finishes need one explicit auditable face group before healing.",
                ),
                constraints=[
                    "Preserve the central functional opening.",
                    "Preserve the circular mounting opening.",
                ],
                success_criteria=[
                    "Legacy outer finishes are removed and support faces heal to one solid."
                ],
            ),
        )
    )
    return cases


def _render_result(
    case_dir: Path,
    task: EditTask,
    result: HarnessResult,
) -> dict[str, Any]:
    if result.execution is None:
        return {}
    views = case_dir / "comparison_views"
    source_packet = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        views / "source",
        marker_mode="none",
        width=1000,
        height=1000,
    )
    candidate_task = EditTask(
        request_id=f"{task.request_id}:candidate",
        instruction=task.instruction,
        step_path=Path(result.execution.output_step_path),
    )
    candidate_packet = build_grounded_view_packet(
        candidate_task,
        canonical_camera_set(),
        views / "candidate",
        marker_mode="none",
        width=1000,
        height=1000,
    )
    _write_json(views / "source_packet.json", source_packet.model_dump(mode="json"))
    _write_json(
        views / "candidate_packet.json",
        candidate_packet.model_dump(mode="json"),
    )
    return {
        "source_views": [
            _portable_path(view.plain_path) for view in source_packet.views
        ],
        "candidate_views": [
            _portable_path(view.plain_path) for view in candidate_packet.views
        ],
    }


def run_experiment(data_root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Experiment output must be new: {output}")
    output.mkdir(parents=True)
    synthetic = _make_synthetic_sources(output)
    records: list[dict[str, Any]] = []
    for label, task, payload in _case_definitions(synthetic, data_root):
        case_dir = output / "runs" / label
        result = Harness(planner=FrozenPlanner(payload), execute=True).run(
            task,
            case_dir,
        )
        checks = (
            verify_execution_contract(result.plan, result.execution)
            if result.plan is not None and result.execution is not None
            else ()
        )
        _write_json(
            case_dir / "deterministic_checks.json",
            [check.model_dump(mode="json") for check in checks],
        )
        views = _render_result(case_dir, task, result)
        record = {
            "label": label,
            "instruction": task.instruction,
            "source_path": _portable_path(task.step_path),
            "status": result.status.value,
            "failure_stage": result.failure_stage,
            "all_deterministic_checks_passed": bool(checks)
            and all(check.passed for check in checks),
            "deterministic_check_count": len(checks),
            **views,
        }
        if result.plan is not None:
            record["compiled_target_count"] = len(result.plan.steps[0].target_handles)
        if result.execution is not None:
            step_result = result.execution.steps[0]
            record.update(
                {
                    "source_solids": result.execution.source_solids,
                    "output_solids": result.execution.output_solids,
                    "source_volume_mm3": result.execution.source_volume_mm3,
                    "output_volume_mm3": result.execution.output_volume_mm3,
                    "volume_delta_mm3": result.execution.volume_delta_mm3,
                    "applied_target_count": len(step_result.applied_target_handles),
                    "applied_parameters": step_result.applied_parameters,
                    "output_step_path": _portable_path(
                        result.execution.output_step_path
                    ),
                }
            )
        records.append(record)
    summary = {
        "experiment": "milestone12_semantic_operations_v1",
        "ground_truth_opened": False,
        "model_calls": 0,
        "case_count": len(records),
        "executed_count": sum(
            record["status"] == HarnessStatus.EXECUTED.value for record in records
        ),
        "all_checks_passed_count": sum(
            record["all_deterministic_checks_passed"] for record in records
        ),
        "cases": records,
    }
    _write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data" / "edit_192_external",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = run_experiment(args.data_root.resolve(), args.output.resolve())
    print(json.dumps(summary, indent=2, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
