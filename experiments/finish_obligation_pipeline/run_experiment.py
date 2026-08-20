"""Run the complete whistle finish-obligation pipeline without reading GT."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cadquery as cq

from experiments.semantic_operations.run_experiment import (
    REBUILD_REQUEST,
    _finish_markers,
)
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
from src.harnesses.neuralcad.edge_semantics import resolve_line_edge_semantics
from src.harnesses.neuralcad.finish_anchor_completion import (
    find_exterior_cylindrical_finish_anchors,
)
from src.harnesses.neuralcad.observer import _shape_records, inspect_step
from src.harnesses.neuralcad.semantic_operations import _surface_radius
from src.harnesses.neuralcad.trace import file_sha256

REPOSITORY = Path(__file__).resolve().parents[2]
DATA_ROOT = REPOSITORY / "data" / "edit_192_external"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "milestone12d_finish_obligation_pipeline_v6"
)
REQUEST_ID = "F332D3FXML85WLR2_1770208398.300075"
SOURCE_NAME = "F332D3FXML85WLR2_1770208405.1848786.step"
RETIRED_M12C = (
    REPOSITORY
    / "experiments/finish_safety/artifacts/milestone12c_finish_transition_v1"
    / "runs/whistle-transition-reconstruction/candidate.step"
)


class FrozenPlanner:
    """Return one analyst-authored plan without a model call."""

    name = "milestone12d-frozen-planner"
    metadata = PlannerMetadata(model="deterministic-milestone12d")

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


def _one_marker(marker: str) -> dict[str, Any]:
    return {
        "kind": "face",
        "scope": "single",
        "view_markers": [marker],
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


def _draft(
    summary: str,
    steps: list[dict[str, Any]],
    *,
    constraints: list[str],
    success: list[str],
) -> dict[str, Any]:
    return {
        "task_summary": summary,
        "steps": steps,
        "constraints": constraints,
        "success_criteria": success,
        "assumptions": [],
        "uncertainties": [],
    }


def _run(
    source: Path,
    output: Path,
    label: str,
    payload: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
) -> HarnessResult:
    task = EditTask(
        request_id=f"{REQUEST_ID}:{label}",
        instruction=REBUILD_REQUEST,
        step_path=source,
        metadata=metadata or {},
    )
    return Harness(planner=FrozenPlanner(payload), execute=True).run(task, output)


def _record(result: HarnessResult) -> dict[str, Any]:
    checks = (
        verify_execution_contract(result.plan, result.execution)
        if result.plan is not None and result.execution is not None
        else ()
    )
    record: dict[str, Any] = {
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "artifact_dir": _portable(result.artifact_dir),
        "checks": [item.model_dump(mode="json") for item in checks],
        "all_checks_passed": bool(checks) and all(item.passed for item in checks),
    }
    if result.plan is not None:
        record["compiled_steps"] = [
            {
                "step_id": item.step_id,
                "compiled_target_count": len(item.target_handles),
                "deferred_to_runtime": bool(
                    item.target_selector and item.target_selector.defer_to_runtime
                ),
            }
            for item in result.plan.steps
        ]
    if result.execution is not None:
        record.update(
            {
                "output_step_path": _portable(result.execution.output_step_path),
                "output_step_sha256": result.execution.output_step_sha256,
                "output_volume_mm3": result.execution.output_volume_mm3,
                "volume_delta_mm3": result.execution.volume_delta_mm3,
                "complete": result.execution.complete,
                "executed_steps": [
                    item.model_dump(mode="json") for item in result.execution.steps
                ],
            }
        )
    failure = Path(result.artifact_dir) / "execution_failure.json"
    if failure.is_file():
        record["execution_failure"] = json.loads(failure.read_text(encoding="utf-8"))
    return record


def _require_output(result: HarnessResult, label: str) -> Path:
    if result.status != HarnessStatus.EXECUTED or result.execution is None:
        raise RuntimeError(f"{label} failed: {result.error}")
    if not result.execution.complete:
        raise RuntimeError(f"{label} published an incomplete candidate")
    return Path(result.execution.output_step_path)


def _finish_relation_metadata(source: Path) -> tuple[dict[str, Any], list[str]]:
    markers, finish_marker_ids = _finish_markers(source)
    snapshot = inspect_step(
        EditTask(
            request_id=f"{REQUEST_ID}:finish-relations",
            instruction=REBUILD_REQUEST,
            step_path=source,
        )
    )
    by_number = {
        int(feature.handle.split(":")[1]): feature
        for feature in snapshot.features
        if feature.kind == "face"
    }
    for marker_id, face_number in (("S01", 21), ("S02", 2)):
        feature = by_number[face_number]
        markers.append(
            {
                "marker_id": marker_id,
                "handle": feature.handle,
                "kind": "face",
                "geometry_type": feature.geometry_type,
                "center_xyz_mm": list(feature.center_xyz_mm),
                "area_mm2": feature.area_mm2,
                "selection_provenance": (
                    "analyst_relation_selected_after_human_failure_diagnosis"
                ),
            }
        )
    return {"planner_markers": markers}, finish_marker_ids


def build_level_relation_metadata(
    source: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    snapshot = inspect_step(
        EditTask(
            request_id=f"{REQUEST_ID}:level-inventory",
            instruction=REBUILD_REQUEST,
            step_path=source,
        )
    )
    horizontal = [
        feature
        for feature in snapshot.features
        if feature.kind == "face"
        and feature.geometry_type == "PLANE"
        and feature.direction_xyz is not None
        and abs(feature.direction_xyz[2]) >= 1.0 - 1e-6
    ]
    minimum_z = min(feature.center_xyz_mm[2] for feature in horizontal)
    targets = [
        feature
        for feature in horizontal
        if math.isclose(feature.center_xyz_mm[2], minimum_z, rel_tol=0.0, abs_tol=1e-4)
    ]
    target = max(targets, key=lambda feature: float(feature.area_mm2 or 0.0))
    root = cq.importers.importStep(str(source)).val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected shape from {source}")
    face_by_handle = {
        handle: face for handle, _, face in _shape_records("face", list(root.Faces()))
    }
    target_face = face_by_handle[target.handle]
    related_higher = [
        feature
        for feature in horizontal
        if feature.center_xyz_mm[2] > minimum_z + 1e-4
        and set(feature.owner_solid_handles).intersection(target.owner_solid_handles)
        and _horizontal_projections_touch_or_overlap(
            target_face,
            face_by_handle[feature.handle],
        )
    ]
    higher_levels = sorted(
        {round(feature.center_xyz_mm[2], 6) for feature in related_higher}
    )
    if not higher_levels:
        raise RuntimeError("No adjacent higher horizontal reference face was found")
    reference_z = higher_levels[0]
    references = [
        feature
        for feature in related_higher
        if math.isclose(
            feature.center_xyz_mm[2], reference_z, rel_tol=0.0, abs_tol=1e-4
        )
    ]
    reference = max(references, key=lambda feature: float(feature.area_mm2 or 0.0))
    markers = [
        {"marker_id": "L01", "handle": target.handle},
        {"marker_id": "L02", "handle": reference.handle},
    ]
    evidence = {
        "rule": (
            "lowest large horizontal face -> nearest same-owner higher horizontal "
            "face whose bounded projection touches or overlaps the target"
        ),
        "target_handle": target.handle,
        "target_center_xyz_mm": list(target.center_xyz_mm),
        "target_area_mm2": target.area_mm2,
        "reference_handle": reference.handle,
        "reference_center_xyz_mm": list(reference.center_xyz_mm),
        "reference_area_mm2": reference.area_mm2,
        "distance_mm": round(reference_z - minimum_z, 6),
    }
    return {"planner_markers": markers}, evidence


def _horizontal_projections_touch_or_overlap(
    left: cq.Shape,
    right: cq.Shape,
    *,
    tolerance_mm: float = 1e-4,
) -> bool:
    """Reject spatially remote coplanar-level distractors before Z ranking."""

    left_box = left.BoundingBox()
    right_box = right.BoundingBox()
    x_gap, x_overlap = _interval_gap_overlap(
        float(left_box.xmin),
        float(left_box.xmax),
        float(right_box.xmin),
        float(right_box.xmax),
    )
    y_gap, y_overlap = _interval_gap_overlap(
        float(left_box.ymin),
        float(left_box.ymax),
        float(right_box.ymin),
        float(right_box.ymax),
    )
    return (
        x_gap <= tolerance_mm
        and y_gap <= tolerance_mm
        and (x_overlap > tolerance_mm or y_overlap > tolerance_mm)
    )


def _interval_gap_overlap(
    left_min: float,
    left_max: float,
    right_min: float,
    right_max: float,
) -> tuple[float, float]:
    gap = max(left_min - right_max, right_min - left_max, 0.0)
    overlap = max(0.0, min(left_max, right_max) - max(left_min, right_min))
    return gap, overlap


def _render(label: str, source: Path, output: Path) -> dict[str, Any]:
    packet = build_grounded_view_packet(
        EditTask(
            request_id=f"{REQUEST_ID}:{label}:views",
            instruction=REBUILD_REQUEST,
            step_path=source,
        ),
        canonical_camera_set(),
        output,
        marker_mode="none",
        width=1100,
        height=1100,
    )
    _write_json(output / "packet.json", packet.model_dump(mode="json"))
    return {
        "label": label,
        "step_path": _portable(source),
        "plain_views": [_portable(view.plain_path) for view in packet.views],
    }


def _shape_facts(path: Path) -> dict[str, Any]:
    shape = cq.importers.importStep(str(path)).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError(f"Expected shape from {path}")
    box = shape.BoundingBox()
    radius_surfaces = Counter()
    for face in shape.Faces():
        radius = _surface_radius(face)
        if radius is not None:
            radius_surfaces[(face.geomType(), round(radius, 4))] += 1
    exterior_lines = resolve_line_edge_semantics(shape, exterior_only=True)
    corner_counts = Counter(item.corner_kind for item in exterior_lines)
    return {
        "valid": shape.isValid(),
        "solids": len(shape.Solids()),
        "faces": len(shape.Faces()),
        "edges": len(shape.Edges()),
        "volume_mm3": round(float(shape.Volume()), 6),
        "bbox_min_xyz_mm": [round(box.xmin, 6), round(box.ymin, 6), round(box.zmin, 6)],
        "bbox_max_xyz_mm": [round(box.xmax, 6), round(box.ymax, 6), round(box.zmax, 6)],
        "radius_surfaces": [
            {"geometry": geometry, "radius_mm": radius, "count": count}
            for (geometry, radius), count in sorted(radius_surfaces.items())
        ],
        "exterior_planar_line_corner_counts": dict(sorted(corner_counts.items())),
    }


def _radius_count(facts: dict[str, Any], radius: float) -> int:
    return sum(
        item["count"]
        for item in facts["radius_surfaces"]
        if math.isclose(item["radius_mm"], radius, rel_tol=0.0, abs_tol=1e-3)
    )


def _compiled_relation_target_handles(result: HarnessResult) -> tuple[str, ...]:
    if result.plan is None or not result.plan.steps:
        return ()
    raw_relations = result.plan.steps[0].parameters.get("reference_rail_relations")
    if not isinstance(raw_relations, list):
        return ()
    handles: list[str] = []
    for relation in raw_relations:
        if not isinstance(relation, dict):
            continue
        handle = relation.get("target_face_handle")
        if isinstance(handle, str):
            handles.append(handle)
    return tuple(handles)


def run_experiment(data_root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Experiment output must be new: {output}")
    output.mkdir(parents=True)
    source = data_root / "breps" / SOURCE_NAME
    if not source.is_file():
        raise FileNotFoundError(source)

    finish_metadata, finish_marker_ids = _finish_relation_metadata(source)
    remove_payload = _draft(
        "Remove every marked legacy finish using explicit support-rail relations.",
        [
            _step(
                "remove-legacy-finishes",
                "remove_edge_finish",
                "The 19 reviewed legacy fillet/chamfer faces.",
                {
                    "kind": "face",
                    "scope": "all",
                    "view_markers": finish_marker_ids,
                },
                {
                    "finish_kind": "mixed",
                    "group_policy": "exact",
                    "source_completion_mode": "exterior_cylindrical_finish_anchors",
                    "reference_rail_relations": [
                        {
                            "target_face_selector": _one_marker("F10"),
                            "reference_support_selector": _one_marker("S01"),
                        },
                        {
                            "target_face_selector": _one_marker("F14"),
                            "reference_support_selector": _one_marker("S02"),
                        },
                    ],
                },
                "Opposite-support finishes need a declared rail; audited exterior corner finishes may be auto-completed from the source inventory.",
            )
        ],
        constraints=[
            "Preserve every surviving support plane.",
            "Preserve functional openings.",
        ],
        success=[
            "All reviewed targets and any audited exterior cylindrical finish anchors disappear without an arbitrary chord."
        ],
    )
    remove_result = _run(
        source,
        output / "runs/remove-legacy-finishes",
        "remove-legacy-finishes",
        remove_payload,
        metadata=finish_metadata,
    )
    sharp = _require_output(remove_result, "legacy-finish removal")

    level_metadata, level_grounding = build_level_relation_metadata(sharp)
    level_payload = _draft(
        "Level the protruding underside with its nearest adjacent horizontal level.",
        [
            _step(
                "level-protruding-side",
                "level_region_to_reference",
                "The lowest large horizontal face and nearest higher support level.",
                _one_marker("L01"),
                {"reference_face_selector": _one_marker("L02")},
                "Derive the reference plane from the selected adjacent face.",
            )
        ],
        constraints=["Bound the change to the selected face sweep."],
        success=["The protruding face reaches the adjacent reference plane."],
    )
    level_result = _run(
        sharp,
        output / "runs/level-protruding-side",
        "level-protruding-side",
        level_payload,
        metadata=level_metadata,
    )
    leveled = _require_output(level_result, "side levelling")

    r20_selector = {
        "kind": "edge",
        "scope": "all",
        "geometry_type": "LINE",
        "axis_dimension": "z",
        "corner_kind": "concave",
        "exterior_only": True,
        "shared_support_rank_by": "largest_area",
        "defer_to_runtime": True,
    }
    r20_payload = _draft(
        "Apply exact R20 to the unique exterior shoulder pair at the narrow/head junction.",
        [
            _step(
                "round-junction-r20",
                "fillet_edges",
                "The exterior concave axial pair sharing the largest canonical support plane.",
                r20_selector,
                {"radius_mm": 20.0, "execution_policy": "exact"},
                "Resolve created sharp edges only after levelling and STEP reimport.",
            )
        ],
        constraints=["Use exactly 20 mm; do not repair the radius or omit an edge."],
        success=["Both shoulder edges execute atomically at R20."],
    )
    r20_result = _run(
        leveled,
        output / "runs/r20-junction",
        "r20-junction",
        r20_payload,
    )
    r20 = _require_output(r20_result, "R20 shoulder pair")

    convex_selector = {
        "kind": "edge",
        "scope": "all",
        "geometry_type": "LINE",
        "corner_kind": "convex",
        "exterior_only": True,
        "defer_to_runtime": True,
    }
    naive_payload = _draft(
        "Naive control: apply R5 to every ordinary exterior convex edge in one feature.",
        [
            _step(
                "naive-r5",
                "fillet_edges",
                "Every exterior convex planar-planar line edge.",
                convex_selector,
                {"radius_mm": 5.0, "execution_policy": "exact"},
                "Measure whether a single all-edge kernel operation is feasible.",
            )
        ],
        constraints=["Use exactly 5 mm and require every target."],
        success=["One atomic exact R5 feature succeeds."],
    )
    naive_result = _run(
        r20,
        output / "runs/naive-r5-control",
        "naive-r5-control",
        naive_payload,
    )
    if naive_result.status != HarnessStatus.FAILED:
        raise RuntimeError("The frozen naive-R5 control unexpectedly changed outcome")

    concave_bridge_selector = {
        "kind": "edge",
        "scope": "all",
        "geometry_type": "LINE",
        "axis_dimension": "z",
        "corner_kind": "concave",
        "exterior_only": True,
        "defer_to_runtime": True,
    }
    staged_payload = _draft(
        "Apply every remaining R5 in topology-safe compound-junction order.",
        [
            _step(
                "round-bridge-r5",
                "fillet_edges",
                "The one remaining exterior concave bridge edge.",
                concave_bridge_selector,
                {"radius_mm": 5.0, "execution_policy": "exact"},
                "Resolve the compound bridge before its incident convex edges.",
            ),
            _step(
                "round-other-edges-r5",
                "fillet_edges",
                "Every exterior convex line after bridge rounding and reobservation.",
                convex_selector,
                {
                    "radius_mm": 5.0,
                    "execution_policy": "exact_topology_complete",
                    "completion_postcondition": "no_exterior_sharp_planar_edges",
                },
                (
                    "Reimport, reobserve, then resolve every remaining ordinary "
                    "finish directly or through a verified adjacent-blend topology change."
                ),
            ),
        ],
        constraints=[
            "Use exactly 5 mm in both stages.",
            "Every resolved target must be direct or proven topology-resolved.",
        ],
        success=[
            "The bridge stage and the reobserved convex-edge stage both complete."
        ],
    )
    staged_result = _run(
        r20,
        output / "runs/staged-r5",
        "staged-r5",
        staged_payload,
    )
    final = _require_output(staged_result, "staged R5")

    facts = {
        "source": _shape_facts(source),
        "retired_m12c": _shape_facts(RETIRED_M12C),
        "sharp": _shape_facts(sharp),
        "levelled": _shape_facts(leveled),
        "r20": _shape_facts(r20),
        "final": _shape_facts(final),
    }
    relation_target_handles = _compiled_relation_target_handles(remove_result)
    source_shape = cq.importers.importStep(str(source)).val()
    sharp_shape = cq.importers.importStep(str(sharp)).val()
    assert isinstance(source_shape, cq.Shape)
    assert isinstance(sharp_shape, cq.Shape)
    source_anchor_inventory = find_exterior_cylindrical_finish_anchors(
        source_shape,
        relation_target_handles=relation_target_handles,
    )
    sharp_anchor_inventory = find_exterior_cylindrical_finish_anchors(sharp_shape)
    remove_applied = (
        remove_result.execution.steps[0].applied_parameters
        if remove_result.execution is not None
        else {}
    )
    raw_reviewed_seed_handles = remove_applied.get("seed_face_handles")
    reviewed_seed_handles = (
        [handle for handle in raw_reviewed_seed_handles if isinstance(handle, str)]
        if isinstance(raw_reviewed_seed_handles, list)
        else []
    )
    expected_completion_additions = sorted(
        set(anchor.handle for anchor in source_anchor_inventory)
        - set(reviewed_seed_handles)
    )
    r20_runtime_targets = (
        len(r20_result.execution.steps[0].applied_target_handles)
        if r20_result.execution is not None
        else 0
    )
    staged_bridge_targets = (
        len(staged_result.execution.steps[0].applied_target_handles)
        if staged_result.execution is not None
        else 0
    )
    staged_convex_targets = (
        len(staged_result.execution.steps[1].target_handles)
        if staged_result.execution is not None
        else 0
    )
    staged_convex_direct = (
        len(staged_result.execution.steps[1].applied_target_handles)
        if staged_result.execution is not None
        else 0
    )
    staged_convex_induced = (
        len(staged_result.execution.steps[1].induced_resolved_target_handles)
        if staged_result.execution is not None
        else 0
    )
    final_facts = facts["final"]
    remaining_exterior_sharp_edges = sum(
        final_facts["exterior_planar_line_corner_counts"].get(kind, 0)
        for kind in ("convex", "concave")
    )
    level_execution = level_result.execution
    level_applied = (
        level_execution.steps[0].applied_parameters
        if level_execution is not None
        else {}
    )
    level_checks = (
        verify_execution_contract(level_result.plan, level_execution)
        if level_result.plan is not None and level_execution is not None
        else ()
    )
    level_sweep = level_applied.get("sweep_distance_mm")
    grounded_distance = level_grounding.get("distance_mm")
    level_relation_complete = (
        level_result.status == HarnessStatus.EXECUTED
        and level_execution is not None
        and level_execution.complete
        and bool(level_checks)
        and all(check.passed for check in level_checks)
        and level_applied.get("source_relation_verified") is True
        and level_applied.get("current_reference_face_verified") is True
        and level_applied.get("reference_region_anchored") is True
        and level_applied.get("target_footprint_reaches_reference") is True
        and level_applied.get("old_target_region_absent") is True
        and level_applied.get("locality_bounded") is True
        and level_applied.get("non_host_collision_free") is True
        and isinstance(level_sweep, (int, float))
        and not isinstance(level_sweep, bool)
        and isinstance(grounded_distance, (int, float))
        and not isinstance(grounded_distance, bool)
        and math.isclose(
            abs(float(level_sweep)),
            float(grounded_distance),
            rel_tol=0.0,
            abs_tol=1e-6,
        )
    )
    obligations = [
        {
            "id": "O1",
            "requirement": "Level the protruding side with the adjacent surface.",
            "passed": level_relation_complete,
            "evidence": {
                "grounding": level_grounding,
                "reference_plane": level_applied.get("reference_plane"),
                "sweep_distance_mm": level_sweep,
                "source_relation_verified": level_applied.get(
                    "source_relation_verified"
                ),
                "reference_region_anchored": level_applied.get(
                    "reference_region_anchored"
                ),
                "target_footprint_reaches_reference": level_applied.get(
                    "target_footprint_reaches_reference"
                ),
                "old_target_region_absent": level_applied.get(
                    "old_target_region_absent"
                ),
                "all_level_contract_checks_passed": bool(level_checks)
                and all(check.passed for check in level_checks),
            },
        },
        {
            "id": "O2",
            "requirement": "Delete all legacy chamfers and radii.",
            "passed": len(sharp_anchor_inventory) == 0
            and remove_applied.get("completion_added_face_handles")
            == expected_completion_additions
            and remove_applied.get("completion_added_face_count")
            == len(expected_completion_additions)
            and remove_applied.get("removed_face_count")
            == len(reviewed_seed_handles) + len(expected_completion_additions),
            "evidence": {
                "reviewed_seed_face_count": len(reviewed_seed_handles),
                "reviewed_seed_face_handles": reviewed_seed_handles,
                "completion_added_face_count": remove_applied.get(
                    "completion_added_face_count"
                ),
                "completion_added_face_handles": remove_applied.get(
                    "completion_added_face_handles"
                ),
                "removed_target_count": remove_applied.get("removed_face_count"),
                "expected_completion_additions": expected_completion_additions,
                "source_exterior_cylindrical_anchor_count": len(
                    source_anchor_inventory
                ),
                "sharp_exterior_cylindrical_anchor_count": len(sharp_anchor_inventory),
                "R10_after_sharp": _radius_count(facts["sharp"], 10.0),
                "R14_1421_after_sharp": _radius_count(facts["sharp"], 14.1421),
            },
        },
        {
            "id": "O3",
            "requirement": "Apply R20 at the narrow/head junction.",
            "passed": _radius_count(final_facts, 20.0) == 2,
            "evidence": {
                "runtime_target_edges": r20_runtime_targets,
                "R20_surfaces": _radius_count(final_facts, 20.0),
            },
        },
        {
            "id": "O4",
            "requirement": "Apply R5 to every other eligible exterior edge.",
            "passed": (
                staged_result.execution is not None
                and staged_result.execution.complete
                and all(
                    item.applied_parameters.get("excluded_edge_count") == 0
                    for item in staged_result.execution.steps
                )
                and staged_convex_direct + staged_convex_induced
                == staged_convex_targets
                and staged_result.execution.steps[1].applied_parameters.get(
                    "topology_completion_verified"
                )
                is True
                and not any(
                    final_facts["exterior_planar_line_corner_counts"].get(kind, 0)
                    for kind in ("convex", "concave")
                )
            ),
            "evidence": {
                "bridge_edges_R5": staged_bridge_targets,
                "reobserved_convex_target_count": staged_convex_targets,
                "direct_convex_R5_count": staged_convex_direct,
                "induced_resolved_convex_target_count": staged_convex_induced,
                "R5_surfaces": _radius_count(final_facts, 5.0),
                "remaining_eligible_sharp_edges": remaining_exterior_sharp_edges,
            },
        },
    ]
    views = {
        "source": _render("source", source, output / "views/source"),
        "retired_m12c": _render(
            "retired-m12c", RETIRED_M12C, output / "views/retired-m12c"
        ),
        "sharp": _render("sharp", sharp, output / "views/sharp"),
        "levelled": _render("levelled", leveled, output / "views/levelled"),
        "r20": _render("r20", r20, output / "views/r20"),
        "final": _render("final", final, output / "views/final"),
    }
    summary = {
        "experiment": "milestone12d_finish_obligation_pipeline_v6",
        "request_id": REQUEST_ID,
        "instruction": REBUILD_REQUEST,
        "source_path": _portable(source),
        "source_sha256": file_sha256(source),
        "model_calls": 0,
        "ground_truth_read_by_run_script": False,
        "policy_devised_after_human_reference_diagnosis": True,
        "fair_holdout_evaluation": False,
        "stages": {
            "remove": _record(remove_result),
            "level": _record(level_result),
            "r20": _record(r20_result),
            "naive_r5_control": _record(naive_result),
            "staged_r5": _record(staged_result),
        },
        "level_grounding": level_grounding,
        "facts": facts,
        "obligations": obligations,
        "source_only_request_complete": all(item["passed"] for item in obligations),
        "views": views,
        "frozen_candidate": {
            "step_path": _portable(final),
            "sha256": file_sha256(final),
        },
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
