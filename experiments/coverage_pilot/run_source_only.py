#!/usr/bin/env python3
"""Run the four-task typed-execution coverage extension without ground truth."""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cadquery as cq

from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from src.harnesses.neuralcad import (
    ClarificationRequired,
    EditPlan,
    EditTask,
    Harness,
    HarnessStatus,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import CheckIssue, SceneSnapshot
from src.harnesses.neuralcad.observer import _shape_records
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("data/edit_192_external")
DEFAULT_OUTPUT = Path("experiments/coverage_pilot/artifacts/run_v1")
STANDARD_VIEWS = (
    "toprightiso",
    "front",
    "back",
    "top",
    "bottom",
    "left",
    "right",
)

TASKS = (
    {
        "label": "platform-hole-pattern",
        "request_id": "3YH2WFSRM22W7DKT_1769773134.1453462",
        "instruction": (
            "Add bigger amount of cylindrical holes into the red platforms to "
            "decrease their weights. Amount of patterns can be chosen by editor."
        ),
        "source_brep_id": "3YH2WFSRM22W7DKT_1769773186.6917107",
        "difficulty": "easy",
        "structural_class": "assembly_parametric",
        "operation_tags": ("additive", "subtractive", "repeat_copy"),
    },
    {
        "label": "spanner-slot-depth",
        "request_id": "B7A2N74ZJBF9MZHU_1770166308.11235",
        "instruction": (
            "If this is a spanner, the main cutout is too deep which is weakening "
            'the tool. Make the cutout shallower by 10mm, but keep the "size" of '
            "the spanner the same - meaning the parallel surfaces remain 20mm "
            "apart."
        ),
        "source_brep_id": "B7A2N74ZJBF9MZHU_1770166417.8141372",
        "difficulty": "easy",
        "structural_class": "singlebody_parametric",
        "operation_tags": ("subtractive", "transform"),
    },
    {
        "label": "central-part-covers",
        "request_id": "F332D3FXML85WLR2_1770204696.542443",
        "instruction": (
            "Create two cover parts, that have matching outer shape to the outer "
            "contour of the central part, sit flush on its outer surface and its "
            "counterpart on the other side and have thickness of 0,254cm"
        ),
        "source_brep_id": "F332D3FXML85WLR2_1770204704.7150607",
        "difficulty": "medium",
        "structural_class": "assembly_nonparametric",
        "operation_tags": ("additive", "assembly_relation"),
    },
    {
        "label": "hook-lock",
        "request_id": "3YH2WFSRM22W7DKT_1769177116.6129558",
        "instruction": (
            "Design simple locking mechanism in the area of the hook to secure "
            "carried load."
        ),
        "source_brep_id": "3YH2WFSRM22W7DKT_1769177138.614976",
        "difficulty": "hard",
        "structural_class": "singlebody_nonparametric",
        "operation_tags": ("additive",),
    },
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def relative(path: Path) -> str:
    return str(path.absolute().relative_to(REPO_ROOT))


def source_step(task_record: dict[str, Any]) -> Path:
    return DATA_ROOT / "breps" / f"{task_record['source_brep_id']}.step"


def source_views(task_record: dict[str, Any]) -> dict[str, Path]:
    prefix = DATA_ROOT / "breps" / str(task_record["source_brep_id"])
    return {name: Path(f"{prefix}_{name}.jpg") for name in STANDARD_VIEWS}


def import_root(path: Path) -> cq.Shape:
    root = cq.importers.importStep(str(path)).val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(root).__name__}")
    return root


def face_normal(face: Any) -> tuple[float, float, float]:
    normal = face.normalAt()
    return (float(normal.x), float(normal.y), float(normal.z))


def parse_length_mm(instruction: str) -> float:
    match = re.search(
        r"([0-9]+(?:[.,][0-9]+)?)\s*(mm|cm)",
        instruction,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError(f"No length found in instruction: {instruction}")
    value = float(match.group(1).replace(",", "."))
    return value * 10.0 if match.group(2).casefold() == "cm" else value


def platform_plan(task: EditTask, snapshot: SceneSnapshot) -> EditPlan:
    solids = sorted(
        (feature for feature in snapshot.features if feature.kind == "solid"),
        key=lambda feature: -(feature.volume_mm3 or 0.0),
    )[:2]
    if len(solids) != 2:
        raise RuntimeError("Expected two platform solids")
    size = solids[0].bbox_size_xyz_mm
    axis_index = min(range(3), key=lambda index: size[index])
    axis_name = ("x", "y", "z")[axis_index]
    if any(feature.bbox_size_xyz_mm != size for feature in solids):
        raise RuntimeError("Platform targets do not share one bounding-box size")
    return EditPlan.model_validate(
        {
            "source_sha256": snapshot.source_sha256,
            "summary": "Cut a source-relative three-by-two hole grid in each plate.",
            "steps": [
                {
                    "step_id": "cut-platform-hole-grids",
                    "operation": "pattern",
                    "target_handles": [feature.handle for feature in solids],
                    "parameters": {
                        "pattern_kind": "through_hole_grid",
                        "radius_mm": 3.0,
                        "grid_shape": [3, 2],
                        "margin_fraction": [0.25, 0.28],
                        "axis_dimension": axis_name,
                        "overshoot_mm": 1.0,
                    },
                    "parameter_provenance": {
                        "pattern_kind": "explicit",
                        "radius_mm": "design_policy",
                        "grid_shape": "design_policy",
                        "margin_fraction": "design_policy",
                        "axis_dimension": "geometry_derived",
                        "overshoot_mm": "design_policy",
                    },
                    "note": (
                        "The request explicitly delegates pattern amount to the "
                        "editor; 3×2 and 3 mm are declared design-policy choices."
                    ),
                }
            ],
            "invariants": [
                "Cut both matching platform solids.",
                "Keep every platform connected and preserve all other solids.",
            ],
            "success_criteria": [
                "Each platform contains six cylindrical through-holes."
            ],
        }
    )


def spanner_geometry(
    task: EditTask,
) -> tuple[str, list[float], list[float], dict[str, float]]:
    root = import_root(task.step_path)
    root_box = root.BoundingBox()
    records = _shape_records("face", list(root.Faces()))
    inward_x_faces: list[tuple[str, cq.Shape, float]] = []
    for handle, data, face in records:
        if face.geomType() != "PLANE":
            continue
        normal = face_normal(face)
        center_x = float(data["center_xyz_mm"][0])
        box = face.BoundingBox()
        if (
            abs(normal[0]) > 0.999
            and normal[0] * center_x < 0.0
            and math.isclose(box.ylen, root_box.ylen, abs_tol=1e-5)
        ):
            inward_x_faces.append((handle, face, center_x))
    if len(inward_x_faces) != 2:
        raise RuntimeError(f"Expected two inward jaw faces, got {len(inward_x_faces)}")
    inward_x_faces.sort(key=lambda item: item[2])
    left, right = inward_x_faces
    gap = right[2] - left[2]
    if not math.isclose(gap, 20.0, abs_tol=1e-4):
        raise RuntimeError(f"Measured jaw gap is {gap:.6f} mm, expected 20 mm")

    side_box = left[1].BoundingBox()
    opening_sign = (
        -1.0
        if abs(side_box.zmin - root_box.zmin) < abs(side_box.zmax - root_box.zmax)
        else 1.0
    )
    closed_side = side_box.zmax if opening_sign < 0.0 else side_box.zmin
    terminal_candidates: list[tuple[float, str, cq.Shape]] = []
    for handle, _, face in records:
        if face.geomType() != "PLANE":
            continue
        normal = face_normal(face)
        box = face.BoundingBox()
        if (
            normal[2] * opening_sign > 0.999
            and math.isclose(box.ylen, root_box.ylen, abs_tol=1e-5)
            and box.xlen <= gap + 1e-4
        ):
            terminal_candidates.append(
                (abs(float(face.Center().z) - closed_side), handle, face)
            )
    if not terminal_candidates:
        raise RuntimeError("No terminal slot face found")
    _, target_handle, terminal = min(terminal_candidates, key=lambda item: item[0])
    reduction = parse_length_mm(task.instruction)
    back_coordinate = float(terminal.Center().z)
    moved_coordinate = back_coordinate + opening_sign * reduction
    minimum = [left[2], float(root_box.ymin), min(back_coordinate, moved_coordinate)]
    size = [gap, float(root_box.ylen), reduction]
    evidence = {
        "measured_jaw_gap_mm": round(gap, 6),
        "source_back_coordinate_mm": round(back_coordinate, 6),
        "opening_direction_z": opening_sign,
        "explicit_depth_reduction_mm": reduction,
    }
    return target_handle, minimum, size, evidence


def spanner_plan(task: EditTask, snapshot: SceneSnapshot) -> EditPlan:
    target, minimum, size, evidence = spanner_geometry(task)
    return EditPlan.model_validate(
        {
            "source_sha256": snapshot.source_sha256,
            "summary": "Fill the deepest 10 mm of the open-jaw slot.",
            "steps": [
                {
                    "step_id": "reduce-slot-depth",
                    "operation": "boolean_add",
                    "target_handles": [target],
                    "parameters": {
                        "primitive": "box",
                        "min_xyz_mm": minimum,
                        "size_xyz_mm": size,
                        "join_to_target": True,
                        "explicit_depth_reduction_mm": evidence[
                            "explicit_depth_reduction_mm"
                        ],
                    },
                    "parameter_provenance": {
                        "primitive": "design_policy",
                        "min_xyz_mm": "geometry_derived",
                        "size_xyz_mm": "geometry_derived",
                        "join_to_target": "design_policy",
                        "explicit_depth_reduction_mm": "explicit",
                    },
                    "note": json.dumps(evidence, sort_keys=True),
                }
            ],
            "invariants": [
                "Keep the two parallel jaw surfaces 20 mm apart.",
                "Preserve one connected spanner solid.",
            ],
            "success_criteria": [
                "The terminal surface of the main cutout moves 10 mm toward its opening."
            ],
        }
    )


def cover_target_handles(task: EditTask) -> tuple[str, str]:
    root = import_root(task.step_path)
    solid_records = _shape_records("solid", list(root.Solids()))
    central_handle, _, central = min(
        solid_records,
        key=lambda item: abs(
            math.log(item[2].BoundingBox().xlen / item[2].BoundingBox().zlen)
        ),
    )
    del central_handle
    central_box = central.BoundingBox()
    central_faces = list(central.Faces())
    candidates: list[tuple[float, str]] = []
    for handle, _, face in _shape_records("face", list(root.Faces())):
        if not any(item.wrapped.IsSame(face.wrapped) for item in central_faces):
            continue
        if face.geomType() != "PLANE":
            continue
        normal = face_normal(face)
        box = face.BoundingBox()
        if (
            abs(normal[1]) > 0.999
            and math.isclose(box.xlen, central_box.xlen, abs_tol=1e-4)
            and math.isclose(box.zlen, central_box.zlen, abs_tol=1e-4)
        ):
            candidates.append((float(face.Center().y), handle))
    if len(candidates) < 2:
        raise RuntimeError("Could not identify two opposite central-part outer faces")
    candidates.sort()
    return (candidates[0][1], candidates[-1][1])


def cover_plan(task: EditTask, snapshot: SceneSnapshot) -> EditPlan:
    handles = cover_target_handles(task)
    thickness = parse_length_mm(task.instruction)
    return EditPlan.model_validate(
        {
            "source_sha256": snapshot.source_sha256,
            "summary": "Extrude two separate covers from opposite outer contours.",
            "steps": [
                {
                    "step_id": "add-opposite-covers",
                    "operation": "boolean_add",
                    "target_handles": handles,
                    "parameters": {
                        "primitive": "face_cover",
                        "thickness_mm": thickness,
                        "outer_wire_only": True,
                        "separate_from_source": True,
                    },
                    "parameter_provenance": {
                        "primitive": "geometry_derived",
                        "thickness_mm": "explicit",
                        "outer_wire_only": "explicit",
                        "separate_from_source": "explicit",
                    },
                    "note": (
                        "The outer wires come from the two source faces; no human "
                        "edit geometry is consulted."
                    ),
                }
            ],
            "invariants": [
                "Keep both covers separate from the source assembly.",
                "Use the complete outer contour and do not inherit the rim opening.",
            ],
            "success_criteria": [
                "Two valid 2.54 mm covers sit flush on opposite outer faces."
            ],
        }
    )


def hook_review_handle(snapshot: SceneSnapshot) -> str:
    cylinders = [
        feature
        for feature in snapshot.features
        if feature.kind == "face"
        and feature.geometry_type == "CYLINDER"
        and feature.center_xyz_mm[0] > 0.0
    ]
    if not cylinders:
        raise RuntimeError("No hook-region cylinder found")
    return max(cylinders, key=lambda feature: feature.area_mm2 or 0.0).handle


class CoveragePilotPlanner:
    """Deterministic source-only probe with explicit parameter provenance."""

    metadata = PlannerMetadata(model="deterministic-coverage-pilot-v1")

    def __init__(self, label: str) -> None:
        self.label = label
        self.name = f"coverage-pilot-{label}"

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> EditPlan:
        if feedback:
            raise RuntimeError("Frozen coverage plans do not mutate after failure")
        if self.label == "platform-hole-pattern":
            return platform_plan(task, snapshot)
        if self.label == "spanner-slot-depth":
            return spanner_plan(task, snapshot)
        if self.label == "central-part-covers":
            return cover_plan(task, snapshot)
        if self.label == "hook-lock":
            raise ClarificationRequired(
                (
                    "Should the lock be a hinged gate, a sliding pin, or a fixed closure?",
                    "What load direction, clearance, and release behavior must it support?",
                ),
                unresolved_parameters=(
                    "mechanism_type",
                    "attachment_or_hinge",
                    "load_direction",
                    "clearance",
                    "release_behavior",
                ),
            )
        raise ValueError(f"Unsupported coverage task {self.label!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {args.output_dir}")

    outputs: list[dict[str, Any]] = []
    for task_record in TASKS:
        label = str(task_record["label"])
        task = EditTask(
            request_id=str(task_record["request_id"]),
            instruction=str(task_record["instruction"]),
            step_path=source_step(task_record),
            source_views=source_views(task_record),
            metadata={
                "difficulty": str(task_record["difficulty"]),
                "structural_class": str(task_record["structural_class"]),
            },
        )
        trace_dir = args.output_dir / "source_only" / label
        result = Harness(
            planner=CoveragePilotPlanner(label),
            max_attempts=1,
            execute=True,
        ).run(task, trace_dir)
        expected = (
            HarnessStatus.CLARIFICATION_REQUIRED
            if label == "hook-lock"
            else HarnessStatus.EXECUTED
        )
        if result.status != expected:
            raise RuntimeError(
                f"{label} ended as {result.status.value}, expected {expected.value}: "
                f"{result.error}"
            )

        review_handles = (
            [handle for step in result.plan.steps for handle in step.target_handles]
            if result.plan is not None
            else [hook_review_handle(result.snapshot)]
            if result.snapshot is not None
            else []
        )
        source_packet = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            args.output_dir / "views" / label / "source",
            marker_mode="handles",
            candidate_handles=review_handles,
            width=1024,
            height=1024,
        )
        source_packet_path = args.output_dir / "packets" / f"{label}-source.json"
        write_json(source_packet_path, source_packet.model_dump(mode="json"))
        source_sheet = args.output_dir / "contact_sheets" / f"{label}-source.png"
        make_contact_sheet(
            source_packet,
            source_sheet,
            grounded=True,
            task_label=f"{label} · source targets",
        )

        candidate_record: dict[str, Any] | None = None
        if result.execution is not None:
            candidate_step = Path(result.execution.output_step_path)
            candidate_task = EditTask(
                request_id=f"{task.request_id}-coverage-candidate",
                instruction=task.instruction,
                step_path=candidate_step,
            )
            candidate_packet = build_grounded_view_packet(
                candidate_task,
                canonical_camera_set(),
                args.output_dir / "views" / label / "candidate",
                marker_mode="none",
                width=1024,
                height=1024,
            )
            candidate_packet_path = (
                args.output_dir / "packets" / f"{label}-candidate.json"
            )
            write_json(
                candidate_packet_path,
                candidate_packet.model_dump(mode="json"),
            )
            candidate_sheet = (
                args.output_dir / "contact_sheets" / f"{label}-candidate.png"
            )
            make_contact_sheet(
                candidate_packet,
                candidate_sheet,
                grounded=False,
                task_label=f"{label} · typed candidate",
            )
            candidate_record = {
                "candidate_step": relative(candidate_step),
                "candidate_step_sha256": result.execution.output_step_sha256,
                "candidate_stl": relative(Path(result.execution.output_stl_path)),
                "candidate_packet": relative(candidate_packet_path),
                "candidate_contact_sheet": relative(candidate_sheet),
                "execution": result.execution.model_dump(mode="json"),
            }

        outputs.append(
            {
                "request_id": task.request_id,
                "label": label,
                "instruction": task.instruction,
                "difficulty": task_record["difficulty"],
                "structural_class": task_record["structural_class"],
                "operation_tags": task_record["operation_tags"],
                "status": result.status.value,
                "source_step": relative(task.step_path),
                "source_step_sha256": file_sha256(task.step_path),
                "trace_dir": relative(trace_dir),
                "result_path": relative(trace_dir / "result.json"),
                "source_packet": relative(source_packet_path),
                "source_contact_sheet": relative(source_sheet),
                "review_handles": review_handles,
                "plan": result.plan.model_dump(mode="json")
                if result.plan is not None
                else None,
                "clarification_questions": result.clarification_questions,
                "unresolved_parameters": result.unresolved_parameters,
                **(candidate_record or {}),
            }
        )

    manifest_path = args.output_dir / "source_only_manifest.json"
    write_json(
        manifest_path,
        {
            "experiment": "typed execution coverage pilot v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "ground_truth_read_during_generation": False,
            "oracle_read_during_generation": False,
            "candidate_policy_frozen_before_posthoc": True,
            "tasks": outputs,
        },
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
