#!/usr/bin/env python3
"""Render a source-only visual gallery of representative catalog operations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("experiments/operation_breadth/artifacts/catalog_gallery_v1")


class GalleryPlanner:
    name = "deterministic-catalog-gallery"
    metadata = PlannerMetadata(model="deterministic-catalog-gallery-v1")

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self._steps = steps

    def propose(self, task, snapshot, feedback):
        del snapshot
        if feedback:
            raise RuntimeError("Gallery plans do not use repair")
        return {
            "task_summary": task.instruction,
            "steps": self._steps,
            "constraints": ["Preserve all geometry not named by the request."],
            "success_criteria": ["Return freshly imported valid geometry."],
            "assumptions": [],
            "uncertainties": [],
        }


def _selector(kind: str, rank_by: str, **extra: Any) -> dict[str, Any]:
    return {"kind": kind, "scope": "single", "rank_by": rank_by, **extra}


def _step(
    step_id: str,
    operation: str,
    parameters: dict[str, Any],
    selector: dict[str, Any] | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "step_id": step_id,
        "operation": operation,
        "target_description": "The feature named in the synthetic request.",
        "parameters": parameters,
        "rationale": "Exercise a public typed operation with visible geometry.",
    }
    if selector is not None:
        value["target_selector"] = selector
    return value


def _cases() -> list[dict[str, Any]]:
    solid = _selector("solid", "largest_volume")
    top_face = _selector("face", "max_z", geometry_type="PLANE")
    return [
        {
            "label": "chamfer-one-edge",
            "request": "Add a 1 mm chamfer to the longest straight edge.",
            "source": cq.Workplane("XY").box(20, 16, 10),
            "steps": [
                _step(
                    "chamfer",
                    "chamfer_edges",
                    {"distance_mm": 1.0},
                    _selector("edge", "longest", geometry_type="LINE"),
                )
            ],
        },
        {
            "label": "rounded-opening",
            "request": (
                "Cut a 10 mm by 6 mm rounded rectangular opening, 4 mm deep, "
                "with a 1.5 mm corner radius into the top face."
            ),
            "source": cq.Workplane("XY").box(24, 18, 10),
            "steps": [
                _step(
                    "opening",
                    "extrude_profile",
                    {
                        "profile_kind": "rounded_rectangle",
                        "mode": "cut",
                        "depth_mm": 4.0,
                        "width_mm": 10.0,
                        "height_mm": 6.0,
                        "corner_radius_mm": 1.5,
                    },
                    top_face,
                )
            ],
        },
        {
            "label": "face-extension",
            "request": "Extend the top planar face outward by exactly 4 mm.",
            "source": cq.Workplane("XY").box(18, 14, 10),
            "steps": [
                _step(
                    "extend",
                    "offset_face",
                    {"distance_mm": 4.0},
                    top_face,
                )
            ],
        },
        {
            "label": "boolean-boss",
            "request": "Fuse a 6 mm cylindrical boss onto the right side of the block.",
            "source": cq.Workplane("XY").box(18, 14, 10),
            "steps": [
                _step(
                    "boss",
                    "boolean_add",
                    {
                        "tool": {
                            "kind": "cylinder",
                            "radius_mm": 3.0,
                            "height_mm": 6.0,
                            "start_xyz_mm": [8.0, 0.0, 0.0],
                            "axis_xyz": [1.0, 0.0, 0.0],
                        }
                    },
                    solid,
                )
            ],
        },
        {
            "label": "circular-pattern",
            "request": "Create three circular copies at 90 degree intervals around Z.",
            "source": cq.Workplane("XY").box(3, 5, 7).translate((12, 0, 0)),
            "steps": [
                _step(
                    "pattern",
                    "pattern",
                    {
                        "pattern_kind": "circular",
                        "copy_count": 3,
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "total_angle_deg": 360.0,
                    },
                    solid,
                )
            ],
        },
        {
            "label": "multistep-transform",
            "request": "Move the block 8 mm right, then scale it by 1.25 about its center.",
            "source": cq.Workplane("XY").box(12, 8, 6),
            "steps": [
                _step(
                    "move",
                    "translate",
                    {"translation_xyz_mm": [8.0, 0.0, 0.0]},
                    solid,
                ),
                _step("scale", "scale", {"factor": 1.25}, solid),
            ],
        },
    ]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evidence: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for index, case in enumerate(_cases(), start=1):
        label = case["label"]
        source_path = OUTPUT / "steps" / f"{label}.source.step"
        source_path.parent.mkdir(parents=True, exist_ok=True)
        cq.exporters.export(case["source"], str(source_path))
        task = EditTask(
            request_id=f"gallery-{index:02d}",
            instruction=case["request"],
            step_path=source_path,
        )
        result = Harness(
            planner=GalleryPlanner(case["steps"]),
            max_attempts=1,
            execute=True,
        ).run(task, OUTPUT / "runs" / label)
        if result.execution is None or result.plan is None:
            raise RuntimeError(f"Gallery case {label} failed: {result.error}")
        source_packet = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            OUTPUT / "views" / label / "source",
            marker_mode="none",
            width=768,
            height=768,
        )
        candidate_task = task.model_copy(
            update={"step_path": Path(result.execution.output_step_path)}
        )
        candidate_packet = build_grounded_view_packet(
            candidate_task,
            canonical_camera_set(),
            OUTPUT / "views" / label / "candidate",
            marker_mode="none",
            width=768,
            height=768,
        )
        source_packet_path = OUTPUT / "packets" / f"{label}.source.json"
        candidate_packet_path = OUTPUT / "packets" / f"{label}.candidate.json"
        _write_json(source_packet_path, source_packet.model_dump(mode="json"))
        _write_json(candidate_packet_path, candidate_packet.model_dump(mode="json"))
        records.append(
            {
                "label": label,
                "request": case["request"],
                "status": result.status.value,
                "operations": [step.operation.value for step in result.plan.steps],
                "source_packet": str(source_packet_path),
                "candidate_packet": str(candidate_packet_path),
                "execution": result.execution.model_dump(mode="json"),
            }
        )
        print(f"[{index}/{len(_cases())}] {label}: {result.status.value}")
    _write_json(
        OUTPUT / "manifest.json",
        {
            "experiment": "typed-operation-catalog-gallery-v1",
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "case_count": len(records),
            "cases": records,
        },
    )
    print(OUTPUT / "manifest.json")


if __name__ == "__main__":
    main()
