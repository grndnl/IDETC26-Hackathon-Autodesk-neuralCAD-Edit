#!/usr/bin/env python3
"""Prove the three non-fillet semantic recipes before making paid calls."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from experiments.openai_loop.common import (
    REPO_ROOT,
    edit_task,
    source_records,
    write_json,
)
from src.harnesses.neuralcad import Harness, HarnessStatus, PlannerMetadata

DEFAULT_OUTPUT = Path("experiments/openai_loop/artifacts/recipe_ceiling_v1")


class RecipeCeilingPlanner:
    """Frozen source-only drafts that test the compiler/executor ceiling."""

    metadata = PlannerMetadata(model="deterministic-openai-loop-recipe-ceiling-v1")

    def __init__(self, label: str) -> None:
        self.label = label
        self.name = f"recipe-ceiling:{label}"

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("The frozen recipe ceiling does not repair plans")
        shared = {
            "constraints": ["Preserve unrelated source geometry."],
            "assumptions": [],
            "uncertainties": [],
        }
        if self.label == "platform-hole-pattern":
            return {
                "task_summary": "Add repeated cylindrical holes to both platforms.",
                "steps": [
                    {
                        "step_id": "platform-holes",
                        "operation": "pattern",
                        "target_description": "Both matching platform solids.",
                        "parameters": {
                            "pattern_kind": "through_hole_grid",
                            "target_scope": "matching_platforms",
                            "grid_shape": [3, 2],
                            "radius_mm": 3.0,
                            "margin_fraction": [0.25, 0.28],
                            "overshoot_mm": 1.0,
                        },
                        "rationale": "The request delegates pattern amount to the editor.",
                    }
                ],
                "success_criteria": ["Both platforms visibly contain repeated holes."],
                "assumptions": ["Use six holes per platform as a design policy."],
                **{key: value for key, value in shared.items() if key != "assumptions"},
            }
        if self.label == "spanner-slot-depth":
            return {
                "task_summary": "Make the main spanner cutout shallower.",
                "steps": [
                    {
                        "step_id": "spanner-slot-fill",
                        "operation": "boolean_add",
                        "target_description": "The terminal face of the open-jaw cutout.",
                        "parameters": {
                            "primitive": "slot_depth_fill",
                            "depth_reduction_mm": 10.0,
                            "preserve_parallel_gap_mm": 20.0,
                        },
                        "rationale": "Both dimensions are explicit in the request.",
                    }
                ],
                "success_criteria": ["The main cutout is visibly shallower."],
                **shared,
            }
        if self.label == "central-part-covers":
            return {
                "task_summary": "Add covers to both sides of the central part.",
                "steps": [
                    {
                        "step_id": "central-covers",
                        "operation": "boolean_add",
                        "target_description": "Opposite full-contour faces of the central part.",
                        "parameters": {
                            "primitive": "opposite_face_covers",
                            "cover_count": 2,
                            "thickness_mm": 2.54,
                        },
                        "rationale": "Count and thickness are explicit in the request.",
                    }
                ],
                "success_criteria": [
                    "Two covers are visibly present on opposite sides."
                ],
                **shared,
            }
        raise ValueError(f"Unsupported recipe ceiling task {self.label!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evidence: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for record in source_records():
        task = edit_task(record)
        trace_dir = args.output_dir / "runs" / record["label"]
        result = Harness(
            planner=RecipeCeilingPlanner(record["label"]),
            max_attempts=1,
            execute=True,
        ).run(task, trace_dir)
        if result.status != HarnessStatus.EXECUTED or result.execution is None:
            raise RuntimeError(
                f"Recipe ceiling failed for {record['label']}: {result.error}"
            )
        tasks.append(
            {
                "label": record["label"],
                "request_id": task.request_id,
                "status": result.status.value,
                "source_step": str(task.step_path),
                "candidate_step": result.execution.output_step_path,
                "execution": result.execution.model_dump(mode="json"),
                "trace_dir": str(trace_dir),
            }
        )
    write_json(
        args.output_dir / "manifest.json",
        {
            "experiment": "openai-loop-non-fillet-recipe-ceiling-v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "tasks": tasks,
        },
    )
    print(args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
