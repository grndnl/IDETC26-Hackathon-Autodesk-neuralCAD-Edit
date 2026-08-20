#!/usr/bin/env python3
"""Execute two frozen targets without reading human edits or oracle files."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessStatus,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import CheckIssue, EditPlan, SceneSnapshot
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = Path("experiments/semantic_resolver/artifacts/run_v1/manifest.json")
DEFAULT_OUTPUT = Path("experiments/typed_execution/artifacts/run_v1")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def radius_mm_from_instruction(instruction: str) -> float:
    match = re.search(
        r"R\s*=\s*([0-9]+(?:[.,][0-9]+)?)\s*(mm|cm)",
        instruction,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError(f"No explicit radius found in: {instruction}")
    value = float(match.group(1).replace(",", "."))
    return value * 10.0 if match.group(2).casefold() == "cm" else value


class FrozenExecutionPlanner:
    """Deterministic hand probe backed only by source-derived resolver evidence."""

    metadata = PlannerMetadata(model="deterministic-typed-hand-probe-v1")

    def __init__(
        self,
        label: str,
        resolution: dict[str, Any],
    ) -> None:
        self.name = f"typed-hand-probe-{label}"
        self._label = label
        self._resolution = resolution

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> EditPlan:
        if feedback:
            raise RuntimeError("Frozen hand probe does not mutate plans after failure")
        candidates = self._resolution["candidates"]
        if self._label == "blade-fillet":
            steps = [
                {
                    "step_id": "fillet-long-edge",
                    "operation": "fillet_edges",
                    "target_handles": [candidates[0]["handle"]],
                    "parameters": {
                        "radius_mm": radius_mm_from_instruction(task.instruction)
                    },
                    "note": "Target is rank 1 from the frozen source-only resolver.",
                }
            ]
            summary = "Apply the requested radius to the resolved long blade edge."
            invariants = ["Preserve all other solids and unselected edges."]
            success = ["Fresh STEP re-import is valid and the target edge is rounded."]
        elif self._label == "bearing-pin":
            paired = [
                item
                for item in candidates
                if item["exact_geometry"]["coaxial_group_size"] == 2
            ]
            steps = [
                {
                    "step_id": "add-bearing-pin",
                    "operation": "add_coaxial_pin",
                    "target_handles": [item["handle"] for item in paired],
                    "parameters": {
                        "clearance_mm": 0.1,
                        "axial_extension_mm": 1.0,
                    },
                    "note": (
                        "Radius and axis come from the selected bores; length spans "
                        "the source bounding box plus 1 mm per side."
                    ),
                }
            ]
            summary = "Add a separate clearance pin through the paired bearing bores."
            invariants = ["Keep the pin separate so the bearing can rotate around it."]
            success = [
                "Pin is coaxial, non-overlapping, and exported as one new solid."
            ]
        else:
            raise ValueError(f"Unsupported frozen hand probe: {self._label}")
        return EditPlan.model_validate(
            {
                "source_sha256": snapshot.source_sha256,
                "summary": summary,
                "steps": steps,
                "invariants": invariants,
                "success_criteria": success,
            }
        )


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if DEFAULT_OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {DEFAULT_OUTPUT}")

    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    outputs = []
    for task_record in sorted(source["tasks"], key=lambda item: item["label"]):
        label = task_record["label"]
        resolution_path = Path(task_record["resolution_path"])
        resolution = json.loads(resolution_path.read_text(encoding="utf-8"))
        task = EditTask(
            request_id=task_record["request_id"],
            instruction=task_record["instruction"],
            step_path=Path(task_record["source_step"]),
        )
        trace_dir = DEFAULT_OUTPUT / "source_only" / label
        result = Harness(
            planner=FrozenExecutionPlanner(label, resolution),
            max_attempts=1,
            execute=True,
        ).run(task, trace_dir)
        if result.status != HarnessStatus.EXECUTED or result.execution is None:
            raise RuntimeError(f"{label} did not execute: {result.error}")

        source_packet = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            DEFAULT_OUTPUT / "views" / label / "source",
            marker_mode="handles",
            candidate_handles=[
                handle for step in result.plan.steps for handle in step.target_handles
            ]
            if result.plan is not None
            else None,
            width=1024,
            height=1024,
        )
        candidate_task = EditTask(
            request_id=f"{task.request_id}-typed-candidate",
            instruction=task.instruction,
            step_path=Path(result.execution.output_step_path),
        )
        candidate_packet = build_grounded_view_packet(
            candidate_task,
            canonical_camera_set(),
            DEFAULT_OUTPUT / "views" / label / "candidate",
            marker_mode="none",
            width=1024,
            height=1024,
        )
        source_packet_path = DEFAULT_OUTPUT / "packets" / f"{label}-source.json"
        candidate_packet_path = DEFAULT_OUTPUT / "packets" / f"{label}-candidate.json"
        write_json(source_packet_path, source_packet.model_dump(mode="json"))
        write_json(candidate_packet_path, candidate_packet.model_dump(mode="json"))
        source_sheet = DEFAULT_OUTPUT / "contact_sheets" / f"{label}-source.png"
        candidate_sheet = DEFAULT_OUTPUT / "contact_sheets" / f"{label}-candidate.png"
        make_contact_sheet(
            source_packet,
            source_sheet,
            grounded=True,
            task_label=f"{label} · frozen target on source",
        )
        make_contact_sheet(
            candidate_packet,
            candidate_sheet,
            grounded=False,
            task_label=f"{label} · typed candidate (fresh STEP import)",
        )
        outputs.append(
            {
                "request_id": task.request_id,
                "label": label,
                "instruction": task.instruction,
                "source_step": str(task.step_path),
                "resolution_path": str(resolution_path),
                "trace_dir": str(trace_dir),
                "result_path": str(trace_dir / "result.json"),
                "candidate_step": result.execution.output_step_path,
                "candidate_step_sha256": result.execution.output_step_sha256,
                "candidate_stl": result.execution.output_stl_path,
                "execution": result.execution.model_dump(mode="json"),
                "source_packet": str(source_packet_path),
                "candidate_packet": str(candidate_packet_path),
                "source_contact_sheet": str(source_sheet),
                "candidate_contact_sheet": str(candidate_sheet),
            }
        )

    manifest_path = DEFAULT_OUTPUT / "source_only_manifest.json"
    write_json(
        manifest_path,
        {
            "experiment": "known-target typed execution v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_manifest": str(SOURCE_MANIFEST),
            "source_manifest_sha256": file_sha256(SOURCE_MANIFEST),
            "ground_truth_read_during_generation": False,
            "oracle_read_during_generation": False,
            "tasks": outputs,
        },
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
