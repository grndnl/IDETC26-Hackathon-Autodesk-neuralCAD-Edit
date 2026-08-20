#!/usr/bin/env python3
"""Compile and execute one unambiguous Batch C routed plan without ground truth."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from experiments.intent_contract.run_batch_b import write_json
from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessStatus,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import CheckIssue, SceneSnapshot
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "experiments/intent_repair/artifacts/batch_c_v1"
OUTPUT_DIR = (
    REPO_ROOT / "experiments/intent_repair/artifacts/execution_gate_all_edges_v1"
)
TASK_LABEL = "all-edge-rounds"


class AllEdgeCompilerPlanner:
    """Compile the model's explicit all-edges plan into source-scoped handles."""

    name = "batch-c-all-edge-compiler-v1"

    def __init__(self, response: dict[str, Any], response_sha256: str) -> None:
        self._response = response
        self.metadata = PlannerMetadata(
            model="gpt-5.6-sol-plan-plus-deterministic-compiler",
            model_config_sha256=response_sha256,
        )

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> dict[str, Any]:
        if feedback:
            raise RuntimeError(
                "Frozen execution gate does not revise the compiled plan"
            )
        source_variant = self._response["variants"][0]
        source_plan = source_variant["plan"]
        edge_handles = [
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        ]
        return {
            "contract": self._response["contract"],
            "variants": [
                {
                    "variant_id": source_variant["variant_id"],
                    "assumptions": source_variant["assumptions"],
                    "varied_parameters": {},
                    "plan": {
                        "source_sha256": snapshot.source_sha256,
                        "summary": source_plan["task_summary"],
                        "steps": [
                            {
                                "step_id": "fillet-all-source-edges",
                                "operation": "fillet_edges",
                                "target_handles": edge_handles,
                                "parameters": {"radius_mm": 0.2},
                                "parameter_provenance": {"radius_mm": "explicit"},
                                "note": (
                                    "Compiled edge_scope=all_edges to every edge handle "
                                    "in the immutable source snapshot."
                                ),
                            }
                        ],
                        "invariants": source_plan["constraints"],
                        "success_criteria": source_plan["success_criteria"],
                    },
                }
            ],
        }


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {OUTPUT_DIR}")

    manifest = json.loads((RUN_DIR / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads(
        (RUN_DIR / "final_validation.json").read_text(encoding="utf-8")
    )["rows"]
    task_record = next(
        task for task in manifest["tasks"] if task["label"] == TASK_LABEL
    )
    response_record = next(
        row
        for row in validation
        if row["request_id"] == task_record["request_id"]
        and row["condition"] == "routed_repair"
    )
    response_path = REPO_ROOT / response_record["selected_response_path"]
    response = json.loads(response_path.read_text(encoding="utf-8"))
    prompt_item = next(
        item
        for item in manifest["items"]
        if item["request_id"] == task_record["request_id"]
        and item["condition"] == "routed_repair"
    )
    prompt = json.loads(
        (REPO_ROOT / prompt_item["prompt_path"]).read_text(encoding="utf-8")
    )
    task = EditTask(
        request_id=task_record["request_id"],
        instruction=prompt["instruction"],
        step_path=REPO_ROOT / task_record["source_step"],
    )

    result = Harness(
        planner=AllEdgeCompilerPlanner(response, file_sha256(response_path)),
        max_attempts=1,
        execute=True,
    ).run(task, OUTPUT_DIR / "trace")

    source_packet = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        OUTPUT_DIR / "views/source",
        marker_mode="none",
        width=1024,
        height=1024,
    )
    source_sheet = OUTPUT_DIR / "contact_sheets/source.png"
    make_contact_sheet(
        source_packet,
        source_sheet,
        grounded=False,
        task_label="Batch C · source before all-edge rounds",
    )

    candidate_step = None
    candidate_sheet = None
    if result.status == HarnessStatus.EXECUTED and result.execution is not None:
        candidate_step = result.execution.output_step_path
        candidate_task = EditTask(
            request_id=f"{task.request_id}-candidate",
            instruction=task.instruction,
            step_path=Path(candidate_step),
        )
        candidate_packet = build_grounded_view_packet(
            candidate_task,
            canonical_camera_set(),
            OUTPUT_DIR / "views/candidate",
            marker_mode="none",
            width=1024,
            height=1024,
        )
        candidate_sheet = OUTPUT_DIR / "contact_sheets/candidate.png"
        make_contact_sheet(
            candidate_packet,
            candidate_sheet,
            grounded=False,
            task_label="Batch C · typed all-edge-round candidate",
        )

    edge_count = (
        len(result.plan.steps[0].target_handles) if result.plan is not None else 0
    )
    write_json(
        OUTPUT_DIR / "manifest.json",
        {
            "experiment": "batch-c-all-edge-execution-gate-v1",
            "created_utc": datetime.now(UTC).isoformat(),
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "request_id": task.request_id,
            "instruction": task.instruction,
            "source_step": str(task.step_path.relative_to(REPO_ROOT)),
            "source_response": str(response_path.relative_to(REPO_ROOT)),
            "source_response_sha256": file_sha256(response_path),
            "compiler_rule": "edge_scope=all_edges -> every source edge handle",
            "compiled_edge_count": edge_count,
            "status": result.status.value,
            "failure_stage": result.failure_stage,
            "error": result.error,
            "result_path": str(
                (OUTPUT_DIR / "trace/result.json").relative_to(REPO_ROOT)
            ),
            "candidate_step": candidate_step,
            "source_contact_sheet": str(source_sheet.relative_to(REPO_ROOT)),
            "candidate_contact_sheet": (
                str(candidate_sheet.relative_to(REPO_ROOT))
                if candidate_sheet is not None
                else None
            ),
        },
    )
    print(OUTPUT_DIR / "manifest.json")


if __name__ == "__main__":
    main()
