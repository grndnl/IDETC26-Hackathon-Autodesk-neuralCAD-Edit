#!/usr/bin/env python3
"""Replay four frozen public plans through opt-in host-normal frame rebinding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.models import GroundedEditTask, PlannerMetadata
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT / "experiments/host_frame_recovery/artifacts/m30_host_frame_recovery_v1"
)
CASES = (
    (
        "rope-ring",
        "m29_contract_recovery_B_v1/cases/01-F332D3FXML85WLR2-1770208371-265217/run_01",
        "attempt_01_raw.json",
    ),
    (
        "button-pair",
        "m29_contract_recovery_C_v1/cases/01-4S7JQK6ZQMAD25GL-1758863286-214549/run_01",
        "attempt_02_raw.json",
    ),
    (
        "sliding-switch",
        "m29_contract_recovery_C_v1/cases/02-4S7JQK6ZQMAD25GL-1758863403-376244/run_01",
        "attempt_02_raw.json",
    ),
    (
        "radiator-ports",
        "m29_contract_recovery_D_v2/cases/01-SUJ2G2UMJQR7PMBX-1759203600-26663/run_01",
        "attempt_02_raw.json",
    ),
)


class FrozenPlanner:
    name = "frozen-host-frame-replay"
    metadata = PlannerMetadata(model="frozen-host-frame-replay")

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def propose(self, task, snapshot, feedback):
        del task, snapshot
        if feedback:
            raise RuntimeError("Frozen replay cannot repair its plan")
        return self._payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output = args.output_dir.resolve()
    summary_path = output / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to replace replay: {summary_path}")
    records = []
    for label, relative, plan_name in CASES:
        source = source_root / relative
        task = GroundedEditTask.model_validate_json(
            (source / "planning_task.json").read_text(encoding="utf-8")
        )
        metadata = dict(task.metadata)
        metadata["allow_host_frame_rebind"] = True
        task = task.model_copy(update={"metadata": metadata})
        payload = _read(source / plan_name)
        run_dir = output / label / "run"
        print(label, flush=True)
        result = Harness(
            planner=FrozenPlanner(payload),
            max_attempts=1,
            execute=True,
        ).run(task, run_dir)
        execution = result.execution
        records.append(
            {
                "label": label,
                "request_id": task.request_id,
                "instruction": task.instruction,
                "source_trace": str(source),
                "frozen_plan_sha256": file_sha256(source / plan_name),
                "model_calls": 0,
                "status": result.status.value,
                "failure_stage": result.failure_stage,
                "error": result.error,
                "plan_operations": (
                    [step.operation.value for step in result.plan.steps]
                    if result.plan
                    else []
                ),
                "execution_valid": execution.valid if execution else None,
                "execution_complete": execution.complete if execution else None,
                "candidate_step": execution.output_step_path if execution else None,
                "volume_delta_mm3": execution.volume_delta_mm3 if execution else None,
                "applied_steps": (
                    [step.model_dump(mode="json") for step in execution.steps]
                    if execution
                    else []
                ),
                "run_dir": str(run_dir),
            }
        )
    payload: dict[str, Any] = {
        "experiment": "milestone30_host_frame_recovery_v1",
        "phase": "source_only_frozen_plan_replay",
        "ground_truth_opened": False,
        "human_reference_opened": False,
        "model_calls": 0,
        "case_count": len(records),
        "candidate_count": sum(record["execution_valid"] is True for record in records),
        "records": records,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(summary_path)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
