#!/usr/bin/env python3
"""Replay the centered-switch plan through feature-contract canonicalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.models import GroundedEditTask, PlannerMetadata
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.trace import canonical_sha256

ROOT = Path(__file__).resolve().parents[2]
SOURCE = next(
    (
        ROOT / "experiments/public48_breadth/artifacts/m29_contract_recovery_C_v1/cases"
    ).glob("02-*/run_01")
)
OUTPUT = ROOT / "experiments/contract_recovery/artifacts/m29_contract_recovery_v2"


class FrozenPlanner:
    name = "frozen-switch-margin-replay"
    metadata = PlannerMetadata(model="frozen-switch-margin-replay")

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def propose(self, task, snapshot, feedback):
        del task, snapshot
        if feedback:
            raise RuntimeError("Frozen replay does not perform model repair")
        return self._payload


def main() -> None:
    summary_path = OUTPUT / "switch_margin_replay.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to replace replay: {summary_path}")
    call = _read(SOURCE / "attempt_02_planner_model_call_01.json")
    content = call["raw_response"]["choices"][0]["message"]["content"]
    payload = json.loads(content)
    task = GroundedEditTask.model_validate_json(
        (SOURCE / "planning_task.json").read_text(encoding="utf-8")
    )
    result = Harness(
        planner=FrozenPlanner(payload),
        max_attempts=1,
        execute=True,
    ).run(task, OUTPUT / "switch_margin_replay")
    plan = result.plan
    canonical_policy = None
    if plan is not None:
        contract = plan.steps[0].parameters.get("feature_contract")
        if isinstance(contract, dict):
            placement = contract.get("placement")
            if isinstance(placement, dict):
                canonical_policy = placement.get("margin_policy")
    evidence: dict[str, Any] = {
        "phase": "source_only_frozen_plan_replay",
        "model_calls": 0,
        "request_id": task.request_id,
        "instruction": task.instruction,
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "canonical_margin_policy": canonical_policy,
        "plan_operations": (
            [step.operation.value for step in plan.steps] if plan is not None else []
        ),
        "execution_valid": result.execution.valid if result.execution else None,
    }
    evidence["summary_sha256"] = canonical_sha256(evidence)
    summary_path.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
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
