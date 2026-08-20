#!/usr/bin/env python3
"""Replay frozen red-platform variants through host-local feature lowering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.models import (
    GroundedEditTask,
    InteractionPolicy,
    PlannerMetadata,
)
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT / "experiments/plural_feature_recovery/artifacts/"
    "m30_plural_feature_recovery_v1"
)


class FrozenPlanner:
    name = "frozen-plural-feature-replay"
    metadata = PlannerMetadata(model="frozen-plural-feature-replay")

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def propose(self, task, snapshot, feedback):
        del task, snapshot
        if feedback:
            raise RuntimeError("Frozen replay cannot repair its plan")
        return self._payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source_run.resolve()
    output = args.output_dir.resolve()
    summary_path = output / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to replace replay: {summary_path}")
    task = GroundedEditTask.model_validate_json(
        (source / "planning_task.json").read_text(encoding="utf-8")
    )
    metadata = dict(task.metadata)
    metadata["allow_host_frame_rebind"] = True
    task = task.model_copy(update={"metadata": metadata})
    payload = _read(source / "attempt_02_raw.json")
    result = Harness(
        planner=FrozenPlanner(payload),
        max_attempts=1,
        execute=True,
        interaction_policy=InteractionPolicy(enabled=False, max_variants=2),
    ).run(task, output / "run")
    execution = result.execution
    evidence: dict[str, Any] = {
        "experiment": "milestone30_plural_feature_recovery_v1",
        "phase": "source_only_frozen_variant_replay",
        "ground_truth_opened": False,
        "human_reference_opened": False,
        "model_calls": 0,
        "request_id": task.request_id,
        "instruction": task.instruction,
        "frozen_plan_sha256": file_sha256(source / "attempt_02_raw.json"),
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "selected_variant_id": result.selected_variant_id,
        "compiled_step_count": len(result.plan.steps) if result.plan else 0,
        "compiled_steps": (
            [step.model_dump(mode="json") for step in result.plan.steps]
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
        "variant_trials": [
            trial.model_dump(mode="json") for trial in result.variant_trials
        ],
    }
    evidence["summary_sha256"] = canonical_sha256(evidence)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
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
