#!/usr/bin/env python3
"""Run two source-only Batch B edits through the compact OpenAI harness."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.compact_variants.common import (
    REPO_ROOT,
    edit_task,
    model_call_files,
    relative,
    source_records,
    token_totals,
    write_json,
)
from src.harnesses.neuralcad import (
    EditPlan,
    EditTask,
    ExecutionGuardedReviewer,
    Harness,
    OpenAIPlanner,
    OpenAIVisualReviewer,
    PlannerMetadata,
    SceneSnapshot,
    build_grounded_view_packet,
    canonical_camera_set,
    load_env_value,
    verify_execution_contract,
)
from src.harnesses.neuralcad.grounded_views import select_feature_markers
from src.harnesses.neuralcad.models import CheckIssue
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import (
    InventoryMode,
    build_source_inventory,
)
from src.harnesses.neuralcad.trace import file_sha256

DEFAULT_OUTPUT = Path("experiments/compact_variants/artifacts/live_terra_v1")


class FrozenPlanPlanner:
    """Replay one already compiled variant without another model call."""

    name = "frozen-compiled-variant"
    metadata = PlannerMetadata(model="frozen-compiled-variant-v1")

    def __init__(self, plan: EditPlan) -> None:
        self._plan = plan

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> EditPlan:
        del task, snapshot
        if feedback:
            raise RuntimeError("Compiled variant replay does not repair plans")
        return self._plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--planner-model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-terra",
    )
    parser.add_argument(
        "--reviewer-model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-terra",
    )
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def _serialized_inventory_size(
    task: EditTask,
    snapshot: SceneSnapshot,
    mode: InventoryMode,
) -> int:
    inventory = build_source_inventory(task, snapshot, mode=mode)
    return len(
        json.dumps(
            inventory,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    )


def _prepare_task(
    record: dict[str, Any], output_dir: Path
) -> tuple[EditTask, Path, dict[str, int | float]]:
    base_task = edit_task(record)
    snapshot = inspect_step(base_task)
    markers = select_feature_markers(
        snapshot.features,
        base_task.instruction,
        limit=6,
    )
    packet = build_grounded_view_packet(
        base_task,
        canonical_camera_set(),
        output_dir / "planner_views" / record["label"],
        marker_mode="handles",
        candidate_handles=[marker.handle for marker in markers],
        width=1024,
        height=1024,
    )
    packet_path = output_dir / "planner_packets" / f"{record['label']}.json"
    write_json(packet_path, packet.model_dump(mode="json"))
    source_views = {
        f"{view.camera.spec.sequence_index:02d}_{view.camera.spec.name}": Path(
            view.grounded_path or view.plain_path
        )
        for view in packet.views
    }
    task = edit_task(
        record,
        source_views=source_views,
        planner_markers=[
            marker.model_dump(mode="json") for marker in packet.candidates
        ],
    )
    prompt_snapshot = inspect_step(task)
    full_chars = _serialized_inventory_size(task, prompt_snapshot, "full")
    compact_chars = _serialized_inventory_size(task, prompt_snapshot, "compact")
    return (
        task,
        packet_path,
        {
            "full_inventory_characters": full_chars,
            "compact_inventory_characters": compact_chars,
            "character_reduction_percent": round(
                100.0 * (1.0 - compact_chars / full_chars),
                3,
            ),
            "compression_ratio": round(full_chars / compact_chars, 3),
        },
    )


def _checks(result: Any) -> list[dict[str, Any]]:
    if result.plan is None or result.execution is None:
        return []
    return [
        check.model_dump(mode="json")
        for check in verify_execution_contract(result.plan, result.execution)
    ]


def _candidate_record(
    *,
    variant_id: str,
    selected: bool,
    result: Any,
    trace_dir: Path,
) -> dict[str, Any]:
    return {
        "variant_id": variant_id,
        "selected_by_source_router": selected,
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "candidate_step": (
            relative(Path(result.execution.output_step_path))
            if result.execution is not None
            else None
        ),
        "candidate_step_sha256": (
            file_sha256(Path(result.execution.output_step_path))
            if result.execution is not None
            else None
        ),
        "execution": (
            result.execution.model_dump(mode="json")
            if result.execution is not None
            else None
        ),
        "deterministic_checks": _checks(result),
        "trace_dir": relative(trace_dir),
    }


def _variant_candidates(
    task: EditTask,
    result: Any,
    main_trace_dir: Path,
    output_dir: Path,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    selected_id = result.selected_variant_id
    experiment_label = task.metadata.get("experiment_label")
    if not isinstance(experiment_label, str):
        raise TypeError("Task metadata lacks a string experiment_label")
    for index, variant in enumerate(result.plan_variants, start=1):
        variant_id = variant.variant_id
        selected = variant_id == selected_id
        if selected:
            candidates.append(
                _candidate_record(
                    variant_id=variant_id,
                    selected=True,
                    result=result,
                    trace_dir=main_trace_dir,
                )
            )
            continue
        replay_dir = (
            output_dir
            / "variant_replays"
            / experiment_label
            / f"{index:02d}_{variant_id}"
        )
        replay = Harness(
            planner=FrozenPlanPlanner(variant.plan),
            max_attempts=1,
            execute=True,
        ).run(task, replay_dir)
        candidates.append(
            _candidate_record(
                variant_id=variant_id,
                selected=False,
                result=replay,
                trace_dir=replay_dir,
            )
        )
    if not candidates and result.plan is not None:
        candidates.append(
            _candidate_record(
                variant_id=selected_id or "direct",
                selected=True,
                result=result,
                trace_dir=main_trace_dir,
            )
        )
    return candidates


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if not args.allow_live_models:
        raise RuntimeError("Refusing paid calls without --allow-live-models")
    if args.max_attempts < 1 or args.max_attempts > 3:
        raise ValueError("max-attempts must be between 1 and 3")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evidence: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    api_key = load_env_value(
        args.env_file.expanduser().resolve(),
        "OPENAI_API_KEY",
        "GPT_API_KEY",
    )
    records: list[dict[str, Any]] = []
    for record in source_records():
        print(f"Preparing {record['label']} source-only evidence", flush=True)
        task, source_packet_path, prompt_stats = _prepare_task(record, output_dir)
        trace_dir = output_dir / "runs" / record["label"]
        planner = OpenAIPlanner(
            api_key=api_key,
            model=args.planner_model,
            inventory_mode="compact",
            output_schema="intent_draft_proposal",
            image_detail="high",
        )
        reviewer = ExecutionGuardedReviewer(
            OpenAIVisualReviewer(
                api_key=api_key,
                model=args.reviewer_model,
                image_detail="high",
            )
        )
        print(f"Running live harness for {record['label']}", flush=True)
        result = Harness(
            planner=planner,
            reviewer=reviewer,
            max_attempts=args.max_attempts,
            execute=True,
        ).run(task, trace_dir)
        print(
            f"Live result {record['label']}: {result.status.value}; "
            f"selected={result.selected_variant_id}",
            flush=True,
        )
        variants = _variant_candidates(task, result, trace_dir, output_dir)
        calls = model_call_files(trace_dir)
        packet_files = sorted(trace_dir.glob("review_attempt_*/packet.json"))
        records.append(
            {
                "label": record["label"],
                "request_id": task.request_id,
                "instruction": task.instruction,
                "source_step": relative(task.step_path),
                "source_step_sha256": file_sha256(task.step_path),
                "planner_packet": relative(source_packet_path),
                "prompt_inventory": prompt_stats,
                "status": result.status.value,
                "failure_stage": result.failure_stage,
                "error": result.error,
                "selected_variant_id": result.selected_variant_id,
                "contract": (
                    result.edit_contract.model_dump(mode="json")
                    if result.edit_contract is not None
                    else None
                ),
                "variant_assessments": [
                    assessment.model_dump(mode="json")
                    for assessment in result.variant_assessments
                ],
                "candidate_variants": variants,
                "review_decisions": [
                    review.decision.value for review in result.candidate_reviews
                ],
                "review_summaries": [
                    review.summary for review in result.candidate_reviews
                ],
                "review_packet": (relative(packet_files[-1]) if packet_files else None),
                "provider_calls": [relative(path) for path in calls],
                "token_totals": token_totals(calls),
                "trace_dir": relative(trace_dir),
            }
        )

    write_json(
        output_dir / "manifest.json",
        {
            "experiment": "compact-multimodal-bounded-variants-v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "planner_model": args.planner_model,
            "reviewer_model": args.reviewer_model,
            "inventory_mode": "compact solid groups",
            "planner_image_policy": "semantic target and orientation only",
            "numerical_policy": "instruction plus deterministic CAD geometry only",
            "candidate_policy_frozen_before_posthoc": True,
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "model_calls_made": sum(
                len(record["provider_calls"]) for record in records
            ),
            "tasks": records,
        },
    )
    print(output_dir / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
