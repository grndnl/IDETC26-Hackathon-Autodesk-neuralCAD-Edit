#!/usr/bin/env python3
"""Run OpenAI planning, typed execution, deterministic checks, and visual review."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.openai_loop.common import (
    REPO_ROOT,
    edit_task,
    model_call_files,
    source_records,
    token_totals,
    write_json,
)
from src.harnesses.neuralcad import (
    ExecutionGuardedReviewer,
    Harness,
    OpenAIPlanner,
    OpenAIVisualReviewer,
    load_env_value,
)

DEFAULT_OUTPUT = Path("experiments/openai_loop/artifacts/terra_terra_v3")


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


def latest_review_packet(trace_dir: Path) -> Path | None:
    packets = sorted(trace_dir.glob("review_attempt_*/packet.json"))
    return packets[-1] if packets else None


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if not args.allow_live_models:
        raise RuntimeError("Refusing paid calls without --allow-live-models")
    if not 1 <= args.max_attempts <= 3:
        raise ValueError("max-attempts must be between 1 and 3")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evidence: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    api_key = load_env_value(
        args.env_file.expanduser().resolve(),
        "OPENAI_API_KEY",
        "GPT_API_KEY",
    )
    tasks: list[dict[str, Any]] = []
    for record in source_records():
        task = edit_task(record)
        trace_dir = args.output_dir / "runs" / record["label"]
        planner = OpenAIPlanner(api_key=api_key, model=args.planner_model)
        reviewer = ExecutionGuardedReviewer(
            OpenAIVisualReviewer(api_key=api_key, model=args.reviewer_model)
        )
        result = Harness(
            planner=planner,
            reviewer=reviewer,
            max_attempts=args.max_attempts,
            execute=True,
        ).run(task, trace_dir)
        calls = model_call_files(trace_dir)
        packet = latest_review_packet(trace_dir)
        tasks.append(
            {
                "label": record["label"],
                "request_id": task.request_id,
                "instruction": task.instruction,
                "source_step": str(task.step_path),
                "status": result.status.value,
                "failure_stage": result.failure_stage,
                "error": result.error,
                "attempts": len(result.attempts),
                "review_decisions": [
                    review.decision.value for review in result.candidate_reviews
                ],
                "review_summaries": [
                    review.summary for review in result.candidate_reviews
                ],
                "execution": (
                    result.execution.model_dump(mode="json")
                    if result.execution is not None
                    else None
                ),
                "provider_calls": [
                    str(path.relative_to(args.output_dir)) for path in calls
                ],
                "token_totals": token_totals(calls),
                "trace_dir": str(trace_dir.relative_to(args.output_dir)),
                "result": str((trace_dir / "result.json").relative_to(args.output_dir)),
                "review_packet": (
                    str(packet.relative_to(args.output_dir)) if packet else None
                ),
            }
        )

    write_json(
        args.output_dir / "manifest.json",
        {
            "experiment": "openai-only-broader-edit-loop-v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "planner_model": args.planner_model,
            "reviewer_model": args.reviewer_model,
            "provider": "openai",
            "review_contract": (
                "deterministic numerical/topological checks, then visual-only "
                "semantic judgment"
            ),
            "excluded_confounds": [
                "known all-edge fillet kernel failure",
                "pixel-based numerical measurement",
            ],
            "max_attempts": args.max_attempts,
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "model_calls_made": sum(len(record["provider_calls"]) for record in tasks),
            "tasks": tasks,
        },
    )
    print(args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
