#!/usr/bin/env python3
"""Run the first direct-model planning, execution, and guarded visual loop."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import (
    DeepSeekPlanner,
    EditTask,
    ExecutionGuardedReviewer,
    Harness,
    OpenAIVisualReviewer,
    load_env_value,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_MANIFEST = Path("experiments/executable_editing/artifacts/run_v1/manifest.json")
DEFAULT_OUTPUT = Path(
    "experiments/live_loop/artifacts/closed_loop_deepseek_flash_terra_v1"
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--planner-model",
        choices=("deepseek-v4-flash", "deepseek-v4-pro"),
        default="deepseek-v4-flash",
    )
    parser.add_argument(
        "--reviewer-model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-terra",
    )
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def call_files(trace_dir: Path) -> list[Path]:
    return sorted(trace_dir.glob("**/*_model_call_*.json"))


def token_totals(paths: list[Path]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for path in paths:
        usage = read_json(path).get("usage", {})
        for key, value in usage.items():
            if isinstance(value, int) and "token" in key:
                totals[key] = totals.get(key, 0) + value
    return dict(sorted(totals.items()))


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

    env_file = args.env_file.expanduser().resolve()
    deepseek_key = load_env_value(env_file, "DEEPSEEK_API_KEY")
    openai_key = load_env_value(env_file, "OPENAI_API_KEY", "GPT_API_KEY")
    source_manifest = read_json(INPUT_MANIFEST)
    if (
        source_manifest["ground_truth_opened"]
        or source_manifest["reference_edit_opened"]
    ):
        raise RuntimeError("Live-loop inputs must remain source-only")

    records: list[dict[str, Any]] = []
    for item in source_manifest["tasks"]:
        task = EditTask(
            request_id=item["request_id"],
            instruction=item["instruction"],
            step_path=Path(item["source_step"]),
        )
        trace_dir = output_dir / "runs" / item["label"]
        planner = DeepSeekPlanner(api_key=deepseek_key, model=args.planner_model)
        visual_reviewer = OpenAIVisualReviewer(
            api_key=openai_key,
            model=args.reviewer_model,
        )
        reviewer = ExecutionGuardedReviewer(visual_reviewer)
        result = Harness(
            planner=planner,
            reviewer=reviewer,
            max_attempts=args.max_attempts,
            execute=True,
        ).run(task, trace_dir)
        provider_calls = call_files(trace_dir)
        records.append(
            {
                "label": item["label"],
                "request_id": item["request_id"],
                "instruction": item["instruction"],
                "source_step": item["source_step"],
                "status": result.status.value,
                "failure_stage": result.failure_stage,
                "error": result.error,
                "planner_attempts": len(result.attempts),
                "review_decisions": [
                    review.decision.value for review in result.candidate_reviews
                ],
                "review_summaries": [
                    review.summary for review in result.candidate_reviews
                ],
                "execution_complete": (
                    result.execution.complete if result.execution is not None else None
                ),
                "provider_calls": [
                    str(path.relative_to(output_dir)) for path in provider_calls
                ],
                "token_totals": token_totals(provider_calls),
                "trace_dir": str(trace_dir.relative_to(output_dir)),
                "result": str((trace_dir / "result.json").relative_to(output_dir)),
            }
        )

    manifest = {
        "experiment": "direct-model-guarded-closed-loop-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "input_manifest": str(INPUT_MANIFEST),
        "planner_model": args.planner_model,
        "reviewer_model": args.reviewer_model,
        "review_policy": "deterministic execution-completeness guard, then vision",
        "max_attempts": args.max_attempts,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "model_calls_made": sum(len(record["provider_calls"]) for record in records),
        "tasks": records,
    }
    write_json(output_dir / "manifest.json", manifest)
    print(output_dir / "manifest.json")


if __name__ == "__main__":
    main()
