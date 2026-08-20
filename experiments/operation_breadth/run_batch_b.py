#!/usr/bin/env python3
"""Run every Batch B request through the operation-breadth harness."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import (
    EditTask,
    ExecutionGuardedReviewer,
    Harness,
    OpenAIPlanner,
    OpenAIVisualReviewer,
    build_grounded_view_packet,
    canonical_camera_set,
    load_env_value,
    verify_execution_contract,
)
from src.harnesses.neuralcad.grounded_views import select_feature_markers
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import build_source_inventory
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_CSV = Path("experiments/bottleneck_study/batches/batch_B.csv")
INPUT_AUDIT = Path("experiments/bottleneck_study/outputs/harness_input_audit.csv")
DATA_CONFIG = Path("src/config/edit_192_external.json")
COVERAGE_MATRIX = Path("experiments/operation_breadth/artifacts/coverage_matrix.json")
DEFAULT_OUTPUT = Path("experiments/operation_breadth/artifacts/batch_b_terra_luna_v1")

LABELS = {
    "B7A2N74ZJBF9MZHU_1770169445.8914912": "heatbreak-chamfer",
    "B7A2N74ZJBF9MZHU_1770169718.2982779": "nozzle-shorten",
    "B7A2N74ZJBF9MZHU_1770169975.851399": "mounting-redesign",
    "F332D3FXML85WLR2_1770208282.204381": "whistle-rounding",
    "F332D3FXML85WLR2_1770208371.265217": "whistle-rope-ring",
    "F332D3FXML85WLR2_1770208398.300075": "whistle-rebuild",
    "ZK22J6VYRKQ2RTFD_1758875163.609787": "bracket-hole-chamfer",
    "ZK22J6VYRKQ2RTFD_1758873912.731081": "bracket-rib",
    "ZK22J6VYRKQ2RTFD_1758874422.1403751": "bracket-hole-grooves",
    "B7A2N74ZJBF9MZHU_1770174133.012106": "lever-extension",
    "B7A2N74ZJBF9MZHU_1770174308.67968": "button-pair",
    "B7A2N74ZJBF9MZHU_1770174519.556716": "coffee-opening",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reuse-planner-evidence",
        type=Path,
        help="Reuse immutable planner_packets and planner_views from another run.",
    )
    parser.add_argument(
        "--planner-model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-terra",
    )
    parser.add_argument(
        "--reviewer-model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-luna",
    )
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument(
        "--planner-output-schema",
        choices=("plan_draft", "intent_draft_proposal"),
        default="plan_draft",
    )
    parser.add_argument(
        "--task",
        action="append",
        choices=tuple(LABELS.values()),
        help="Run only this label; repeat to select more than one.",
    )
    parser.add_argument("--skip-visual-review", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _source_records(selected: set[str] | None) -> list[dict[str, Any]]:
    batches = _read_rows(BATCH_CSV)
    audits = {
        row["request_id"]: row for row in _read_rows(INPUT_AUDIT) if row["batch"] == "B"
    }
    config = _read_json(DATA_CONFIG)
    storage_root = Path(config["storage_dir"]["path"])
    if not storage_root.is_absolute():
        storage_root = REPO_ROOT / storage_root
    coverage = {
        record["request_id"]: record
        for record in _read_json(COVERAGE_MATRIX)["records"]
    }
    records: list[dict[str, Any]] = []
    for batch in batches:
        request_id = batch["request_id"]
        label = LABELS[request_id]
        if selected is not None and label not in selected:
            continue
        audit = audits[request_id]
        source_step = storage_root / audit["step_path"]
        if not source_step.is_file():
            raise FileNotFoundError(source_step)
        records.append(
            {
                "label": label,
                "request_id": request_id,
                "instruction": batch["text"],
                "difficulty": batch["difficulty"],
                "structural_class": batch["structural_class"],
                "operation_tags": batch["operation_tags"].split(";"),
                "source_step": source_step.resolve(),
                "expected_coverage_mode": coverage[request_id]["coverage_mode"],
                "expected_operations": coverage[request_id]["operations"],
                "coverage_reason": coverage[request_id]["reason"],
            }
        )
    return records


def _base_task(record: dict[str, Any]) -> EditTask:
    return EditTask(
        request_id=record["request_id"],
        instruction=record["instruction"],
        step_path=record["source_step"],
        metadata={
            "experiment_label": record["label"],
            "batch": "B",
            "difficulty": record["difficulty"],
            "structural_class": record["structural_class"],
            "operation_tags": record["operation_tags"],
            "allow_python_fallback": False,
            "require_obligation_ledger": True,
            "render_target_audit": True,
            "target_audit_width_px": 768,
        },
    )


def _prepare_task(
    record: dict[str, Any],
    output_dir: Path,
    reuse_planner_evidence: Path | None = None,
) -> tuple[EditTask, Path, dict[str, int | float]]:
    base_task = _base_task(record)
    snapshot = inspect_step(base_task)
    if reuse_planner_evidence is None:
        features = select_feature_markers(
            snapshot.features,
            base_task.instruction,
            limit=14,
        )
        packet = build_grounded_view_packet(
            base_task,
            canonical_camera_set(),
            output_dir / "planner_views" / record["label"],
            marker_mode="handles",
            candidate_handles=[feature.handle for feature in features],
            width=1024,
            height=1024,
        )
        packet_data = packet.model_dump(mode="json")
        packet_path = output_dir / "planner_packets" / f"{record['label']}.json"
        _write_json(packet_path, packet_data)
    else:
        packet_path = (
            reuse_planner_evidence / "planner_packets" / f"{record['label']}.json"
        ).resolve()
        if not packet_path.is_file():
            raise FileNotFoundError(packet_path)
        packet_data = _read_json(packet_path)
        if packet_data["request_id"] != record["request_id"]:
            raise RuntimeError(f"Reused packet/request mismatch: {packet_path}")
    source_views = {
        f"{view['camera']['spec']['sequence_index']:02d}_{view['camera']['spec']['name']}": Path(
            view["grounded_path"] or view["plain_path"]
        )
        for view in packet_data["views"]
    }
    metadata = dict(base_task.metadata)
    metadata["planner_markers"] = packet_data["candidates"]
    task = base_task.model_copy(
        update={"source_views": source_views, "metadata": metadata}
    )
    full = len(
        json.dumps(
            build_source_inventory(task, snapshot, mode="full"),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    compact = len(
        json.dumps(
            build_source_inventory(task, snapshot, mode="compact"),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    return (
        task,
        packet_path,
        {
            "full_inventory_characters": full,
            "compact_inventory_characters": compact,
            "character_reduction_percent": round(100.0 * (1.0 - compact / full), 3),
            "compression_ratio": round(full / compact, 3),
        },
    )


def _model_calls(trace_dir: Path) -> list[Path]:
    return sorted(trace_dir.glob("**/*_model_call_*.json"))


def _token_totals(paths: list[Path]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for path in paths:
        usage = _read_json(path).get("usage", {})
        for name, value in usage.items():
            if isinstance(value, int) and "token" in name:
                totals[name] = totals.get(name, 0) + value
    return dict(sorted(totals.items()))


def _review_packet(trace_dir: Path) -> Path | None:
    packets = sorted(trace_dir.glob("review_attempt_*/packet.json"))
    return packets[-1] if packets else None


def _task_record(
    record: dict[str, Any],
    task: EditTask,
    packet_path: Path,
    prompt_stats: dict[str, int | float],
    result: Any,
    trace_dir: Path,
) -> dict[str, Any]:
    calls = _model_calls(trace_dir)
    review_packet = _review_packet(trace_dir)
    checks = (
        verify_execution_contract(result.plan, result.execution)
        if result.plan is not None and result.execution is not None
        else ()
    )
    planned_operations = (
        [step.operation.value for step in result.plan.steps]
        if result.plan is not None
        else []
    )
    executed_operations = (
        [step.operation.value for step in result.execution.steps]
        if result.execution is not None
        else []
    )
    return {
        "label": record["label"],
        "request_id": record["request_id"],
        "instruction": record["instruction"],
        "difficulty": record["difficulty"],
        "structural_class": record["structural_class"],
        "expected_coverage_mode": record["expected_coverage_mode"],
        "expected_operations": record["expected_operations"],
        "coverage_reason": record["coverage_reason"],
        "source_step": _relative(task.step_path),
        "source_step_sha256": file_sha256(task.step_path),
        "planner_packet": _relative(packet_path),
        "prompt_inventory": prompt_stats,
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "attempt_count": len(result.attempts),
        "attempt_stages": [attempt.terminal_stage for attempt in result.attempts],
        "contract": (
            result.edit_contract.model_dump(mode="json")
            if result.edit_contract is not None
            else None
        ),
        "selected_variant_id": result.selected_variant_id,
        "planned_operations": planned_operations,
        "executed_operations": executed_operations,
        "plan": (
            result.plan.model_dump(mode="json") if result.plan is not None else None
        ),
        "execution": (
            result.execution.model_dump(mode="json")
            if result.execution is not None
            else None
        ),
        "deterministic_checks": [check.model_dump(mode="json") for check in checks],
        "review_decisions": [
            review.decision.value for review in result.candidate_reviews
        ],
        "review_summaries": [review.summary for review in result.candidate_reviews],
        "review_packet": _relative(review_packet)
        if review_packet is not None
        else None,
        "provider_calls": [_relative(path) for path in calls],
        "token_totals": _token_totals(calls),
        "trace_dir": _relative(trace_dir),
    }


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if not 1 <= args.max_attempts <= 3:
        raise ValueError("max-attempts must be between 1 and 3")
    if not args.prepare_only and not args.allow_live_models:
        raise RuntimeError("Refusing paid calls without --allow-live-models")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evidence: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = set(args.task) if args.task else None
    records = _source_records(selected)
    reuse_planner_evidence = (
        args.reuse_planner_evidence.expanduser().resolve()
        if args.reuse_planner_evidence is not None
        else None
    )

    api_key = ""
    if not args.prepare_only:
        api_key = load_env_value(
            args.env_file.expanduser().resolve(),
            "OPENAI_API_KEY",
            "GPT_API_KEY",
        )
    tasks: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        label = record["label"]
        print(f"[{index}/{len(records)}] Preparing {label}", flush=True)
        task, packet_path, prompt_stats = _prepare_task(
            record,
            output_dir,
            reuse_planner_evidence,
        )
        if args.prepare_only:
            tasks.append(
                {
                    "label": label,
                    "request_id": record["request_id"],
                    "instruction": record["instruction"],
                    "source_step": _relative(task.step_path),
                    "planner_packet": _relative(packet_path),
                    "prompt_inventory": prompt_stats,
                    "status": "prepared",
                }
            )
            continue

        trace_dir = output_dir / "runs" / label
        planner = OpenAIPlanner(
            api_key=api_key,
            model=args.planner_model,
            reasoning_effort="medium",
            inventory_mode="compact",
            output_schema=args.planner_output_schema,
            image_detail="high",
        )
        reviewer = None
        if not args.skip_visual_review:
            reviewer = ExecutionGuardedReviewer(
                OpenAIVisualReviewer(
                    api_key=api_key,
                    model=args.reviewer_model,
                    image_detail="high",
                )
            )
        print(f"[{index}/{len(records)}] Running {label}", flush=True)
        result = Harness(
            planner=planner,
            reviewer=reviewer,
            max_attempts=args.max_attempts,
            execute=True,
        ).run(task, trace_dir)
        print(
            f"[{index}/{len(records)}] {label}: {result.status.value} "
            f"({result.failure_stage or 'complete'})",
            flush=True,
        )
        tasks.append(
            _task_record(
                record,
                task,
                packet_path,
                prompt_stats,
                result,
                trace_dir,
            )
        )

    status_counts: dict[str, int] = {}
    failure_stage_counts: dict[str, int] = {}
    for task_record in tasks:
        status = task_record["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
        stage = task_record.get("failure_stage")
        if stage:
            failure_stage_counts[stage] = failure_stage_counts.get(stage, 0) + 1
    _write_json(
        output_dir / "manifest.json",
        {
            "experiment": "operation-breadth-batch-b-v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "planner_model": None if args.prepare_only else args.planner_model,
            "reviewer_model": (
                None
                if args.prepare_only or args.skip_visual_review
                else args.reviewer_model
            ),
            "planner_output_schema": args.planner_output_schema,
            "inventory_mode": "compact with 14 feature markers and seven views",
            "reused_planner_evidence": (
                str(reuse_planner_evidence) if reuse_planner_evidence else None
            ),
            "max_attempts": args.max_attempts,
            "task_count": len(tasks),
            "status_counts": dict(sorted(status_counts.items())),
            "failure_stage_counts": dict(sorted(failure_stage_counts.items())),
            "model_calls_made": sum(
                len(task.get("provider_calls", [])) for task in tasks
            ),
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "batch_d_opened": False,
            "tasks": tasks,
        },
    )
    print(output_dir / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
