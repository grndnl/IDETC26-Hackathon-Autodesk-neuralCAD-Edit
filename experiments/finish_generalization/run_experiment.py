#!/usr/bin/env python3
"""Run the frozen Batch B/C target-group generalization protocol."""

from __future__ import annotations

import argparse
import json
import subprocess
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
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import build_source_inventory
from src.harnesses.neuralcad.target_group_discovery import (
    candidate_marker_handles,
    discover_target_groups,
)
from src.harnesses.neuralcad.trace import canonical_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(
    "experiments/finish_generalization/artifacts/milestone13_finish_generalization_v2"
)

EXPERIMENT_ID = "milestone13_finish_generalization_v2"

PROTOCOL: dict[str, tuple[dict[str, str], ...]] = {
    "batch-b": (
        {
            "label": "heatbreak-chamfer",
            "request_id": "B7A2N74ZJBF9MZHU_1770169445.8914912",
            "instruction": (
                "Add chamfer to main/biggest cylindrical section of Heatbreak "
                "body/component. The chamfer should be same size as present on top "
                "of the part, but should be added to the lower edge of the cylinder. "
                "This should allow easier insertion of the part during assembly."
            ),
            "source": (
                "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770169581.2959814.step"
            ),
            "role": "development-positive: match an existing axial finish",
        },
        {
            "label": "bracket-hole-chamfer",
            "request_id": "ZK22J6VYRKQ2RTFD_1758875163.609787",
            "instruction": "Add 0.2 mm chamfer to the hole edges to improve fitting.",
            "source": (
                "data/edit_192_external/breps/ZK22J6VYRKQ2RTFD_1758875194.249227.step"
            ),
            "role": "development-positive: complete through-hole rim groups",
        },
        {
            "label": "coffee-opening",
            "request_id": "B7A2N74ZJBF9MZHU_1770174519.556716",
            "instruction": (
                "Add rectangular openining to the lower back of the coffee machine, "
                "which might serve as draft location for plug and main ON/OFF switch. "
                "Opening should be 20cm x 10cm and 3cm deep rectangle with roundend "
                "corners (radius 1cm). Position should be more or less equally "
                "distanced from bottom and sides of the device."
            ),
            "source": (
                "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174682.209837.step"
            ),
            "role": "development-negative: route a rounded profile cut, not a fillet",
        },
    ),
    "batch-c": (
        {
            "label": "wheel-slot-fillet",
            "request_id": "4S7JQK6ZQMAD25GL_1758863141.735564",
            "instruction": (
                "Add a 2 millimetre fillet to the edges of the scrolling wheel slot "
                "to ensure a smooth surface."
            ),
            "source": (
                "data/edit_192_external/breps/4S7JQK6ZQMAD25GL_1758863189.5437753.step"
            ),
            "role": "frozen-confirmation: relational slot perimeter",
        },
        {
            "label": "fillet-to-chamfer",
            "request_id": "SUJ2G2UMJQR7PMBX_1759209917.917027",
            "instruction": (
                "Hi , Please remove the fillet at the front center and add a 1 "
                "millimeter chamfer instead"
            ),
            "source": (
                "data/edit_192_external/breps/SUJ2G2UMJQR7PMBX_1759209969.3178794.step"
            ),
            "role": "frozen-confirmation: inverse finish then deferred replacement",
        },
        {
            "label": "all-edge-rounds",
            "request_id": "F332D3FXML85WLR2_1769424096.996583",
            "instruction": "Add rounds to all edges of the part. R=0,2mm",
            "source": (
                "data/edit_192_external/breps/F332D3FXML85WLR2_1769424114.3880424.step"
            ),
            "role": "frozen-confirmation: complete all-edge quantifier",
        },
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=tuple(PROTOCOL))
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
        default="gpt-5.6-luna",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-live-models", action="store_true")
    parser.add_argument(
        "--task",
        action="append",
        help="Limit the phase to one label; repeat to select multiple labels.",
    )
    return parser.parse_args()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _git_state() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "commit": commit,
        "dirty": bool(diff),
        "working_diff_sha256": canonical_sha256({"diff": diff}),
    }


def _base_task(record: dict[str, str], phase: str) -> EditTask:
    source = (REPO_ROOT / record["source"]).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    return EditTask(
        request_id=record["request_id"],
        instruction=record["instruction"],
        step_path=source,
        metadata={
            "experiment": EXPERIMENT_ID,
            "experiment_label": record["label"],
            "phase": phase,
            "protocol_role": record["role"],
            "allow_python_fallback": False,
            "require_obligation_ledger": True,
            "render_target_audit": True,
            "target_audit_width_px": 900,
        },
    )


def _prepare_task(
    record: dict[str, str],
    phase: str,
    phase_dir: Path,
) -> tuple[EditTask, dict[str, Any]]:
    base_task = _base_task(record, phase)
    snapshot = inspect_step(base_task)
    groups = discover_target_groups(base_task, snapshot)
    marker_handles = candidate_marker_handles(groups)
    if not marker_handles:
        raise RuntimeError(f"No visual markers for {record['label']}")
    packet = build_grounded_view_packet(
        base_task,
        canonical_camera_set(),
        phase_dir / "planner_views" / record["label"],
        marker_mode="handles",
        candidate_handles=marker_handles,
        width=1200,
        height=1200,
    )
    packet_path = phase_dir / "planner_packets" / f"{record['label']}.json"
    _write_json(packet_path, packet.model_dump(mode="json"))
    source_views = {
        f"{view.camera.spec.sequence_index:02d}_{view.camera.spec.name}": Path(
            view.grounded_path or view.plain_path
        )
        for view in packet.views
    }
    metadata = dict(base_task.metadata)
    metadata["planner_markers"] = [
        marker.model_dump(mode="json") for marker in packet.candidates
    ]
    metadata["candidate_target_groups"] = [
        group.model_dump(mode="json") for group in groups
    ]
    task = base_task.model_copy(
        update={"source_views": source_views, "metadata": metadata}
    )
    inventory = build_source_inventory(task, snapshot, mode="compact")
    inventory_path = phase_dir / "planner_inventories" / f"{record['label']}.json"
    _write_json(inventory_path, inventory)
    return task, {
        "source_step": record["source"],
        "source_sha256": snapshot.source_sha256,
        "planner_packet": _relative(packet_path),
        "planner_inventory": _relative(inventory_path),
        "candidate_group_count": len(groups),
        "candidate_marker_count": len(marker_handles),
        "candidate_groups": [
            {
                "group_id": group.group_id,
                "member_kind": group.member_kind,
                "member_count": len(group.member_handles),
                "semantic_summary": group.semantic_summary,
                "compatible_operations": [
                    operation.value for operation in group.compatible_operations
                ],
            }
            for group in groups
        ],
    }


def _call_paths(trace_dir: Path) -> list[Path]:
    return sorted(trace_dir.glob("**/*_model_call_*.json"))


def _token_totals(paths: list[Path]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        usage = payload.get("usage", {})
        if not isinstance(usage, dict):
            continue
        for name, value in usage.items():
            if isinstance(value, int) and "token" in name:
                totals[name] = totals.get(name, 0) + value
    return dict(sorted(totals.items()))


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if not args.prepare_only and not args.allow_live_models:
        raise RuntimeError("Refusing paid calls without --allow-live-models")
    selected = set(args.task or ())
    unknown = selected - {record["label"] for record in PROTOCOL[args.phase]}
    if unknown:
        raise ValueError(
            f"Unknown labels for {args.phase}: {', '.join(sorted(unknown))}"
        )
    records = [
        record
        for record in PROTOCOL[args.phase]
        if not selected or record["label"] in selected
    ]
    output_root = args.output_dir.expanduser().resolve()
    phase_dir = output_root / args.phase.replace("-", "_")
    if phase_dir.exists() and any(phase_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite phase evidence: {phase_dir}")
    phase_dir.mkdir(parents=True, exist_ok=True)
    api_key = ""
    if not args.prepare_only:
        api_key = load_env_value(
            args.env_file.expanduser().resolve(),
            "OPENAI_API_KEY",
            "GPT_API_KEY",
        )
    results = []
    for index, record in enumerate(records, start=1):
        label = record["label"]
        print(f"[{index}/{len(records)}] Preparing {label}", flush=True)
        task, evidence = _prepare_task(record, args.phase, phase_dir)
        task_record: dict[str, Any] = {
            "label": label,
            "request_id": record["request_id"],
            "instruction": record["instruction"],
            "protocol_role": record["role"],
            **evidence,
        }
        if args.prepare_only:
            task_record["status"] = "prepared"
            results.append(task_record)
            continue
        planner = OpenAIPlanner(
            api_key=api_key,
            model=args.planner_model,
            reasoning_effort="medium",
            inventory_mode="compact",
            output_schema="plan_draft",
            image_detail="high",
        )
        reviewer = None
        if label == "coffee-opening":
            reviewer = ExecutionGuardedReviewer(
                OpenAIVisualReviewer(
                    api_key=api_key,
                    model=args.reviewer_model,
                    reasoning_effort="medium",
                    image_detail="high",
                )
            )
        trace_dir = phase_dir / "runs" / label
        max_attempts = 2 if args.phase == "batch-b" else 1
        print(f"[{index}/{len(records)}] Running {label}", flush=True)
        result = Harness(
            planner=planner,
            reviewer=reviewer,
            max_attempts=max_attempts,
            execute=True,
        ).run(task, trace_dir)
        calls = _call_paths(trace_dir)
        task_record.update(
            {
                "status": result.status.value,
                "failure_stage": result.failure_stage,
                "error": result.error,
                "attempt_count": len(result.attempts),
                "trace_dir": _relative(trace_dir),
                "result_json": _relative(trace_dir / "result.json"),
                "provider_calls": [_relative(path) for path in calls],
                "token_totals": _token_totals(calls),
                "output_step": (
                    _relative(Path(result.execution.output_step_path))
                    if result.execution is not None
                    else None
                ),
                "output_step_sha256": (
                    result.execution.output_step_sha256
                    if result.execution is not None
                    else None
                ),
                "execution_complete": (
                    result.execution.complete if result.execution is not None else None
                ),
                "candidate_reviews": [
                    review.model_dump(mode="json")
                    for review in result.candidate_reviews
                ],
            }
        )
        results.append(task_record)
        print(
            f"[{index}/{len(records)}] {label}: {result.status.value} "
            f"({result.failure_stage or 'complete'})",
            flush=True,
        )
    status_counts: dict[str, int] = {}
    for result in results:
        status = str(result["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    manifest = {
        "experiment": EXPERIMENT_ID,
        "phase": args.phase,
        "protocol_frozen_at_utc": "2026-08-16T00:00:00+00:00",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "development_attempt_limit": 2,
        "confirmation_attempt_limit": 1,
        "planner_model": None if args.prepare_only else args.planner_model,
        "visual_reviewer": args.reviewer_model,
        "visual_review_policy": (
            "only the large coffee profile-cut control receives binary semantic "
            "location review; sub-millimeter finish magnitude is not delegated to "
            "a VLM"
        ),
        "ground_truth_access": "closed during candidate generation",
        "git_state": _git_state(),
        "status_counts": status_counts,
        "tasks": results,
    }
    _write_json(phase_dir / "manifest.json", manifest)
    print(f"Wrote {_relative(phase_dir / 'manifest.json')}", flush=True)


if __name__ == "__main__":
    main()
