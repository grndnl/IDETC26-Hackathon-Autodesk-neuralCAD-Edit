#!/usr/bin/env python3
"""Replay the final stored Batch B direct plans without provider calls."""

from __future__ import annotations

import argparse
import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import EditTask, Harness, PlannerMetadata
from src.harnesses.neuralcad.grounded_views import (
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256

from experiments.operation_breadth.offline_replay_cases import (
    OBLIGATIONS,
    STEP_COVERAGE,
    TARGET_AUDIT_LABELS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(
    "experiments/operation_breadth/artifacts/batch_b_plan_draft_v2/manifest.json"
)
DEFAULT_OUTPUT = Path(
    "experiments/operation_breadth/artifacts/milestone11a_offline_replay_v1"
)


class ReplayPlanner:
    """Serve one immutable stored response through the real Harness boundary."""

    name = "offline-stored-plan-replay"
    metadata = PlannerMetadata(model="stored-gpt-5.6-terra-response")

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def propose(self, task, snapshot, feedback):
        return copy.deepcopy(self._payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-views", action="store_true")
    parser.add_argument(
        "--task",
        action="append",
        choices=tuple(OBLIGATIONS),
        help="Replay only this label; repeat to select more than one.",
    )
    return parser.parse_args()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        return (REPO_ROOT / path).resolve()
    if path.exists():
        return path.resolve()
    for anchor in ("experiments", "reports", "data"):
        positions = [index for index, part in enumerate(path.parts) if part == anchor]
        if positions:
            candidate = REPO_ROOT.joinpath(*path.parts[positions[-1] :])
            if candidate.exists():
                return candidate.resolve()
    raise FileNotFoundError(path)


def _final_raw(trace_dir: Path) -> Path:
    candidates = sorted(trace_dir.glob("attempt_*_raw.json"))
    if not candidates:
        raise FileNotFoundError(f"No stored JSON response under {trace_dir}")
    return candidates[-1]


def _with_obligation_audit(label: str, raw: dict[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(raw)
    payload["obligations"] = copy.deepcopy(OBLIGATIONS[label])
    coverage = STEP_COVERAGE[label]
    for step in payload.get("steps", []):
        step["obligation_ids"] = coverage.get(step.get("step_id", ""), [])
    return payload


def _task(
    baseline_task: dict[str, Any],
    source_step: Path,
    label: str,
    *,
    obligation_gate: bool,
) -> EditTask:
    metadata = dict(baseline_task.get("metadata", {}))
    metadata.update(
        {
            "experiment_label": label,
            "offline_replay": True,
            "require_obligation_ledger": obligation_gate,
            "render_target_audit": obligation_gate and label in TARGET_AUDIT_LABELS,
            "target_audit_width_px": 768,
        }
    )
    return EditTask(
        request_id=baseline_task["request_id"],
        instruction=baseline_task["instruction"],
        step_path=source_step,
        metadata=metadata,
    )


def _compilation_normalizations(trace_dir: Path) -> list[dict[str, Any]]:
    compilations = sorted(trace_dir.glob("attempt_*_compilation.json"))
    if not compilations:
        return []
    compilation = _json(compilations[-1])
    return [
        {
            "step_id": step["step_id"],
            "parameter_normalizations": step.get("parameter_normalizations", []),
        }
        for step in compilation["steps"]
        if step.get("parameter_normalizations")
    ]


def _render_candidate_views(
    task: EditTask, result: Any, output_dir: Path
) -> str | None:
    if result.execution is None:
        return None
    packet = build_grounded_view_packet(
        task.model_copy(update={"step_path": Path(result.execution.output_step_path)}),
        canonical_camera_set(),
        output_dir,
        marker_mode="none",
        width=768,
        height=768,
    )
    packet_path = output_dir / "packet.json"
    _write_json(packet_path, packet.model_dump(mode="json"))
    return str(packet_path.resolve())


def _record(
    label: str,
    condition: str,
    baseline_record: dict[str, Any],
    raw_path: Path,
    result: Any,
    trace_dir: Path,
    candidate_packet: str | None,
) -> dict[str, Any]:
    issues = [
        issue.model_dump(mode="json")
        for attempt in result.attempts
        for issue in attempt.issues
    ]
    return {
        "label": label,
        "condition": condition,
        "baseline_status": baseline_record["status"],
        "baseline_failure_stage": baseline_record["failure_stage"],
        "baseline_error": baseline_record["error"],
        "stored_raw_path": str(raw_path.resolve()),
        "stored_raw_sha256": file_sha256(raw_path),
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "attempt_stages": [attempt.terminal_stage for attempt in result.attempts],
        "issue_codes": [issue["code"] for issue in issues],
        "issues": issues,
        "planned_operations": (
            [step.operation.value for step in result.plan.steps]
            if result.plan is not None
            else []
        ),
        "executed_operations": (
            [step.operation.value for step in result.execution.steps]
            if result.execution is not None
            else []
        ),
        "execution": (
            result.execution.model_dump(mode="json")
            if result.execution is not None
            else None
        ),
        "parameter_normalizations": _compilation_normalizations(trace_dir),
        "candidate_view_packet": candidate_packet,
        "target_audit": (
            str((trace_dir / "target_audit_attempt_01/index.json").resolve())
            if (trace_dir / "target_audit_attempt_01/index.json").is_file()
            else None
        ),
        "trace_dir": str(trace_dir.resolve()),
    }


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evidence: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline = _json(BASELINE)
    selected = set(args.task) if args.task else None
    baseline_records = [
        record
        for record in baseline["tasks"]
        if selected is None or record["label"] in selected
    ]
    records: list[dict[str, Any]] = []
    for task_index, baseline_record in enumerate(baseline_records, start=1):
        label = baseline_record["label"]
        source_step = _resolve(baseline_record["source_step"])
        baseline_trace = _resolve(baseline_record["trace_dir"])
        baseline_task = _json(baseline_trace / "task.json")
        raw_path = _final_raw(baseline_trace)
        raw = _json(raw_path)
        for condition, obligation_gate, execute in (
            ("raw_compile", False, False),
            ("obligation_execute", True, True),
        ):
            payload = _with_obligation_audit(label, raw) if obligation_gate else raw
            task = _task(
                baseline_task,
                source_step,
                label,
                obligation_gate=obligation_gate,
            )
            trace_dir = output_dir / condition / "runs" / label
            print(
                f"[{task_index:02d}/{len(baseline_records):02d}] {condition}: {label}",
                flush=True,
            )
            result = Harness(
                planner=ReplayPlanner(payload),
                max_attempts=1,
                execute=execute,
            ).run(task, trace_dir)
            candidate_packet = None
            if not args.skip_views:
                candidate_packet = _render_candidate_views(
                    task,
                    result,
                    output_dir / condition / "candidate_views" / label,
                )
            records.append(
                _record(
                    label,
                    condition,
                    baseline_record,
                    raw_path,
                    result,
                    trace_dir,
                    candidate_packet,
                )
            )

    status_counts: dict[str, dict[str, int]] = {}
    stage_counts: dict[str, dict[str, int]] = {}
    for record in records:
        condition = record["condition"]
        status = record["status"]
        status_counts.setdefault(condition, {})[status] = (
            status_counts.setdefault(condition, {}).get(status, 0) + 1
        )
        stage = record["failure_stage"] or "complete"
        stage_counts.setdefault(condition, {})[stage] = (
            stage_counts.setdefault(condition, {}).get(stage, 0) + 1
        )
    manifest = {
        "experiment": "milestone11a-offline-stored-plan-replay-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_manifest": str(BASELINE),
        "task_count": len(baseline_records),
        "condition_count": 2,
        "model_calls_made": 0,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "batch_d_opened": False,
        "analyst_authored_obligation_audit": True,
        "status_counts": status_counts,
        "stage_counts": stage_counts,
        "records": records,
    }
    _write_json(output_dir / "manifest.json", manifest)
    print(
        json.dumps(
            {"status_counts": status_counts, "stage_counts": stage_counts}, indent=2
        )
    )


if __name__ == "__main__":
    main()
