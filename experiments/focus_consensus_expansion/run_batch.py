#!/usr/bin/env python3
"""Run the frozen multi-sample focus policy on one 12-request batch."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.harnesses.neuralcad.active_perception import ActivePerception, PerceptionPacket
from src.harnesses.neuralcad.active_perception_models import OpenAIFocusJudge
from src.harnesses.neuralcad.certification import ExecutionGuardedReviewer
from src.harnesses.neuralcad.focused_views import TargetFitFocusRenderer
from src.harnesses.neuralcad.live_models import (
    OpenAIModel,
    OpenAIPlanner,
    OpenAIVisualReviewer,
    load_env_value,
)
from src.harnesses.neuralcad.models import EditTask, HarnessResult, InteractionPolicy
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
    SemanticTargetDiscovery,
)
from src.harnesses.neuralcad.semantic_interpretation_models import (
    OpenAISemanticInterpreter,
)
from src.harnesses.neuralcad.trace import canonical_sha256

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments" / "bottleneck_study" / "batches"
DATA = ROOT / "data" / "edit_192_external"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=("B", "C"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--task", action="append")
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.allow_live_models:
        raise RuntimeError("Live model calls require --allow-live-models")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Frozen summary already exists: {summary_path}")
    env_file = args.env_file
    if not env_file.is_absolute():
        env_file = (ROOT / env_file).resolve()
    api_key = load_env_value(env_file, "GPT_API_KEY", "OPENAI_API_KEY")
    cases = _batch_cases(args.batch)
    requested = set(args.task or ())
    unknown = requested - {case["request_id"] for case in cases}
    if unknown:
        raise ValueError("Unknown request IDs: " + ", ".join(sorted(unknown)))
    selected = [
        case for case in cases if not requested or case["request_id"] in requested
    ]
    records = []
    for index, case in enumerate(selected, start=1):
        case_dir = output_dir / "cases" / f"{index:02d}-{_safe(case['request_id'])}"
        case_summary = case_dir / "case_summary.json"
        if case_summary.is_file():
            records.append(_read_json(case_summary))
            continue
        records.append(_run_case(case, case_dir, api_key, args.model))
    payload: dict[str, Any] = {
        "experiment": "focus_consensus_expansion_v1",
        "batch": args.batch,
        "created_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "policy": {
            "scout_samples": 2,
            "confirmation_samples": 2,
            "max_hypotheses": 3,
            "interaction_enabled": False,
            "planner_output": "auto_by_focused_group_count",
            "planner_attempts": 3,
            "visual_review": "execution_guarded",
        },
        "git": _git_state(),
        "case_count": len(records),
        "results": records,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    _write_json(summary_path, payload)
    print(
        json.dumps(
            {"batch": args.batch, "cases": len(records), "output": str(output_dir)},
            indent=2,
        )
    )


def _run_case(
    case: dict[str, str],
    case_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True, exist_ok=False)
    task = EditTask(
        request_id=case["request_id"],
        instruction=case["instruction"],
        step_path=Path(case["source_step"]),
        metadata={
            "experiment": "focus_consensus_expansion_v1",
            "batch": case["batch"],
            "difficulty": case["difficulty"],
            "source_only": True,
        },
    )
    planner = OpenAIPlanner(
        api_key,
        model=model,
        reasoning_effort="medium",
        inventory_mode="compact",
        output_schema="auto",
    )
    reviewer = ExecutionGuardedReviewer(
        OpenAIVisualReviewer(api_key, model=model, reasoning_effort="low")
    )
    harness = Harness(
        planner=planner,
        max_attempts=3,
        execute=True,
        reviewer=reviewer,
        semantic_discovery=SemanticTargetDiscovery(
            OpenAISemanticInterpreter(api_key, model=model, reasoning_effort="medium"),
            GenericSemanticCandidateExpander(),
            render_width_px=900,
            render_height_px=900,
        ),
        perception=ActivePerception(
            OpenAIFocusJudge(
                api_key,
                model=model,
                reasoning_effort="medium",
                stage="scout",
            ),
            TargetFitFocusRenderer(max_views=3),
            confirmation_judge=OpenAIFocusJudge(
                api_key,
                model=model,
                reasoning_effort="medium",
                stage="confirmation",
            ),
            max_hypotheses=3,
            max_focus_views=3,
            scout_samples=2,
            confirmation_samples=2,
        ),
        interaction_policy=InteractionPolicy(enabled=False, max_variants=3),
        certification_repair=True,
    )
    result = harness.run(task, case_dir / "run")
    record = _case_record(case, case_dir, task, result)
    _write_json(case_dir / "case_summary.json", record)
    return record


def _case_record(
    case: dict[str, str],
    case_dir: Path,
    task: EditTask,
    result: HarnessResult,
) -> dict[str, Any]:
    run_dir = case_dir / "run"
    interpretation = _read_json(
        run_dir / "semantic_discovery" / "02_interpretation.json"
    )
    hypotheses = interpretation.get("hypotheses", [])
    chosen = max(
        (item for item in hypotheses if isinstance(item, dict)),
        key=lambda item: (
            float(item.get("confidence", 0.0)),
            str(item.get("hypothesis_id")),
        ),
        default={},
    )
    packet_path = run_dir / "active_perception" / "04_perception_packet.json"
    packet = (
        PerceptionPacket.model_validate_json(packet_path.read_text())
        if packet_path.is_file()
        else None
    )
    groups = _private_groups(run_dir / "semantic_discovery_task.json")
    selected_ids = tuple(packet.selected_group_ids) if packet else ()
    selected = [group for group in groups if group.get("group_id") in selected_ids]
    execution = result.execution
    certification = result.certification
    return {
        **case,
        "source_sha256": inspect_step(task).source_sha256,
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "candidate_disposition": result.candidate_disposition.value,
        "decision_class": interpretation.get("decision_class"),
        "semantic_query": chosen.get("geometry_query"),
        "semantic_role": chosen.get("target_role"),
        "candidate_group_count": len(groups),
        "perception_outcome": packet.outcome.value if packet else None,
        "selected_group_ids": list(selected_ids),
        "selected_groups": [_public_group(group) for group in selected],
        "focus_sample_count": len(
            list((run_dir / "active_perception").glob("02_focus_sample_*.json"))
        ),
        "confirmation_sample_count": len(
            list((run_dir / "active_perception").glob("04_confirmation_sample_*.json"))
        ),
        "plan_operations": [step.operation.value for step in result.plan.steps]
        if result.plan
        else [],
        "variant_count": len(result.plan_variants),
        "variant_trial_count": len(result.variant_trials),
        "execution_valid": execution.valid if execution else None,
        "execution_complete": execution.complete if execution else None,
        "volume_delta_mm3": execution.volume_delta_mm3 if execution else None,
        "certification_status": certification.status.value if certification else None,
        "request_complete": certification.request_complete if certification else False,
        "review_decisions": [
            review.decision.value for review in result.candidate_reviews
        ],
        "attempt_count": len(result.attempts),
        "model_calls": _model_calls(run_dir),
        "source_views": _source_views(run_dir),
        "focus_views": [
            view.image_path for view in (packet.focus_views if packet else ())
        ],
        "candidate_views": _candidate_views(run_dir),
        "candidate_step": execution.output_step_path if execution else None,
        "trace_dir": str(run_dir.resolve()),
    }


def _batch_cases(batch: str) -> list[dict[str, str]]:
    csv_rows = pd.read_csv(STUDY / f"batch_{batch}.csv")
    frames = pd.read_parquet(STUDY / f"batch_{batch}.parquet")
    frame_by_request = {str(row["request"]): row for _, row in frames.iterrows()}
    cases: list[dict[str, str]] = []
    for _, row in csv_rows.iterrows():
        request_id = str(row["request_id"])
        frame = frame_by_request[request_id]
        relative = next(
            value
            for value in _flatten(frame["brep_start_path"])
            if value.endswith(".step")
        )
        source = (DATA / relative).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        cases.append(
            {
                "batch": batch,
                "family": str(row["family"]),
                "request_id": request_id,
                "difficulty": str(row["difficulty"]),
                "operation_tags": str(row["operation_tags"]),
                "instruction": str(row["text"]),
                "source_step": str(source),
            }
        )
    if len(cases) != 12:
        raise ValueError(f"Batch {batch} must contain exactly 12 requests")
    return cases


def _flatten(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif hasattr(value, "tolist"):
        yield from _flatten(value.tolist())
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten(item)


def _private_groups(path: Path) -> list[dict[str, Any]]:
    payload = _read_json(path)
    grounding = payload.get("grounding")
    raw = grounding.get("candidate_groups") if isinstance(grounding, dict) else None
    return (
        [item for item in raw if isinstance(item, dict)]
        if isinstance(raw, list)
        else []
    )


def _public_group(group: dict[str, Any]) -> dict[str, Any]:
    evidence = group.get("source_evidence")
    return {
        "group_id": group.get("group_id"),
        "member_kind": group.get("member_kind"),
        "member_count": len(group.get("member_handles", [])),
        "reference_count": len(group.get("reference_handles", [])),
        "semantic_summary": group.get("semantic_summary"),
        "source_evidence": evidence if isinstance(evidence, dict) else {},
    }


def _model_calls(run_dir: Path) -> dict[str, Any]:
    calls = [_read_json(path) for path in sorted(run_dir.rglob("*model_call*.json"))]
    return {
        "count": len(calls),
        "errors": sum(bool(call.get("error")) for call in calls),
        "duration_ms": sum(int(call.get("duration_ms", 0)) for call in calls),
        "input_tokens": sum(
            _usage(call, "input_tokens", "prompt_tokens") for call in calls
        ),
        "output_tokens": sum(
            _usage(call, "output_tokens", "completion_tokens") for call in calls
        ),
    }


def _usage(call: dict[str, Any], *names: str) -> int:
    usage = call.get("usage")
    if not isinstance(usage, dict):
        return 0
    for name in names:
        value = usage.get(name)
        if isinstance(value, int):
            return value
    return 0


def _source_views(run_dir: Path) -> list[str]:
    return [
        str(path.resolve())
        for path in sorted(
            (run_dir / "semantic_discovery" / "candidate_views").glob("*_targets.png")
        )[:3]
    ]


def _candidate_views(run_dir: Path) -> list[str]:
    packets = sorted(run_dir.glob("review_attempt_*/packet.json"))
    if not packets:
        return []
    packet = _read_json(packets[-1])
    candidate = packet.get("candidate_views")
    views = candidate.get("views") if isinstance(candidate, dict) else None
    return (
        [
            str(Path(view["plain_path"]).resolve())
            for view in views[:3]
            if isinstance(view, dict) and isinstance(view.get("plain_path"), str)
        ]
        if isinstance(views, list)
        else []
    )


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _safe(value: str) -> str:
    return "".join(char if char.isalnum() else "-" for char in value)[:72]


def _git_state() -> dict[str, Any]:
    return {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        ),
    }


if __name__ == "__main__":
    main()
