#!/usr/bin/env python3
"""Run one public 12-request batch through a streamlined current harness."""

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
from src.harnesses.neuralcad.focused_views import TargetFitFocusRenderer
from src.harnesses.neuralcad.live_models import (
    OpenAIModel,
    OpenAIPlanner,
    load_env_value,
)
from src.harnesses.neuralcad.models import (
    EditTask,
    HarnessResult,
    InteractionPolicy,
)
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
STUDY = ROOT / "experiments/bottleneck_study/batches"
DATA = ROOT / "data/edit_192_external"
APPEARANCE_SOURCE_NAME = {
    "toprightiso": "toprightiso",
    "front": "top",
    "back": "bottom",
    "top": "back",
    "bottom": "front",
    "left": "left",
    "right": "right",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=("A", "B", "C", "D"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--experiment-name", default="milestone28_public48_breadth_v1")
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--preserve-appearance-views", action="store_true")
    parser.add_argument("--allow-host-frame-rebind", action="store_true")
    parser.add_argument("--task", action="append")
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.allow_live_models:
        raise RuntimeError("Live model calls require --allow-live-models")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Frozen batch summary already exists: {summary_path}")
    api_key = load_env_value(args.env_file.resolve(), "GPT_API_KEY", "OPENAI_API_KEY")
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
        case_root = output / "cases" / f"{index:02d}-{_safe(case['request_id'])}"
        summary = case_root / "case_summary.json"
        if summary.is_file():
            records.append(_read(summary))
            continue
        case_root.mkdir(parents=True, exist_ok=True)
        run_dir = _new_run_dir(case_root)
        try:
            record = _run_case(
                case,
                run_dir,
                api_key,
                args.model,
                max_attempts=args.max_attempts,
                preserve_appearance_views=args.preserve_appearance_views,
                experiment_name=args.experiment_name,
                allow_host_frame_rebind=args.allow_host_frame_rebind,
            )
        except Exception as exc:  # noqa: BLE001 - orchestration errors remain evidence
            record = {
                **case,
                "status": "failed",
                "failure_stage": "orchestration",
                "error": f"{type(exc).__name__}: {exc}",
                "causal_class": "orchestration",
                "trace_dir": str(run_dir),
                "prior_incomplete_run_count": len(_prior_runs(case_root)) - 1,
            }
        _write(summary, record)
        records.append(record)
        _write(
            output / "progress.json",
            {
                "batch": args.batch,
                "completed": len(records),
                "selected": len(selected),
                "terminal_counts": _counts(records, "causal_class"),
            },
        )
        print(
            json.dumps(
                {
                    "batch": args.batch,
                    "index": index,
                    "request_id": case["request_id"],
                    "status": record.get("status"),
                    "causal_class": record.get("causal_class"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    payload: dict[str, Any] = {
        "experiment": args.experiment_name,
        "batch": args.batch,
        "created_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "source_only": True,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "policy": {
            "semantic_samples": 1,
            "scout_samples": 1,
            "confirmation_samples": 1,
            "planner_attempts": args.max_attempts,
            "visual_candidate_review": False,
            "certification_repair": False,
            "interaction_enabled": False,
            "max_autonomous_variants": 2,
            "preserve_appearance_views": args.preserve_appearance_views,
            "allow_host_frame_rebind": args.allow_host_frame_rebind,
        },
        "git": _git_state(),
        "case_count": len(records),
        "status_counts": _counts(records, "status"),
        "causal_counts": _counts(records, "causal_class"),
        "failure_stage_counts": _counts(records, "failure_stage"),
        "results": records,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    _write(summary_path, payload)
    print(summary_path)


def _run_case(
    case: dict[str, str],
    run_dir: Path,
    api_key: str,
    model: OpenAIModel,
    *,
    max_attempts: int,
    preserve_appearance_views: bool,
    experiment_name: str,
    allow_host_frame_rebind: bool,
) -> dict[str, Any]:
    task = EditTask(
        request_id=case["request_id"],
        instruction=case["instruction"],
        step_path=Path(case["source_step"]),
        source_views=(
            _appearance_views(Path(case["source_step"]))
            if preserve_appearance_views
            else {}
        ),
        metadata={
            "experiment": experiment_name,
            "batch": case["batch"],
            "difficulty": case["difficulty"],
            "source_only": True,
            "allow_host_frame_rebind": allow_host_frame_rebind,
        },
    )
    planner = OpenAIPlanner(
        api_key,
        model=model,
        reasoning_effort="medium",
        inventory_mode="compact",
        output_schema="auto",
    )
    harness = Harness(
        planner=planner,
        max_attempts=max_attempts,
        execute=True,
        semantic_discovery=SemanticTargetDiscovery(
            OpenAISemanticInterpreter(
                api_key,
                model=model,
                reasoning_effort="medium",
            ),
            GenericSemanticCandidateExpander(),
            render_width_px=700,
            render_height_px=700,
            preserve_input_views=preserve_appearance_views,
        ),
        perception=ActivePerception(
            OpenAIFocusJudge(
                api_key,
                model=model,
                reasoning_effort="low",
                stage="scout",
            ),
            TargetFitFocusRenderer(max_views=3),
            confirmation_judge=OpenAIFocusJudge(
                api_key,
                model=model,
                reasoning_effort="low",
                stage="confirmation",
            ),
            max_hypotheses=3,
            max_focus_views=3,
            scout_samples=1,
            confirmation_samples=1,
        ),
        interaction_policy=InteractionPolicy(enabled=False, max_variants=2),
        certification_repair=False,
    )
    result = harness.run(task, run_dir)
    return _record(case, task, run_dir, result)


def _appearance_views(source_step: Path) -> dict[str, Path]:
    views = {}
    for index, name in enumerate(
        ("toprightiso", "front", "back", "top", "bottom", "left", "right")
    ):
        source_name = APPEARANCE_SOURCE_NAME[name]
        path = source_step.with_name(f"{source_step.stem}_{source_name}.jpg")
        if not path.is_file():
            raise FileNotFoundError(path)
        views[f"{index:02d}_{name}"] = path
    return views


def _record(
    case: dict[str, str],
    task: EditTask,
    run_dir: Path,
    result: HarnessResult,
) -> dict[str, Any]:
    interpretation = _read(run_dir / "semantic_discovery" / "02_interpretation.json")
    hypotheses = [
        item for item in interpretation.get("hypotheses", []) if isinstance(item, dict)
    ]
    packet_path = run_dir / "active_perception" / "04_perception_packet.json"
    packet = (
        PerceptionPacket.model_validate_json(packet_path.read_text())
        if packet_path.is_file()
        else None
    )
    planning_task = _read(run_dir / "planning_task.json")
    grounding = planning_task.get("grounding")
    groups = (
        grounding.get("candidate_groups", []) if isinstance(grounding, dict) else []
    )
    selected_ids = tuple(packet.selected_group_ids) if packet else ()
    selected_groups = [
        _public_group(group)
        for group in groups
        if isinstance(group, dict) and group.get("group_id") in selected_ids
    ]
    execution = result.execution
    certification = result.certification
    model_calls = _model_calls(run_dir)
    plan_operations = (
        [step.operation.value for step in result.plan.steps] if result.plan else []
    )
    record: dict[str, Any] = {
        **case,
        "source_sha256": inspect_step(task).source_sha256,
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "causal_class": _causal_class(result),
        "decision_class": interpretation.get("decision_class"),
        "semantic_queries": [item.get("geometry_query") for item in hypotheses],
        "semantic_roles": [item.get("target_role") for item in hypotheses],
        "candidate_group_count": len(groups),
        "perception_outcome": packet.outcome.value if packet else None,
        "selected_group_ids": list(selected_ids),
        "selected_groups": selected_groups,
        "plan_operations": plan_operations,
        "plan_step_count": len(result.plan.steps) if result.plan else 0,
        "variant_count": len(result.plan_variants),
        "variant_trial_count": len(result.variant_trials),
        "execution_valid": execution.valid if execution else None,
        "execution_complete": execution.complete if execution else None,
        "source_solids": execution.source_solids if execution else None,
        "output_solids": execution.output_solids if execution else None,
        "volume_delta_mm3": execution.volume_delta_mm3 if execution else None,
        "roundtrip_volume_drift_mm3": (
            execution.roundtrip_volume_drift_mm3 if execution else None
        ),
        "certification_status": certification.status.value if certification else None,
        "request_complete": certification.request_complete if certification else False,
        "candidate_disposition": result.candidate_disposition.value,
        "model_calls": model_calls,
        "candidate_step": execution.output_step_path if execution else None,
        "trace_dir": str(run_dir.resolve()),
        "prior_incomplete_run_count": len(_prior_runs(run_dir.parent)) - 1,
    }
    return record


def _causal_class(result: HarnessResult) -> str:
    stage = result.failure_stage or ""
    error = (result.error or "").casefold()
    if result.execution is not None:
        if result.certification and result.certification.request_complete:
            return "complete"
        return "certification_or_semantic_postcondition"
    if result.status.value == "clarification_required":
        return "semantic_grounding_or_design_choice"
    if stage in {"semantic_discovery", "perception", "target_contract"}:
        return "semantic_grounding"
    if stage == "obligation":
        return "semantic_grounding_or_design_choice"
    if stage == "grounding":
        return "planner_or_contract"
    if stage in {"feature_binding", "preflight"}:
        return "planner_or_contract"
    if stage in {"planner", "routing", "parameter_binding", "compilation"}:
        if any(
            phrase in error
            for phrase in (
                "no catalog executor",
                "unsupported",
                "python_fallback",
                "no executable",
            )
        ):
            return "missing_hand"
        return "planner_or_contract"
    if stage == "execution":
        if any(
            phrase in error
            for phrase in ("kernel", "stdfail", "notdone", "invalid geometry")
        ):
            return "kernel_feasibility"
        if "no catalog executor" in error or "unsupported" in error:
            return "missing_hand"
        return "hand_execution"
    return "orchestration_or_unknown"


def _batch_cases(batch: str) -> list[dict[str, str]]:
    csv_rows = pd.read_csv(STUDY / f"batch_{batch}.csv")
    frames = pd.read_parquet(STUDY / f"batch_{batch}.parquet")
    frame_by_request = {str(row["request"]): row for _, row in frames.iterrows()}
    cases = []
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


def _new_run_dir(case_root: Path) -> Path:
    index = len(_prior_runs(case_root)) + 1
    run_dir = case_root / f"run_{index:02d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _prior_runs(case_root: Path) -> list[Path]:
    return sorted(path for path in case_root.glob("run_*") if path.is_dir())


def _public_group(group: dict[str, Any]) -> dict[str, Any]:
    evidence = group.get("source_evidence")
    return {
        "group_id": group.get("group_id"),
        "member_kind": group.get("member_kind"),
        "member_count": len(group.get("member_handles", [])),
        "reference_count": len(group.get("reference_handles", [])),
        "semantic_summary": group.get("semantic_summary"),
        "compatible_operations": group.get("compatible_operations", []),
        "source_evidence": evidence if isinstance(evidence, dict) else {},
    }


def _model_calls(run_dir: Path) -> dict[str, int]:
    calls = [_read(path) for path in sorted(run_dir.rglob("*model_call*.json"))]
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


def _counts(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    output: dict[str, int] = {}
    for record in records:
        value = str(record.get(key) or "none")
        output[value] = output.get(value, 0) + 1
    return dict(sorted(output.items()))


def _flatten(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif hasattr(value, "tolist"):
        yield from _flatten(value.tolist())
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten(item)


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _safe(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value)[
        :72
    ]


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
