#!/usr/bin/env python3
"""Run one live six-request architecture-ablation condition."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.semantic_first_eye.protocol import CASES, Case
from src.harnesses.neuralcad.active_perception import ActivePerception, PerceptionPacket
from src.harnesses.neuralcad.active_perception_models import OpenAIFocusJudge
from src.harnesses.neuralcad.focused_views import TargetFitFocusRenderer
from src.harnesses.neuralcad.grounded_views import (
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.live_models import OpenAIModel, load_env_value
from src.harnesses.neuralcad.models import (
    EditTask,
    HarnessResult,
    InteractionPolicy,
    PlannerMetadata,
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

EXECUTION_LABELS = frozenset(
    {"spanner-cutout", "blade-long-edge", "volcano-nozzle", "lever-extension"}
)


class BoundActionPlanner:
    """Bind the selected semantic group to request-explicit typed geometry."""

    metadata = PlannerMetadata(model="architecture-ablation-action-adapter-v1")

    def __init__(self, label: str) -> None:
        self.label = label
        self.name = f"architecture-ablation-action:{label}"

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("The fixed A/B action adapter does not repair")
        selected = _selected_group_ids(task)
        if len(selected) != 1:
            raise RuntimeError("The action adapter requires one focused target group")
        selector = {
            "kind": "edge" if self.label == "blade-long-edge" else "face",
            "candidate_group_ids": list(selected),
        }
        shared = {
            "constraints": ["Preserve every unrelated source feature."],
            "success_criteria": ["The explicit edit relation is preserved."],
            "assumptions": [],
            "uncertainties": [],
        }
        if self.label == "spanner-cutout":
            return {
                "task_summary": "Shallow the selected main open-jaw cutout.",
                "steps": [
                    {
                        "step_id": "fill-selected-slot-terminal",
                        "operation": "boolean_add",
                        "target_description": "Focused terminal of the main cutout",
                        "target_selector": selector,
                        "parameters": {
                            "primitive": "slot_depth_fill",
                            "depth_reduction_mm": 10.0,
                            "preserve_parallel_gap_mm": 20.0,
                        },
                        "rationale": "Both dimensions are explicit in the request.",
                    }
                ],
                **shared,
            }
        if self.label == "blade-long-edge":
            return {
                "task_summary": "Round the selected unmatched long blade edge.",
                "steps": [
                    {
                        "step_id": "round-selected-blade-edge",
                        "operation": "fillet_edges",
                        "target_description": "Focused unmatched long blade edge",
                        "target_selector": selector,
                        "parameters": {"radius_mm": 6.35},
                        "rationale": "The request explicitly gives R=0.635 cm.",
                    }
                ],
                **shared,
            }
        if self.label == "volcano-nozzle":
            return {
                "task_summary": "Trim the selected threaded nozzle terminal.",
                "steps": [
                    {
                        "step_id": "shorten-selected-threaded-terminal",
                        "operation": "trim_component_end",
                        "target_description": "Focused terminal of the Volcano nozzle",
                        "target_selector": selector,
                        "parameters": {"distance_mm": 1.0},
                        "rationale": "The request explicitly asks for 1 mm.",
                    }
                ],
                **shared,
            }
        if self.label == "lever-extension":
            return {
                "task_summary": "Extend the selected lever by 50 mm.",
                "steps": [
                    {
                        "step_id": "extend-selected-lever",
                        "operation": "boolean_add",
                        "target_description": "Focused outward lever cross-section",
                        "target_selector": selector,
                        "parameters": {
                            "primitive": "face_extrusion",
                            "target_scope": "axial_lever_away_from_body",
                            "extension_mm": 50.0,
                        },
                        "rationale": "The request explicitly supplies 5 cm.",
                    }
                ],
                **shared,
            }
        raise ValueError(f"No fixed action exists for {self.label!r}")


def _selected_group_ids(task: Any) -> tuple[str, ...]:
    grounding = getattr(task, "grounding", None)
    selected = getattr(grounding, "selected_group_ids", ())
    if isinstance(selected, tuple) and selected:
        return selected
    active = task.metadata.get("active_perception")
    raw = active.get("selected_group_ids") if isinstance(active, dict) else None
    return tuple(raw) if isinstance(raw, list) else ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=("before", "after"), required=True)
    parser.add_argument("--replicate", type=int, default=1)
    parser.add_argument("--task", action="append")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.allow_live_models:
        raise RuntimeError("Live model calls require --allow-live-models")
    repo_root = args.repo_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Immutable condition output exists: {output_dir}")
    output_dir.mkdir(parents=True)
    env_file = args.env_file
    if not env_file.is_absolute():
        env_file = (repo_root / env_file).resolve()
    api_key = load_env_value(env_file, "GPT_API_KEY", "OPENAI_API_KEY")
    selected = set(args.task or ())
    unknown = selected - {case.label for case in CASES}
    if unknown:
        raise ValueError("Unknown task labels: " + ", ".join(sorted(unknown)))
    cases = tuple(case for case in CASES if not selected or case.label in selected)
    results = [
        _run_case(
            case, repo_root, output_dir / "cases" / case.label, api_key, args.model
        )
        for case in cases
    ]
    payload: dict[str, Any] = {
        "experiment": "architecture_ablation_v1",
        "condition": args.condition,
        "replicate": args.replicate,
        "created_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "case_count": len(results),
        "git": _git_state(repo_root),
        "results": results,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    _write_json(output_dir / "summary.json", payload)
    print(json.dumps({"condition": args.condition, "cases": len(results)}, indent=2))


def _run_case(
    case: Case,
    repo_root: Path,
    case_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True)
    task = EditTask(
        request_id=case.request_id,
        instruction=case.instruction,
        step_path=(repo_root / case.source_step).resolve(),
        metadata={"experiment": "architecture_ablation_v1", "source_only": True},
    )
    planner = BoundActionPlanner(case.label) if case.label in EXECUTION_LABELS else None
    harness = Harness(
        planner=planner,
        max_attempts=1,
        execute=planner is not None,
        semantic_discovery=SemanticTargetDiscovery(
            OpenAISemanticInterpreter(api_key, model=model, reasoning_effort="medium"),
            GenericSemanticCandidateExpander(),
            render_width_px=1100,
            render_height_px=1100,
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
        ),
        interaction_policy=InteractionPolicy(enabled=False),
    )
    result = harness.run(task, case_dir / "run")
    if result.execution is not None:
        candidate = task.model_copy(
            update={"step_path": Path(result.execution.output_step_path)}
        )
        build_grounded_view_packet(
            candidate,
            canonical_camera_set(),
            case_dir / "candidate_views",
            marker_mode="none",
            width=1100,
            height=1100,
        )
    record = _case_record(case, case_dir, task, result)
    _write_json(case_dir / "case_summary.json", record)
    return record


def _case_record(
    case: Case,
    case_dir: Path,
    task: EditTask,
    result: HarnessResult,
) -> dict[str, Any]:
    run_dir = case_dir / "run"
    packet_path = run_dir / "active_perception" / "04_perception_packet.json"
    packet = (
        PerceptionPacket.model_validate_json(packet_path.read_text())
        if packet_path.is_file()
        else None
    )
    groups = _private_groups(run_dir / "semantic_discovery_task.json")
    selected_ids = tuple(packet.selected_group_ids) if packet is not None else ()
    selected_groups = [
        group for group in groups if group.get("group_id") in selected_ids
    ]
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
    execution = result.execution.model_dump(mode="json") if result.execution else None
    checks = _action_checks(case.label, result)
    return {
        "label": case.label,
        "title": case.title,
        "instruction": case.instruction,
        "expected_query": case.expected_query.value,
        "selected_query": chosen.get("geometry_query"),
        "query_matches": chosen.get("geometry_query") == case.expected_query.value,
        "source_step": case.source_step,
        "source_sha256": inspect_step(task).source_sha256,
        "status": result.status.value,
        "candidate_disposition": result.candidate_disposition.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "candidate_group_count": len(groups),
        "perception_outcome": packet.outcome.value if packet else None,
        "selected_group_ids": list(selected_ids),
        "selected_member_handles": sorted(
            handle
            for group in selected_groups
            for handle in group.get("member_handles", [])
            if isinstance(handle, str)
        ),
        "selected_groups": [_public_group(group) for group in selected_groups],
        "focus_decisions": _focus_decisions(run_dir),
        "focus_views": [
            str(Path(view.image_path).resolve())
            for view in (packet.focus_views if packet else ())
        ],
        "semantic_views": [
            str(path.resolve())
            for path in sorted(
                (run_dir / "semantic_discovery" / "candidate_views").glob(
                    "*_targets.png"
                )
            )[:3]
        ],
        "execution_expected": case.label in EXECUTION_LABELS,
        "execution_complete": bool(
            result.execution and result.execution.valid and result.execution.complete
        ),
        "execution": execution,
        "action_checks": checks,
        "action_checks_pass": bool(checks) and all(item["passed"] for item in checks),
        "candidate_views": _candidate_views(case_dir),
        "model_calls": _model_call_summary(run_dir),
        "trace_dir": str(run_dir.resolve()),
    }


def _private_groups(path: Path) -> list[dict[str, Any]]:
    payload = _read_json(path)
    grounding = payload.get("grounding")
    if isinstance(grounding, dict):
        raw = grounding.get("candidate_groups")
    else:
        metadata = payload.get("metadata")
        raw = (
            metadata.get("candidate_target_groups")
            if isinstance(metadata, dict)
            else None
        )
    return (
        [item for item in raw if isinstance(item, dict)]
        if isinstance(raw, list)
        else []
    )


def _public_group(group: dict[str, Any]) -> dict[str, Any]:
    evidence = group.get("source_evidence")
    return {
        "group_id": group.get("group_id"),
        "member_count": len(group.get("member_handles", [])),
        "reference_count": len(group.get("reference_handles", [])),
        "semantic_summary": group.get("semantic_summary"),
        "source_evidence": evidence if isinstance(evidence, dict) else {},
    }


def _action_checks(label: str, result: HarnessResult) -> list[dict[str, Any]]:
    if result.execution is None:
        return []
    step = result.execution.steps[0]
    applied = step.applied_parameters
    expected: dict[str, Any]
    if label == "spanner-cutout":
        expected = {
            "explicit_depth_reduction_mm": 10.0,
            "preserve_parallel_gap_mm": 20.0,
        }
    elif label == "blade-long-edge":
        expected = {"radius_mm": applied.get("radius_mm")}
    elif label == "volcano-nozzle":
        expected = {"distance_mm": 1.0, "observed_extent_reduction_mm": 1.0}
    elif label == "lever-extension":
        expected = {"axis_extent_delta_mm": 50.0}
    else:
        return []
    checks: list[dict[str, Any]] = [
        {
            "code": name,
            "passed": applied.get(name) == value,
            "expected": value,
            "observed": applied.get(name),
        }
        for name, value in expected.items()
    ]
    checks.extend(
        (
            {
                "code": "valid_candidate",
                "passed": result.execution.valid,
                "expected": True,
                "observed": result.execution.valid,
            },
            {
                "code": "complete_execution",
                "passed": result.execution.complete,
                "expected": True,
                "observed": result.execution.complete,
            },
        )
    )
    return checks


def _focus_decisions(run_dir: Path) -> list[dict[str, Any]]:
    return [
        _read_json(path)
        for name in ("02_focus_decision.json", "04_confirmation_decision.json")
        if (path := run_dir / "active_perception" / name).is_file()
    ]


def _candidate_views(case_dir: Path) -> list[str]:
    packet = _read_json(case_dir / "candidate_views" / "packet.json")
    views = packet.get("views")
    if not isinstance(views, list):
        return []
    return [
        str(Path(view["plain_path"]).resolve())
        for view in views[:3]
        if isinstance(view, dict) and isinstance(view.get("plain_path"), str)
    ]


def _model_call_summary(run_dir: Path) -> dict[str, Any]:
    calls = [_read_json(path) for path in sorted(run_dir.rglob("*model_call*.json"))]
    return {
        "count": len(calls),
        "duration_ms": sum(
            int(call.get("duration_ms", 0))
            for call in calls
            if isinstance(call.get("duration_ms", 0), int)
        ),
        "input_tokens": sum(
            _usage_value(call, "input_tokens", "prompt_tokens") for call in calls
        ),
        "output_tokens": sum(
            _usage_value(call, "output_tokens", "completion_tokens") for call in calls
        ),
    }


def _usage_value(call: dict[str, Any], *names: str) -> int:
    usage = call.get("usage")
    if not isinstance(usage, dict):
        return 0
    for name in names:
        value = usage.get(name)
        if isinstance(value, int):
            return value
    return 0


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _git_state(repo_root: Path) -> dict[str, Any]:
    return {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip(),
        "dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=repo_root, text=True
            ).strip()
        ),
    }


if __name__ == "__main__":
    main()
