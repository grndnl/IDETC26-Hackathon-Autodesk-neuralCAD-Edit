#!/usr/bin/env python3
"""Run paired relational focus on the whistle and execute the selected lever."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from experiments.relational_focus_execution.protocol import (
    ARTIFACT_ROOT,
    EXPERIMENT_ID,
    SELECTED_CASES,
)
from experiments.semantic_first_eye.protocol import Case
from src.harnesses.neuralcad import (
    ActivePerception,
    EditTask,
    Harness,
    InteractionPolicy,
    OpenAIFocusJudge,
    PlannerMetadata,
    TargetFitFocusRenderer,
    build_grounded_view_packet,
    canonical_camera_set,
    load_env_value,
)
from src.harnesses.neuralcad.active_perception import PerceptionPacket
from src.harnesses.neuralcad.live_models import OpenAIModel
from src.harnesses.neuralcad.models import HarnessResult
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
    SemanticTargetDiscovery,
)
from src.harnesses.neuralcad.semantic_interpretation_models import (
    OpenAISemanticInterpreter,
)
from src.harnesses.neuralcad.trace import canonical_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]


class SelectedLeverPlanner:
    """Route the visually selected lever terminal into the typed stretch operation."""

    name = "selected-lever-action-adapter-v1"
    metadata = PlannerMetadata(model="deterministic-selected-lever-action-adapter-v1")

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("The frozen selected-lever adapter does not repair")
        active = task.metadata.get("active_perception")
        selected = (
            active.get("selected_group_ids") if isinstance(active, dict) else None
        )
        if not isinstance(selected, list) or len(selected) != 1:
            raise RuntimeError("Lever extension requires one visually selected group")
        return {
            "task_summary": "Extend the visually selected lever by 50 mm.",
            "steps": [
                {
                    "step_id": "extend-selected-lever",
                    "operation": "boolean_add",
                    "target_description": "VLM-selected outward lever cross-section",
                    "target_selector": {
                        "kind": "face",
                        "candidate_group_ids": selected,
                    },
                    "parameters": {
                        "primitive": "face_extrusion",
                        "target_scope": "axial_lever_away_from_body",
                        "extension_mm": 50.0,
                    },
                    "rationale": (
                        "The VLM resolves component identity and cross-section; the "
                        "request explicitly supplies the 50 mm extent change."
                    ),
                }
            ],
            "constraints": [
                "Preserve all non-selected components.",
                "Preserve the selected cross-section profile.",
            ],
            "success_criteria": [
                "The selected owner grows exactly 50 mm along its outward axis.",
                "The assembly remains valid with the same solid count.",
            ],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-terra",
    )
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.allow_live_models:
        raise RuntimeError("Live model calls require --allow-live-models")
    output_dir = (REPO_ROOT / args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Immutable artifact root already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    env_file = args.env_file
    if not env_file.is_absolute():
        env_file = (REPO_ROOT / env_file).resolve()
    api_key = load_env_value(env_file, "GPT_API_KEY", "OPENAI_API_KEY")
    records = [
        _run_case(case, output_dir / "cases" / case.label, api_key, args.model)
        for case in SELECTED_CASES
    ]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "created_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "case_count": len(records),
        "git": _git_state(),
        "results": records,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    _write_json(output_dir / "summary.json", payload)
    print(json.dumps({"output": str(output_dir), "cases": len(records)}, indent=2))


def _run_case(
    case: Case,
    case_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True)
    task = EditTask(
        request_id=case.request_id,
        instruction=case.instruction,
        step_path=(REPO_ROOT / case.source_step).resolve(),
        metadata={
            "experiment": EXPERIMENT_ID,
            "experiment_case": case.label,
            "source_only": True,
        },
    )
    planner = SelectedLeverPlanner() if case.label == "lever-extension" else None
    harness = Harness(
        planner=planner,
        max_attempts=1,
        execute=planner is not None,
        semantic_discovery=SemanticTargetDiscovery(
            OpenAISemanticInterpreter(
                api_key,
                model=model,
                reasoning_effort="medium",
            ),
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
        candidate_task = task.model_copy(
            update={"step_path": Path(result.execution.output_step_path)}
        )
        build_grounded_view_packet(
            candidate_task,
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
    semantic_task_path = run_dir / "semantic_discovery_task.json"
    semantic_task = (
        EditTask.model_validate_json(semantic_task_path.read_text())
        if semantic_task_path.is_file()
        else task
    )
    raw_groups = semantic_task.metadata.get("candidate_target_groups")
    groups = raw_groups if isinstance(raw_groups, list) else []
    selected_ids = list(packet.selected_group_ids) if packet is not None else []
    selected_groups = [
        _public_group(group)
        for group in groups
        if isinstance(group, dict) and group.get("group_id") in selected_ids
    ]
    focus_decisions = []
    for name in ("02_focus_decision.json", "04_confirmation_decision.json"):
        path = run_dir / "active_perception" / name
        if path.is_file():
            focus_decisions.append(json.loads(path.read_text()))
    execution = result.execution.model_dump(mode="json") if result.execution else None
    postconditions = _lever_postconditions(task, result) if result.execution else []
    return {
        "label": case.label,
        "title": case.title,
        "instruction": case.instruction,
        "source_step": case.source_step,
        "source_sha256": inspect_step(task).source_sha256,
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "candidate_group_count": len(groups),
        "relation_axes": sorted(
            {
                evidence.get("relation_axis")
                for group in groups
                if isinstance(group, dict)
                and isinstance((evidence := group.get("source_evidence")), dict)
                and isinstance(evidence.get("relation_axis"), str)
            }
        ),
        "selected_group_ids": selected_ids,
        "selected_groups": selected_groups,
        "focus_decisions": focus_decisions,
        "focus_views": [
            {
                "name": view.name,
                "path": _relative(Path(view.image_path)),
                "group_ids": list(view.group_ids),
            }
            for view in (packet.focus_views if packet else ())
        ],
        "execution": execution,
        "postconditions": postconditions,
        "candidate_step": (
            _relative(Path(result.execution.output_step_path))
            if result.execution
            else None
        ),
        "candidate_view_packet": (
            _relative(case_dir / "candidate_views" / "packet.json")
            if result.execution
            else None
        ),
        "trace_dir": _relative(run_dir),
    }


def _public_group(group: dict[str, Any]) -> dict[str, Any]:
    evidence = group.get("source_evidence")
    return {
        "group_id": group.get("group_id"),
        "member_count": len(group.get("member_handles", [])),
        "reference_count": len(group.get("reference_handles", [])),
        "semantic_summary": group.get("semantic_summary"),
        "source_evidence": evidence if isinstance(evidence, dict) else {},
    }


def _lever_postconditions(
    task: EditTask,
    result: HarnessResult,
) -> list[dict[str, Any]]:
    assert result.execution is not None
    source = cast(cq.Shape, cq.importers.importStep(str(task.step_path)).val())
    output = cast(
        cq.Shape,
        cq.importers.importStep(result.execution.output_step_path).val(),
    )
    step = result.execution.steps[0]
    applied = step.applied_parameters
    checks = (
        (
            "same_solid_count",
            len(source.Solids()) == len(output.Solids()),
            len(source.Solids()),
            len(output.Solids()),
        ),
        (
            "valid_output",
            bool(output.isValid()),
            True,
            bool(output.isValid()),
        ),
        (
            "exact_owner_extent_delta_mm",
            applied.get("axis_extent_delta_mm") == 50.0,
            50.0,
            applied.get("axis_extent_delta_mm"),
        ),
        (
            "selected_target_applied",
            tuple(step.applied_target_handles) == tuple(step.target_handles),
            list(step.target_handles),
            list(step.applied_target_handles),
        ),
    )
    return [
        {"code": code, "passed": passed, "expected": expected, "observed": observed}
        for code, passed, expected, observed in checks
    ]


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _git_state() -> dict[str, Any]:
    return {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip(),
        "dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
            ).strip()
        ),
    }


if __name__ == "__main__":
    main()
