#!/usr/bin/env python3
"""Run the source-only deterministic-first versus semantic-first eye ablation."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import (
    ActivePerception,
    EditTask,
    Harness,
    InteractionPolicy,
    OpenAIFocusJudge,
    TargetFitFocusRenderer,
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
from src.harnesses.neuralcad.semantic_interpretation import SemanticInterpretation
from src.harnesses.neuralcad.semantic_interpretation_models import (
    OpenAISemanticInterpreter,
)
from src.harnesses.neuralcad.target_group_discovery import (
    TargetGroupDiscoveryError,
    discover_target_groups,
)
from src.harnesses.neuralcad.trace import canonical_sha256

from experiments.semantic_first_eye.protocol import (
    ARTIFACT_ROOT,
    CASES,
    EXPERIMENT_ID,
    Case,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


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
    parser.add_argument("--task", action="append")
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
    selected = set(args.task or ())
    known = {case.label for case in CASES}
    if selected - known:
        raise ValueError("Unknown tasks: " + ", ".join(sorted(selected - known)))
    cases = tuple(case for case in CASES if not selected or case.label in selected)
    results = [
        _run_case(case, output_dir / "cases" / case.label, api_key, args.model)
        for case in cases
    ]
    payload = {
        "experiment": EXPERIMENT_ID,
        "created_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "ground_truth_opened": False,
        "case_count": len(results),
        "git": _git_state(),
        "results": results,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    _write_json(output_dir / "summary.json", payload)
    print(json.dumps({"output": str(output_dir), "cases": len(results)}, indent=2))


def _run_case(
    case: Case,
    case_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True)
    source = (REPO_ROOT / case.source_step).resolve()
    task = EditTask(
        request_id=case.request_id,
        instruction=case.instruction,
        step_path=source,
        metadata={
            "experiment": EXPERIMENT_ID,
            "experiment_case": case.label,
            "source_only": True,
        },
    )
    snapshot = inspect_step(task)
    deterministic = _deterministic_first(task, snapshot)

    interpreter = OpenAISemanticInterpreter(
        api_key,
        model=model,
        reasoning_effort="medium",
    )
    semantic_result = Harness(
        semantic_discovery=SemanticTargetDiscovery(
            interpreter,
            GenericSemanticCandidateExpander(),
            render_width_px=1000,
            render_height_px=1000,
        )
    ).run(task, case_dir / "semantic")
    semantic_payload = _semantic_payload(case_dir, semantic_result, case)

    focus_payload: dict[str, Any] = {
        "attempted": False,
        "status": "not_attempted",
        "reason": "semantic discovery did not publish a prepared task",
    }
    prepared_path = case_dir / "semantic" / "semantic_discovery_task.json"
    if prepared_path.is_file():
        prepared_task = EditTask.model_validate_json(prepared_path.read_text())
        focus_result = Harness(
            perception=ActivePerception(
                OpenAIFocusJudge(
                    api_key,
                    model=model,
                    reasoning_effort="medium",
                    stage="scout",
                ),
                TargetFitFocusRenderer(max_views=2),
                confirmation_judge=OpenAIFocusJudge(
                    api_key,
                    model=model,
                    reasoning_effort="medium",
                    stage="confirmation",
                ),
                max_hypotheses=3,
                max_focus_views=2,
            ),
            interaction_policy=InteractionPolicy(enabled=False),
        ).run(prepared_task, case_dir / "focus")
        focus_payload = _focus_payload(case_dir, focus_result)

    return {
        "label": case.label,
        "title": case.title,
        "request_id": case.request_id,
        "instruction": case.instruction,
        "source_step": case.source_step,
        "source_sha256": snapshot.source_sha256,
        "source_solids": snapshot.summary.solids,
        "source_faces": snapshot.summary.faces,
        "expected_query": case.expected_query.value,
        "human_semantic_check": list(case.human_semantic_check),
        "deterministic_first": deterministic,
        "semantic_first": semantic_payload,
        "semantic_first_focus": focus_payload,
        "execution_attempted": False,
    }


def _deterministic_first(task: EditTask, snapshot) -> dict[str, Any]:
    try:
        groups = discover_target_groups(task, snapshot)
    except TargetGroupDiscoveryError as exc:
        return {
            "candidate_generation": "failed",
            "candidate_group_count": 0,
            "error": str(exc),
        }
    return {
        "candidate_generation": "succeeded",
        "candidate_group_count": len(groups),
        "groups": [
            {
                "group_id": group.group_id,
                "member_kind": group.member_kind,
                "member_count": len(group.member_handles),
                "semantic_summary": group.semantic_summary,
            }
            for group in groups
        ],
    }


def _semantic_payload(
    case_dir: Path,
    result: HarnessResult,
    case: Case,
) -> dict[str, Any]:
    interpretation_path = (
        case_dir / "semantic" / "semantic_discovery" / "02_interpretation.json"
    )
    interpretation = None
    if interpretation_path.is_file():
        interpretation = SemanticInterpretation.model_validate_json(
            interpretation_path.read_text()
        )
    selected = (
        max(
            interpretation.hypotheses,
            key=lambda item: (item.confidence, item.hypothesis_id),
        )
        if interpretation is not None
        else None
    )
    prepared_path = case_dir / "semantic" / "semantic_discovery_task.json"
    candidate_count = 0
    if prepared_path.is_file():
        prepared = EditTask.model_validate_json(prepared_path.read_text())
        raw_groups = prepared.metadata.get("candidate_target_groups")
        candidate_count = len(raw_groups) if isinstance(raw_groups, list) else 0
    return {
        "status": result.status.value,
        "error": result.error,
        "interpretation_available": interpretation is not None,
        "decision_class": (
            interpretation.decision_class.value if interpretation is not None else None
        ),
        "hypotheses": (
            [item.model_dump(mode="json") for item in interpretation.hypotheses]
            if interpretation is not None
            else []
        ),
        "selected_query": selected.geometry_query.value if selected else None,
        "query_matches_preregistered_rubric": (
            selected.geometry_query == case.expected_query if selected else False
        ),
        "candidate_group_count": candidate_count,
        "interpretation_artifact": _relative(interpretation_path)
        if interpretation_path.is_file()
        else None,
        "candidate_view_packet": _relative(
            case_dir
            / "semantic"
            / "semantic_discovery"
            / "04_candidate_view_packet.json"
        ),
    }


def _focus_payload(case_dir: Path, result: HarnessResult) -> dict[str, Any]:
    packet_path = case_dir / "focus" / "active_perception" / "04_perception_packet.json"
    packet = (
        PerceptionPacket.model_validate_json(packet_path.read_text())
        if packet_path.is_file()
        else None
    )
    return {
        "attempted": True,
        "status": result.status.value,
        "error": result.error,
        "outcome": packet.outcome.value if packet is not None else None,
        "candidate_group_ids": list(packet.report.candidate_group_ids)
        if packet is not None
        else [],
        "selected_group_ids": list(packet.selected_group_ids)
        if packet is not None
        else [],
        "rationale": _decision_rationale(case_dir),
        "focus_views": [
            {
                "name": view.name,
                "path": _relative(Path(view.image_path)),
                "group_ids": list(view.group_ids),
            }
            for view in (packet.focus_views if packet is not None else ())
        ],
        "packet_artifact": _relative(packet_path) if packet_path.is_file() else None,
    }


def _decision_rationale(case_dir: Path) -> str | None:
    perception_dir = case_dir / "focus" / "active_perception"
    candidates = (
        perception_dir / "04_confirmation_decision.json",
        perception_dir / "02_focus_decision.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        raw = json.loads(path.read_text())
        rationale = raw.get("rationale")
        if isinstance(rationale, str):
            return rationale
    return None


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


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
