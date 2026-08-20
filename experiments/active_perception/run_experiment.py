#!/usr/bin/env python3
"""Run the three progressive Milestone 14 active-perception rounds."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import (
    ActivePerception,
    CanonicalViewEvidence,
    EditTask,
    FocusDecision,
    FocusOutcome,
    FocusRequest,
    Harness,
    OpenAIFocusJudge,
    OpenAIPlanner,
    PerceptionPacket,
    TargetFitFocusRenderer,
    build_grounded_view_packet,
    canonical_camera_set,
    load_env_value,
)
from src.harnesses.neuralcad.active_perception import FocusRender
from src.harnesses.neuralcad.candidate_groups import load_candidate_target_groups
from src.harnesses.neuralcad.live_models import OpenAIModel
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.target_group_discovery import (
    candidate_marker_handles,
    discover_target_groups,
)
from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

from experiments.active_perception.protocol import (
    EXPERIMENT_ID,
    ROUND_SPECS,
    Case,
    Round,
    RoundSpec,
    artifact_dir,
    round_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _ReplayFocusJudge:
    """Replay a frozen Round 2 target choice without another paid call."""

    name = "frozen-round2-focus-replay"

    def __init__(self, decision: FocusDecision) -> None:
        self._decision = decision

    def choose(self, request: FocusRequest) -> FocusDecision:
        return self._decision.model_copy(
            update={"source_sha256": request.source_sha256}
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=tuple(item.value for item in Round))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-terra",
    )
    parser.add_argument("--allow-live-models", action="store_true")
    parser.add_argument(
        "--task",
        action="append",
        help="Limit this round to one case label; repeat to select more cases.",
    )
    return parser.parse_args()


def _write_json(path: Path, value: object) -> None:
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


def _git_state() -> dict[str, object]:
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
    untracked_output = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    ).stdout
    untracked_paths = tuple(
        sorted(Path(raw.decode()) for raw in untracked_output.split(b"\0") if raw)
    )
    untracked_sha256 = {
        str(path): file_sha256(REPO_ROOT / path)
        for path in untracked_paths
        if (REPO_ROOT / path).is_file()
    }
    return {
        "commit": commit,
        "dirty": bool(diff or untracked_sha256),
        "working_diff_sha256": canonical_sha256({"diff": diff}),
        "untracked_file_sha256": untracked_sha256,
        "working_tree_evidence_sha256": canonical_sha256(
            {"tracked_diff": diff, "untracked_file_sha256": untracked_sha256}
        ),
    }


def _select_cases(spec: RoundSpec, labels: list[str] | None) -> tuple[Case, ...]:
    selected = set(labels or ())
    known = {case.label for case in spec.cases}
    unknown = selected - known
    if unknown:
        raise ValueError("Unknown case labels: " + ", ".join(sorted(unknown)))
    return tuple(case for case in spec.cases if not selected or case.label in selected)


def _base_task(case: Case) -> EditTask:
    source = (REPO_ROOT / case.source).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    return EditTask(
        request_id=case.request_id,
        instruction=case.instruction,
        step_path=source,
        metadata={
            "experiment": EXPERIMENT_ID,
            "experiment_label": case.label,
            "source_only": True,
            "allow_python_fallback": False,
            "require_obligation_ledger": True,
            "render_target_audit": True,
            "target_audit_width_px": 900,
        },
    )


def _prepare_case(case: Case, case_dir: Path) -> tuple[EditTask, dict[str, Any]]:
    base_task = _base_task(case)
    source_snapshot = inspect_step(base_task)
    groups = discover_target_groups(base_task, source_snapshot)
    marker_handles = candidate_marker_handles(groups)
    if not marker_handles:
        raise RuntimeError(f"No visual markers were discovered for {case.label}")
    packet = build_grounded_view_packet(
        base_task,
        canonical_camera_set(),
        case_dir / "global_views",
        marker_mode="handles",
        candidate_handles=marker_handles,
        width=1200,
        height=1200,
    )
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
    snapshot = inspect_step(task)
    _write_json(case_dir / "task.json", task.model_dump(mode="json"))
    _write_json(case_dir / "snapshot.json", snapshot.model_dump(mode="json"))
    _write_json(case_dir / "global_view_packet.json", packet.model_dump(mode="json"))
    return task, {
        "source_sha256": snapshot.source_sha256,
        "candidate_group_count": len(groups),
        "candidate_marker_count": len(marker_handles),
        "candidate_groups": [
            {
                "group_id": group.group_id,
                "member_kind": group.member_kind,
                "member_count": len(group.member_handles),
                "semantic_summary": group.semantic_summary,
            }
            for group in groups
        ],
        "global_views": [
            {
                "name": view.camera.spec.name,
                "plain_path": _relative(Path(view.plain_path)),
                "grounded_path": _relative(Path(view.grounded_path or view.plain_path)),
            }
            for view in packet.views
        ],
    }


def _write_call_records(case_dir: Path, prefix: str, adapter: object) -> list[str]:
    drain = getattr(adapter, "drain_call_records", None)
    if not callable(drain):
        return []
    paths: list[str] = []
    for index, record in enumerate(drain(), start=1):
        path = case_dir / f"{prefix}_model_call_{index:02d}.json"
        _write_json(path, record.model_dump(mode="json"))
        paths.append(_relative(path))
    return paths


def _oracle_evidence(case: Case, group_ids: tuple[str, ...]) -> dict[str, object]:
    oracle = set(case.oracle_group_ids)
    observed = set(group_ids)
    return {
        "oracle_group_ids": list(case.oracle_group_ids),
        "oracle_basis": case.oracle_basis,
        "contains_oracle": bool(oracle & observed),
        "exact_oracle": observed == oracle,
    }


def _run_scout(
    spec: RoundSpec,
    cases: tuple[Case, ...],
    output_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] Scout: {case.label}", flush=True)
        case_dir = output_dir / "cases" / case.label
        case_dir.mkdir(parents=True)
        task, preparation = _prepare_case(case, case_dir)
        snapshot = inspect_step(task)
        judge = OpenAIFocusJudge(
            api_key=api_key,
            model=model,
            stage="scout",
            reasoning_effort="medium",
            image_detail="high",
        )
        perception = ActivePerception(
            judge,
            TargetFitFocusRenderer(max_views=2),
            max_hypotheses=3,
            max_focus_views=2,
        )
        packet = perception.perceive(task, snapshot, case_dir / "perception")
        calls = _write_call_records(case_dir, "scout", perception)
        record = {
            "label": case.label,
            "request_id": case.request_id,
            "instruction": case.instruction,
            "role": case.role,
            "expected_bottleneck": case.expected_bottleneck,
            **preparation,
            "outcome": packet.outcome.value,
            "shortlist_group_ids": list(packet.selected_group_ids),
            "rationale": json.loads(
                (case_dir / "perception" / "02_focus_decision.json").read_text()
            )["rationale"],
            "focus_views": [
                {
                    "name": view.name,
                    "parent_view_name": view.parent_view_name,
                    "image_path": _relative(Path(view.image_path)),
                    "group_ids": list(view.group_ids),
                }
                for view in packet.focus_views
            ],
            "provider_calls": calls,
            **_oracle_evidence(case, packet.selected_group_ids),
        }
        _write_json(case_dir / "round_result.json", record)
        results.append(record)
    return results


def _load_round1_case(case: Case) -> tuple[EditTask, PerceptionPacket]:
    root = artifact_dir(REPO_ROOT, ROUND_SPECS[Round.SCOUT]) / "cases" / case.label
    task = EditTask.model_validate_json((root / "task.json").read_text())
    packet = PerceptionPacket.model_validate_json(
        (root / "perception" / "04_perception_packet.json").read_text()
    )
    return task, packet


def _confirmation_request(
    task: EditTask,
    packet: PerceptionPacket,
    focused_views: tuple[FocusRender, ...],
) -> FocusRequest:
    selected = set(packet.selected_group_ids)
    return FocusRequest(
        request_id=task.request_id,
        instruction=task.instruction,
        source_sha256=packet.source_sha256,
        canonical_views=tuple(
            CanonicalViewEvidence(
                name=view.name,
                image_path=view.image_path,
                image_sha256=file_sha256(Path(view.image_path)),
            )
            for view in focused_views
        ),
        hypotheses=tuple(
            hypothesis
            for hypothesis in packet.hypotheses
            if hypothesis.group_id in selected
        ),
    )


def _run_confirmation(
    spec: RoundSpec,
    cases: tuple[Case, ...],
    output_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] Confirm: {case.label}", flush=True)
        case_dir = output_dir / "cases" / case.label
        case_dir.mkdir(parents=True)
        task, scout = _load_round1_case(case)
        snapshot = inspect_step(task)
        groups_by_id = load_candidate_target_groups(task, snapshot)
        selected_groups = tuple(
            groups_by_id[group_id] for group_id in scout.selected_group_ids
        )
        focused_views = tuple(
            TargetFitFocusRenderer(max_views=2).render(
                task,
                snapshot,
                selected_groups,
                case_dir / "target_aligned_focus",
            )
        )
        request = _confirmation_request(task, scout, focused_views)
        _write_json(
            case_dir / "01_confirmation_request.json", request.model_dump(mode="json")
        )
        calls: list[str] = []
        if scout.outcome == FocusOutcome.FOCUSED:
            decision = FocusDecision(
                source_sha256=scout.source_sha256,
                outcome=FocusOutcome.FOCUSED,
                group_ids=scout.selected_group_ids,
                rationale="One source-frozen candidate existed; no second VLM call was needed.",
            )
            decision_mode = "single_candidate_passthrough"
        elif scout.outcome == FocusOutcome.AMBIGUOUS:
            judge = OpenAIFocusJudge(
                api_key=api_key,
                model=model,
                stage="confirmation",
                reasoning_effort="high",
                image_detail="high",
            )
            decision = judge.choose(request)
            calls = _write_call_records(case_dir, "confirmation", judge)
            decision_mode = "focused_vlm_confirmation"
        else:
            decision = FocusDecision(
                source_sha256=scout.source_sha256,
                outcome=FocusOutcome.UNAVAILABLE,
                rationale="Round 1 did not produce a focusable shortlist.",
            )
            decision_mode = "scout_unavailable"
        _write_json(
            case_dir / "02_confirmation_decision.json", decision.model_dump(mode="json")
        )
        record = {
            "label": case.label,
            "request_id": case.request_id,
            "instruction": case.instruction,
            "role": case.role,
            "scout_outcome": scout.outcome.value,
            "scout_group_ids": list(scout.selected_group_ids),
            "decision_mode": decision_mode,
            "outcome": decision.outcome.value,
            "selected_group_ids": list(decision.group_ids),
            "rationale": decision.rationale,
            "focus_views": [
                {
                    "name": view.name,
                    "parent_view_name": view.parent_view_name,
                    "image_path": _relative(Path(view.image_path)),
                    "group_ids": list(view.group_ids),
                }
                for view in focused_views
            ],
            "provider_calls": calls,
            **_oracle_evidence(case, decision.group_ids),
        }
        _write_json(case_dir / "round_result.json", record)
        results.append(record)
    return results


def _load_confirmation(case: Case) -> FocusDecision:
    path = (
        artifact_dir(REPO_ROOT, ROUND_SPECS[Round.FOCUS_CONFIRMATION])
        / "cases"
        / case.label
        / "02_confirmation_decision.json"
    )
    return FocusDecision.model_validate_json(path.read_text())


def _consensus_decision(
    scout: PerceptionPacket,
    confirmation: FocusDecision,
) -> tuple[FocusDecision, str]:
    if confirmation.outcome != FocusOutcome.FOCUSED:
        return confirmation, "confirmation_not_unique"
    if scout.outcome == FocusOutcome.FOCUSED:
        if scout.selected_group_ids == confirmation.group_ids:
            return confirmation, "single_candidate_stable"
        retained = tuple(
            dict.fromkeys((*scout.selected_group_ids, *confirmation.group_ids))
        )
        return (
            FocusDecision(
                source_sha256=confirmation.source_sha256,
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=retained,
                rationale="Single-candidate scout and confirmation disagreed.",
            ),
            "single_candidate_disagreement",
        )
    if scout.outcome == FocusOutcome.AMBIGUOUS:
        scout_first = scout.selected_group_ids[:1]
        if confirmation.group_ids == scout_first:
            return confirmation, "scout_rank1_confirmed"
        retained = tuple(dict.fromkeys((*scout_first, *confirmation.group_ids)))
        return (
            FocusDecision(
                source_sha256=confirmation.source_sha256,
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=retained,
                rationale=(
                    "Global scout and target-aligned confirmation selected different "
                    "first choices; execution is withheld instead of guessing."
                ),
            ),
            "cross_view_disagreement",
        )
    return confirmation, "scout_unavailable"


def _run_grounded_planning(
    spec: RoundSpec,
    cases: tuple[Case, ...],
    output_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] Act: {case.label}", flush=True)
        case_dir = output_dir / "cases" / case.label
        case_dir.mkdir(parents=True)
        task, scout = _load_round1_case(case)
        confirmation = _load_confirmation(case)
        decision, consensus_rule = _consensus_decision(scout, confirmation)
        base = {
            "label": case.label,
            "request_id": case.request_id,
            "instruction": case.instruction,
            "role": case.role,
            "scout_group_ids": list(scout.selected_group_ids),
            "confirmation_group_ids": list(confirmation.group_ids),
            "consensus_rule": consensus_rule,
            "grounding_outcome": decision.outcome.value,
            "selected_group_ids": list(decision.group_ids),
            **_oracle_evidence(case, decision.group_ids),
        }
        if decision.outcome != FocusOutcome.FOCUSED:
            record = {
                **base,
                "status": "localization_ambiguous",
                "failure_stage": "perception",
                "error": decision.rationale,
                "trace_dir": None,
                "output_step": None,
            }
            _write_json(case_dir / "round_result.json", record)
            results.append(record)
            continue
        perception = ActivePerception(
            _ReplayFocusJudge(decision),
            TargetFitFocusRenderer(max_views=2),
            max_hypotheses=3,
            max_focus_views=2,
        )
        planner = OpenAIPlanner(
            api_key=api_key,
            model=model,
            reasoning_effort="medium",
            inventory_mode="compact",
            output_schema="plan_draft",
            image_detail="high",
        )
        trace_dir = case_dir / "run"
        result = Harness(
            planner=planner,
            perception=perception,
            execute=True,
            max_attempts=1,
        ).run(task, trace_dir)
        record = {
            **base,
            "status": result.status.value,
            "failure_stage": result.failure_stage,
            "error": result.error,
            "trace_dir": _relative(trace_dir),
            "perception_artifact": (
                _relative(Path(result.perception_artifact))
                if result.perception_artifact
                else None
            ),
            "plan_operation": (
                [step.operation.value for step in result.plan.steps]
                if result.plan is not None
                else []
            ),
            "planned_target_group_ids": (
                [
                    list(step.target_selector.candidate_group_ids)
                    for step in result.plan.steps
                    if step.target_selector is not None
                ]
                if result.plan is not None
                else []
            ),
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
                result.execution.complete if result.execution is not None else False
            ),
        }
        _write_json(case_dir / "round_result.json", record)
        results.append(record)
    return results


def _status_counts(results: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        value = str(result.get(key, "unknown"))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if not args.allow_live_models:
        raise RuntimeError("Refusing paid model calls without --allow-live-models")
    round_id = Round(args.round)
    spec = ROUND_SPECS[round_id]
    cases = _select_cases(spec, args.task)
    output_dir = (args.output_dir or artifact_dir(REPO_ROOT, spec)).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Artifact directory must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_env_value(
        args.env_file.expanduser().resolve(),
        "OPENAI_API_KEY",
        "GPT_API_KEY",
    )
    if round_id == Round.SCOUT:
        results = _run_scout(spec, cases, output_dir, api_key, args.model)
        status_key = "outcome"
    elif round_id == Round.FOCUS_CONFIRMATION:
        results = _run_confirmation(spec, cases, output_dir, api_key, args.model)
        status_key = "outcome"
    else:
        results = _run_grounded_planning(spec, cases, output_dir, api_key, args.model)
        status_key = "status"
    call_count = sum(len(result.get("provider_calls", [])) for result in results)
    if round_id == Round.GROUNDED_PLANNING:
        call_count = len(list(output_dir.glob("cases/*/run/**/*_model_call_*.json")))
    manifest = {
        "experiment": EXPERIMENT_ID,
        "round": round_id.value,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol": round_payload(spec),
        "model": args.model,
        "call_count": call_count,
        "call_budget": spec.call_budget,
        "status_counts": _status_counts(results, status_key),
        "oracle_note": (
            "All cases were opened during M13 diagnosis; oracle labels are used only "
            "to measure this post-diagnosis mechanism experiment, not as blind holdout evidence."
        ),
        "git_state": _git_state(),
        "cases": results,
    }
    if call_count > spec.call_budget:
        raise RuntimeError(
            f"Provider call budget exceeded: {call_count} > {spec.call_budget}"
        )
    _write_json(output_dir / "manifest.json", manifest)
    print(output_dir / "manifest.json")


if __name__ == "__main__":
    main()
