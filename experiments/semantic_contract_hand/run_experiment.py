#!/usr/bin/env python3
"""Run source-only target-contract and typed-hand mechanism checks."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from experiments.active_perception.protocol import COFFEE_OPENING, FILLET_TO_CHAMFER
from src.harnesses.neuralcad import (
    CandidateTargetGroup,
    EditTask,
    FocusHypothesis,
    FocusOutcome,
    FocusView,
    Harness,
    HarnessStatus,
    Operation,
    PerceptionPacket,
    PlannerMetadata,
    SemanticTargetContractor,
)
from src.harnesses.neuralcad.active_perception import PerceptionReport
from src.harnesses.neuralcad.candidate_review import verify_execution_contract
from src.harnesses.neuralcad.models import EditPlan, ExecutionResult, SceneSnapshot
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.target_group_discovery import discover_target_groups
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPO_ROOT / "experiments/semantic_contract_hand/artifacts/"
    "milestone15_semantic_contract_hand_v1"
)


@dataclass(frozen=True)
class _RealCase:
    label: str
    request_id: str
    instruction: str
    source: str
    initial_outcome: FocusOutcome
    initial_selected: tuple[str, ...]
    contextual_groups: tuple[str, ...]
    chosen_group: str
    operation: Operation
    frame_terms: tuple[str, ...]
    focus_assets: tuple[str, ...]


REAL_CASES = (
    _RealCase(
        label="front-center-finish",
        request_id=FILLET_TO_CHAMFER.request_id,
        instruction=FILLET_TO_CHAMFER.instruction,
        source=FILLET_TO_CHAMFER.source,
        initial_outcome=FocusOutcome.FOCUSED,
        initial_selected=("TG01",),
        contextual_groups=("TG03", "TG01", "TG02"),
        chosen_group="TG03",
        operation=Operation.REPLACE_EDGE_FINISH,
        frame_terms=("front", "center"),
        focus_assets=(
            "reports/active-perception-round2-focus-confirmation-v1/assets/"
            "fillet-to-chamfer-target-aligned-01.png",
            "reports/active-perception-round2-focus-confirmation-v1/assets/"
            "fillet-to-chamfer-target-aligned-02.png",
        ),
    ),
    _RealCase(
        label="coffee-lower-back-opening",
        request_id=COFFEE_OPENING.request_id,
        instruction=COFFEE_OPENING.instruction,
        source=COFFEE_OPENING.source,
        initial_outcome=FocusOutcome.AMBIGUOUS,
        initial_selected=("TG09", "TG11"),
        contextual_groups=("TG09", "TG10", "TG11"),
        chosen_group="TG09",
        operation=Operation.EXTRUDE_PROFILE,
        frame_terms=("back", "bottom"),
        focus_assets=(
            "reports/active-perception-round2-focus-confirmation-v1/assets/"
            "coffee-opening-target-aligned-01.png",
            "reports/active-perception-round2-focus-confirmation-v1/assets/"
            "coffee-opening-target-aligned-02.png",
        ),
    ),
)


class _ReplayPerception:
    """Return one frozen source-view decision without another model call."""

    def __init__(self, packet: PerceptionPacket) -> None:
        self._packet = packet

    def perceive(self, task, snapshot, output_dir):
        return self._packet


class _LockedDraftPlanner:
    """Exercise compiler binding after the semantic contract fixes the target."""

    name = "deterministic-semantic-contract-planner"
    metadata = PlannerMetadata(model="deterministic-milestone15")

    def __init__(
        self,
        group: CandidateTargetGroup,
        operation: Operation,
    ) -> None:
        self._group = group
        self._operation = operation

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": task.instruction,
            "steps": [
                {
                    "step_id": "execute-locked-target",
                    "operation": self._operation.value,
                    "target_description": "The immutable semantic target group.",
                    "target_selector": {
                        "kind": self._group.member_kind,
                        "candidate_group_ids": [self._group.group_id],
                    },
                    "parameters": {},
                    "rationale": (
                        "Use exact source-frozen membership and bound operation "
                        "parameters from the semantic contract."
                    ),
                }
            ],
            "constraints": ["Preserve unrelated source solids and openings."],
            "success_criteria": ["The typed hand passes deterministic checks."],
            "assumptions": [],
            "uncertainties": [],
        }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _markers(groups: tuple[CandidateTargetGroup, ...]) -> list[dict[str, str]]:
    markers: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, group in enumerate(groups, start=1):
        for handle in group.marker_handles:
            if handle in seen:
                continue
            seen.add(handle)
            markers.append({"marker_id": f"C{index:02d}", "handle": handle})
    return markers


def _task_and_groups(
    case: _RealCase,
) -> tuple[EditTask, SceneSnapshot, tuple[CandidateTargetGroup, ...]]:
    base = EditTask(
        request_id=case.request_id,
        instruction=case.instruction,
        step_path=REPO_ROOT / case.source,
        metadata={"source_only": True, "postdiagnosis_target_choice": True},
    )
    snapshot = inspect_step(base)
    groups = discover_target_groups(base, snapshot)
    metadata = {
        **base.metadata,
        "candidate_target_groups": [group.model_dump(mode="json") for group in groups],
        "planner_markers": _markers(groups),
        "target_semantics": {
            "reference_frame": {
                "terms": list(case.frame_terms),
                "resolved": False,
                "basis": "view_relative",
                "marker_ids": [],
            },
            "target_role": {
                "role": "request-relative candidate selected by finite clarification",
                "resolved": False,
                "marker_ids": [],
            },
            "operation_intent": {
                "compatible_operations": [case.operation.value],
                "requested_effect": case.instruction,
            },
            "obligations": [case.instruction],
        },
    }
    task = base.model_copy(update={"metadata": metadata})
    return task, inspect_step(task), groups


def _packet(
    case: _RealCase,
    task: EditTask,
    snapshot: SceneSnapshot,
    groups: tuple[CandidateTargetGroup, ...],
) -> PerceptionPacket:
    marker_by_handle = {
        marker["handle"]: marker["marker_id"]
        for marker in cast(list[dict[str, str]], task.metadata["planner_markers"])
    }
    hypotheses = tuple(
        FocusHypothesis(
            group_id=group.group_id,
            member_kind=group.member_kind,
            member_count=len(group.member_handles),
            semantic_summary=group.semantic_summary,
            marker_ids=tuple(
                marker_by_handle[handle]
                for handle in group.marker_handles
                if handle in marker_by_handle
            ),
        )
        for group in groups
    )
    views = tuple(
        FocusView(
            name=f"frozen_focus_{index:02d}",
            parent_view_name="target_aligned",
            image_path=str(REPO_ROOT / relative_path),
            image_sha256=file_sha256(REPO_ROOT / relative_path),
            group_ids=case.contextual_groups,
        )
        for index, relative_path in enumerate(case.focus_assets, start=1)
    )
    return PerceptionPacket(
        request_id=task.request_id,
        source_sha256=snapshot.source_sha256,
        outcome=case.initial_outcome,
        hypotheses=hypotheses,
        selected_group_ids=case.initial_selected,
        focus_views=views,
        report=PerceptionReport(
            source_sha256=snapshot.source_sha256,
            outcome=case.initial_outcome,
            candidate_group_ids=tuple(group.group_id for group in groups),
            selected_group_ids=case.initial_selected,
            focus_view_count=len(views),
            judge_name="frozen-milestone14-replay",
            renderer_name="frozen-target-fit-views",
        ),
    )


def _ticket_payload(path: str | None) -> dict[str, Any]:
    if path is None:
        raise RuntimeError("Target-contract artifact is missing")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    clarification = payload.get("clarification")
    if not isinstance(clarification, dict):
        raise RuntimeError("Expected a finite clarification ticket")
    return clarification


def _run_real(case: _RealCase) -> dict[str, Any]:
    case_dir = OUTPUT / case.label
    task, snapshot, groups = _task_and_groups(case)
    group_by_id = {group.group_id: group for group in groups}
    packet = _packet(case, task, snapshot, groups)
    contractor = SemanticTargetContractor()
    planner = _LockedDraftPlanner(group_by_id[case.chosen_group], case.operation)
    candidate = case_dir / "candidate.step"
    if candidate.is_file():
        ticket = _ticket_payload(
            str(case_dir / "clarification" / "target_contract.json")
        )
        plan = EditPlan.model_validate(
            json.loads(
                (case_dir / "execution" / "attempt_01_plan.json").read_text(
                    encoding="utf-8"
                )
            )
        )
        execution = ExecutionResult.model_validate(
            json.loads(
                (case_dir / "execution" / "execution.json").read_text(encoding="utf-8")
            )
        )
        checks = verify_execution_contract(plan, execution)
        if not all(check.passed for check in checks):
            raise RuntimeError(f"{case.label} resumed review failed")
        clarification_seconds = (
            case_dir / "clarification" / "result.json"
        ).stat().st_mtime - (case_dir / "clarification" / "run.json").stat().st_mtime
        execution_seconds = (case_dir / "execution" / "result.json").stat().st_mtime - (
            case_dir / "execution" / "run.json"
        ).stat().st_mtime
        return _real_record(
            case,
            snapshot,
            ticket,
            candidate,
            execution,
            checks,
            clarification_seconds,
            execution_seconds,
        )

    start = time.monotonic()
    clarification_result = Harness(
        planner=planner,
        perception=_ReplayPerception(packet),
        target_contractor=contractor,
    ).run(task, case_dir / "clarification")
    clarification_seconds = time.monotonic() - start
    if clarification_result.status != HarnessStatus.CLARIFICATION_REQUIRED:
        raise RuntimeError(clarification_result.error or "Expected clarification")
    ticket = _ticket_payload(clarification_result.target_contract_artifact)
    offered = [candidate["group_id"] for candidate in ticket["candidates"]]
    if case.chosen_group not in offered:
        raise RuntimeError(f"Chosen target {case.chosen_group} was not offered")

    resumed_task = task.model_copy(
        update={
            "metadata": {
                **task.metadata,
                "target_choice": {
                    "ticket_id": ticket["ticket_id"],
                    "candidate_id": case.chosen_group,
                },
            }
        }
    )
    start = time.monotonic()
    result = Harness(
        planner=planner,
        execute=True,
        perception=_ReplayPerception(packet),
        target_contractor=contractor,
    ).run(resumed_task, case_dir / "execution")
    execution_seconds = time.monotonic() - start
    if result.status != HarnessStatus.EXECUTED:
        raise RuntimeError(result.error or f"{case.label} did not execute")
    assert result.plan is not None and result.execution is not None
    checks = verify_execution_contract(result.plan, result.execution)
    if not all(check.passed for check in checks):
        raise RuntimeError(f"{case.label} deterministic review failed")
    shutil.copy2(result.execution.output_step_path, candidate)
    return _real_record(
        case,
        snapshot,
        ticket,
        candidate,
        result.execution,
        checks,
        clarification_seconds,
        execution_seconds,
    )


def _real_record(
    case: _RealCase,
    snapshot: SceneSnapshot,
    ticket: dict[str, Any],
    candidate: Path,
    execution: ExecutionResult,
    checks: tuple[Any, ...],
    clarification_seconds: float,
    execution_seconds: float,
) -> dict[str, Any]:
    return {
        "label": case.label,
        "request_id": case.request_id,
        "instruction": case.instruction,
        "source_step": case.source,
        "source_sha256": snapshot.source_sha256,
        "postdiagnosis_choice": True,
        "initial_perception_outcome": case.initial_outcome.value,
        "initial_selected_group_ids": list(case.initial_selected),
        "clarification_ticket_id": ticket["ticket_id"],
        "clarification_candidates": ticket["candidates"],
        "chosen_group_id": case.chosen_group,
        "operation": case.operation.value,
        "clarification_seconds": round(clarification_seconds, 3),
        "execution_seconds": round(execution_seconds, 3),
        "candidate_step": _relative(candidate),
        "candidate_sha256": file_sha256(candidate),
        "source_solids": execution.source_solids,
        "output_solids": execution.output_solids,
        "volume_delta_mm3": execution.volume_delta_mm3,
        "roundtrip_volume_drift_mm3": execution.roundtrip_volume_drift_mm3,
        "applied_parameters": execution.steps[0].applied_parameters,
        "deterministic_checks": [check.model_dump(mode="json") for check in checks],
        "all_deterministic_checks_passed": True,
    }


def _run_sweep_control() -> dict[str, Any]:
    label = "curved-edge-sweep-control"
    case_dir = OUTPUT / label
    case_dir.mkdir(parents=True, exist_ok=True)
    source = case_dir / "source.step"
    shape = cq.Workplane("XY").circle(10.0).extrude(20.0).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError("Synthetic sweep source did not produce a shape")
    cq.exporters.export(shape, str(source))
    task = EditTask(
        request_id=label,
        instruction="Sweep a circular 0.75 mm radius rib along the curved edge.",
        step_path=source,
        metadata={"source_only": True},
    )
    snapshot = inspect_step(task)
    groups = discover_target_groups(task, snapshot)
    group = groups[0]
    metadata = {
        **task.metadata,
        "candidate_target_groups": [item.model_dump(mode="json") for item in groups],
        "planner_markers": _markers(groups),
        "target_semantics": {
            "operation_intent": {
                "compatible_operations": [Operation.SWEEP_PROFILE.value],
                "requested_effect": "add a circular rib along the selected path",
            }
        },
    }
    task = task.model_copy(update={"metadata": metadata})
    snapshot = inspect_step(task)
    start = time.monotonic()
    result = Harness(
        planner=_LockedDraftPlanner(group, Operation.SWEEP_PROFILE),
        execute=True,
    ).run(task, case_dir / "execution")
    execution_seconds = time.monotonic() - start
    if result.status != HarnessStatus.EXECUTED:
        raise RuntimeError(result.error or "Sweep control did not execute")
    assert result.plan is not None and result.execution is not None
    checks = verify_execution_contract(result.plan, result.execution)
    if not all(check.passed for check in checks):
        raise RuntimeError("Sweep control deterministic review failed")
    candidate = case_dir / "candidate.step"
    shutil.copy2(result.execution.output_step_path, candidate)
    return {
        "label": label,
        "request_id": label,
        "instruction": task.instruction,
        "source_step": _relative(source),
        "source_sha256": snapshot.source_sha256,
        "postdiagnosis_choice": False,
        "initial_perception_outcome": "focused",
        "initial_selected_group_ids": [group.group_id],
        "clarification_candidates": [],
        "chosen_group_id": group.group_id,
        "operation": Operation.SWEEP_PROFILE.value,
        "execution_seconds": round(execution_seconds, 3),
        "candidate_step": _relative(candidate),
        "candidate_sha256": file_sha256(candidate),
        "source_solids": result.execution.source_solids,
        "output_solids": result.execution.output_solids,
        "volume_delta_mm3": result.execution.volume_delta_mm3,
        "roundtrip_volume_drift_mm3": result.execution.roundtrip_volume_drift_mm3,
        "applied_parameters": result.execution.steps[0].applied_parameters,
        "deterministic_checks": [check.model_dump(mode="json") for check in checks],
        "all_deterministic_checks_passed": True,
        "hand_only_control": True,
    }


def main() -> None:
    if (OUTPUT / "summary.json").exists():
        raise FileExistsError(f"Refusing to replace frozen output: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases = [_run_real(case) for case in REAL_CASES]
    cases.append(_run_sweep_control())
    summary = {
        "experiment": "milestone15_semantic_contract_hand_v1",
        "source_only_execution": True,
        "development_evidence_not_blind_generalization": True,
        "case_count": len(cases),
        "executed_count": sum(
            case["all_deterministic_checks_passed"] for case in cases
        ),
        "cases": cases,
    }
    _write_json(OUTPUT / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
