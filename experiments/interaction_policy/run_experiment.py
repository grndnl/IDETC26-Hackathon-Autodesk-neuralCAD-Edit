"""Exercise the interaction contract and replay the four-plus-six hold split."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from src.harnesses.neuralcad import (
    CandidateTargetGroup,
    ClarificationRequired,
    EditTask,
    Harness,
    HarnessResult,
    InteractionPolicy,
    Operation,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.active_perception import (
    FocusHypothesis,
    FocusOutcome,
    FocusView,
    PerceptionPacket,
    PerceptionReport,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.target_contract import SemanticTargetContractor
from src.harnesses.neuralcad.trace import file_sha256, harness_code_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT
    / "experiments/interaction_policy/artifacts"
    / "milestone21_interaction_policy_v1"
)
HOLD_SUMMARY = (
    REPO_ROOT
    / "experiments/guard_hold_diagnosis/artifacts"
    / "milestone20b_guard_hold_fillet_diagnosis_v1/summary.json"
)
INPUT_AUDIT = REPO_ROOT / "experiments/bottleneck_study/outputs/harness_input_audit.csv"
DATA_ROOT = REPO_ROOT / "data/edit_192_external"


class DesignProbePlanner:
    """Ask once, branch autonomously, or honor a resumed requester answer."""

    name = "interaction-design-control"
    metadata = PlannerMetadata(model="deterministic-interaction-design-control")

    def propose(self, task, snapshot, feedback):
        raw_contract = task.metadata.get("clarification_contract")
        if isinstance(raw_contract, dict):
            answers = [item["answer_text"] for item in raw_contract["constraints"]]
            return _copy_plan(
                snapshot.source_sha256,
                snapshot.features,
                [[20.0, 0.0, 0.0], [40.0, 0.0, 0.0]],
                expected_count=2,
                invariants=("Keep the source component.", *answers),
            )
        if not feedback:
            raise ClarificationRequired(
                ("Should this control create one copy or two copies?",),
                unresolved_parameters=("copy_count",),
            )

        one = _copy_plan(
            snapshot.source_sha256,
            snapshot.features,
            [[20.0, 0.0, 0.0]],
            expected_count=2,
        )
        two = _copy_plan(
            snapshot.source_sha256,
            snapshot.features,
            [[20.0, 0.0, 0.0], [40.0, 0.0, 0.0]],
            expected_count=2,
        )
        return {
            "contract": {
                "objective": "Choose a bounded copy count.",
                "hard_constraints": ["Keep the source component."],
                "invariants": ["Preserve component identity."],
                "parameters": [],
                "free_parameters": [],
                "missing_decisions": ["copy_count"],
                "assumptions": [],
                "route": "concept_branches",
            },
            "variants": [
                {
                    "variant_id": "one-copy",
                    "plan": one,
                    "assumptions": ["Assume one copy is sufficient."],
                },
                {
                    "variant_id": "two-copies",
                    "plan": two,
                    "assumptions": ["Assume two copies are required."],
                },
            ],
        }


class TargetProbePlanner:
    """Use one locked group or branch over both source-frozen groups."""

    name = "interaction-target-control"
    metadata = PlannerMetadata(model="deterministic-interaction-target-control")

    def propose(self, task, snapshot, feedback):
        raw_groups = task.metadata["candidate_target_groups"]
        group_ids = tuple(item["group_id"] for item in raw_groups)
        if len(group_ids) == 1:
            return _target_plan(group_ids[0])
        return {
            "contract": {
                "objective": "Round the intended marked edge.",
                "hard_constraints": ["Use one source-frozen candidate edge."],
                "invariants": ["Preserve unrelated geometry."],
                "parameters": [],
                "free_parameters": [],
                "missing_decisions": ["target_group"],
                "assumptions": [],
                "route": "concept_branches",
            },
            "variants": [
                {
                    "variant_id": f"choose-{group_id}",
                    "plan": _target_plan(group_id),
                    "assumptions": [f"Assume {group_id} is the intended edge."],
                }
                for group_id in group_ids
            ],
        }


class PacketPerception:
    def __init__(self, packet: PerceptionPacket) -> None:
        self.packet = packet

    def perceive(self, task, snapshot, output_dir):
        return self.packet


def _copy_plan(
    source_sha256: str,
    features: tuple[Any, ...],
    translations: list[list[float]],
    *,
    expected_count: int,
    invariants: tuple[str, ...] = ("Keep the source component.",),
) -> dict[str, Any]:
    target = next(feature.handle for feature in features if feature.kind == "solid")
    return {
        "source_sha256": source_sha256,
        "summary": f"Create {len(translations)} translated copies.",
        "obligations": [
            {
                "obligation_id": "O1",
                "requirement": "Create the assumed copy count.",
                "required_predicates": [
                    {
                        "predicate_id": "identity-count",
                        "predicate": "component_identity",
                        "parameters": {
                            "action": "copy",
                            "expected_count": expected_count,
                        },
                    }
                ],
            }
        ],
        "steps": [
            {
                "step_id": "copy-component",
                "operation": "copy",
                "target_handles": [target],
                "parameters": {"translations_xyz_mm": translations},
                "obligation_ids": ["O1"],
            }
        ],
        "invariants": list(invariants),
        "success_criteria": ["The assumed copy count is present."],
    }


def _target_plan(group_id: str) -> dict[str, Any]:
    return {
        "task_summary": f"Round candidate {group_id}.",
        "steps": [
            {
                "step_id": "round-candidate",
                "operation": "fillet_edges",
                "target_description": f"Source-frozen candidate {group_id}.",
                "target_selector": {
                    "kind": "edge",
                    "candidate_group_ids": [group_id],
                },
                "parameters": {"radius_mm": 0.5, "execution_policy": "exact"},
                "rationale": "Exercise one immutable visual target group.",
            }
        ],
        "constraints": ["Preserve unrelated geometry."],
        "success_criteria": ["The selected edge has a 0.5 mm round."],
        "assumptions": [f"Assume {group_id} is the intended edge."],
        "uncertainties": [],
    }


def _run_design_controls() -> dict[str, Any]:
    root = ARTIFACT / "controls/design"
    root.mkdir(parents=True)
    source = root / "source.step"
    cq.exporters.export(cq.Workplane("XY").box(8, 10, 12), str(source))
    task = EditTask(
        request_id="interaction-design-control",
        instruction="Create a useful number of translated copies.",
        step_path=source,
        metadata={"require_obligation_ledger": True},
    )
    autonomous = Harness(
        planner=DesignProbePlanner(),
        max_attempts=2,
        execute=True,
    ).run(task, root / "autonomous")
    interactive = Harness(
        planner=DesignProbePlanner(),
        interaction_policy=InteractionPolicy(enabled=True),
        execute=True,
    ).run(task, root / "interactive")
    ticket = interactive.interaction_ticket
    if ticket is None:
        raise RuntimeError("Interactive design control did not publish a ticket")
    question_id = ticket.questions[0].question_id
    answer = "Create exactly two translated copies."
    resumed_task = task.model_copy(
        update={
            "metadata": {
                **task.metadata,
                "interaction_resume": {
                    "ticket": ticket.model_dump(mode="json"),
                    "response": {
                        "ticket_id": ticket.ticket_id,
                        "resume_token": ticket.resume_token,
                        "disposition": "answered",
                        "answers": [
                            {"question_id": question_id, "answer_text": answer}
                        ],
                    },
                },
            }
        }
    )
    resumed = Harness(
        planner=DesignProbePlanner(),
        interaction_policy=InteractionPolicy(enabled=True),
        execute=True,
    ).run(resumed_task, root / "resumed")
    views = {"source": _render_iso(task, root / "views/source")}
    for trial in autonomous.variant_trials:
        if trial.execution is None:
            continue
        views[trial.variant_id] = _render_iso(
            EditTask(
                request_id=f"design-{trial.variant_id}",
                instruction=task.instruction,
                step_path=Path(trial.execution.output_step_path),
            ),
            root / f"views/{trial.variant_id}",
        )
    return {
        "request": task.instruction,
        "autonomous": _result_summary(autonomous),
        "interactive": _result_summary(interactive),
        "resumed": _result_summary(resumed),
        "answer": answer,
        "views": views,
    }


def _run_target_controls() -> dict[str, Any]:
    root = ARTIFACT / "controls/target"
    root.mkdir(parents=True)
    source = root / "source.step"
    source_shape = cast(cq.Shape, cq.Workplane("XY").box(20, 12, 8).val())
    cq.exporters.export(source_shape, str(source))
    base = EditTask(
        request_id="interaction-target-control",
        instruction="Round the intended front-center marked edge by 0.5 mm.",
        step_path=source,
    )
    snapshot = inspect_step(base)
    edge_handles = tuple(
        feature.handle for feature in snapshot.features if feature.kind == "edge"
    )
    handles = (edge_handles[0], edge_handles[3])
    board = build_grounded_view_packet(
        base,
        canonical_camera_set(),
        root / "target-board",
        marker_mode="handles",
        candidate_handles=handles,
        candidate_colors_rgb=((0.95, 0.25, 0.05), (0.05, 0.45, 0.95)),
        width=700,
        height=700,
    )
    board_view = next(view for view in board.views if view.grounded_path is not None)
    assert board_view.grounded_path is not None
    groups = tuple(
        CandidateTargetGroup(
            group_id=f"TG{index:02d}",
            source_sha256=snapshot.source_sha256,
            member_kind="edge",
            member_handles=(handle,),
            marker_handles=(handle,),
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary=f"Candidate marked edge {index}.",
        )
        for index, handle in enumerate(handles, start=1)
    )
    task = base.model_copy(
        update={
            "source_views": {"target_board": Path(board_view.plain_path)},
            "metadata": {
                "candidate_target_groups": [
                    group.model_dump(mode="json") for group in groups
                ],
                "planner_markers": [
                    {"marker_id": f"C{index:02d}", "handle": handle}
                    for index, handle in enumerate(handles, start=1)
                ],
                "target_semantics": {
                    "reference_frame": {
                        "terms": ["front", "center"],
                        "resolved": True,
                        "basis": "view_relative",
                        "marker_ids": [],
                    },
                    "operation_intent": {
                        "compatible_operations": ["fillet_edges"],
                        "requested_effect": "round the selected edge",
                    },
                },
            },
        }
    )
    packet = _ambiguous_packet(
        task, snapshot.source_sha256, groups, board_view.grounded_path
    )
    autonomous = Harness(
        planner=TargetProbePlanner(),
        perception=PacketPerception(packet),
        target_contractor=SemanticTargetContractor(),
        execute=True,
    ).run(task, root / "autonomous")
    policy = InteractionPolicy(enabled=True)
    interactive = Harness(
        planner=TargetProbePlanner(),
        perception=PacketPerception(packet),
        target_contractor=SemanticTargetContractor(),
        interaction_policy=policy,
        execute=True,
    ).run(task, root / "interactive")
    ticket = interactive.interaction_ticket
    if ticket is None:
        raise RuntimeError("Interactive target control did not publish a ticket")
    question = ticket.questions[0]
    resumed_task = task.model_copy(
        update={
            "metadata": {
                **task.metadata,
                "interaction_resume": {
                    "ticket": ticket.model_dump(mode="json"),
                    "response": {
                        "ticket_id": ticket.ticket_id,
                        "resume_token": ticket.resume_token,
                        "disposition": "answered",
                        "answers": [
                            {
                                "question_id": question.question_id,
                                "selected_option_id": "TG02",
                                "answer_text": "Use the blue TG02 marked edge.",
                            }
                        ],
                    },
                },
            }
        }
    )
    resumed = Harness(
        planner=TargetProbePlanner(),
        perception=PacketPerception(packet),
        target_contractor=SemanticTargetContractor(),
        interaction_policy=policy,
        execute=True,
    ).run(resumed_task, root / "resumed")
    return {
        "request": task.instruction,
        "autonomous": _result_summary(autonomous),
        "interactive": _result_summary(interactive),
        "resumed": _result_summary(resumed),
        "target_board": _relative(Path(board_view.grounded_path)),
    }


def _ambiguous_packet(
    task: EditTask,
    source_sha256: str,
    groups: tuple[CandidateTargetGroup, ...],
    board_path: str,
) -> PerceptionPacket:
    board = Path(board_path)
    hypotheses = tuple(
        FocusHypothesis(
            group_id=group.group_id,
            member_kind=group.member_kind,
            member_count=len(group.member_handles),
            semantic_summary=group.semantic_summary,
            marker_ids=(f"C{index:02d}",),
        )
        for index, group in enumerate(groups, start=1)
    )
    return PerceptionPacket(
        request_id=task.request_id,
        source_sha256=source_sha256,
        outcome=FocusOutcome.AMBIGUOUS,
        hypotheses=hypotheses,
        selected_group_ids=tuple(group.group_id for group in groups),
        focus_views=tuple(
            FocusView(
                name=f"focus_{group.group_id}",
                parent_view_name="target_board",
                image_path=str(board),
                image_sha256=sha256(board.read_bytes()).hexdigest(),
                group_ids=(group.group_id,),
            )
            for group in groups
        ),
        report=PerceptionReport(
            source_sha256=source_sha256,
            outcome=FocusOutcome.AMBIGUOUS,
            candidate_group_ids=tuple(group.group_id for group in groups),
            selected_group_ids=tuple(group.group_id for group in groups),
            focus_view_count=len(groups),
            judge_name="deterministic-control",
            renderer_name="grounded-view-control",
        ),
    )


def _render_iso(task: EditTask, output_dir: Path) -> str:
    packet = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        output_dir,
        marker_mode="none",
        width=700,
        height=700,
    )
    return _relative(Path(packet.views[0].plain_path))


def _result_summary(result: HarnessResult) -> dict[str, Any]:
    summary = {
        "status": result.status.value,
        "interaction_state": result.interaction_state.value,
        "candidate_disposition": result.candidate_disposition.value,
        "selected_variant_id": result.selected_variant_id,
        "interaction_assumptions": list(result.interaction_assumptions),
        "ticket": (
            result.interaction_ticket.model_dump(mode="json")
            if result.interaction_ticket is not None
            else None
        ),
        "clarification_contract": (
            result.clarification_contract.model_dump(mode="json")
            if result.clarification_contract is not None
            else None
        ),
        "request_complete": (
            result.certification.request_complete
            if result.certification is not None
            else None
        ),
        "output_step_path": (
            _relative(Path(result.execution.output_step_path))
            if result.execution is not None
            else None
        ),
        "variant_trials": [
            {
                "variant_id": trial.variant_id,
                "hard_constraints_passed": trial.hard_constraints_passed,
                "deterministic_geometry_passed": (trial.deterministic_geometry_passed),
                "semantic_postconditions_passed": (
                    trial.semantic_postconditions_passed
                ),
                "visual_review_passed": trial.visual_review_passed,
                "edit_magnitude_mm3": trial.edit_magnitude_mm3,
                "selected": trial.selected,
                "output_step_path": (
                    _relative(Path(trial.execution.output_step_path))
                    if trial.execution is not None
                    else None
                ),
            }
            for trial in result.variant_trials
        ],
    }
    return cast(dict[str, Any], _repo_relative_paths(summary))


def _case_replay() -> list[dict[str, Any]]:
    hold_summary = _read_json(HOLD_SUMMARY)
    audit = _input_audit()
    cases: list[dict[str, Any]] = []
    for hold in hold_summary["holds"]:
        if hold["group"] == "missing_hand":
            continue
        row = audit[hold["request_id"]]
        source = DATA_ROOT / row["step_path"]
        if not source.is_file():
            raise FileNotFoundError(source)
        route = hold["group"]
        cases.append(
            {
                **hold,
                "source_step": str(source.relative_to(REPO_ROOT)),
                "source_sha256": file_sha256(source),
                "source_solids": int(row["imported_solids"]),
                "source_faces": int(row["imported_faces"]),
                "interaction_on": (
                    "Ask up to three bounded questions per round; install answers as "
                    "immutable requester constraints."
                    if route == "design_choice"
                    else "Ask the requester to choose among two or three marker-linked "
                    "target hypotheses if focused analysis remains ambiguous."
                ),
                "interaction_off": (
                    "Generate two or three assumption-explicit design variants and "
                    "execute/check each hard-valid branch."
                    if route == "design_choice"
                    else "Retain two or three source-frozen target hypotheses, execute "
                    "hard-valid branches, and disclose the selected assumption."
                ),
                "new_framework_status": (
                    "routing_path_complete_case_geometry_not_rerun"
                    if route == "design_choice"
                    else "interaction_path_complete_target_resolver_still_case_specific"
                ),
            }
        )
    return cases


def _input_audit() -> dict[str, dict[str, str]]:
    with INPUT_AUDIT.open(newline="", encoding="utf-8") as stream:
        return {row["request_id"]: row for row in csv.DictReader(stream)}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected object in {path}")
    return value


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT))


def _repo_relative_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _repo_relative_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_repo_relative_paths(item) for item in value]
    if isinstance(value, str):
        path = Path(value)
        if path.is_absolute() and path.is_relative_to(REPO_ROOT):
            return _relative(path)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if ARTIFACT.exists():
        if not args.replace:
            raise FileExistsError(f"Refusing to replace frozen artifact: {ARTIFACT}")
        shutil.rmtree(ARTIFACT)
    ARTIFACT.mkdir(parents=True)

    controls = {
        "design": _run_design_controls(),
        "target": _run_target_controls(),
    }
    cases = _case_replay()
    design_cases = [case for case in cases if case["group"] == "design_choice"]
    grounding_cases = [case for case in cases if case["group"] == "semantic_grounding"]
    summary = {
        "experiment": "milestone21-interaction-policy-v1",
        "ground_truth_opened": False,
        "model_calls_made": 0,
        "harness_code_sha256": harness_code_sha256(),
        "source_hold_summary_sha256": file_sha256(HOLD_SUMMARY),
        "policy": InteractionPolicy().model_dump(mode="json"),
        "priority_order": [
            "hard_constraints",
            "deterministic_geometry",
            "semantic_postconditions",
            "visual_review",
            "minimal_edit",
        ],
        "controls": controls,
        "case_count": len(cases),
        "design_choice_count": len(design_cases),
        "semantic_grounding_count": len(grounding_cases),
        "cases": cases,
        "conclusion": (
            "The global interaction/autonomous-completion protocol is executable and "
            "auditable. It removes the framework-level stop for four design-choice "
            "cases. The six grounding cases remain limited by case-specific semantic "
            "candidate and reference-relation generation, not by the ticket protocol."
        ),
    }
    (ARTIFACT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "artifact": _relative(ARTIFACT),
                "cases": len(cases),
                "design": len(design_cases),
                "grounding": len(grounding_cases),
                "selected_design_variant": controls["design"]["autonomous"][
                    "selected_variant_id"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
