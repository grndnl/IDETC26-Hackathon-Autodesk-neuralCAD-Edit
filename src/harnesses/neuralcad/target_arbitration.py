"""Build bounded planner-versus-focus target arbitration tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

from .candidate_groups import CandidateGroupError, load_candidate_target_groups
from .models import (
    CandidateTargetGroup,
    EditPlan,
    EditStep,
    EditTask,
    GroundedEditTask,
    Operation,
    SceneSnapshot,
)
from .selection import SelectorResolutionError, resolve_selector


@dataclass(frozen=True)
class TargetChallenge:
    """One private comparison task and the planner-proposed group IDs within it."""

    task: EditTask
    challenger_group_ids: tuple[str, ...]


def build_target_challenge(
    task: EditTask,
    snapshot: SceneSnapshot,
    plan: EditPlan,
    focused_group_ids: tuple[str, ...],
) -> TargetChallenge | None:
    """Return a source-revalidated incumbent/challenger comparison, or fail closed."""

    try:
        groups = load_candidate_target_groups(task, snapshot)
    except CandidateGroupError:
        return None
    incumbents = [
        groups[group_id] for group_id in focused_group_ids if group_id in groups
    ]
    if len(incumbents) != len(focused_group_ids):
        return None
    challengers: list[CandidateTargetGroup] = []
    for step in plan.steps:
        selector = step.target_selector
        if selector is None or selector.candidate_group_ids:
            continue
        try:
            resolution = resolve_selector(task, snapshot, selector)
        except SelectorResolutionError:
            return None
        if resolution.handles != step.target_handles:
            return None
        matching = [
            group
            for group in groups.values()
            if step.operation in group.compatible_operations
            and _candidate_group_targets(group, step.operation) == step.target_handles
        ]
        if len(matching) == 1:
            challenger = matching[0]
        elif not matching:
            challenger = _synthesized_target_challenger(
                snapshot,
                step,
                occupied_group_ids=set(groups),
            )
            if challenger is None:
                return None
        else:
            return None
        if challenger.group_id not in focused_group_ids and all(
            item.group_id != challenger.group_id for item in challengers
        ):
            challengers.append(challenger)
    if not challengers or len(incumbents) + len(challengers) > 3:
        return None
    comparison = (*incumbents, *challengers)
    marker_handles = {
        handle
        for group in comparison
        for handle in (
            group.context_marker_handles
            or group.marker_handles
            or group.member_handles[:1]
        )
    }
    raw_marker_value = (
        task.grounding.planner_markers
        if isinstance(task, GroundedEditTask)
        else task.metadata.get("planner_markers", ())
    )
    raw_markers = (
        raw_marker_value if isinstance(raw_marker_value, (list, tuple)) else ()
    )
    markers = [
        marker
        for marker in raw_markers
        if isinstance(marker, dict) and marker.get("handle") in marker_handles
    ]
    marked_handles = {
        marker.get("handle") for marker in markers if isinstance(marker, dict)
    }
    next_marker = 90
    for handle in sorted(marker_handles - marked_handles):
        markers.append({"marker_id": f"C{next_marker:02d}", "handle": handle})
        next_marker += 1
    if isinstance(task, GroundedEditTask):
        grounding = task.grounding.model_copy(
            update={
                "candidate_groups": comparison,
                "planner_markers": tuple(markers),
                "selected_group_ids": (),
                "perception_outcome": None,
                "target_contract": None,
            }
        )
        challenge_task = task.model_copy(update={"grounding": grounding})
    else:
        metadata = dict(task.metadata)
        metadata["candidate_target_groups"] = [
            group.model_dump(mode="json") for group in comparison
        ]
        metadata["planner_markers"] = markers
        challenge_task = task.model_copy(update={"metadata": metadata})
    return TargetChallenge(
        task=challenge_task,
        challenger_group_ids=tuple(group.group_id for group in challengers),
    )


def _candidate_group_targets(
    group: CandidateTargetGroup,
    operation: Operation,
) -> tuple[str, ...]:
    return group.operation_target_handles.get(
        operation.value,
        group.member_handles,
    )


def _synthesized_target_challenger(
    snapshot: SceneSnapshot,
    step: EditStep,
    *,
    occupied_group_ids: set[str],
) -> CandidateTargetGroup | None:
    target_handles = step.target_handles
    if not target_handles:
        return None
    features = {feature.handle: feature for feature in snapshot.features}
    targets = [features.get(handle) for handle in target_handles]
    if any(feature is None for feature in targets):
        return None
    target_kinds = {feature.kind for feature in targets if feature is not None}
    if len(target_kinds) != 1:
        return None
    target_kind = next(iter(target_kinds))
    operation_targets: dict[str, tuple[str, ...]] = {}
    context_handles: tuple[str, ...] = ()
    if target_kind == "solid":
        representatives = []
        for target_handle in target_handles:
            owned_faces = [
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and target_handle in feature.owner_solid_handles
            ]
            if not owned_faces:
                return None
            representatives.append(
                max(
                    owned_faces,
                    key=lambda feature: (feature.area_mm2 or 0.0, feature.handle),
                )
            )
        member_kind: Literal["solid", "face", "edge"] = "face"
        member_handles = tuple(feature.handle for feature in representatives)
        context_handles = target_handles
        operation_targets = {step.operation.value: target_handles}
    else:
        member_kind = cast(Literal["solid", "face", "edge"], target_kind)
        member_handles = target_handles
    group_id = next(
        (
            f"TG{index:02d}"
            for index in range(99, 89, -1)
            if f"TG{index:02d}" not in occupied_group_ids
        ),
        None,
    )
    if group_id is None:
        return None
    return CandidateTargetGroup(
        group_id=group_id,
        source_sha256=snapshot.source_sha256,
        member_kind=member_kind,
        member_handles=member_handles,
        marker_handles=member_handles[:14],
        context_handles=context_handles,
        context_marker_handles=context_handles[:14],
        compatible_operations=(step.operation,),
        operation_target_handles=operation_targets,
        semantic_summary=(
            "Planner-proposed source-grounded alternative; compare its visible "
            "object identity against the incumbent focus lock."
        ),
        source_evidence={
            "origin": "planner_target_challenge",
            "operation": step.operation.value,
        },
    )
