"""Validated source-frozen target groups at the vision-to-topology seam."""

from __future__ import annotations

from pydantic import JsonValue, ValidationError

from .models import (
    CandidateTargetGroup,
    EditTask,
    GroundedEditTask,
    Operation,
    SceneSnapshot,
    TargetSelector,
)


class CandidateGroupError(ValueError):
    """Candidate-group evidence is stale, malformed, or incompatible."""


def load_candidate_target_groups(
    task: EditTask,
    snapshot: SceneSnapshot,
) -> dict[str, CandidateTargetGroup]:
    """Parse and verify exact group members against the current source snapshot."""

    raw_groups = (
        task.grounding.candidate_groups
        if isinstance(task, GroundedEditTask)
        else task.metadata.get("candidate_target_groups")
    )
    if raw_groups is None:
        return {}
    if not isinstance(raw_groups, (list, tuple)):
        raise CandidateGroupError("candidate_target_groups must be a sequence")
    features = {feature.handle: feature for feature in snapshot.features}
    groups: dict[str, CandidateTargetGroup] = {}
    for index, raw in enumerate(raw_groups):
        try:
            group = CandidateTargetGroup.model_validate(raw)
        except ValidationError as exc:
            raise CandidateGroupError(
                f"Invalid candidate target group at index {index}: {exc}"
            ) from exc
        if group.group_id in groups:
            raise CandidateGroupError(
                f"Duplicate candidate target group {group.group_id!r}"
            )
        if group.source_sha256 != snapshot.source_sha256:
            raise CandidateGroupError(
                f"Candidate target group {group.group_id!r} belongs to a stale source"
            )
        unknown = [handle for handle in group.member_handles if handle not in features]
        if unknown:
            raise CandidateGroupError(
                f"Candidate target group {group.group_id!r} has unknown members: "
                + ", ".join(unknown)
            )
        unknown_references = [
            handle for handle in group.reference_handles if handle not in features
        ]
        if unknown_references:
            raise CandidateGroupError(
                f"Candidate target group {group.group_id!r} has unknown references: "
                + ", ".join(unknown_references)
            )
        unknown_context = [
            handle for handle in group.context_handles if handle not in features
        ]
        if unknown_context:
            raise CandidateGroupError(
                f"Candidate target group {group.group_id!r} has unknown context: "
                + ", ".join(unknown_context)
            )
        unknown_operation_targets = [
            handle
            for handles in group.operation_target_handles.values()
            for handle in handles
            if handle not in features
        ]
        if unknown_operation_targets:
            raise CandidateGroupError(
                f"Candidate target group {group.group_id!r} has unknown "
                "operation targets: " + ", ".join(unknown_operation_targets)
            )
        wrong_kind = [
            handle
            for handle in group.member_handles
            if features[handle].kind != group.member_kind
        ]
        if wrong_kind:
            raise CandidateGroupError(
                f"Candidate target group {group.group_id!r} has wrong-kind members: "
                + ", ".join(wrong_kind)
            )
        groups[group.group_id] = group
    return groups


def selected_candidate_target_groups(
    task: EditTask,
    snapshot: SceneSnapshot,
    selector: TargetSelector,
    operation: Operation | None = None,
) -> tuple[CandidateTargetGroup, ...]:
    """Return explicitly selected groups in selector order, failing closed."""

    if not selector.candidate_group_ids:
        return ()
    groups = load_candidate_target_groups(task, snapshot)
    unknown = [
        group_id for group_id in selector.candidate_group_ids if group_id not in groups
    ]
    if unknown:
        raise CandidateGroupError(
            "Unknown candidate target groups: " + ", ".join(unknown)
        )
    selected = tuple(groups[group_id] for group_id in selector.candidate_group_ids)
    feature_kind = {feature.handle: feature.kind for feature in snapshot.features}
    wrong_kind = []
    for group in selected:
        if group.member_kind == selector.kind:
            continue
        projected = (
            group.operation_target_handles.get(operation.value)
            if operation is not None
            else None
        )
        if projected and all(
            feature_kind.get(handle) == selector.kind for handle in projected
        ):
            continue
        wrong_kind.append(group.group_id)
    if wrong_kind:
        raise CandidateGroupError(
            f"Selector kind {selector.kind!r} conflicts with candidate groups: "
            + ", ".join(wrong_kind)
        )
    return selected


def candidate_group_parameters(
    task: EditTask,
    snapshot: SceneSnapshot,
    selector: TargetSelector | None,
    operation: Operation,
) -> tuple[dict[str, JsonValue], dict[str, str], tuple[str, ...]]:
    """Merge source/instruction-derived parameters declared by selected groups."""

    if selector is None or not selector.candidate_group_ids:
        return {}, {}, ()
    selected = selected_candidate_target_groups(
        task,
        snapshot,
        selector,
        operation,
    )
    incompatible = [
        group.group_id
        for group in selected
        if operation not in group.compatible_operations
    ]
    if incompatible:
        raise CandidateGroupError(
            f"Operation {operation.value!r} is incompatible with candidate groups: "
            + ", ".join(incompatible)
        )
    merged: dict[str, JsonValue] = {}
    sources: dict[str, str] = {}
    for group in selected:
        parameters = group.bound_parameters_by_operation.get(operation.value, {})
        group_sources = group.bound_parameter_sources_by_operation.get(
            operation.value, {}
        )
        for name, value in parameters.items():
            if name in merged and merged[name] != value:
                raise CandidateGroupError(
                    f"Candidate groups disagree on bound parameter {name!r}"
                )
            merged[name] = value
            source = group_sources.get(name, "geometry_derived")
            if name in sources and sources[name] != source:
                raise CandidateGroupError(
                    f"Candidate groups disagree on provenance for parameter {name!r}"
                )
            sources[name] = source
    return merged, sources, tuple(group.group_id for group in selected)


def candidate_group_operation_targets(
    task: EditTask,
    snapshot: SceneSnapshot,
    selector: TargetSelector | None,
    operation: Operation,
) -> tuple[str, ...] | None:
    """Return an explicit face-to-owner (or similar) target projection."""

    if selector is None or not selector.candidate_group_ids:
        return None
    selected = selected_candidate_target_groups(
        task,
        snapshot,
        selector,
        operation,
    )
    mapped = [group.operation_target_handles.get(operation.value) for group in selected]
    if not any(handles is not None for handles in mapped):
        return None
    if any(handles is None for handles in mapped):
        raise CandidateGroupError(
            "Selected candidate groups mix native and operation-projected targets"
        )
    return tuple(handle for handles in mapped for handle in handles or ())


def planner_candidate_group_payload(
    task: EditTask,
    snapshot: SceneSnapshot,
    marker_by_handle: dict[str, str],
) -> list[dict[str, JsonValue]]:
    """Expose semantic group labels and markers while withholding exact handles."""

    payload: list[dict[str, JsonValue]] = []
    for group in load_candidate_target_groups(task, snapshot).values():
        visual_markers = group.context_marker_handles or group.marker_handles
        markers = [
            marker_by_handle[handle]
            for handle in visual_markers
            if handle in marker_by_handle
        ]
        payload.append(
            {
                "candidate_group_id": group.group_id,
                "member_kind": group.member_kind,
                "member_count": len(group.member_handles),
                "compatible_operations": [
                    operation.value for operation in group.compatible_operations
                ],
                "semantic_summary": group.semantic_summary,
                "view_markers": markers,
                "source_evidence": group.source_evidence,
            }
        )
    return payload
