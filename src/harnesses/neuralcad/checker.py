"""Static preflight checks for model-authored edit plans."""

from __future__ import annotations

from .capabilities import capability_for, required_parameters_for
from .models import CheckIssue, EditPlan, SceneSnapshot


def check_plan(snapshot: SceneSnapshot, plan: EditPlan) -> tuple[CheckIssue, ...]:
    """Return every actionable preflight issue without executing geometry."""

    issues: list[CheckIssue] = []
    if plan.source_sha256 != snapshot.source_sha256:
        issues.append(
            CheckIssue(
                code="source_hash_mismatch",
                message="Plan source_sha256 does not match the current SceneSnapshot.",
            )
        )

    by_handle = {feature.handle: feature for feature in snapshot.features}
    seen_step_ids: set[str] = set()
    for step in plan.steps:
        if step.step_id in seen_step_ids:
            issues.append(
                CheckIssue(
                    code="duplicate_step_id",
                    message=f"step_id {step.step_id!r} is not unique.",
                    step_id=step.step_id,
                )
            )
        seen_step_ids.add(step.step_id)

        capability = capability_for(step.operation)
        missing_parameters = [
            name
            for name in required_parameters_for(step.operation, step.parameters)
            if name not in step.parameters
        ]
        if missing_parameters:
            issues.append(
                CheckIssue(
                    code="missing_operation_parameter",
                    message=(
                        f"Operation {step.operation.value!r} requires parameters: "
                        + ", ".join(missing_parameters)
                    ),
                    step_id=step.step_id,
                )
            )
        deferred_runtime_target = (
            step.target_selector is not None and step.target_selector.defer_to_runtime
        )
        if (
            not step.target_handles
            and capability.target_required
            and not deferred_runtime_target
        ):
            issues.append(
                CheckIssue(
                    code="missing_target",
                    message=f"Operation {step.operation.value} requires a target handle.",
                    step_id=step.step_id,
                )
            )
            continue

        allowed = set(capability.target_kinds)
        for handle in step.target_handles:
            feature = by_handle.get(handle)
            if feature is None:
                issues.append(
                    CheckIssue(
                        code="unknown_target",
                        message=f"Target handle {handle!r} is absent from the snapshot.",
                        step_id=step.step_id,
                    )
                )
            elif feature.kind not in allowed:
                issues.append(
                    CheckIssue(
                        code="wrong_target_kind",
                        message=(
                            f"Operation {step.operation.value} cannot target "
                            f"{feature.kind} handle {handle!r}."
                        ),
                        step_id=step.step_id,
                    )
                )
    return tuple(issues)
