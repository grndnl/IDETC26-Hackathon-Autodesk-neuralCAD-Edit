"""Compiler-owned normalization and lowering for constructed feature drafts."""

from __future__ import annotations

from pydantic import JsonValue

from .models import Operation, PlanDraftStep, SelectorScope, TargetSelector


def canonicalize_feature_contract(
    raw: JsonValue | None,
    *,
    allow_host_frame_rebind: bool = False,
) -> tuple[JsonValue | None, tuple[str, ...]]:
    """Remove contradictory placement syntax without inventing geometry."""

    if not isinstance(raw, dict):
        return raw, ()
    placement = raw.get("placement")
    if not isinstance(placement, dict):
        return raw, ()
    normalizations: list[str] = []
    canonical_placement = dict(placement)
    if (
        placement.get("margin_policy") == "equal_side_and_vertical"
        and placement.get("horizontal") == "center"
        and placement.get("vertical") == "center"
    ):
        canonical_placement["margin_policy"] = "none"
        normalizations.append(
            "centered feature placement canonicalized the inapplicable "
            "equal_side_and_vertical margin policy to none"
        )
    if allow_host_frame_rebind and "frame_policy" not in canonical_placement:
        canonical_placement["frame_policy"] = "host_normal"
        normalizations.append(
            "task policy enabled bounded host-normal reference-frame rebinding"
        )
    if not normalizations:
        return raw, ()
    canonical = dict(raw)
    canonical["placement"] = canonical_placement
    return canonical, tuple(normalizations)


def expand_host_local_feature_steps(
    step: PlanDraftStep,
) -> tuple[PlanDraftStep, ...]:
    """Lower one plural construction into independent host-local draft steps."""

    selector = step.target_selector
    if (
        step.operation != Operation.CONSTRUCT_FEATURE
        or selector is None
        or selector.scope != SelectorScope.MULTIPLE
        or len(selector.candidate_group_ids) < 2
        or selector.count != len(selector.candidate_group_ids)
    ):
        return (step,)
    count = len(selector.candidate_group_ids)
    expanded = []
    for index, group_id in enumerate(selector.candidate_group_ids, start=1):
        local_selector = TargetSelector.model_validate(
            {
                "kind": selector.kind,
                "scope": "single",
                "count": 1,
                "candidate_group_ids": [group_id],
            }
        )
        expanded.append(
            step.model_copy(
                update={
                    "step_id": f"{step.step_id}__host_{index:02d}",
                    "target_description": (
                        f"{step.target_description} [host {index}/{count}]"
                    ),
                    "target_selector": local_selector,
                }
            )
        )
    return tuple(expanded)
