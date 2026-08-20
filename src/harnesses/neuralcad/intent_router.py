"""Ambiguity routing and source-only variant selection for edit proposals."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .checker import check_plan
from .models import (
    CheckIssue,
    IntentProposal,
    IntentRoute,
    ParameterSource,
    PlanVariant,
    SceneSnapshot,
    VariantAssessment,
)


@dataclass(frozen=True)
class IntentSelection:
    """Internal selection result consumed by the deep harness implementation."""

    selected: PlanVariant | None
    assessments: tuple[VariantAssessment, ...]
    issues: tuple[CheckIssue, ...]


@dataclass(frozen=True)
class IntentRouteDecision:
    """Route implied by the contract's own evidence, in precedence order."""

    route: IntentRoute
    reasons: tuple[str, ...]


class IntentStructureError(ValueError):
    """Structured variant-count contradiction eligible for one repair."""

    def __init__(self, issues: tuple[CheckIssue, ...]) -> None:
        if not issues:
            raise ValueError("IntentStructureError needs at least one issue")
        self.issues = issues
        super().__init__("; ".join(issue.message for issue in issues))


def derive_intent_route(contract: Mapping[str, Any]) -> IntentRouteDecision:
    """Apply concept > bounded > geometry-grounded > direct precedence."""

    missing_decisions = tuple(
        str(value) for value in contract.get("missing_decisions", ()) if str(value)
    )
    free_parameters = tuple(
        str(value) for value in contract.get("free_parameters", ()) if str(value)
    )
    parameters = contract.get("parameters", ())
    unresolved_parameters: list[str] = []
    geometry_parameters: list[str] = []
    if isinstance(parameters, (list, tuple)):
        for parameter in parameters:
            if not isinstance(parameter, Mapping):
                continue
            name = str(parameter.get("name", "unnamed parameter"))
            source = parameter.get("source")
            if source == ParameterSource.UNRESOLVED.value:
                unresolved_parameters.append(name)
            elif source == ParameterSource.GEOMETRY_DERIVED.value:
                geometry_parameters.append(name)

    if missing_decisions:
        return IntentRouteDecision(
            route=IntentRoute.CONCEPT_BRANCHES,
            reasons=(
                "unresolved design decisions change the edit concept: "
                + ", ".join(missing_decisions),
            ),
        )
    if free_parameters or unresolved_parameters:
        choices = tuple(dict.fromkeys((*free_parameters, *unresolved_parameters)))
        return IntentRouteDecision(
            route=IntentRoute.BOUNDED_VARIANTS,
            reasons=(
                "the concept is fixed but parameters remain free: "
                + ", ".join(choices),
            ),
        )
    if geometry_parameters or contract.get("route") == IntentRoute.GEOMETRY_GROUNDED:
        detail = ": " + ", ".join(geometry_parameters) if geometry_parameters else ""
        return IntentRouteDecision(
            route=IntentRoute.GEOMETRY_GROUNDED,
            reasons=("the edit depends on source-grounded geometry" + detail,),
        )
    return IntentRouteDecision(
        route=IntentRoute.DIRECT,
        reasons=("the instruction and explicit parameters determine one edit",),
    )


def check_intent_structure(
    payload: Mapping[str, Any],
    *,
    waive_single_branch: bool = False,
) -> tuple[CheckIssue, ...]:
    """Return repairable branch-count contradictions before parsing."""

    contract = payload.get("contract")
    variants = payload.get("variants")
    if not isinstance(contract, Mapping) or not isinstance(variants, (list, tuple)):
        return ()
    decision = derive_intent_route(contract)
    issues: list[CheckIssue] = []
    branching = decision.route in {
        IntentRoute.BOUNDED_VARIANTS,
        IntentRoute.CONCEPT_BRANCHES,
    }
    count = len(variants)
    valid_count = (
        (1 <= count <= 3 if waive_single_branch else 2 <= count <= 3)
        if branching
        else count == 1
    )
    if not valid_count:
        expected = "2-3" if branching else "exactly one"
        issues.append(
            CheckIssue(
                code="variant_count_mismatch",
                message=(
                    f"Route {decision.route.value!r} requires {expected} variants; "
                    f"received {count}."
                ),
            )
        )
    return tuple(issues)


def _variant_issues(
    snapshot: SceneSnapshot,
    proposal: IntentProposal,
    variant: PlanVariant,
) -> tuple[CheckIssue, ...]:
    issues = list(check_plan(snapshot, variant.plan))
    route = proposal.contract.route

    if route == IntentRoute.BOUNDED_VARIANTS:
        free = set(proposal.contract.free_parameters)
        varied = set(variant.varied_parameters)
        missing = free - varied
        extra = varied - free
        if missing:
            issues.append(
                CheckIssue(
                    code="unvaried_free_parameter",
                    message=(
                        f"Variant {variant.variant_id!r} does not bind free parameters: "
                        + ", ".join(sorted(missing))
                    ),
                )
            )
        if extra:
            issues.append(
                CheckIssue(
                    code="undeclared_varied_parameter",
                    message=(
                        f"Variant {variant.variant_id!r} varies undeclared parameters: "
                        + ", ".join(sorted(extra))
                    ),
                )
            )

    unresolved_steps = [
        step.step_id
        for step in variant.plan.steps
        if ParameterSource.UNRESOLVED in step.parameter_provenance.values()
    ]
    if unresolved_steps:
        issues.append(
            CheckIssue(
                code="unresolved_execution_parameter",
                message=(
                    "Executable variants cannot retain unresolved parameters in steps: "
                    + ", ".join(unresolved_steps)
                ),
            )
        )
    return tuple(issues)


def _selection_score(
    proposal: IntentProposal,
    variant: PlanVariant,
    issues: tuple[CheckIssue, ...],
) -> int:
    if issues:
        return -1000 - 10 * len(issues)

    parameter_count = 0
    documented_count = 0
    design_policy_count = 0
    for step in variant.plan.steps:
        keys = set(step.parameters)
        parameter_count += len(keys)
        documented_count += len(keys & set(step.parameter_provenance))
        design_policy_count += sum(
            source == ParameterSource.DESIGN_POLICY
            for source in step.parameter_provenance.values()
        )

    provenance_score = (
        10 if parameter_count == 0 else round(10 * documented_count / parameter_count)
    )
    return (
        100
        + provenance_score
        - design_policy_count
        - len(variant.assumptions)
        + _bounded_median_bonus(proposal, variant)
    )


def _bounded_median_bonus(
    proposal: IntentProposal,
    variant: PlanVariant,
) -> int:
    """Prefer central numeric choices without consulting reference geometry."""

    if proposal.contract.route != IntentRoute.BOUNDED_VARIANTS:
        return 0
    bonus = 0
    for name in proposal.contract.free_parameters:
        values = [
            candidate.varied_parameters.get(name) for candidate in proposal.variants
        ]
        numeric: list[float] = []
        for value in values:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                numeric = []
                break
            numeric.append(float(value))
        if len(numeric) != len(values):
            continue
        numeric.sort()
        midpoint = (numeric[(len(numeric) - 1) // 2] + numeric[len(numeric) // 2]) / 2
        distances = [abs(value - midpoint) for value in numeric]
        selected = variant.varied_parameters.get(name)
        if isinstance(selected, (int, float)) and not isinstance(selected, bool):
            if abs(float(selected) - midpoint) == min(distances):
                bonus += 2
    return bonus


def select_intent_variant(
    snapshot: SceneSnapshot,
    proposal: IntentProposal,
) -> IntentSelection:
    """Select a feasible variant without consulting reference-edit geometry."""

    assessments: list[VariantAssessment] = []
    for variant in proposal.variants:
        issues = _variant_issues(snapshot, proposal, variant)
        score = _selection_score(proposal, variant, issues)
        reasons = [
            "source preflight passed" if not issues else "source preflight failed",
            "score uses provenance coverage, assumptions, and bounded centrality",
        ]
        if _bounded_median_bonus(proposal, variant):
            reasons.append(
                "central numeric design-policy value preferred among bounded choices"
            )
        assessments.append(
            VariantAssessment(
                variant_id=variant.variant_id,
                preflight_passed=not issues,
                selection_score=score,
                issues=issues,
                reasons=tuple(reasons),
            )
        )

    valid = [
        (variant, assessment)
        for variant, assessment in zip(
            proposal.variants,
            assessments,
            strict=True,
        )
        if assessment.preflight_passed
    ]
    if not valid:
        flattened = tuple(
            issue for assessment in assessments for issue in assessment.issues
        )
        return IntentSelection(
            selected=None,
            assessments=tuple(assessments),
            issues=flattened
            or (
                CheckIssue(
                    code="no_selectable_variant",
                    message="No intent variant passed source-only selection.",
                ),
            ),
        )

    selected, _ = max(
        valid,
        key=lambda item: (
            item[1].selection_score,
            -next(
                index
                for index, candidate in enumerate(proposal.variants)
                if candidate.variant_id == item[0].variant_id
            ),
        ),
    )
    return IntentSelection(
        selected=selected,
        assessments=tuple(assessments),
        issues=(),
    )
