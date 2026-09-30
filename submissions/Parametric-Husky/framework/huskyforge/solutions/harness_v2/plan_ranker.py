"""Deterministic hard-invariant ranking for semantic edit hypotheses.

The ranker consumes only source-observation facts, request-parameter IDs, and
typed grounding produced from the request.  It has no target, evaluator, cost,
or provider interface.  It rejects unsafe hypotheses first, deduplicates equal
plans, and selects only a unique maximal grounded-evidence set.  Ties abstain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Iterable, Mapping

from .semantic_ir import (
    AbstentionReason,
    CardinalityMode,
    ContainmentMode,
    HypothesisResponse,
    MaterialMode,
    PlanHypothesis,
    ProfileTransition,
    ReferenceKind,
    ReferencePlacement,
    TopologyClass,
    UncertaintyCode,
    parse_hypothesis_response,
    plan_sha256,
)


_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")


class FeatureCapability(StrEnum):
    EDGE_BOUNDARY = "edge_boundary"
    PROFILE = "profile"
    AXIS = "axis"
    COPYABLE_FEATURE = "copyable_feature"
    TEXT_SUPPORT = "text_support"
    RIM_PAIR = "rim_pair"
    INTERFACE_PAIR = "interface_pair"
    OPPOSITE_HOST_SIDE = "opposite_host_side"
    FEATURE_ENVELOPE = "feature_envelope"
    COMPONENT_ENVELOPE = "component_envelope"


class DecisionStatus(StrEnum):
    SELECTED = "selected"
    ABSTAINED = "abstained"


class DecisionReason(StrEnum):
    UNIQUE_MAXIMAL = "unique_maximal_hypothesis"
    AMBIGUOUS_SCOPE = "ambiguous_scope"
    AMBIGUOUS_TOPOLOGY = "ambiguous_topology"
    AMBIGUOUS_MATERIAL_MODE = "ambiguous_material_mode"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    AMBIGUOUS_PARAMETER_BINDING = "ambiguous_parameter_binding"
    AMBIGUOUS_HYPOTHESES = "ambiguous_hypotheses"
    NO_SAFE_HYPOTHESIS = "no_safe_hypothesis"
    PROVIDER_ABSTAINED = "provider_abstained"


@dataclass(frozen=True)
class FeatureGrounding:
    feature_id: str
    capabilities: frozenset[FeatureCapability]
    equivalence_group_id: str | None = None

    def __post_init__(self) -> None:
        _validate_id(self.feature_id, "feature_id")
        capabilities = frozenset(FeatureCapability(value) for value in self.capabilities)
        if not capabilities:
            raise ValueError("Feature grounding must expose at least one capability")
        object.__setattr__(self, "capabilities", capabilities)
        if self.equivalence_group_id is not None:
            _validate_id(self.equivalence_group_id, "equivalence_group_id")


@dataclass(frozen=True)
class GroundedEvidence:
    """Typed request evidence used as a partial order, never a weighted score."""

    feature_scopes: tuple[frozenset[str], ...] = ()
    material_modes: frozenset[MaterialMode] = field(default_factory=frozenset)
    topology_classes: frozenset[TopologyClass] = field(default_factory=frozenset)
    reference_placements: frozenset[ReferencePlacement] = field(
        default_factory=frozenset
    )
    profile_transitions: frozenset[ProfileTransition] = field(
        default_factory=frozenset
    )
    containment_modes: frozenset[ContainmentMode] = field(default_factory=frozenset)
    parameter_ids: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        scopes = tuple(
            sorted(
                (frozenset(scope) for scope in self.feature_scopes),
                key=lambda scope: tuple(sorted(scope)),
            )
        )
        if any(not scope for scope in scopes) or len(set(scopes)) != len(scopes):
            raise ValueError("Grounded feature scopes must be non-empty and unique")
        for scope in scopes:
            for feature_id in scope:
                _validate_id(feature_id, "grounded feature ID")
        object.__setattr__(self, "feature_scopes", scopes)
        object.__setattr__(
            self,
            "material_modes",
            frozenset(MaterialMode(value) for value in self.material_modes),
        )
        object.__setattr__(
            self,
            "topology_classes",
            frozenset(TopologyClass(value) for value in self.topology_classes),
        )
        object.__setattr__(
            self,
            "reference_placements",
            frozenset(
                ReferencePlacement(value) for value in self.reference_placements
            ),
        )
        object.__setattr__(
            self,
            "profile_transitions",
            frozenset(
                ProfileTransition(value) for value in self.profile_transitions
            ),
        )
        object.__setattr__(
            self,
            "containment_modes",
            frozenset(ContainmentMode(value) for value in self.containment_modes),
        )
        parameters = frozenset(self.parameter_ids)
        for parameter_id in parameters:
            _validate_id(parameter_id, "grounded parameter ID")
        object.__setattr__(self, "parameter_ids", parameters)


@dataclass(frozen=True)
class RankingContext:
    features: tuple[FeatureGrounding, ...]
    source_datum_ids: frozenset[str]
    parameter_ids: frozenset[str]
    grounded_evidence: GroundedEvidence = field(default_factory=GroundedEvidence)
    require_grounded_evidence: bool = True

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.features, key=lambda item: item.feature_id))
        if len({item.feature_id for item in ordered}) != len(ordered):
            raise ValueError("Ranking context feature IDs must be unique")
        object.__setattr__(self, "features", ordered)
        datums = frozenset(self.source_datum_ids)
        parameters = frozenset(self.parameter_ids)
        for value in datums:
            _validate_id(value, "source datum ID")
        for value in parameters:
            _validate_id(value, "request parameter ID")
        object.__setattr__(self, "source_datum_ids", datums)
        object.__setattr__(self, "parameter_ids", parameters)
        if type(self.require_grounded_evidence) is not bool:
            raise ValueError("require_grounded_evidence must be a boolean")
        known_features = {item.feature_id for item in ordered}
        if any(
            not scope.issubset(known_features)
            for scope in self.grounded_evidence.feature_scopes
        ):
            raise ValueError("Grounded feature scope contains an unknown feature")
        if not self.grounded_evidence.parameter_ids.issubset(parameters):
            raise ValueError("Grounded evidence contains an unknown parameter")


@dataclass(frozen=True)
class HypothesisAssessment:
    hypothesis_ids: tuple[str, ...]
    representative: PlanHypothesis
    plan_sha256: str
    hard_failures: tuple[str, ...]
    grounded_evidence: tuple[str, ...]

    @property
    def safe(self) -> bool:
        return not self.hard_failures


@dataclass(frozen=True)
class PlanDecision:
    status: DecisionStatus
    reason: DecisionReason
    provider_abstention_reason: AbstentionReason
    selected_hypothesis_id: str | None
    selected_plan_sha256: str | None
    assessments: tuple[HypothesisAssessment, ...]


_TOPOLOGY_CAPABILITY = {
    TopologyClass.EDGE_TRANSITION: FeatureCapability.EDGE_BOUNDARY,
    TopologyClass.PROFILE_SWEEP: FeatureCapability.PROFILE,
    TopologyClass.AXISYMMETRIC_PROFILE: FeatureCapability.AXIS,
    TopologyClass.FEATURE_COPY: FeatureCapability.COPYABLE_FEATURE,
    TopologyClass.TEXT_RELIEF: FeatureCapability.TEXT_SUPPORT,
}

_PLACEMENT_CAPABILITY = {
    ReferencePlacement.BOTH_RIMS: FeatureCapability.RIM_PAIR,
    ReferencePlacement.BETWEEN_INTERFACES: FeatureCapability.INTERFACE_PAIR,
    ReferencePlacement.SYMMETRIC_PAIR: FeatureCapability.INTERFACE_PAIR,
    ReferencePlacement.BOTH_ENDS: FeatureCapability.AXIS,
    ReferencePlacement.AXIS_SPAN: FeatureCapability.AXIS,
    ReferencePlacement.OPPOSITE_HOST_SIDE: FeatureCapability.OPPOSITE_HOST_SIDE,
    ReferencePlacement.ON_FACE: FeatureCapability.TEXT_SUPPORT,
    ReferencePlacement.ONE_RIM: FeatureCapability.EDGE_BOUNDARY,
}

_ALLOWED_MODES = {
    TopologyClass.EDGE_TRANSITION: frozenset({MaterialMode.CUT}),
    TopologyClass.PROFILE_SWEEP: frozenset({MaterialMode.ADD, MaterialMode.CUT}),
    TopologyClass.AXISYMMETRIC_PROFILE: frozenset(
        {MaterialMode.ADD, MaterialMode.CUT}
    ),
    TopologyClass.FEATURE_COPY: frozenset({MaterialMode.ADD, MaterialMode.CUT}),
    TopologyClass.TEXT_RELIEF: frozenset({MaterialMode.ADD, MaterialMode.CUT}),
}

_ALLOWED_TRANSITIONS = {
    TopologyClass.EDGE_TRANSITION: frozenset(
        {
            ProfileTransition.CHAMFER,
            ProfileTransition.FILLET,
            ProfileTransition.TAPERED,
        }
    ),
    TopologyClass.PROFILE_SWEEP: frozenset(
        {
            ProfileTransition.NONE,
            ProfileTransition.RECTANGULAR,
            ProfileTransition.ROUNDED_RECTANGULAR,
            ProfileTransition.TAPERED,
            ProfileTransition.COPY,
        }
    ),
    TopologyClass.AXISYMMETRIC_PROFILE: frozenset(
        {
            ProfileTransition.NONE,
            ProfileTransition.CIRCULAR,
            ProfileTransition.TAPERED,
            ProfileTransition.GROOVED,
        }
    ),
    TopologyClass.FEATURE_COPY: frozenset({ProfileTransition.COPY}),
    TopologyClass.TEXT_RELIEF: frozenset({ProfileTransition.NONE}),
}

_ALLOWED_PLACEMENTS = {
    TopologyClass.EDGE_TRANSITION: frozenset(
        {ReferencePlacement.BOTH_RIMS, ReferencePlacement.ONE_RIM}
    ),
    TopologyClass.PROFILE_SWEEP: frozenset(
        {
            ReferencePlacement.THROUGH_ALL,
            ReferencePlacement.BETWEEN_INTERFACES,
            ReferencePlacement.SYMMETRIC_PAIR,
            ReferencePlacement.OUTWARD_FROM_DATUM,
            ReferencePlacement.INTO_HOST,
        }
    ),
    TopologyClass.AXISYMMETRIC_PROFILE: frozenset(
        {
            ReferencePlacement.THROUGH_ALL,
            ReferencePlacement.BOTH_ENDS,
            ReferencePlacement.AXIS_SPAN,
            ReferencePlacement.OUTWARD_FROM_DATUM,
            ReferencePlacement.INTO_HOST,
        }
    ),
    TopologyClass.FEATURE_COPY: frozenset(
        {ReferencePlacement.OPPOSITE_HOST_SIDE}
    ),
    TopologyClass.TEXT_RELIEF: frozenset({ReferencePlacement.ON_FACE}),
}


def _validate_id(value: str, label: str) -> None:
    if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a bounded identifier")


def _feature_map(context: RankingContext) -> dict[str, FeatureGrounding]:
    return {item.feature_id: item for item in context.features}


def _assess_hard_invariants(
    hypothesis: PlanHypothesis, context: RankingContext
) -> tuple[str, ...]:
    features = _feature_map(context)
    grounding = context.grounded_evidence
    grounded_scope_is_ambiguous = len(grounding.feature_scopes) > 1
    failures: list[str] = []
    referenced_parameters: set[str] = set()
    for uncertainty in hypothesis.uncertainties:
        failures.append(f"unresolved_uncertainty:{uncertainty.value}")

    preceding_steps: set[str] = set()
    for step in hypothesis.steps:
        selected = set(step.selection.feature_ids)
        selected_scope = frozenset(selected)
        unknown_selected = sorted(selected - set(features))
        for feature_id in unknown_selected:
            failures.append(f"unknown_feature:{step.step_id}:{feature_id}")
        known_selected = [features[item] for item in sorted(selected & set(features))]

        topology_capability = _TOPOLOGY_CAPABILITY[step.topology_class]
        # Through-all and directional host placements are meaningful for more
        # than one topology family.  Their necessary source capability is the
        # topology capability itself; specialized legacy placements retain an
        # additional independent capability check.
        placement_capability = _PLACEMENT_CAPABILITY.get(
            step.reference.placement,
            topology_capability,
        )
        for item in known_selected:
            if topology_capability not in item.capabilities:
                failures.append(
                    f"missing_capability:{step.step_id}:{item.feature_id}:"
                    f"{topology_capability.value}"
                )
            if placement_capability not in item.capabilities:
                failures.append(
                    f"missing_capability:{step.step_id}:{item.feature_id}:"
                    f"{placement_capability.value}"
                )

        if step.material_mode not in _ALLOWED_MODES[step.topology_class]:
            failures.append(f"unsupported_material_mode:{step.step_id}")
        if step.profile_transition not in _ALLOWED_TRANSITIONS[step.topology_class]:
            failures.append(f"unsupported_profile_transition:{step.step_id}")
        if step.reference.placement not in _ALLOWED_PLACEMENTS[step.topology_class]:
            failures.append(f"unsupported_reference_placement:{step.step_id}")

        # A provider-authored plan may narrow ambiguity, but it may not invent
        # semantic evidence.  Every orthogonal plan dimension must be explicitly
        # supported by the controller-owned request/source grounding.  This is
        # deliberately a hard invariant rather than a weighted preference.
        grounded_dimensions = (
            (
                selected_scope in set(grounding.feature_scopes),
                "scope",
            ),
            (
                step.material_mode in grounding.material_modes,
                "material_mode",
            ),
            (
                step.topology_class in grounding.topology_classes,
                "topology",
            ),
            (
                step.reference.placement in grounding.reference_placements,
                "reference_placement",
            ),
            (
                step.profile_transition in grounding.profile_transitions,
                "profile_transition",
            ),
            (
                step.containment.mode in grounding.containment_modes,
                "containment",
            ),
        )
        for grounded, dimension in grounded_dimensions:
            if not grounded:
                failures.append(
                    f"ungrounded_{dimension}:{step.step_id}"
                )
        if grounded_scope_is_ambiguous:
            # Multiple controller-grounded scopes cannot become
            # unambiguous merely because a provider returns only one of them.
            # Selection requires an upstream source/request discriminator.
            failures.append(f"ambiguous_grounded_scope:{step.step_id}")

        if step.selection.cardinality == CardinalityMode.ALL_EQUIVALENT:
            groups = {item.equivalence_group_id for item in known_selected}
            if len(groups) != 1 or None in groups:
                failures.append(f"non_equivalent_selection:{step.step_id}")
            else:
                group = next(iter(groups))
                complete_group = {
                    item.feature_id
                    for item in context.features
                    if item.equivalence_group_id == group
                    and topology_capability in item.capabilities
                }
                if selected != complete_group:
                    failures.append(f"incomplete_equivalence_group:{step.step_id}")
        elif step.selection.cardinality == CardinalityMode.ALL_SELECTED:
            complete_domain = {
                item.feature_id
                for item in context.features
                if topology_capability in item.capabilities
            }
            if selected != complete_domain:
                failures.append(f"incomplete_selection_domain:{step.step_id}")

        reference_ids = set(step.reference.reference_ids)
        if step.reference.kind == ReferenceKind.SELECTED_FEATURE:
            if not reference_ids.issubset(selected):
                failures.append(f"reference_outside_selection:{step.step_id}")
        elif step.reference.kind == ReferenceKind.SOURCE_DATUM:
            for reference_id in sorted(reference_ids - context.source_datum_ids):
                failures.append(
                    f"unknown_source_datum:{step.step_id}:{reference_id}"
                )
        elif step.reference.kind == ReferenceKind.PRIOR_STEP:
            for reference_id in sorted(reference_ids - preceding_steps):
                failures.append(f"unknown_prior_step:{step.step_id}:{reference_id}")

        if step.topology_class == TopologyClass.FEATURE_COPY:
            if step.reference.kind != ReferenceKind.SELECTED_FEATURE:
                failures.append(
                    f"feature_copy_requires_selected_feature_reference:{step.step_id}"
                )
            if step.reference.placement != ReferencePlacement.OPPOSITE_HOST_SIDE:
                failures.append(f"feature_copy_requires_local_opposite_side:{step.step_id}")

        containment_ids = set(step.containment.reference_ids)
        if step.containment.mode == ContainmentMode.HOST_BBOX:
            for reference_id in sorted(containment_ids - context.source_datum_ids):
                failures.append(
                    f"unknown_containment_datum:{step.step_id}:{reference_id}"
                )
        else:
            if not containment_ids.issubset(selected):
                failures.append(f"containment_outside_selection:{step.step_id}")
            required = (
                FeatureCapability.FEATURE_ENVELOPE
                if step.containment.mode == ContainmentMode.FEATURE_ENVELOPE
                else FeatureCapability.COMPONENT_ENVELOPE
            )
            for reference_id in sorted(containment_ids & set(features)):
                if required not in features[reference_id].capabilities:
                    failures.append(
                        f"missing_containment_capability:{step.step_id}:"
                        f"{reference_id}:{required.value}"
                    )

        for parameter_id in step.parameter_ids:
            referenced_parameters.add(parameter_id)
            if parameter_id not in context.parameter_ids:
                failures.append(
                    f"unknown_parameter:{step.step_id}:{parameter_id}"
                )
            if parameter_id not in grounding.parameter_ids:
                failures.append(
                    f"ungrounded_parameter:{step.step_id}:{parameter_id}"
                )
        preceding_steps.add(step.step_id)
    for parameter_id in sorted(context.parameter_ids - referenced_parameters):
        failures.append(f"unconsumed_request_parameter:{parameter_id}")
    return tuple(sorted(set(failures)))


def _grounded_evidence(
    hypothesis: PlanHypothesis, context: RankingContext
) -> tuple[str, ...]:
    grounding = context.grounded_evidence
    tokens: set[str] = set()
    grounded_scopes = set(grounding.feature_scopes)
    for step in hypothesis.steps:
        prefix = step.step_id
        scope = frozenset(step.selection.feature_ids)
        if scope in grounded_scopes:
            tokens.add(f"{prefix}:scope:{','.join(sorted(scope))}")
        if step.material_mode in grounding.material_modes:
            tokens.add(f"{prefix}:material_mode:{step.material_mode.value}")
        if step.topology_class in grounding.topology_classes:
            tokens.add(f"{prefix}:topology:{step.topology_class.value}")
        if step.reference.placement in grounding.reference_placements:
            tokens.add(f"{prefix}:placement:{step.reference.placement.value}")
        if step.profile_transition in grounding.profile_transitions:
            tokens.add(f"{prefix}:transition:{step.profile_transition.value}")
        if step.containment.mode in grounding.containment_modes:
            tokens.add(f"{prefix}:containment:{step.containment.mode.value}")
        for parameter_id in step.parameter_ids:
            if parameter_id in grounding.parameter_ids:
                tokens.add(f"{prefix}:parameter:{parameter_id}")
    return tuple(sorted(tokens))


def _deduplicate(
    hypotheses: Iterable[PlanHypothesis],
) -> tuple[tuple[PlanHypothesis, tuple[str, ...], str], ...]:
    grouped: dict[str, list[PlanHypothesis]] = {}
    for hypothesis in hypotheses:
        grouped.setdefault(plan_sha256(hypothesis), []).append(hypothesis)
    result: list[tuple[PlanHypothesis, tuple[str, ...], str]] = []
    for digest, duplicates in sorted(grouped.items()):
        ordered = sorted(duplicates, key=lambda item: item.hypothesis_id)
        representative = ordered[0]
        merged_uncertainties = tuple(
            sorted(
                {
                    uncertainty
                    for item in ordered
                    for uncertainty in item.uncertainties
                },
                key=lambda item: item.value,
            )
        )
        if merged_uncertainties != representative.uncertainties:
            representative = PlanHypothesis(
                hypothesis_id=representative.hypothesis_id,
                steps=representative.steps,
                uncertainties=merged_uncertainties,
            )
        result.append(
            (
                representative,
                tuple(item.hypothesis_id for item in ordered),
                digest,
            )
        )
    return tuple(result)


def _ambiguity_reason(
    assessments: tuple[HypothesisAssessment, ...]
) -> DecisionReason:
    hypotheses = [item.representative for item in assessments]
    scopes = {
        tuple(tuple(step.selection.feature_ids) for step in hypothesis.steps)
        for hypothesis in hypotheses
    }
    if len(scopes) > 1:
        return DecisionReason.AMBIGUOUS_SCOPE
    material_modes = {
        tuple(step.material_mode for step in hypothesis.steps)
        for hypothesis in hypotheses
    }
    if len(material_modes) > 1:
        return DecisionReason.AMBIGUOUS_MATERIAL_MODE
    references = {
        tuple(
            (
                step.reference.kind,
                step.reference.reference_ids,
                step.reference.placement,
            )
            for step in hypothesis.steps
        )
        for hypothesis in hypotheses
    }
    if len(references) > 1:
        placements = {
            tuple(step.reference.placement for step in hypothesis.steps)
            for hypothesis in hypotheses
        }
        if len(placements) > 1:
            return DecisionReason.AMBIGUOUS_TOPOLOGY
        return DecisionReason.AMBIGUOUS_REFERENCE
    topologies = {
        tuple(
            (step.topology_class, step.profile_transition)
            for step in hypothesis.steps
        )
        for hypothesis in hypotheses
    }
    if len(topologies) > 1:
        return DecisionReason.AMBIGUOUS_TOPOLOGY
    parameters = {
        tuple(step.parameter_ids for step in hypothesis.steps)
        for hypothesis in hypotheses
    }
    if len(parameters) > 1:
        return DecisionReason.AMBIGUOUS_PARAMETER_BINDING
    return DecisionReason.AMBIGUOUS_HYPOTHESES


def rank_hypotheses(
    response: HypothesisResponse | Mapping[str, Any],
    context: RankingContext,
) -> PlanDecision:
    """Select a unique invariant-dominant plan or return an auditably safe abstention."""

    parsed = (
        response
        if isinstance(response, HypothesisResponse)
        else parse_hypothesis_response(response)
    )
    if not parsed.hypotheses:
        return PlanDecision(
            status=DecisionStatus.ABSTAINED,
            reason=DecisionReason.PROVIDER_ABSTAINED,
            provider_abstention_reason=parsed.abstention.reason,
            selected_hypothesis_id=None,
            selected_plan_sha256=None,
            assessments=(),
        )

    assessments: list[HypothesisAssessment] = []
    for representative, hypothesis_ids, digest in _deduplicate(parsed.hypotheses):
        failures = list(_assess_hard_invariants(representative, context))
        evidence = _grounded_evidence(representative, context)
        if context.require_grounded_evidence and not evidence:
            failures.append("no_grounded_evidence")
        assessments.append(
            HypothesisAssessment(
                hypothesis_ids=hypothesis_ids,
                representative=representative,
                plan_sha256=digest,
                hard_failures=tuple(sorted(set(failures))),
                grounded_evidence=evidence,
            )
        )
    ordered_assessments = tuple(sorted(assessments, key=lambda item: item.plan_sha256))
    safe = tuple(item for item in ordered_assessments if item.safe)
    if not safe:
        no_safe_reason = (
            DecisionReason.AMBIGUOUS_SCOPE
            if any(
                any(
                    failure.startswith("ambiguous_grounded_scope:")
                    for failure in item.hard_failures
                )
                for item in ordered_assessments
            )
            else DecisionReason.NO_SAFE_HYPOTHESIS
        )
        return PlanDecision(
            status=DecisionStatus.ABSTAINED,
            reason=no_safe_reason,
            provider_abstention_reason=AbstentionReason.NONE,
            selected_hypothesis_id=None,
            selected_plan_sha256=None,
            assessments=ordered_assessments,
        )

    evidence_sets = {
        item.plan_sha256: frozenset(item.grounded_evidence) for item in safe
    }
    maximal = tuple(
        item
        for item in safe
        if not any(
            evidence_sets[other.plan_sha256]
            > evidence_sets[item.plan_sha256]
            for other in safe
            if other.plan_sha256 != item.plan_sha256
        )
    )
    if len(maximal) != 1:
        return PlanDecision(
            status=DecisionStatus.ABSTAINED,
            reason=_ambiguity_reason(maximal),
            provider_abstention_reason=AbstentionReason.NONE,
            selected_hypothesis_id=None,
            selected_plan_sha256=None,
            assessments=ordered_assessments,
        )

    selected = maximal[0]
    return PlanDecision(
        status=DecisionStatus.SELECTED,
        reason=DecisionReason.UNIQUE_MAXIMAL,
        provider_abstention_reason=AbstentionReason.NONE,
        selected_hypothesis_id=selected.representative.hypothesis_id,
        selected_plan_sha256=selected.plan_sha256,
        assessments=ordered_assessments,
    )


def assessment_payload(value: HypothesisAssessment) -> dict[str, Any]:
    return {
        "hypothesis_ids": list(value.hypothesis_ids),
        "representative_hypothesis_id": value.representative.hypothesis_id,
        "plan_sha256": value.plan_sha256,
        "hard_failures": list(value.hard_failures),
        "grounded_evidence": list(value.grounded_evidence),
        "safe": value.safe,
    }


def decision_payload(value: PlanDecision) -> dict[str, Any]:
    return {
        "schema_version": "semantic-plan-decision-0.1",
        "status": value.status.value,
        "reason": value.reason.value,
        "provider_abstention_reason": value.provider_abstention_reason.value,
        "selected_hypothesis_id": value.selected_hypothesis_id,
        "selected_plan_sha256": value.selected_plan_sha256,
        "assessments": [assessment_payload(item) for item in value.assessments],
    }


__all__ = [
    "DecisionReason",
    "DecisionStatus",
    "FeatureCapability",
    "FeatureGrounding",
    "GroundedEvidence",
    "HypothesisAssessment",
    "PlanDecision",
    "RankingContext",
    "assessment_payload",
    "decision_payload",
    "rank_hypotheses",
]
