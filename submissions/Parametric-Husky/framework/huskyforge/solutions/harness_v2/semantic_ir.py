"""Closed, source-grounded semantic edit-plan representation.

The v1 typed experiments encoded one composite operation per experiment.  This
module defines the smaller E23 contract used to describe the same edits as
ordered combinations of selection, material mode, reference, topology,
profile transition, parameter references, and containment.  Provider-authored
plans contain identifiers only: request numbers and strings live in a separate
controller-owned parameter ledger.

This module deliberately has no CadQuery or provider dependency.  Parsing,
normalization, and hashing are therefore deterministic and testable offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Mapping, Sequence

from .hashing import sha256_json


SEMANTIC_EDIT_HYPOTHESES_CONTRACT = "semantic_edit_hypotheses_v1"

MAX_HYPOTHESES = 3
MAX_STEPS = 4
MAX_FEATURE_IDS = 32
MAX_PARAMETER_IDS = 16

_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")


class SemanticIRValidationError(ValueError):
    """Raised when a semantic-plan payload is not exactly within the contract."""


class CardinalityMode(StrEnum):
    """How a selected feature set relates to the observed feature catalog."""

    EXACT_SELECTED = "exact_selected"
    ALL_EQUIVALENT = "all_equivalent"
    ALL_SELECTED = "all_selected"


class MaterialMode(StrEnum):
    ADD = "add"
    CUT = "cut"


class ReferenceKind(StrEnum):
    SELECTED_FEATURE = "selected_feature"
    SOURCE_DATUM = "source_datum"
    PRIOR_STEP = "prior_step"


class ReferencePlacement(StrEnum):
    THROUGH_ALL = "through_all"
    BOTH_RIMS = "both_rims"
    BETWEEN_INTERFACES = "between_interfaces"
    SYMMETRIC_PAIR = "symmetric_pair"
    BOTH_ENDS = "both_ends"
    AXIS_SPAN = "axis_span"
    OPPOSITE_HOST_SIDE = "opposite_host_side"
    ON_FACE = "on_face"
    ONE_RIM = "one_rim"
    OUTWARD_FROM_DATUM = "outward_from_datum"
    INTO_HOST = "into_host"


class TopologyClass(StrEnum):
    EDGE_TRANSITION = "edge_transition"
    PROFILE_SWEEP = "profile_sweep"
    AXISYMMETRIC_PROFILE = "axisymmetric_profile"
    FEATURE_COPY = "feature_copy"
    TEXT_RELIEF = "text_relief"


class ProfileTransition(StrEnum):
    NONE = "none"
    CHAMFER = "chamfer"
    FILLET = "fillet"
    CIRCULAR = "circular"
    RECTANGULAR = "rectangular"
    ROUNDED_RECTANGULAR = "rounded_rectangular"
    TAPERED = "tapered"
    GROOVED = "grooved"
    COPY = "copy"


class ContainmentMode(StrEnum):
    FEATURE_ENVELOPE = "feature_envelope"
    SELECTED_COMPONENTS = "selected_components"
    HOST_BBOX = "host_bbox"


class UncertaintyCode(StrEnum):
    SCOPE = "scope"
    TOPOLOGY = "topology"
    MATERIAL_MODE = "material_mode"
    REFERENCE = "reference"
    PROFILE_TRANSITION = "profile_transition"
    PARAMETER_BINDING = "parameter_binding"
    CONTAINMENT = "containment"


class AbstentionReason(StrEnum):
    NONE = "none"
    AMBIGUOUS_SCOPE = "ambiguous_scope"
    AMBIGUOUS_TOPOLOGY = "ambiguous_topology"
    AMBIGUOUS_MATERIAL_MODE = "ambiguous_material_mode"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    AMBIGUOUS_PARAMETER_BINDING = "ambiguous_parameter_binding"
    NO_SAFE_HYPOTHESIS = "no_safe_hypothesis"
    MISSING_PARAMETER = "missing_parameter"
    UNSUPPORTED_REQUEST = "unsupported_request"


@dataclass(frozen=True)
class Selection:
    feature_ids: tuple[str, ...]
    cardinality: CardinalityMode


@dataclass(frozen=True)
class Reference:
    kind: ReferenceKind
    reference_ids: tuple[str, ...]
    placement: ReferencePlacement


@dataclass(frozen=True)
class Containment:
    mode: ContainmentMode
    reference_ids: tuple[str, ...]


@dataclass(frozen=True)
class EditStep:
    step_id: str
    selection: Selection
    material_mode: MaterialMode
    reference: Reference
    topology_class: TopologyClass
    profile_transition: ProfileTransition
    parameter_ids: tuple[str, ...]
    containment: Containment


@dataclass(frozen=True)
class PlanHypothesis:
    hypothesis_id: str
    steps: tuple[EditStep, ...]
    uncertainties: tuple[UncertaintyCode, ...]


@dataclass(frozen=True)
class ExplicitAbstention:
    requested: bool
    reason: AbstentionReason


@dataclass(frozen=True)
class HypothesisResponse:
    contract: str
    hypotheses: tuple[PlanHypothesis, ...]
    abstention: ExplicitAbstention


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    observed = set(value)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise SemanticIRValidationError(
            f"{label} has invalid keys (missing={missing}, extra={extra})"
        )


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SemanticIRValidationError(f"{label} must be an object")
    return value


def _require_list(value: Any, label: str, *, maximum: int, allow_empty: bool) -> list[Any]:
    if not isinstance(value, list):
        raise SemanticIRValidationError(f"{label} must be an array")
    if not allow_empty and not value:
        raise SemanticIRValidationError(f"{label} must not be empty")
    if len(value) > maximum:
        raise SemanticIRValidationError(f"{label} exceeds the maximum of {maximum}")
    return value


def _require_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
        raise SemanticIRValidationError(f"{label} must be a bounded identifier")
    return value


def _require_bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise SemanticIRValidationError(f"{label} must be a boolean")
    return value


def _enum(enum_type, value: Any, label: str):
    if not isinstance(value, str):
        raise SemanticIRValidationError(f"{label} must be a string enum")
    try:
        return enum_type(value)
    except ValueError as error:
        allowed = ", ".join(item.value for item in enum_type)
        raise SemanticIRValidationError(
            f"{label} has unsupported value {value!r}; expected one of {allowed}"
        ) from error


def _ids(
    value: Any,
    label: str,
    *,
    maximum: int,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    values = _require_list(value, label, maximum=maximum, allow_empty=allow_empty)
    parsed = tuple(_require_id(item, f"{label}[]") for item in values)
    if len(set(parsed)) != len(parsed):
        raise SemanticIRValidationError(f"{label} must contain unique identifiers")
    return tuple(sorted(parsed))


def _parse_selection(value: Any, label: str) -> Selection:
    raw = _require_mapping(value, label)
    _require_exact_keys(raw, {"feature_ids", "cardinality"}, label)
    return Selection(
        feature_ids=_ids(
            raw["feature_ids"],
            f"{label}.feature_ids",
            maximum=MAX_FEATURE_IDS,
        ),
        cardinality=_enum(
            CardinalityMode, raw["cardinality"], f"{label}.cardinality"
        ),
    )


def _parse_reference(value: Any, label: str) -> Reference:
    raw = _require_mapping(value, label)
    _require_exact_keys(raw, {"kind", "reference_ids", "placement"}, label)
    return Reference(
        kind=_enum(ReferenceKind, raw["kind"], f"{label}.kind"),
        reference_ids=_ids(
            raw["reference_ids"],
            f"{label}.reference_ids",
            maximum=MAX_FEATURE_IDS,
        ),
        placement=_enum(
            ReferencePlacement, raw["placement"], f"{label}.placement"
        ),
    )


def _parse_containment(value: Any, label: str) -> Containment:
    raw = _require_mapping(value, label)
    _require_exact_keys(raw, {"mode", "reference_ids"}, label)
    return Containment(
        mode=_enum(ContainmentMode, raw["mode"], f"{label}.mode"),
        reference_ids=_ids(
            raw["reference_ids"],
            f"{label}.reference_ids",
            maximum=MAX_FEATURE_IDS,
        ),
    )


def _parse_step(value: Any, label: str, prior_step_ids: set[str]) -> EditStep:
    raw = _require_mapping(value, label)
    _require_exact_keys(
        raw,
        {
            "step_id",
            "selection",
            "material_mode",
            "reference",
            "topology_class",
            "profile_transition",
            "parameter_ids",
            "containment",
        },
        label,
    )
    step_id = _require_id(raw["step_id"], f"{label}.step_id")
    reference = _parse_reference(raw["reference"], f"{label}.reference")
    if reference.kind == ReferenceKind.PRIOR_STEP:
        if not reference.reference_ids or not set(reference.reference_ids).issubset(
            prior_step_ids
        ):
            raise SemanticIRValidationError(
                f"{label}.reference must name only preceding step IDs"
            )
    elif any(reference_id in prior_step_ids for reference_id in reference.reference_ids):
        raise SemanticIRValidationError(
            f"{label}.reference uses a step ID without kind=prior_step"
        )
    return EditStep(
        step_id=step_id,
        selection=_parse_selection(raw["selection"], f"{label}.selection"),
        material_mode=_enum(
            MaterialMode, raw["material_mode"], f"{label}.material_mode"
        ),
        reference=reference,
        topology_class=_enum(
            TopologyClass, raw["topology_class"], f"{label}.topology_class"
        ),
        profile_transition=_enum(
            ProfileTransition,
            raw["profile_transition"],
            f"{label}.profile_transition",
        ),
        parameter_ids=_ids(
            raw["parameter_ids"],
            f"{label}.parameter_ids",
            maximum=MAX_PARAMETER_IDS,
            allow_empty=True,
        ),
        containment=_parse_containment(
            raw["containment"], f"{label}.containment"
        ),
    )


def _parse_hypothesis(value: Any, label: str) -> PlanHypothesis:
    raw = _require_mapping(value, label)
    _require_exact_keys(raw, {"hypothesis_id", "steps", "uncertainties"}, label)
    step_values = _require_list(
        raw["steps"], f"{label}.steps", maximum=MAX_STEPS, allow_empty=False
    )
    steps: list[EditStep] = []
    step_ids: set[str] = set()
    for index, item in enumerate(step_values):
        step = _parse_step(item, f"{label}.steps[{index}]", set(step_ids))
        if step.step_id in step_ids:
            raise SemanticIRValidationError(f"{label}.steps has duplicate step IDs")
        steps.append(step)
        step_ids.add(step.step_id)

    # Step labels are provider-authored handles, not plan semantics.  Rewrite
    # them by execution order after validating the provider's references so a
    # harmless rename cannot change plan hashes, deduplication, or evidence
    # dominance.  PRIOR_STEP references must follow the same rewrite.
    canonical_step_ids = {
        step.step_id: f"step_{index + 1:03d}" for index, step in enumerate(steps)
    }
    canonical_steps: list[EditStep] = []
    for step in steps:
        reference = step.reference
        if reference.kind == ReferenceKind.PRIOR_STEP:
            reference = replace(
                reference,
                reference_ids=tuple(
                    sorted(canonical_step_ids[item] for item in reference.reference_ids)
                ),
            )
        canonical_steps.append(
            replace(
                step,
                step_id=canonical_step_ids[step.step_id],
                reference=reference,
            )
        )
    uncertainty_values = _require_list(
        raw["uncertainties"],
        f"{label}.uncertainties",
        maximum=len(UncertaintyCode),
        allow_empty=True,
    )
    uncertainties = tuple(
        sorted(
            (
                _enum(
                    UncertaintyCode,
                    item,
                    f"{label}.uncertainties[]",
                )
                for item in uncertainty_values
            ),
            key=lambda item: item.value,
        )
    )
    if len(set(uncertainties)) != len(uncertainties):
        raise SemanticIRValidationError(
            f"{label}.uncertainties must contain unique values"
        )
    return PlanHypothesis(
        hypothesis_id=_require_id(raw["hypothesis_id"], f"{label}.hypothesis_id"),
        steps=tuple(canonical_steps),
        uncertainties=uncertainties,
    )


def parse_hypothesis_response(value: Any) -> HypothesisResponse:
    """Parse and canonicalize one strict E23/E24 response payload."""

    raw = _require_mapping(value, "response")
    _require_exact_keys(raw, {"contract", "hypotheses", "abstention"}, "response")
    if raw["contract"] != SEMANTIC_EDIT_HYPOTHESES_CONTRACT:
        raise SemanticIRValidationError("response.contract is unsupported")
    hypothesis_values = _require_list(
        raw["hypotheses"],
        "response.hypotheses",
        maximum=MAX_HYPOTHESES,
        allow_empty=True,
    )
    hypotheses = tuple(
        _parse_hypothesis(item, f"response.hypotheses[{index}]")
        for index, item in enumerate(hypothesis_values)
    )
    hypothesis_ids = [item.hypothesis_id for item in hypotheses]
    if len(set(hypothesis_ids)) != len(hypothesis_ids):
        raise SemanticIRValidationError("response hypothesis IDs must be unique")

    abstention_raw = _require_mapping(raw["abstention"], "response.abstention")
    _require_exact_keys(
        abstention_raw, {"requested", "reason"}, "response.abstention"
    )
    abstention = ExplicitAbstention(
        requested=_require_bool(
            abstention_raw["requested"], "response.abstention.requested"
        ),
        reason=_enum(
            AbstentionReason,
            abstention_raw["reason"],
            "response.abstention.reason",
        ),
    )
    if hypotheses:
        if abstention.requested or abstention.reason != AbstentionReason.NONE:
            raise SemanticIRValidationError(
                "a response with hypotheses must declare abstention=false, reason=none"
            )
    elif not abstention.requested or abstention.reason == AbstentionReason.NONE:
        raise SemanticIRValidationError(
            "a response without hypotheses must declare an explicit abstention reason"
        )

    # Hypothesis order is not semantic.  Plan hash first also keeps duplicates
    # adjacent for deterministic ranker deduplication.
    normalized = tuple(
        sorted(
            hypotheses,
            key=lambda item: (plan_sha256(item), item.hypothesis_id),
        )
    )
    return HypothesisResponse(
        contract=SEMANTIC_EDIT_HYPOTHESES_CONTRACT,
        hypotheses=normalized,
        abstention=abstention,
    )


def selection_payload(value: Selection) -> dict[str, Any]:
    return {
        "feature_ids": list(value.feature_ids),
        "cardinality": value.cardinality.value,
    }


def reference_payload(value: Reference) -> dict[str, Any]:
    return {
        "kind": value.kind.value,
        "reference_ids": list(value.reference_ids),
        "placement": value.placement.value,
    }


def containment_payload(value: Containment) -> dict[str, Any]:
    return {
        "mode": value.mode.value,
        "reference_ids": list(value.reference_ids),
    }


def step_payload(value: EditStep) -> dict[str, Any]:
    return {
        "step_id": value.step_id,
        "selection": selection_payload(value.selection),
        "material_mode": value.material_mode.value,
        "reference": reference_payload(value.reference),
        "topology_class": value.topology_class.value,
        "profile_transition": value.profile_transition.value,
        "parameter_ids": list(value.parameter_ids),
        "containment": containment_payload(value.containment),
    }


def plan_payload(value: PlanHypothesis) -> dict[str, Any]:
    """Return plan semantics only, excluding proposal identity/uncertainty claims."""

    return {"steps": [step_payload(step) for step in value.steps]}


def hypothesis_payload(value: PlanHypothesis) -> dict[str, Any]:
    return {
        "hypothesis_id": value.hypothesis_id,
        **plan_payload(value),
        "uncertainties": [item.value for item in value.uncertainties],
    }


def response_payload(value: HypothesisResponse) -> dict[str, Any]:
    return {
        "contract": value.contract,
        "hypotheses": [hypothesis_payload(item) for item in value.hypotheses],
        "abstention": {
            "requested": value.abstention.requested,
            "reason": value.abstention.reason.value,
        },
    }


def plan_sha256(value: PlanHypothesis) -> str:
    """Hash executable plan semantics, excluding provider-assigned labels."""

    return sha256_json(plan_payload(value))


def response_sha256(value: HypothesisResponse | Mapping[str, Any]) -> str:
    parsed = (
        value
        if isinstance(value, HypothesisResponse)
        else parse_hypothesis_response(value)
    )
    return sha256_json(response_payload(parsed))


def contains_free_numeric_values(value: HypothesisResponse | Mapping[str, Any]) -> bool:
    """Return whether a normalized provider plan contains an authored number.

    The one allowed boolean is the explicit abstention flag.  Cardinality is
    represented symbolically and all geometry/text parameters are identifiers.
    """

    parsed = (
        value
        if isinstance(value, HypothesisResponse)
        else parse_hypothesis_response(value)
    )

    def walk(item: Any, *, abstention_flag: bool = False) -> bool:
        if isinstance(item, bool):
            return not abstention_flag
        if isinstance(item, (int, float)):
            return True
        if isinstance(item, Mapping):
            return any(
                walk(
                    child,
                    abstention_flag=(key == "requested"),
                )
                for key, child in item.items()
            )
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            return any(walk(child) for child in item)
        return False

    return walk(response_payload(parsed))


__all__ = [
    "AbstentionReason",
    "CardinalityMode",
    "Containment",
    "ContainmentMode",
    "EditStep",
    "ExplicitAbstention",
    "HypothesisResponse",
    "MaterialMode",
    "PlanHypothesis",
    "ProfileTransition",
    "Reference",
    "ReferenceKind",
    "ReferencePlacement",
    "SEMANTIC_EDIT_HYPOTHESES_CONTRACT",
    "Selection",
    "SemanticIRValidationError",
    "TopologyClass",
    "UncertaintyCode",
    "contains_free_numeric_values",
    "hypothesis_payload",
    "parse_hypothesis_response",
    "plan_payload",
    "plan_sha256",
    "response_payload",
    "response_sha256",
    "step_payload",
]
