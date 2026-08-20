"""Deterministic compiler for source-grounded semantic edit plans.

The semantic contract intentionally describes edits with small orthogonal
types.  This compiler preserves that boundary: dispatch is performed only by
``(topology_class, material_mode)`` and never by an experiment/task label.
Every selected feature, reference, containment scope, and parameter must
resolve in controller-owned source/request ledgers before any code is emitted.

Some semantic combinations are representable before their geometry primitive
is trustworthy.  Those combinations compile to explicit fail-closed runtime
steps.  This lets the E23 expressivity gate distinguish "the plan cannot be
represented" from "execution support is not yet safe" without silently
falling back to a whole-body or opposite-material operation.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from .hashing import sha256_json
from .request_parameters import (
    ParameterExtraction,
    ParameterRole,
    ParameterValueKind,
    RequestParameter,
    extraction_payload,
    extraction_sha256,
    parameter_payload,
)
from .semantic_ir import (
    ContainmentMode,
    EditStep,
    MaterialMode,
    PlanHypothesis,
    ProfileTransition,
    ReferenceKind,
    ReferencePlacement,
    SEMANTIC_EDIT_HYPOTHESES_CONTRACT,
    TopologyClass,
    hypothesis_payload,
    parse_hypothesis_response,
    plan_payload,
    plan_sha256,
)


class SemanticPlanCompileError(ValueError):
    """Raised before code emission when a semantic plan is not source-grounded."""


@dataclass(frozen=True)
class CompiledSemanticPlan:
    """Auditable output of one deterministic semantic-plan compilation."""

    normalized_plan: dict[str, Any]
    plan_sha256: str
    code: str
    request_assertions: dict[str, Any]


@dataclass(frozen=True)
class _CompileContext:
    step_index: int
    step: EditStep
    features: tuple[dict[str, Any], ...]
    parameters: tuple[RequestParameter, ...]

    @property
    def prefix(self) -> str:
        return f"s{self.step_index:02d}"


@dataclass(frozen=True)
class _StepEmission:
    lines: tuple[str, ...]
    runtime_support: str
    primitive: str


_StepCompiler = Callable[[_CompileContext], _StepEmission]


def _canonical_json_value(value: Any, label: str) -> Any:
    """Deep-copy JSON input while making dict ordering and numbers deterministic."""

    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        return json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise SemanticPlanCompileError(f"{label} must be finite JSON data") from error


def _canonical_hypothesis(value: PlanHypothesis) -> PlanHypothesis:
    if not isinstance(value, PlanHypothesis):
        raise SemanticPlanCompileError("plan must be a parsed PlanHypothesis")
    # Re-parse even trusted dataclasses.  Dataclasses can be constructed directly,
    # whereas this boundary must enforce the same closed contract as provider data.
    try:
        response = parse_hypothesis_response(
            {
                "contract": SEMANTIC_EDIT_HYPOTHESES_CONTRACT,
                "hypotheses": [hypothesis_payload(value)],
                "abstention": {"requested": False, "reason": "none"},
            }
        )
    except (TypeError, ValueError) as error:
        raise SemanticPlanCompileError(f"plan is not valid semantic IR: {error}") from error
    return response.hypotheses[0]


def _feature_ledger(
    feature_candidates: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    if isinstance(feature_candidates, (str, bytes)) or not isinstance(
        feature_candidates, Sequence
    ):
        raise SemanticPlanCompileError("feature_candidates must be a sequence")
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(feature_candidates):
        if not isinstance(raw, Mapping):
            raise SemanticPlanCompileError(
                f"feature_candidates[{index}] must be an object"
            )
        feature = _canonical_json_value(dict(raw), f"feature_candidates[{index}]")
        feature_id = feature.get("feature_id")
        if not isinstance(feature_id, str) or not feature_id:
            raise SemanticPlanCompileError(
                f"feature_candidates[{index}] has no valid feature_id"
            )
        if feature_id in result:
            raise SemanticPlanCompileError("feature candidate IDs must be unique")
        result[feature_id] = feature
    return result


def _parameter_ledger(extraction: ParameterExtraction) -> dict[str, RequestParameter]:
    if not isinstance(extraction, ParameterExtraction):
        raise SemanticPlanCompileError(
            "request_parameters must be a ParameterExtraction ledger"
        )
    if not extraction.complete:
        raise SemanticPlanCompileError(
            "request parameter ledger contains unresolved literals"
        )
    if extraction.schema_version != "request-parameter-ledger-0.1":
        raise SemanticPlanCompileError("request parameter ledger schema is unsupported")
    if (
        not isinstance(extraction.instruction_sha256, str)
        or len(extraction.instruction_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in extraction.instruction_sha256
        )
    ):
        raise SemanticPlanCompileError(
            "request parameter ledger instruction hash is invalid"
        )
    result: dict[str, RequestParameter] = {}
    for parameter in extraction.parameters:
        if not isinstance(parameter, RequestParameter):
            raise SemanticPlanCompileError("parameter ledger contains an invalid entry")
        if parameter.parameter_id in result:
            raise SemanticPlanCompileError("request parameter IDs must be unique")
        result[parameter.parameter_id] = parameter
    return result


def _validate_references(
    plan: PlanHypothesis,
    *,
    features: Mapping[str, dict[str, Any]],
    parameters: Mapping[str, RequestParameter],
    source_datum_ids: frozenset[str],
) -> None:
    known_features = frozenset(features)
    preceding_steps: set[str] = set()
    for step in plan.steps:
        selected = frozenset(step.selection.feature_ids)
        unknown_features = sorted(selected - known_features)
        if unknown_features:
            raise SemanticPlanCompileError(
                f"step {step.step_id!r} selects unknown features: {unknown_features}"
            )
        unknown_parameters = sorted(set(step.parameter_ids) - set(parameters))
        if unknown_parameters:
            raise SemanticPlanCompileError(
                f"step {step.step_id!r} references unknown parameters: "
                f"{unknown_parameters}"
            )

        reference_ids = frozenset(step.reference.reference_ids)
        if step.reference.kind == ReferenceKind.SELECTED_FEATURE:
            allowed_references = known_features
            if reference_ids != selected:
                raise SemanticPlanCompileError(
                    f"step {step.step_id!r} selected-feature reference must exactly "
                    "match its selected feature scope"
                )
        elif step.reference.kind == ReferenceKind.SOURCE_DATUM:
            allowed_references = source_datum_ids
        elif step.reference.kind == ReferenceKind.PRIOR_STEP:
            allowed_references = frozenset(preceding_steps)
        else:  # Defensive against directly constructed future enum values.
            raise SemanticPlanCompileError(
                f"step {step.step_id!r} has unsupported reference kind"
            )
        unknown_references = sorted(reference_ids - allowed_references)
        if not reference_ids or unknown_references:
            raise SemanticPlanCompileError(
                f"step {step.step_id!r} has unresolved references: "
                f"{unknown_references or sorted(reference_ids)}"
            )

        containment_ids = frozenset(step.containment.reference_ids)
        if step.containment.mode in {
            ContainmentMode.FEATURE_ENVELOPE,
            ContainmentMode.SELECTED_COMPONENTS,
        }:
            allowed_containment = known_features
            if containment_ids != selected:
                raise SemanticPlanCompileError(
                    f"step {step.step_id!r} containment must exactly match its "
                    "selected feature scope"
                )
        elif step.containment.mode == ContainmentMode.HOST_BBOX:
            allowed_containment = source_datum_ids
            if containment_ids != frozenset({"host_bbox"}):
                raise SemanticPlanCompileError(
                    f"step {step.step_id!r} host containment must name host_bbox"
                )
        else:
            raise SemanticPlanCompileError(
                f"step {step.step_id!r} has unsupported containment mode"
            )
        unknown_containment = sorted(containment_ids - allowed_containment)
        if not containment_ids or unknown_containment:
            raise SemanticPlanCompileError(
                f"step {step.step_id!r} has unresolved containment references: "
                f"{unknown_containment or sorted(containment_ids)}"
            )
        preceding_steps.add(step.step_id)


def _require_feature_kinds(
    context: _CompileContext, allowed: frozenset[str], *, count: int | None = None
) -> None:
    if count is not None and len(context.features) != count:
        raise SemanticPlanCompileError(
            f"step {context.step.step_id!r} requires exactly {count} selected feature(s)"
        )
    observed = {feature.get("kind") for feature in context.features}
    if not observed or not observed.issubset(allowed):
        raise SemanticPlanCompileError(
            f"step {context.step.step_id!r} has unsupported feature kinds: "
            f"{sorted(str(value) for value in observed)}"
        )


def _require_parameters(
    context: _CompileContext, expected_roles: tuple[ParameterRole, ...]
) -> dict[ParameterRole, RequestParameter]:
    roles = tuple(parameter.role for parameter in context.parameters)
    if sorted(role.value for role in roles) != sorted(
        role.value for role in expected_roles
    ):
        raise SemanticPlanCompileError(
            f"step {context.step.step_id!r} parameter roles are "
            f"{[role.value for role in roles]!r}; expected "
            f"{[role.value for role in expected_roles]!r}"
        )
    by_role: dict[ParameterRole, RequestParameter] = {}
    for parameter in context.parameters:
        if parameter.role in by_role:
            raise SemanticPlanCompileError(
                f"step {context.step.step_id!r} repeats parameter role "
                f"{parameter.role.value!r}"
            )
        by_role[parameter.role] = parameter
    return by_role


def _require_parameter_groups(
    context: _CompileContext,
    groups: Mapping[str, frozenset[ParameterRole]],
) -> dict[str, RequestParameter]:
    """Bind one parameter per semantic role group without positional guessing."""

    if len(context.parameters) != len(groups):
        raise SemanticPlanCompileError(
            f"step {context.step.step_id!r} has {len(context.parameters)} parameters; "
            f"expected exactly {len(groups)} semantic bindings"
        )
    result: dict[str, RequestParameter] = {}
    used: set[str] = set()
    for label, allowed in groups.items():
        matches = [item for item in context.parameters if item.role in allowed]
        if len(matches) != 1:
            raise SemanticPlanCompileError(
                f"step {context.step.step_id!r} requires exactly one {label!r} "
                f"parameter from {sorted(item.value for item in allowed)}"
            )
        parameter = matches[0]
        if parameter.parameter_id in used:
            raise SemanticPlanCompileError(
                f"step {context.step.step_id!r} has an ambiguous parameter binding"
            )
        used.add(parameter.parameter_id)
        result[label] = parameter
    if used != {item.parameter_id for item in context.parameters}:
        raise SemanticPlanCompileError(
            f"step {context.step.step_id!r} contains an unconsumed parameter"
        )
    return result


def _length_value(parameter: RequestParameter) -> float:
    if parameter.value_kind != ParameterValueKind.LENGTH or parameter.unit != "mm":
        raise SemanticPlanCompileError(
            f"parameter {parameter.parameter_id!r} must be a millimetre length"
        )
    try:
        value = Decimal(parameter.canonical_value)
    except InvalidOperation as error:
        raise SemanticPlanCompileError(
            f"parameter {parameter.parameter_id!r} is not decimal"
        ) from error
    if not value.is_finite() or value <= 0:
        raise SemanticPlanCompileError(
            f"parameter {parameter.parameter_id!r} must be positive and finite"
        )
    return float(value)


def _text_value(parameter: RequestParameter, kind: ParameterValueKind) -> str:
    if parameter.value_kind != kind or not parameter.canonical_value:
        raise SemanticPlanCompileError(
            f"parameter {parameter.parameter_id!r} has the wrong value kind"
        )
    return parameter.canonical_value


def _fail_closed(context: _CompileContext, reason: str, primitive: str) -> _StepEmission:
    message = (
        f"semantic step {context.step.step_id}: {reason}; "
        "execution intentionally refused"
    )
    return _StepEmission(
        lines=(f"raise RuntimeError({message!r})",),
        runtime_support="fail_closed",
        primitive=primitive,
    )


def _compile_single_edge_cut(context: _CompileContext) -> _StepEmission:
    step = context.step
    if (
        step.reference.placement != ReferencePlacement.ONE_RIM
        or step.containment.mode != ContainmentMode.FEATURE_ENVELOPE
        or step.profile_transition
        not in {ProfileTransition.CHAMFER, ProfileTransition.FILLET}
    ):
        raise SemanticPlanCompileError(
            "single-edge transition is outside the closed primitive"
        )
    _require_feature_kinds(
        context, frozenset({"analytic_rim_datum", "edge_chain_datum"}), count=1
    )
    allowed_amount_roles = (
        frozenset({ParameterRole.CHAMFER_DISTANCE})
        if step.profile_transition == ProfileTransition.CHAMFER
        else frozenset({ParameterRole.FILLET_RADIUS, ParameterRole.RADIUS})
    )
    parameters = _require_parameter_groups(
        context, {"edge_transition_amount": allowed_amount_roles}
    )
    amount = _length_value(parameters["edge_transition_amount"])
    feature = context.features[0]
    kind = str(feature.get("kind"))
    p = context.prefix
    if kind == "analytic_rim_datum":
        try:
            if (
                feature["rim_curve"] != "circle"
                or feature["curve_type"] != "CIRCLE"
            ):
                raise SemanticPlanCompileError(
                    "single-rim transition requires an analytic circle"
                )
            center = tuple(float(value) for value in feature["center_mm"])
            radius = float(feature["radius_mm"])
            span = float(feature["angular_span_degrees"])
            length = radius * 3.141592653589793 * span / 180.0
        except (KeyError, TypeError, ValueError) as error:
            raise SemanticPlanCompileError(
                "analytic rim geometry is malformed"
            ) from error
        if len(center) != 3 or radius <= 0 or not 0 < span <= 360.00001:
            raise SemanticPlanCompileError("analytic rim geometry is invalid")
        limit = radius
        lines = (
            f"expected_center_{p} = {center!r}",
            f"expected_radius_{p} = {radius!r}",
            f"expected_length_{p} = {length!r}",
            f"matches_{p} = []",
            f"for edge_{p} in edited.Edges():",
            f"    if str(edge_{p}.geomType()) != 'CIRCLE':",
            "        continue",
            f"    center_{p} = tuple(float(value) for value in edge_{p}.Center().toTuple())",
            f"    if max(abs(left - right) for left, right in zip(center_{p}, expected_center_{p})) > 1e-5:",
            "        continue",
            "    try:",
            f"        radius_{p} = float(edge_{p}.radius())",
            "    except Exception:",
            "        continue",
            f"    if abs(radius_{p} - expected_radius_{p}) > 1e-5:",
            "        continue",
            f"    if abs(float(edge_{p}.Length()) - expected_length_{p}) > max(1e-5, expected_length_{p} * 1e-8):",
            "        continue",
            f"    matches_{p}.append(edge_{p})",
        )
    else:
        try:
            if (
                feature["chain_type"] != "single_edge"
                or feature["edge_count"] != 1
                or feature["curve_types"] != ["LINE"]
                or feature["closed"] is not False
            ):
                raise SemanticPlanCompileError(
                    "edge-chain transition requires one open LINE atom"
                )
            center = tuple(float(value) for value in feature["center_mm"])
            endpoints = tuple(
                tuple(float(value) for value in point)
                for point in feature["endpoint_pair_mm"]
            )
            length = float(feature["length_mm"])
        except (KeyError, TypeError, ValueError) as error:
            raise SemanticPlanCompileError(
                "single-edge chain geometry is malformed"
            ) from error
        if len(center) != 3 or len(endpoints) != 2 or length <= 0:
            raise SemanticPlanCompileError("single-edge chain geometry is invalid")
        limit = length / 2.0
        endpoint_set = sorted(tuple(round(value, 6) for value in point) for point in endpoints)
        lines = (
            f"expected_center_{p} = {center!r}",
            f"expected_endpoints_{p} = {endpoint_set!r}",
            f"expected_length_{p} = {length!r}",
            f"matches_{p} = []",
            f"for edge_{p} in edited.Edges():",
            f"    if str(edge_{p}.geomType()) != 'LINE':",
            "        continue",
            f"    center_{p} = tuple(float(value) for value in edge_{p}.Center().toTuple())",
            f"    if max(abs(left - right) for left, right in zip(center_{p}, expected_center_{p})) > 1e-5:",
            "        continue",
            f"    if abs(float(edge_{p}.Length()) - expected_length_{p}) > max(1e-5, expected_length_{p} * 1e-8):",
            "        continue",
            f"    endpoints_{p} = sorted(tuple(round(float(value), 6) for value in vertex.Center().toTuple()) for vertex in edge_{p}.Vertices())",
            f"    if endpoints_{p} != expected_endpoints_{p}:",
            "        continue",
            f"    matches_{p}.append(edge_{p})",
        )
    if amount >= limit:
        raise SemanticPlanCompileError(
            "edge-transition amount exceeds the source-derived limit"
        )
    operation = (
        "chamfer"
        if step.profile_transition == ProfileTransition.CHAMFER
        else "fillet"
    )
    lines = (*lines,
        f"if len(matches_{p}) != 1:",
        "    raise RuntimeError('Semantic edge descriptor did not resolve uniquely')",
        f"edited = cq.Workplane(obj=edited).newObject(matches_{p}).{operation}({amount!r}).val()",
    )
    return _StepEmission(
        lines=lines,
        runtime_support="executable",
        primitive=f"edge_transition_cut_single_{operation}",
    )


def _oriented_axis_descriptor(feature: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize only source-grounded, unambiguously oriented axis interfaces."""

    kind = feature.get("kind")
    if kind == "planar_face_datum":
        if feature.get("inner_edge_ids") != []:
            raise SemanticPlanCompileError(
                "axisymmetric cylinder refuses a perforated planar datum"
            )
        frame = feature.get("local_frame")
        if not isinstance(frame, Mapping):
            frame = {}
        origin = feature.get("origin_mm", frame.get("origin_mm", feature.get("center_mm")))
        return {
            "kind": kind,
            "origin": tuple(float(value) for value in origin),
            "outward": tuple(float(value) for value in feature["normal"]),
            "area": float(feature["area_mm2"]),
            "center": tuple(float(value) for value in feature.get("center_mm", origin)),
            "normal": tuple(float(value) for value in feature["normal"]),
            "frame": dict(frame),
        }
    if kind == "analytic_rim_datum":
        if feature.get("rim_curve") != "circle":
            raise SemanticPlanCompileError("axisymmetric rim datum must be circular")
        outward = feature.get("outward_normal", feature.get("normal"))
        if outward is None:
            raise SemanticPlanCompileError(
                "axisymmetric rim datum has no unambiguous outward normal"
            )
        return {
            "kind": kind,
            "origin": tuple(float(value) for value in feature["center_mm"]),
            "outward": tuple(float(value) for value in outward),
            "center": tuple(float(value) for value in feature["center_mm"]),
            "radius": float(feature["radius_mm"]),
            "span": float(feature["angular_span_degrees"]),
        }
    if kind == "analytic_axis_datum":
        interfaces = feature.get("endpoint_interfaces", ())
        axis = tuple(float(value) for value in feature["axis_direction"])
        interval = tuple(float(value) for value in feature["extent_interval_mm"])
        oriented: list[Mapping[str, Any]] = []
        for item in interfaces:
            if (
                not isinstance(item, Mapping)
                or item.get("outward_normal") is None
                or item.get("center_mm") is None
            ):
                continue
            coordinate = float(item.get("axial_coordinate_mm", 0.0))
            expected = tuple(
                -value if abs(coordinate - interval[0]) <= abs(coordinate - interval[1]) else value
                for value in axis
            )
            outward = tuple(float(value) for value in item["outward_normal"])
            if sum(left * right for left, right in zip(expected, outward, strict=True)) >= 1.0 - 1e-6:
                oriented.append(item)
        if len(oriented) != 1:
            raise SemanticPlanCompileError(
                "analytic axis datum must expose exactly one oriented endpoint interface"
            )
        interface = oriented[0]
        center = feature.get("center_mm", feature.get("axis_origin_mm"))
        axial_length = feature.get("axial_length_mm")
        if axial_length is None:
            interval = tuple(float(value) for value in feature["extent_interval_mm"])
            axial_length = interval[1] - interval[0]
        return {
            "kind": kind,
            "origin": tuple(float(value) for value in interface["center_mm"]),
            "outward": tuple(float(value) for value in interface["outward_normal"]),
            "center": tuple(float(value) for value in center),
            "axis": axis,
            "axis_origin": tuple(float(value) for value in feature["axis_origin_mm"]),
            "radius": float(feature["radius_mm"]),
            "axial_length": float(axial_length),
            "span": float(feature.get("angular_span_degrees", 360.0)),
            "bounds": tuple(
                float(value)
                for value in (
                    *feature["bounding_box_mm"]["min_mm"],
                    *feature["bounding_box_mm"]["max_mm"],
                )
            ),
        }
    raise SemanticPlanCompileError("axisymmetric primitive requires an analytic datum")


def _compile_axisymmetric_cylinder(
    context: _CompileContext, *, material_mode: MaterialMode
) -> _StepEmission:
    step = context.step
    bounded_placement = (
        ReferencePlacement.OUTWARD_FROM_DATUM
        if material_mode == MaterialMode.ADD
        else ReferencePlacement.INTO_HOST
    )
    through_all = (
        material_mode == MaterialMode.CUT
        and step.reference.placement == ReferencePlacement.THROUGH_ALL
    )
    if (
        step.profile_transition != ProfileTransition.CIRCULAR
        or step.containment.mode != ContainmentMode.FEATURE_ENVELOPE
        or step.reference.placement not in {bounded_placement, ReferencePlacement.THROUGH_ALL}
        or (
            material_mode == MaterialMode.ADD
            and step.reference.placement == ReferencePlacement.THROUGH_ALL
        )
    ):
        raise SemanticPlanCompileError(
            "axisymmetric cylinder is outside the closed primitive"
        )
    _require_feature_kinds(
        context,
        frozenset({"planar_face_datum", "analytic_axis_datum", "analytic_rim_datum"}),
        count=1,
    )
    parameter_groups = {"diameter": frozenset({ParameterRole.DIAMETER})}
    if not through_all:
        parameter_groups["depth"] = frozenset(
            {
                ParameterRole.PROFILE_DEPTH,
                ParameterRole.DEPTH,
                ParameterRole.HEIGHT,
            }
        )
    parameters = _require_parameter_groups(context, parameter_groups)
    diameter = _length_value(parameters["diameter"])
    depth = (
        None
        if through_all
        else _length_value(parameters["depth"])
    )
    feature = context.features[0]
    if (
        feature.get("kind") == "planar_face_datum"
        and feature.get("inner_edge_ids") != []
    ):
        raise SemanticPlanCompileError(
            "axisymmetric cylinder refuses a perforated planar datum"
        )
    try:
        if through_all and feature.get("kind") == "analytic_axis_datum":
            center = feature.get("center_mm", feature.get("axis_origin_mm"))
            axial_length = feature.get("axial_length_mm")
            if axial_length is None:
                interval = tuple(float(value) for value in feature["extent_interval_mm"])
                axial_length = interval[1] - interval[0]
            descriptor = {
                "kind": "analytic_axis_datum",
                "origin": tuple(float(value) for value in center),
                "outward": tuple(float(value) for value in feature["axis_direction"]),
                "center": tuple(float(value) for value in center),
                "axis": tuple(float(value) for value in feature["axis_direction"]),
                "axis_origin": tuple(float(value) for value in feature["axis_origin_mm"]),
                "radius": float(feature["radius_mm"]),
                "axial_length": float(axial_length),
                "span": float(feature.get("angular_span_degrees", 360.0)),
                "bounds": tuple(
                    float(value)
                    for value in (
                        *feature["bounding_box_mm"]["min_mm"],
                        *feature["bounding_box_mm"]["max_mm"],
                    )
                ),
                "neutral_through_all": True,
            }
        else:
            descriptor = _oriented_axis_descriptor(feature)
    except (KeyError, TypeError, ValueError) as error:
        raise SemanticPlanCompileError("axis datum geometry is malformed") from error
    if len(descriptor["origin"]) != 3 or len(descriptor["outward"]) != 3:
        raise SemanticPlanCompileError("axis datum vectors must be three-dimensional")
    magnitude = sum(value * value for value in descriptor["outward"]) ** 0.5
    if abs(magnitude - 1.0) > 1e-6:
        raise SemanticPlanCompileError("axis outward direction must be a unit vector")
    if descriptor["kind"] in {"analytic_axis_datum", "analytic_rim_datum"}:
        if diameter > descriptor["radius"] * 2.0 + 1e-9:
            raise SemanticPlanCompileError(
                "cylinder diameter exceeds its analytic datum diameter"
            )
    p = context.prefix
    lines: list[str] = [
        f"axis_descriptor_{p} = {descriptor!r}",
        f"axis_matches_{p} = []",
    ]
    if descriptor["kind"] == "planar_face_datum":
        lines.extend(
            [
                f"for face_{p} in edited.Faces():",
                f"    if str(face_{p}.geomType()) != 'PLANE':",
                "        continue",
                f"    center_{p} = tuple(float(value) for value in face_{p}.Center().toTuple())",
                f"    if abs(float(face_{p}.Area()) - axis_descriptor_{p}['area']) > max(1e-5, axis_descriptor_{p}['area'] * 1e-8):",
                "        continue",
                f"    if max(abs(left - right) for left, right in zip(center_{p}, axis_descriptor_{p}['center'])) > 1e-5:",
                "        continue",
                "    try:",
                f"        normal_{p} = tuple(float(value) for value in face_{p}.normalAt().toTuple())",
                "    except Exception:",
                "        continue",
                f"    if max(abs(left - right) for left, right in zip(normal_{p}, axis_descriptor_{p}['normal'])) > 1e-6:",
                "        continue",
                f"    if len(face_{p}.Wires()) != 1:",
                "        continue",
                f"    axis_matches_{p}.append(face_{p})",
            ]
        )
    elif descriptor["kind"] == "analytic_rim_datum":
        expected_length = descriptor["radius"] * 3.141592653589793 * descriptor["span"] / 180.0
        lines.extend(
            [
                f"expected_length_{p} = {expected_length!r}",
                f"for edge_{p} in edited.Edges():",
                f"    if str(edge_{p}.geomType()) != 'CIRCLE':",
                "        continue",
                f"    center_{p} = tuple(float(value) for value in edge_{p}.Center().toTuple())",
                f"    if max(abs(left - right) for left, right in zip(center_{p}, axis_descriptor_{p}['center'])) > 1e-5:",
                "        continue",
                f"    if abs(float(edge_{p}.radius()) - axis_descriptor_{p}['radius']) > 1e-5:",
                "        continue",
                f"    if abs(float(edge_{p}.Length()) - expected_length_{p}) > max(1e-5, expected_length_{p} * 1e-8):",
                "        continue",
                f"    axis_matches_{p}.append(edge_{p})",
            ]
        )
    else:
        expected_area = (
            descriptor["radius"]
            * descriptor["axial_length"]
            * 3.141592653589793
            * descriptor["span"]
            / 180.0
        )
        lines.extend(
            [
                f"expected_area_{p} = {expected_area!r}",
                f"from OCP.BRepAdaptor import BRepAdaptor_Surface as BRepAdaptor_Surface_{p}",
                f"for face_{p} in edited.Faces():",
                f"    if str(face_{p}.geomType()) != 'CYLINDER':",
                "        continue",
                f"    if abs(float(face_{p}.Area()) - expected_area_{p}) > max(1e-5, expected_area_{p} * 1e-7):",
                "        continue",
                "    try:",
                f"        cylinder_{p} = BRepAdaptor_Surface_{p}(face_{p}.wrapped).Cylinder()",
                f"        radius_{p} = float(cylinder_{p}.Radius())",
                f"        direction_{p} = (float(cylinder_{p}.Axis().Direction().X()), float(cylinder_{p}.Axis().Direction().Y()), float(cylinder_{p}.Axis().Direction().Z()))",
                f"        location_{p} = (float(cylinder_{p}.Axis().Location().X()), float(cylinder_{p}.Axis().Location().Y()), float(cylinder_{p}.Axis().Location().Z()))",
                "    except Exception:",
                "        continue",
                f"    if abs(radius_{p} - axis_descriptor_{p}['radius']) > 1e-5:",
                "        continue",
                f"    if 1.0 - abs(sum(left * right for left, right in zip(direction_{p}, axis_descriptor_{p}['axis']))) > 1e-6:",
                "        continue",
                f"    offset_{p} = tuple(location_{p}[index] - axis_descriptor_{p}['axis_origin'][index] for index in range(3))",
                f"    projection_{p} = sum(offset_{p}[index] * axis_descriptor_{p}['axis'][index] for index in range(3))",
                f"    radial_{p} = tuple(offset_{p}[index] - projection_{p} * axis_descriptor_{p}['axis'][index] for index in range(3))",
                f"    if sum(value * value for value in radial_{p}) ** 0.5 > 1e-5:",
                "        continue",
                f"    box_{p} = face_{p}.BoundingBox()",
                f"    bounds_{p} = (box_{p}.xmin, box_{p}.ymin, box_{p}.zmin, box_{p}.xmax, box_{p}.ymax, box_{p}.zmax)",
                f"    if max(abs(left - right) for left, right in zip(bounds_{p}, axis_descriptor_{p}['bounds'])) > 1e-5:",
                "        continue",
                f"    axis_matches_{p}.append(face_{p})",
            ]
        )
    lines.extend(
        [
            f"if len(axis_matches_{p}) != 1:",
            "    raise RuntimeError('Semantic axis datum did not resolve uniquely')",
        ]
    )
    if descriptor["kind"] == "planar_face_datum":
        lines.extend(
            [
                f"axis_face_{p} = axis_matches_{p}[0]",
                f"axis_origin_vertex_{p} = cq.Vertex.makeVertex(*axis_descriptor_{p}['origin'])",
                f"axis_boundary_distances_{p} = [float(edge.distance(axis_origin_vertex_{p})) for edge in axis_face_{p}.Edges()]",
                f"if float(axis_face_{p}.distance(axis_origin_vertex_{p})) > 1e-5 or not axis_boundary_distances_{p} or {diameter / 2.0!r} > min(axis_boundary_distances_{p}) + 1e-5:",
                "    raise RuntimeError('Semantic circular disk is not contained by its planar datum')",
            ]
        )
    lines.extend(
        [
            f"source_box_{p} = edited.BoundingBox()",
            f"diagonal_{p} = max((source_box_{p}.xlen ** 2 + source_box_{p}.ylen ** 2 + source_box_{p}.zlen ** 2) ** 0.5, 1.0)",
            f"overlap_{p} = max(1e-3, diagonal_{p} * 1e-5)",
            f"origin_{p} = axis_descriptor_{p}['origin']",
            f"outward_{p} = axis_descriptor_{p}['outward']",
            f"depth_{p} = diagonal_{p} * 2.0 if {through_all!r} else {depth!r}",
        ]
    )
    if through_all and descriptor.get("neutral_through_all"):
        lines.extend(
            [
                f"direction_{p} = outward_{p}",
                f"start_{p} = tuple(origin_{p}[index] - outward_{p}[index] * diagonal_{p} for index in range(3))",
                f"depth_{p} = 2.0 * diagonal_{p} - overlap_{p}",
            ]
        )
        combine = "cut"
    elif material_mode == MaterialMode.ADD:
        lines.extend(
            [
                f"direction_{p} = outward_{p}",
                f"start_{p} = tuple(origin_{p}[index] - outward_{p}[index] * overlap_{p} for index in range(3))",
            ]
        )
        combine = "fuse"
    else:
        lines.extend(
            [
                f"direction_{p} = tuple(-value for value in outward_{p})",
                f"start_{p} = tuple(origin_{p}[index] + outward_{p}[index] * overlap_{p} for index in range(3))",
            ]
        )
        combine = "cut"
    lines.extend(
        [
            f"tool_{p} = cq.Solid.makeCylinder({diameter / 2.0!r}, depth_{p} + overlap_{p}, cq.Vector(*start_{p}), cq.Vector(*direction_{p}))",
            f"edited = edited.{combine}(tool_{p})",
        ]
    )
    suffix = "through_all" if through_all else "bounded"
    return _StepEmission(
        lines=tuple(lines),
        runtime_support="executable",
        primitive=f"axisymmetric_cylinder_{material_mode.value}_{suffix}",
    )


def _compile_bounded_profile(
    context: _CompileContext, *, material_mode: MaterialMode
) -> _StepEmission:
    step = context.step
    placement = (
        ReferencePlacement.OUTWARD_FROM_DATUM
        if material_mode == MaterialMode.ADD
        else ReferencePlacement.INTO_HOST
    )
    through_all = (
        material_mode == MaterialMode.CUT
        and step.reference.placement == ReferencePlacement.THROUGH_ALL
    )
    if (
        step.profile_transition
        not in {ProfileTransition.RECTANGULAR, ProfileTransition.ROUNDED_RECTANGULAR}
        or step.reference.placement not in {placement, ReferencePlacement.THROUGH_ALL}
        or (
            material_mode == MaterialMode.ADD
            and step.reference.placement == ReferencePlacement.THROUGH_ALL
        )
        or step.containment.mode != ContainmentMode.FEATURE_ENVELOPE
    ):
        raise SemanticPlanCompileError("bounded profile is outside the closed primitive")
    _require_feature_kinds(context, frozenset({"planar_face_datum"}), count=1)
    rounded = step.profile_transition == ProfileTransition.ROUNDED_RECTANGULAR
    parameter_groups: dict[str, frozenset[ParameterRole]] = {
        "width": frozenset({ParameterRole.PROFILE_WIDTH, ParameterRole.WIDTH}),
        "height": frozenset({ParameterRole.PROFILE_HEIGHT, ParameterRole.HEIGHT}),
    }
    if not through_all:
        parameter_groups["depth"] = frozenset(
            {
                ParameterRole.PROFILE_DEPTH,
                ParameterRole.DEPTH,
                ParameterRole.RAISED_HEIGHT,
            }
        )
    if rounded:
        parameter_groups["corner_radius"] = frozenset(
            {
                ParameterRole.CORNER_RADIUS,
                ParameterRole.FILLET_RADIUS,
                ParameterRole.RADIUS,
            }
        )
    parameters = _require_parameter_groups(context, parameter_groups)
    width = _length_value(parameters["width"])
    height = _length_value(parameters["height"])
    depth = None if through_all else _length_value(parameters["depth"])
    corner = (
        _length_value(parameters["corner_radius"]) if rounded else None
    )
    if corner is not None and corner >= min(width, height) / 2.0:
        raise SemanticPlanCompileError(
            "rounded-rectangle radius must be smaller than half each profile dimension"
        )
    feature = context.features[0]
    try:
        frame = feature["local_frame"]
        if frame["status"] != "resolved":
            raise SemanticPlanCompileError("planar datum local frame is ambiguous")
        if feature.get("inner_edge_ids") not in (None, []):
            raise SemanticPlanCompileError(
                "bounded profile refuses a perforated support face"
            )
        descriptor = {
            "area": float(feature["area_mm2"]),
            "center": tuple(float(value) for value in feature["center_mm"]),
            "normal": tuple(float(value) for value in feature["normal"]),
            "origin": tuple(float(value) for value in frame["origin_mm"]),
            "x_direction": tuple(float(value) for value in frame["x_direction"]),
        }
    except (KeyError, TypeError, ValueError) as error:
        raise SemanticPlanCompileError("planar profile datum is malformed") from error
    p = context.prefix
    lines = [
        f"face_descriptor_{p} = {descriptor!r}",
        f"face_matches_{p} = []",
        f"for face_{p} in edited.Faces():",
        f"    if str(face_{p}.geomType()) != 'PLANE':",
        "        continue",
        f"    center_{p} = tuple(float(value) for value in face_{p}.Center().toTuple())",
        f"    if abs(float(face_{p}.Area()) - face_descriptor_{p}['area']) > max(1e-5, face_descriptor_{p}['area'] * 1e-8):",
        "        continue",
        f"    if max(abs(left - right) for left, right in zip(center_{p}, face_descriptor_{p}['center'])) > 1e-5:",
        "        continue",
        "    try:",
        f"        normal_observed_{p} = tuple(float(value) for value in face_{p}.normalAt().toTuple())",
        "    except Exception:",
        "        continue",
        f"    if max(abs(left - right) for left, right in zip(normal_observed_{p}, face_descriptor_{p}['normal'])) > 1e-6:",
        "        continue",
        f"    face_matches_{p}.append(face_{p})",
        f"if len(face_matches_{p}) != 1:",
        "    raise RuntimeError('Semantic planar datum did not resolve uniquely')",
        f"source_box_{p} = edited.BoundingBox()",
        f"diagonal_{p} = max((source_box_{p}.xlen ** 2 + source_box_{p}.ylen ** 2 + source_box_{p}.zlen ** 2) ** 0.5, 1.0)",
        f"overlap_{p} = max(1e-3, diagonal_{p} * 1e-5)",
        f"normal_{p} = face_descriptor_{p}['normal']",
    ]
    if material_mode == MaterialMode.ADD:
        lines.extend(
            [
                f"plane_origin_{p} = tuple(face_descriptor_{p}['origin'][index] - normal_{p}[index] * overlap_{p} for index in range(3))",
                f"extrusion_{p} = {depth!r} + overlap_{p}",
            ]
        )
        combine = "fuse"
    else:
        lines.extend(
            [
                f"plane_origin_{p} = tuple(face_descriptor_{p}['origin'][index] + normal_{p}[index] * overlap_{p} for index in range(3))",
                f"depth_{p} = diagonal_{p} * 2.0 if {through_all!r} else {depth!r}",
                f"extrusion_{p} = -(depth_{p} + overlap_{p})",
            ]
        )
        combine = "cut"
    lines.append(
        f"plane_{p} = cq.Plane(origin=cq.Vector(*plane_origin_{p}), xDir=cq.Vector(*face_descriptor_{p}['x_direction']), normal=cq.Vector(*normal_{p}))"
    )
    if rounded:
        lines.extend(
            [
                f"sketch_{p} = cq.Sketch().rect({width!r}, {height!r}).vertices().fillet({corner!r})",
                f"profile_{p} = cq.Workplane(plane_{p}).placeSketch(sketch_{p})",
            ]
        )
    else:
        lines.append(
            f"profile_{p} = cq.Workplane(plane_{p}).rect({width!r}, {height!r})"
        )
    lines.extend(
        [
            f"tool_{p} = profile_{p}.extrude(extrusion_{p}, combine=False).val()",
            f"edited = edited.{combine}(tool_{p})",
        ]
    )
    profile_name = "rounded_rectangle" if rounded else "rectangle"
    suffix = "through_all" if through_all else "bounded"
    return _StepEmission(
        lines=tuple(lines),
        runtime_support="executable",
        primitive=f"profile_sweep_{material_mode.value}_{profile_name}_{suffix}",
    )
def _compile_profile_cut(context: _CompileContext) -> _StepEmission:
    step = context.step
    if step.profile_transition in {
        ProfileTransition.RECTANGULAR,
        ProfileTransition.ROUNDED_RECTANGULAR,
    }:
        return _compile_bounded_profile(context, material_mode=MaterialMode.CUT)
    if (
        step.profile_transition != ProfileTransition.NONE
        or step.reference.placement != ReferencePlacement.THROUGH_ALL
        or step.containment.mode != ContainmentMode.FEATURE_ENVELOPE
    ):
        raise SemanticPlanCompileError("profile-sweep cut is outside the closed primitive")
    _require_feature_kinds(
        context, frozenset({"capsule_slot", "paired_floor_pocket"}), count=1
    )
    _require_parameters(context, ())
    feature = context.features[0]
    try:
        descriptor = feature["floor_faces"][0]
        axis = str(feature["through_axis"])
        direction = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[axis]
        expected_area = float(descriptor["area_mm2"])
        expected_center = tuple(float(value) for value in descriptor["center_mm"])
        expected_normal = tuple(float(value) for value in descriptor["normal"])
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise SemanticPlanCompileError("profile-sweep feature geometry is malformed") from error
    p = context.prefix
    return _StepEmission(
        lines=(
            f"expected_area_{p} = {expected_area!r}",
            f"expected_center_{p} = {expected_center!r}",
            f"expected_normal_{p} = {expected_normal!r}",
            f"matches_{p} = []",
            f"for face_{p} in edited.Faces():",
            f"    if str(face_{p}.geomType()) != 'PLANE':",
            "        continue",
            f"    center_{p} = tuple(float(value) for value in face_{p}.Center().toTuple())",
            "    try:",
            f"        normal_{p} = tuple(float(value) for value in face_{p}.normalAt().toTuple())",
            "    except Exception:",
            "        continue",
            f"    if abs(float(face_{p}.Area()) - expected_area_{p}) > max(1e-5, abs(expected_area_{p}) * 1e-8):",
            "        continue",
            f"    if max(abs(left - right) for left, right in zip(center_{p}, expected_center_{p})) > 1e-5:",
            "        continue",
            f"    if max(abs(left - right) for left, right in zip(normal_{p}, expected_normal_{p})) > 1e-6:",
            "        continue",
            f"    matches_{p}.append(face_{p})",
            f"if len(matches_{p}) != 1:",
            "    raise RuntimeError('Semantic floor descriptor did not resolve uniquely')",
            f"bbox_{p} = edited.BoundingBox()",
            f"span_{p} = max(2.0 * (bbox_{p}.xlen ** 2 + bbox_{p}.ylen ** 2 + bbox_{p}.zlen ** 2) ** 0.5, 1.0)",
            f"direction_{p} = {direction!r}",
            f"positive_{p} = cq.Vector(*(value * span_{p} for value in direction_{p}))",
            f"negative_{p} = cq.Vector(*(-value * span_{p} for value in direction_{p}))",
            f"floor_{p} = matches_{p}[0]",
            f"tool_positive_{p} = cq.Solid.extrudeLinear(floor_{p}.outerWire(), floor_{p}.innerWires(), positive_{p})",
            f"tool_negative_{p} = cq.Solid.extrudeLinear(floor_{p}.outerWire(), floor_{p}.innerWires(), negative_{p})",
            f"edited = edited.cut(tool_positive_{p}.fuse(tool_negative_{p}))",
        ),
        runtime_support="executable",
        primitive="profile_sweep_cut_through_all",
    )


def _compile_edge_cut(context: _CompileContext) -> _StepEmission:
    step = context.step
    if step.reference.placement == ReferencePlacement.ONE_RIM:
        return _compile_single_edge_cut(context)
    if (
        step.profile_transition != ProfileTransition.CHAMFER
        or step.reference.placement != ReferencePlacement.BOTH_RIMS
        or step.containment.mode != ContainmentMode.FEATURE_ENVELOPE
    ):
        raise SemanticPlanCompileError("edge-transition cut is outside the closed primitive")
    _require_feature_kinds(context, frozenset({"through_hole"}))
    parameters = _require_parameters(context, (ParameterRole.CHAMFER_DISTANCE,))
    distance = _length_value(parameters[ParameterRole.CHAMFER_DISTANCE])
    descriptors: list[dict[str, Any]] = []
    try:
        for feature in context.features:
            radius = float(feature["radius_mm"])
            if distance >= radius:
                raise SemanticPlanCompileError(
                    "chamfer distance must be smaller than every selected radius"
                )
            descriptors.append(
                {
                    "area": float(feature["face_area_mm2"]),
                    "center": tuple(float(value) for value in feature["face_center_mm"]),
                    "radius": radius,
                }
            )
    except (KeyError, TypeError, ValueError) as error:
        raise SemanticPlanCompileError("edge-transition feature geometry is malformed") from error
    p = context.prefix
    return _StepEmission(
        lines=(
            f"descriptors_{p} = {descriptors!r}",
            f"selected_edges_{p} = []",
            f"for descriptor_{p} in descriptors_{p}:",
            f"    faces_{p} = []",
            f"    for face_{p} in edited.Faces():",
            f"        if str(face_{p}.geomType()) != 'CYLINDER':",
            "            continue",
            f"        center_{p} = tuple(float(value) for value in face_{p}.Center().toTuple())",
            f"        if abs(float(face_{p}.Area()) - descriptor_{p}['area']) > max(1e-5, descriptor_{p}['area'] * 1e-8):",
            "            continue",
            f"        if max(abs(left - right) for left, right in zip(center_{p}, descriptor_{p}['center'])) > 1e-5:",
            "            continue",
            f"        faces_{p}.append(face_{p})",
            f"    if len(faces_{p}) != 1:",
            "        raise RuntimeError('Semantic cylinder descriptor did not resolve uniquely')",
            f"    rims_{p} = []",
            f"    for edge_{p} in faces_{p}[0].Edges():",
            f"        if str(edge_{p}.geomType()) != 'CIRCLE':",
            "            continue",
            f"        if abs(float(edge_{p}.radius()) - descriptor_{p}['radius']) > 1e-5:",
            "            continue",
            f"        if float(edge_{p}.Length()) < 2.0 * 3.141592653589793 * descriptor_{p}['radius'] * 0.98:",
            "            continue",
            f"        rims_{p}.append(edge_{p})",
            f"    if len(rims_{p}) != 2:",
            "        raise RuntimeError('Semantic cylinder did not resolve to two rims')",
            f"    selected_edges_{p}.extend(rims_{p})",
            f"edited = cq.Workplane(obj=edited).newObject(selected_edges_{p}).chamfer({distance!r}).val()",
        ),
        runtime_support="executable",
        primitive="edge_transition_cut_chamfer",
    )


def _compile_profile_add(context: _CompileContext) -> _StepEmission:
    step = context.step
    if step.profile_transition in {
        ProfileTransition.RECTANGULAR,
        ProfileTransition.ROUNDED_RECTANGULAR,
    }:
        return _compile_bounded_profile(context, material_mode=MaterialMode.ADD)
    if (
        step.profile_transition != ProfileTransition.TAPERED
        or step.reference.placement != ReferencePlacement.SYMMETRIC_PAIR
        or step.containment.mode != ContainmentMode.FEATURE_ENVELOPE
    ):
        raise SemanticPlanCompileError("profile-sweep add is outside the closed primitive")
    _require_feature_kinds(context, frozenset({"clevis_gap"}), count=1)
    parameters = _require_parameters(context, (ParameterRole.RIB_THICKNESS,))
    _length_value(parameters[ParameterRole.RIB_THICKNESS])
    return _fail_closed(
        context,
        "paired tapered profile construction is not independently localized",
        "profile_sweep_add_symmetric_tapered",
    )


def _compile_axisymmetric_add(context: _CompileContext) -> _StepEmission:
    step = context.step
    if step.profile_transition == ProfileTransition.CIRCULAR:
        return _compile_axisymmetric_cylinder(
            context, material_mode=MaterialMode.ADD
        )
    if (
        step.profile_transition == ProfileTransition.TAPERED
        and step.reference.placement == ReferencePlacement.BOTH_ENDS
        and step.containment.mode == ContainmentMode.SELECTED_COMPONENTS
    ):
        _require_feature_kinds(context, frozenset({"long_pin"}))
        _require_parameters(context, ())
        descriptors: list[dict[str, Any]] = []
        try:
            for feature in context.features:
                policy = feature["derived_head_policy"]
                descriptors.append(
                    {
                        "feature_id": str(feature["feature_id"]),
                        "minimum": tuple(
                            float(value)
                            for value in feature["solid_bounding_box_mm"]["min_mm"]
                        ),
                        "maximum": tuple(
                            float(value)
                            for value in feature["solid_bounding_box_mm"]["max_mm"]
                        ),
                        "volume": float(feature["solid_volume_mm3"]),
                        "axis": tuple(float(value) for value in feature["axis"]),
                        "endpoints": tuple(
                            tuple(float(value) for value in endpoint)
                            for endpoint in feature["axis_endpoints_mm"]
                        ),
                        "diameter": float(policy["diameter_mm"]),
                        "thickness": float(policy["thickness_mm"]),
                        "overlap": float(policy["attachment_overlap_mm"]),
                    }
                )
        except (KeyError, TypeError, ValueError) as error:
            raise SemanticPlanCompileError(
                "axisymmetric selected-component geometry is malformed"
            ) from error
        p = context.prefix
        return _StepEmission(
            lines=(
                f"descriptors_{p} = {descriptors!r}",
                f"output_{p} = []",
                f"matched_{p} = set()",
                f"for solid_{p} in edited.Solids():",
                f"    box_{p} = solid_{p}.BoundingBox()",
                f"    bounds_{p} = (box_{p}.xmin, box_{p}.ymin, box_{p}.zmin, box_{p}.xmax, box_{p}.ymax, box_{p}.zmax)",
                f"    candidates_{p} = []",
                f"    for descriptor_{p} in descriptors_{p}:",
                f"        expected_{p} = descriptor_{p}['minimum'] + descriptor_{p}['maximum']",
                f"        if max(abs(left - right) for left, right in zip(bounds_{p}, expected_{p})) > 1e-5:",
                "            continue",
                f"        if abs(float(solid_{p}.Volume()) - descriptor_{p}['volume']) > max(1e-5, descriptor_{p}['volume'] * 1e-7):",
                "            continue",
                f"        candidates_{p}.append(descriptor_{p})",
                f"    if len(candidates_{p}) > 1:",
                "        raise RuntimeError('Semantic component descriptor was ambiguous')",
                f"    if not candidates_{p}:",
                f"        output_{p}.append(solid_{p})",
                "        continue",
                f"    descriptor_{p} = candidates_{p}[0]",
                f"    axis_{p} = descriptor_{p}['axis']",
                f"    lower_{p}, upper_{p} = descriptor_{p}['endpoints']",
                f"    thickness_{p} = descriptor_{p}['thickness']",
                f"    overlap_{p} = descriptor_{p}['overlap']",
                f"    radius_{p} = descriptor_{p}['diameter'] / 2.0",
                f"    lower_start_{p} = cq.Vector(*(lower_{p}[index] - axis_{p}[index] * thickness_{p} for index in range(3)))",
                f"    upper_start_{p} = cq.Vector(*(upper_{p}[index] - axis_{p}[index] * overlap_{p} for index in range(3)))",
                f"    direction_{p} = cq.Vector(*axis_{p})",
                f"    heads_{p} = (",
                f"        cq.Solid.makeCylinder(radius_{p}, thickness_{p} + overlap_{p}, lower_start_{p}, direction_{p}),",
                f"        cq.Solid.makeCylinder(radius_{p}, thickness_{p} + overlap_{p}, upper_start_{p}, direction_{p}),",
                "    )",
                f"    component_{p} = solid_{p}",
                f"    for head_{p} in heads_{p}:",
                f"        component_{p} = component_{p}.fuse(head_{p})",
                f"    output_{p}.append(component_{p})",
                f"    matched_{p}.add(descriptor_{p}['feature_id'])",
                f"if matched_{p} != {{item['feature_id'] for item in descriptors_{p}}}:",
                "    raise RuntimeError('Not every semantic component resolved')",
                f"edited = cq.Compound.makeCompound(output_{p})",
            ),
            runtime_support="executable",
            primitive="axisymmetric_add_both_ends",
        )

    if (
        step.profile_transition == ProfileTransition.GROOVED
        and step.reference.placement == ReferencePlacement.AXIS_SPAN
        and step.containment.mode == ContainmentMode.FEATURE_ENVELOPE
    ):
        _require_feature_kinds(context, frozenset({"clevis_gap"}), count=1)
        parameters = _require_parameters(
            context, (ParameterRole.DIAMETER, ParameterRole.GROOVE_DEPTH)
        )
        diameter = _length_value(parameters[ParameterRole.DIAMETER])
        groove_depth = _length_value(parameters[ParameterRole.GROOVE_DEPTH])
        if groove_depth >= diameter / 2.0:
            raise SemanticPlanCompileError(
                "groove depth must be smaller than the additive profile radius"
            )
        return _fail_closed(
            context,
            "additive grooved connector geometry lacks a closed source-only profile",
            "axisymmetric_add_grooved",
        )

    raise SemanticPlanCompileError("axisymmetric add is outside the closed primitive")


def _compile_axisymmetric_cut(context: _CompileContext) -> _StepEmission:
    return _compile_axisymmetric_cylinder(context, material_mode=MaterialMode.CUT)


def _compile_feature_copy_add(context: _CompileContext) -> _StepEmission:
    step = context.step
    if (
        step.profile_transition != ProfileTransition.COPY
        or step.reference.placement != ReferencePlacement.OPPOSITE_HOST_SIDE
        or step.containment.mode != ContainmentMode.HOST_BBOX
    ):
        raise SemanticPlanCompileError("feature-copy add is outside the closed primitive")
    _require_feature_kinds(context, frozenset({"lowered_plateau"}), count=1)
    _require_parameters(context, ())
    return _fail_closed(
        context,
        "a local feature solid cannot be isolated from the observed plateau face",
        "feature_copy_add_local",
    )


def _compile_text_add(context: _CompileContext) -> _StepEmission:
    step = context.step
    if (
        step.profile_transition != ProfileTransition.NONE
        or step.reference.placement != ReferencePlacement.ON_FACE
        or step.containment.mode != ContainmentMode.FEATURE_ENVELOPE
    ):
        raise SemanticPlanCompileError("text-relief add is outside the closed primitive")
    _require_feature_kinds(context, frozenset({"lowered_plateau"}), count=1)
    parameters = _require_parameters(
        context,
        (
            ParameterRole.TEXT_VALUE,
            ParameterRole.FONT_NAME,
            ParameterRole.FONT_HEIGHT,
            ParameterRole.RAISED_HEIGHT,
        ),
    )
    text = _text_value(parameters[ParameterRole.TEXT_VALUE], ParameterValueKind.TEXT)
    font = _text_value(parameters[ParameterRole.FONT_NAME], ParameterValueKind.FONT)
    font_height = _length_value(parameters[ParameterRole.FONT_HEIGHT])
    raised_height = _length_value(parameters[ParameterRole.RAISED_HEIGHT])
    feature = context.features[0]
    try:
        center = tuple(float(value) for value in feature["center_mm"])
        x_direction = tuple(
            float(value) for value in feature["text_workplane"]["x_direction"]
        )
        normal = tuple(float(value) for value in feature["text_workplane"]["normal"])
        x_bounds = tuple(float(value) for value in feature["plateau_bounds_mm"]["X"])
        z_bounds = tuple(float(value) for value in feature["plateau_bounds_mm"]["Z"])
        relief_height = float(feature["relief_height_mm"])
    except (KeyError, TypeError, ValueError) as error:
        raise SemanticPlanCompileError("text-relief feature geometry is malformed") from error
    if raised_height > relief_height + 1e-6:
        raise SemanticPlanCompileError("raised text exceeds the source-derived relief height")
    p = context.prefix
    return _StepEmission(
        lines=(
            f"plane_{p} = cq.Plane(origin=cq.Vector(*{center!r}), xDir=cq.Vector(*{x_direction!r}), normal=cq.Vector(*{normal!r}))",
            f"text_tool_{p} = (cq.Workplane(plane_{p}).text({text!r}, {font_height!r}, {raised_height!r}, combine=False, font={font!r}, kind='regular', halign='center', valign='center').val())",
            f"text_box_{p} = text_tool_{p}.BoundingBox()",
            f"if text_box_{p}.xmin < {x_bounds[0]!r} - 1e-5 or text_box_{p}.xmax > {x_bounds[1]!r} + 1e-5 or text_box_{p}.zmin < {z_bounds[0]!r} - 1e-5 or text_box_{p}.zmax > {z_bounds[1]!r} + 1e-5:",
            "    raise RuntimeError('Semantic text exceeds its selected feature envelope')",
            f"edited = edited.fuse(text_tool_{p})",
        ),
        runtime_support="executable",
        primitive="text_relief_add_on_face",
    )


STEP_COMPILER_REGISTRY: Mapping[
    tuple[TopologyClass, MaterialMode], _StepCompiler
] = MappingProxyType(
    {
        (TopologyClass.EDGE_TRANSITION, MaterialMode.CUT): _compile_edge_cut,
        (TopologyClass.PROFILE_SWEEP, MaterialMode.CUT): _compile_profile_cut,
        (TopologyClass.PROFILE_SWEEP, MaterialMode.ADD): _compile_profile_add,
        (TopologyClass.AXISYMMETRIC_PROFILE, MaterialMode.ADD): _compile_axisymmetric_add,
        (TopologyClass.AXISYMMETRIC_PROFILE, MaterialMode.CUT): _compile_axisymmetric_cut,
        (TopologyClass.FEATURE_COPY, MaterialMode.ADD): _compile_feature_copy_add,
        (TopologyClass.TEXT_RELIEF, MaterialMode.ADD): _compile_text_add,
    }
)


def compile_semantic_plan(
    plan: PlanHypothesis,
    feature_candidates: Sequence[Mapping[str, Any]],
    parameter_extraction: ParameterExtraction,
    source_solid_count: int,
    *,
    source_datum_ids: Sequence[str] = ("host_bbox",),
) -> CompiledSemanticPlan:
    """Compile one selected semantic hypothesis without task-name dispatch."""

    if isinstance(source_solid_count, bool) or not isinstance(source_solid_count, int):
        raise SemanticPlanCompileError("source_solid_count must be a positive integer")
    if source_solid_count <= 0:
        raise SemanticPlanCompileError("source_solid_count must be a positive integer")
    if isinstance(source_datum_ids, (str, bytes)):
        raise SemanticPlanCompileError("source_datum_ids must be a sequence of IDs")
    datum_ids = frozenset(source_datum_ids)
    if any(not isinstance(value, str) or not value for value in datum_ids):
        raise SemanticPlanCompileError("source_datum_ids contains an invalid ID")

    canonical_plan = _canonical_hypothesis(plan)
    features = _feature_ledger(feature_candidates)
    parameters = _parameter_ledger(parameter_extraction)
    _validate_references(
        canonical_plan,
        features=features,
        parameters=parameters,
        source_datum_ids=datum_ids,
    )
    consumed_parameter_sequence = [
        parameter_id
        for step in canonical_plan.steps
        for parameter_id in step.parameter_ids
    ]
    consumed_parameter_ids = set(consumed_parameter_sequence)
    if (
        consumed_parameter_ids != set(parameters)
        or len(consumed_parameter_sequence) != len(consumed_parameter_ids)
    ):
        raise SemanticPlanCompileError(
            "semantic plans must consume every request parameter exactly once "
            "through typed step bindings"
        )

    emissions: list[_StepEmission] = []
    assertion_steps: list[dict[str, Any]] = []
    for index, step in enumerate(canonical_plan.steps, start=1):
        key = (step.topology_class, step.material_mode)
        compiler = STEP_COMPILER_REGISTRY.get(key)
        if compiler is None:
            raise SemanticPlanCompileError(
                "unsupported semantic compiler key: "
                f"({step.topology_class.value}, {step.material_mode.value})"
            )
        selected_features = tuple(
            copy.deepcopy(features[feature_id]) for feature_id in step.selection.feature_ids
        )
        selected_parameters = tuple(parameters[value] for value in step.parameter_ids)
        context = _CompileContext(
            step_index=index,
            step=step,
            features=selected_features,
            parameters=selected_parameters,
        )
        emission = compiler(context)
        emissions.append(emission)
        assertion_steps.append(
            {
                "step_id": step.step_id,
                "dispatch_key": [step.topology_class.value, step.material_mode.value],
                "primitive": emission.primitive,
                "runtime_support": emission.runtime_support,
                "selection": {
                    "feature_ids": list(step.selection.feature_ids),
                    "cardinality": step.selection.cardinality.value,
                    "features": list(selected_features),
                },
                "reference": {
                    "kind": step.reference.kind.value,
                    "reference_ids": list(step.reference.reference_ids),
                    "placement": step.reference.placement.value,
                },
                "parameters": [parameter_payload(value) for value in selected_parameters],
                "containment": {
                    "mode": step.containment.mode.value,
                    "reference_ids": list(step.containment.reference_ids),
                },
            }
        )

    normalized = _canonical_json_value(plan_payload(canonical_plan), "normalized plan")
    digest = plan_sha256(canonical_plan)
    lines = [
        "def my_cad_function(args):",
        "    import cadquery as cq",
        "",
        "    imported = cq.importers.importStep(args['input_file'])",
        "    values = imported.vals()",
        "    if not values:",
        "        raise RuntimeError('STEP import produced no shapes')",
        "    edited = values[0] if len(values) == 1 else cq.Compound.makeCompound(values)",
    ]
    for step, emission in zip(canonical_plan.steps, emissions, strict=True):
        lines.extend(("", f"    # semantic_step:{step.step_id}"))
        lines.extend(f"    {line}" if line else "" for line in emission.lines)
    lines.extend(("", "    return edited", ""))
    code = "\n".join(lines)
    try:
        compile(code, "<semantic-plan>", "exec")
    except SyntaxError as error:  # This is a compiler defect, surfaced fail-closed.
        raise SemanticPlanCompileError("generated semantic plan is not valid Python") from error

    request_assertions = _canonical_json_value(
        {
            "schema_version": "semantic-request-assertions-0.2",
            "plan_sha256": digest,
            "request_instruction_sha256": parameter_extraction.instruction_sha256,
            "parameter_extraction": extraction_payload(parameter_extraction),
            "parameter_extraction_sha256": extraction_sha256(parameter_extraction),
            "parameter_ledger_sha256": sha256_json(
                {
                    "parameter_ids": sorted(parameters),
                    "parameters": [
                        parameter_payload(parameters[parameter_id])
                        for parameter_id in sorted(parameters)
                    ],
                }
            ),
            "parameter_ledger_ids": sorted(parameters),
            "source_solid_count": source_solid_count,
            "source_datum_ids": sorted(datum_ids),
            "steps": assertion_steps,
        },
        "request assertions",
    )
    return CompiledSemanticPlan(
        normalized_plan=normalized,
        plan_sha256=digest,
        code=code,
        request_assertions=request_assertions,
    )


__all__ = [
    "CompiledSemanticPlan",
    "STEP_COMPILER_REGISTRY",
    "SemanticPlanCompileError",
    "compile_semantic_plan",
]
