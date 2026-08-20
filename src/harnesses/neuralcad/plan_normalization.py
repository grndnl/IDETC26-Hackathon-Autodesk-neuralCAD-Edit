"""Audited, deterministic normalization of model-authored plan dialects."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from pydantic import JsonValue

from .strict_model import StrictModel

if TYPE_CHECKING:
    from .models import SceneSnapshot


# Frozen-plan motivations for this bounded dialect table:
# - Public-48 case 01's typed-direct plan emitted ``hole_diameter_mm`` for pattern.
# - Milestone 11A ``bracket-hole-grooves/attempt_01_raw.json`` emitted ``diameter_mm``.
# - The Phase-3 ``depth_to_extent`` regression fixture freezes the extent spelling.
# - The Phase-3 ``fillet_radius`` and ``chamfer_size`` fixtures freeze model dialects
#   seen in validator-failure probes even though those rejected payloads were not
#   promoted to experiment artifacts.
_PARAMETER_ALIASES: tuple[tuple[str, str, float], ...] = (
    ("hole_diameter_mm", "radius_mm", 0.5),
    ("diameter_mm", "radius_mm", 0.5),
    ("depth_mm", "extent_mm", 1.0),
    ("fillet_radius_mm", "radius_mm", 1.0),
    ("chamfer_size_mm", "distance_mm", 1.0),
)
_MM_NAME = re.compile(r"\b[a-z][a-z0-9_]*_mm\b")
_SIDE_VOCABULARY = re.compile(
    r"\bside\s*=\s*(outward\|inward|inward\|outward|positive\|negative|negative\|positive)"
)
_RELATIVE_TO_SIGNED = {"outward": "positive", "inward": "negative"}
_SIGNED_TO_RELATIVE = {value: key for key, value in _RELATIVE_TO_SIGNED.items()}
_UNIT_SUFFIXES: tuple[tuple[str, float, str], ...] = (
    ("_inches", 25.4, "inches"),
    ("_inch", 25.4, "inches"),
    ("_in", 25.4, "inches"),
    ("_cm", 10.0, "centimeters"),
)
# Frozen-failure motivation for this legacy-recipe table:
# Public-48 request 04 (spanner) died in
# ``cases/04-B7A2N74ZJBF9MZHU-1770166308-11235/run_01/routes/typed_direct/
# execution_attempt_02/failure.json`` with
# ``ExecutionError: Unsupported boolean-add primitive 'spanner-fill'``.
# The planner prompt advertises that legacy macro by its English name
# ("spanner-fill", ``live_models.py``) while ``compiler.py`` dispatches on the
# literal ``slot_depth_fill`` and reads ``depth_reduction_mm`` and
# ``preserve_parallel_gap_mm``. ``capabilities/catalog.py`` declares the
# boolean-add parameter contract only as "legacy primitive recipe or tool
# primitive object", so neither the primitive vocabulary nor its parameter
# names can be derived from the catalog; the pair is frozen here instead.
# Each entry renames one primitive and, with it, the recipe parameter names it
# implies. A rename copies the model-authored value unchanged.
_RECIPE_PRIMITIVE_ALIASES: Mapping[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    "spanner_fill": (
        "slot_depth_fill",
        (
            ("cutout_shallower_by_mm", "depth_reduction_mm"),
            ("parallel_surface_spacing_mm", "preserve_parallel_gap_mm"),
        ),
    ),
}
_RECIPE_COMPILE_MODES = frozenset({"boolean_add_recipe"})
# Single-vector field names, harvested from the code that reads them:
# ``parameter_binding`` calls ``_vector`` on ``min_xyz_mm``, ``size_xyz_mm``,
# ``center_xyz_mm``, ``start_xyz_mm`` and ``axis_xyz``, and ``_axis`` also reads
# ``axis_direction_xyz``; ``executor`` reads ``direction_xyz`` and ``normal_xyz``;
# ``capabilities/catalog`` parameter contracts declare ``axis_start_xyz_mm``,
# ``base_point_xyz_mm``, ``max_xyz_mm``, ``origin_xyz_mm``,
# ``profile_center_xyz_mm`` and ``translation_xyz_mm``.
# The plural ``translations_xyz_mm`` and ``centers_xyz_mm`` names are deliberately
# absent: they carry a *sequence* of vectors, so a list of three-number lists is
# their valid shape rather than a mis-shaped vector. Public-48 requests 02, 11, 23
# and 33 all emit two-, three- and four-element lists of vectors under
# ``translations_xyz_mm``, and coercing those would corrupt a valid payload.
_SINGLE_VECTOR_FIELDS = frozenset(
    {
        "axis_direction_xyz",
        "axis_start_xyz_mm",
        "axis_xyz",
        "base_point_xyz_mm",
        "center_xyz_mm",
        "direction_xyz",
        "max_xyz_mm",
        "min_xyz_mm",
        "normal_xyz",
        "origin_xyz_mm",
        "profile_center_xyz_mm",
        "size_xyz_mm",
        "start_xyz_mm",
        "translation_xyz_mm",
    }
)
_VECTOR_COMPONENT_NAMES: tuple[tuple[str, ...], ...] = (
    ("x", "x_mm"),
    ("y", "y_mm"),
    ("z", "z_mm"),
)
_VECTOR_COMPONENT_VOCABULARY = frozenset(
    name for names in _VECTOR_COMPONENT_NAMES for name in names
)
_VECTOR_TEXT_SEPARATOR = re.compile(r"[,;\s]+")
# Frozen-failure motivation for this primitive base-point dialect:
# Public-48 request 39 died in ``routes/typed_direct`` with
# ``primitive.placement.center_xyz_mm must contain three numbers`` while every
# tube and cylinder carried ``placement.base_center_xyz_mm``.
# ``parameter_binding._canonical_primitive`` reads a cylinder or tube base point
# from ``primitive.start_xyz_mm`` and derives it from ``placement.center_xyz_mm``
# as ``center - axis * height / 2``, so "base center" names ``start_xyz_mm``
# exactly and renaming it to ``center_xyz_mm`` would displace the primitive by
# half its height. That request's own numbers prove the base reading: its cap
# base sits at the neck base plus the neck height, twice.
# ``axis_start_xyz_mm`` joined the dialect from Public-48 request 21: replaying
# its planner with connective guidance produced ``placement.axis_start_xyz_mm``
# in 2 of 2 samples and died on the same error. The start of the axis is the
# base-face centre, so it names ``start_xyz_mm`` exactly, like ``base_center``.
_PRIMITIVE_BASE_POINT_ALIASES = ("base_center_xyz_mm", "axis_start_xyz_mm")
_PRIMITIVE_BASE_POINT_KINDS = frozenset({"cylinder", "tube"})
# Frozen-failure motivation for the tube outer-measure dialect:
# ``parameter_binding._canonical_primitive`` reads a tube's outer measure only
# from ``outer_radius_mm``/``outer_diameter_mm``, yet the dialect it *emits* --
# and the one ``capabilities/runtime._make_primitive`` reads back -- spells that
# same measure ``radius_mm``. A planner that writes the harness's own published
# tube dialect is therefore rejected for it. Public-48 request 21 died exactly
# there: ``primitive.outer_diameter_mm must be numeric`` on a groove tool
# declared ``{kind: tube, radius_mm: 1.06, inner_radius_mm: 0.95}``, which threw
# away the connecting bridge and the 1.7 mm bore planned in the same payload.
# The rename is only safe when the spec names its *other* radius explicitly:
# a tube has exactly two, so once one is labelled ``inner`` the unqualified one
# can only be the outer. Without an inner measure the spec is not yet a tube and
# the binder's own error is the right answer.
_TUBE_OUTER_MEASURE_ALIASES = (
    ("radius_mm", "outer_radius_mm"),
    ("diameter_mm", "outer_diameter_mm"),
)
_TUBE_INNER_MEASURE_NAMES = ("inner_radius_mm", "inner_diameter_mm")
# Frozen-failure motivation for dropping a re-declared primitive creation:
# ``capabilities/runtime._boolean`` builds its tool from the declared ``tool``
# spec (``tools = [_make_primitive(tool_spec)]``) and reads an *existing*
# step-output solid only through ``tool_solid_handles``. So a ``create_primitive``
# step whose primitive a later boolean re-declares as its own ``tool`` never
# feeds that boolean: its one observable effect is a duplicate solid left beside
# the boolean's result, which ``_create_primitive`` then refuses outright when
# the duplicate overlaps the source. Public-48 request 21 lost its whole
# partial-recovery candidate that way -- ``New separate solid overlaps source by
# 0.678583 mm3`` -- on a plan that created a bridging sleeve and fused the same
# sleeve in the very next step. Dropping the creation leaves exactly the
# geometry the boolean was already going to build.
_BOOLEAN_TOOL_OPERATIONS = frozenset(
    {"boolean_add", "boolean_cut", "boolean_intersect"}
)
_EQUAL_SIDE_AND_VERTICAL = "equal_side_and_vertical"
_CONTRACT_PARAMETER_FIELDS = ("source", "value", "units", "rationale")
_FREE_PARAMETER_SOURCES = frozenset({"design_policy", "unresolved"})
_PARAMETER_NAME_CONNECTORS = frozenset({"per", "of", "to", "and"})
_PARAMETER_NAME_UNITS = frozenset({"mm", "cm", "m", "in", "inch", "inches"})
_CONTRACT_WORD = re.compile(r"[a-z0-9]+")


class Normalization(StrictModel):
    """One exact, auditable rewrite of a planner payload."""

    rule: str
    path: str
    before: JsonValue
    after: JsonValue
    rationale: str


class NormalizationResult(StrictModel):
    """An immutable-copy result and every deterministic rewrite applied to it."""

    payload: dict[str, JsonValue]
    normalizations: tuple[Normalization, ...]


class ContractNormalizationResult(StrictModel):
    """A normalized contract copy and its field-hygiene audit trail."""

    contract: dict[str, JsonValue]
    normalizations: tuple[Normalization, ...]


def normalize_contract(contract: Mapping[str, Any]) -> ContractNormalizationResult:
    """Normalize contract bookkeeping before strict ``EditContract`` parsing.

    The pass cannot infer dimensions, selectors, or feature geometry. It only
    repairs duplicate parameter bookkeeping, provenance, and the route label
    implied by the contract's already-authored fields.
    """

    normalized = copy.deepcopy(dict(contract))
    normalizations: list[Normalization] = []
    _dedupe_parameter_names(normalized, normalizations)
    _ensure_free_parameter_records(normalized, normalizations)
    _normalize_free_parameter_provenance(normalized, normalizations)
    _normalize_route_from_fields(normalized, normalizations)
    return ContractNormalizationResult(
        contract=cast(dict[str, JsonValue], normalized),
        normalizations=tuple(normalizations),
    )


def normalize_plan_payload(
    payload: Mapping[str, Any],
    snapshot: SceneSnapshot,
    *,
    catalog: Mapping[Any, Any],
) -> NormalizationResult:
    """Return a normalized deep copy without changing model-authored geometry intent."""

    normalized = copy.deepcopy(dict(payload))
    normalizations: list[Normalization] = []
    contract = normalized.get("contract")
    if isinstance(contract, dict):
        contract_result = normalize_contract(contract)
        contract = cast(dict[str, Any], contract_result.contract)
        normalized["contract"] = contract
        normalizations.extend(contract_result.normalizations)
        variants = normalized.get("variants")
        route = contract.get("route")
        branching = route in {"bounded_variants", "concept_branches"}
        if branching and isinstance(variants, list) and len(variants) == 1:
            normalizations.append(
                Normalization(
                    rule="variant_count_from_route",
                    path="variants",
                    before=1,
                    after=1,
                    rationale=(
                        f"The derived {route!r} route normally requires branching; "
                        "the branch obligation was waived because the planner supplied "
                        "exactly one otherwise auditable variant."
                    ),
                )
            )
        elif not branching and isinstance(variants, list) and len(variants) > 1:
            # A non-branching route admits exactly one variant. The route was derived
            # from the contract's own fields, so an absence of free parameters and
            # missing decisions means there is nothing left to branch on and the extra
            # variants are redundant rather than alternative interpretations.
            discarded = [
                variant.get("variant_id") if isinstance(variant, dict) else None
                for variant in variants[1:]
            ]
            normalized["variants"] = variants[:1]
            normalizations.append(
                Normalization(
                    rule="variant_count_from_route",
                    path="variants",
                    before=len(variants),
                    after=1,
                    rationale=(
                        f"The derived {route!r} route admits exactly one variant "
                        "because the contract declares no free parameter and no "
                        "missing decision; the first variant was retained and "
                        f"{len(discarded)} redundant variant(s) were dropped "
                        f"(discarded ids: {discarded})."
                    ),
                )
            )
    for step, step_path in _plan_steps(normalized):
        _normalize_operation_alias(
            step,
            step_path,
            snapshot,
            catalog,
            normalizations,
        )
        operation = step.get("operation")
        spec = _capability_for_name(operation, catalog)
        parameters = step.get("parameters")
        if spec is None or not isinstance(parameters, dict):
            continue
        _normalize_recipe_primitive(
            parameters,
            spec,
            f"{step_path}.parameters",
            normalizations,
        )
        declared = _declared_parameter_names(spec, parameters)
        _normalize_units(
            parameters,
            f"{step_path}.parameters",
            declared,
            normalizations,
        )
        _normalize_parameter_aliases(
            parameters,
            f"{step_path}.parameters",
            declared,
            normalizations,
        )
        _lift_bounded_variant_parameter(
            parameters,
            spec,
            f"{step_path}.parameters",
            normalizations,
        )
        _normalize_placement_margin_policy(
            parameters,
            f"{step_path}.parameters",
            normalizations,
        )
        _normalize_vector_fields(
            parameters,
            f"{step_path}.parameters",
            normalizations,
        )
        _normalize_primitive_base_point(
            parameters,
            f"{step_path}.parameters",
            normalizations,
        )
        _normalize_tube_outer_measure(
            parameters,
            f"{step_path}.parameters",
            normalizations,
        )
        vocabulary = _placement_side_vocabulary(spec)
        if vocabulary is not None:
            _normalize_placement_sides(
                parameters,
                f"{step_path}.parameters",
                vocabulary,
                normalizations,
            )
    for plan, plan_path in _plan_bodies(normalized):
        _drop_redundant_primitive_creation(plan, plan_path, normalizations)
    return NormalizationResult(
        payload=cast(dict[str, JsonValue], normalized),
        normalizations=tuple(normalizations),
    )


def _dedupe_parameter_names(
    contract: dict[str, Any],
    normalizations: list[Normalization],
) -> None:
    parameters = contract.get("parameters")
    if not isinstance(parameters, list):
        return

    retained: list[Any] = []
    first_index_by_name: dict[str, int] = {}
    for index, parameter in enumerate(parameters):
        if not isinstance(parameter, dict):
            retained.append(parameter)
            continue
        parameter_record = cast(dict[str, Any], parameter)
        name = parameter_record.get("name")
        if not isinstance(name, str) or name not in first_index_by_name:
            if isinstance(name, str):
                first_index_by_name[name] = len(retained)
            retained.append(parameter_record)
            continue

        retained_index = first_index_by_name[name]
        first = cast(dict[str, Any], retained[retained_index])
        merged = copy.deepcopy(first)
        for field in _CONTRACT_PARAMETER_FIELDS:
            if merged.get(field) is None and parameter_record.get(field) is not None:
                merged[field] = parameter_record[field]
        retained[retained_index] = merged
        normalizations.append(
            Normalization(
                rule="dedupe_parameter_names",
                path=f"contract.parameters[{index}]",
                before=cast(JsonValue, parameter_record),
                after=cast(JsonValue, merged),
                rationale=(
                    f"dedupe_parameter_names retained the first {name!r} record and "
                    "filled only its null bookkeeping fields from this duplicate."
                ),
            )
        )

    if retained != parameters:
        contract["parameters"] = retained


def _ensure_free_parameter_records(
    contract: dict[str, Any],
    normalizations: list[Normalization],
) -> None:
    free_parameters = contract.get("free_parameters")
    if not isinstance(free_parameters, list):
        return

    raw_parameters = contract.get("parameters")
    if raw_parameters is None:
        parameters: list[Any] = []
    elif isinstance(raw_parameters, list):
        parameters = raw_parameters
    else:
        return
    parameter_names = {
        parameter["name"]
        for parameter in parameters
        if isinstance(parameter, dict) and isinstance(parameter.get("name"), str)
    }
    retained_free: list[Any] = []
    changed_free_parameters = False
    for index, name in enumerate(free_parameters):
        if not isinstance(name, str) or name in parameter_names:
            retained_free.append(name)
            continue
        if _parameter_name_is_grounded_in_contract(name, contract):
            record = {
                "name": name,
                "source": "unresolved",
                "value": None,
                "units": None,
                "rationale": (
                    "free_parameter_record synthesized this unresolved parameter "
                    "because its name is present in the contract objective or hard "
                    "constraints."
                ),
            }
            if raw_parameters is None:
                contract["parameters"] = parameters
                raw_parameters = parameters
            parameters.append(record)
            parameter_names.add(name)
            normalizations.append(
                Normalization(
                    rule="free_parameter_record",
                    path=f"contract.parameters[{len(parameters) - 1}]",
                    before=None,
                    after=cast(JsonValue, record),
                    rationale=(
                        f"free_parameter_record added unresolved bookkeeping for "
                        f"free parameter {name!r} named by the contract."
                    ),
                )
            )
            retained_free.append(name)
            continue

        changed_free_parameters = True
        normalizations.append(
            Normalization(
                rule="free_parameter_record",
                path=f"contract.free_parameters[{index}]",
                before=name,
                after=None,
                rationale=(
                    f"free_parameter_record removed {name!r} because it is absent "
                    "from the contract objective and hard constraints."
                ),
            )
        )

    if changed_free_parameters:
        contract["free_parameters"] = retained_free


def _normalize_free_parameter_provenance(
    contract: dict[str, Any],
    normalizations: list[Normalization],
) -> None:
    free_parameters = contract.get("free_parameters")
    parameters = contract.get("parameters")
    if not isinstance(free_parameters, list) or not isinstance(parameters, list):
        return
    free_names = {name for name in free_parameters if isinstance(name, str)}
    for index, parameter in enumerate(parameters):
        if not isinstance(parameter, dict):
            continue
        parameter_record = cast(dict[str, Any], parameter)
        if parameter_record.get("name") not in free_names:
            continue
        before = parameter_record.get("source")
        source = getattr(before, "value", before)
        if source in _FREE_PARAMETER_SOURCES:
            continue
        parameter_record["source"] = "design_policy"
        normalizations.append(
            Normalization(
                rule="free_parameter_provenance",
                path=f"contract.parameters[{index}].source",
                before=cast(JsonValue, before),
                after="design_policy",
                rationale=(
                    "free_parameter_provenance marks an existing free parameter as "
                    "design_policy without changing its name, value, units, or target."
                ),
            )
        )


def _normalize_route_from_fields(
    contract: dict[str, Any],
    normalizations: list[Normalization],
) -> None:
    from .intent_router import derive_intent_route

    decision = derive_intent_route(contract)
    before = contract.get("route")
    after = decision.route.value
    if before == after:
        return
    contract["route"] = after
    normalizations.append(
        Normalization(
            rule="route_from_fields",
            path="contract.route",
            before=cast(JsonValue, before),
            after=after,
            rationale=(
                "route_from_fields derives route precedence from post-hygiene "
                "contract fields: " + decision.reasons[0] + "."
            ),
        )
    )


def _parameter_name_is_grounded_in_contract(
    name: str,
    contract: Mapping[str, Any],
) -> bool:
    terms = _parameter_name_terms(name)
    if not terms:
        return False
    evidence = [contract.get("objective")]
    hard_constraints = contract.get("hard_constraints")
    if isinstance(hard_constraints, (list, tuple)):
        evidence.extend(hard_constraints)
    words = {
        _singularize(word)
        for item in evidence
        if isinstance(item, str)
        for word in _CONTRACT_WORD.findall(item.lower())
    }
    return all(term in words for term in terms)


def _parameter_name_terms(name: str) -> tuple[str, ...]:
    raw_terms = _identifier(name).split("_")
    terms = [
        _singularize(term)
        for term in raw_terms
        if term
        and term not in _PARAMETER_NAME_CONNECTORS
        and term not in _PARAMETER_NAME_UNITS
    ]
    return tuple(dict.fromkeys(terms))


def _singularize(value: str) -> str:
    if value.endswith("ies") and len(value) > 3:
        return value[:-3] + "y"
    if value.endswith("s") and not value.endswith(("ss", "us", "is")):
        return value[:-1]
    return value


def _plan_steps(payload: dict[str, Any]) -> tuple[tuple[dict[str, Any], str], ...]:
    steps: list[tuple[dict[str, Any], str]] = []
    direct = payload.get("steps")
    if isinstance(direct, list):
        for index, step in enumerate(direct):
            if isinstance(step, dict):
                steps.append((cast(dict[str, Any], step), f"steps[{index}]"))
    variants = payload.get("variants")
    if isinstance(variants, list):
        for variant_index, variant in enumerate(variants):
            if not isinstance(variant, dict):
                continue
            plan = variant.get("plan")
            if not isinstance(plan, dict):
                continue
            variant_steps = plan.get("steps")
            if not isinstance(variant_steps, list):
                continue
            for step_index, step in enumerate(variant_steps):
                if isinstance(step, dict):
                    steps.append(
                        (
                            cast(dict[str, Any], step),
                            f"variants[{variant_index}].plan.steps[{step_index}]",
                        )
                    )
    return tuple(steps)


def _plan_bodies(payload: dict[str, Any]) -> tuple[tuple[dict[str, Any], str], ...]:
    """Return every plan body that owns a step list, with its payload path."""

    bodies: list[tuple[dict[str, Any], str]] = []
    if isinstance(payload.get("steps"), list):
        bodies.append((payload, ""))
    variants = payload.get("variants")
    if isinstance(variants, list):
        for index, variant in enumerate(variants):
            if not isinstance(variant, dict):
                continue
            plan = variant.get("plan")
            if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
                bodies.append((cast(dict[str, Any], plan), f"variants[{index}].plan"))
    return tuple(bodies)


def _drop_redundant_primitive_creation(
    plan: dict[str, Any],
    path: str,
    normalizations: list[Normalization],
) -> None:
    """Remove a primitive creation a later boolean re-declares as its own tool.

    A boolean step builds its tool from the ``tool`` spec it declares, so an
    earlier ``create_primitive`` carrying that same spec contributes nothing to
    it -- only a duplicate solid published beside the boolean's result. The
    creation is dropped only when every obligation it claims survives on another
    step, because a dropped step that carried a clause on its own would leave
    that clause uncovered, which is a different defect than a redundant step.
    """

    steps = plan.get("steps")
    if not isinstance(steps, list):
        return
    consumers: dict[int, str] = {}
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or step.get("operation") != "create_primitive":
            continue
        parameters = step.get("parameters")
        if not isinstance(parameters, dict):
            continue
        primitive = parameters.get("primitive")
        if not isinstance(primitive, dict):
            continue
        for later in steps[index + 1 :]:
            if (
                not isinstance(later, dict)
                or later.get("operation") not in _BOOLEAN_TOOL_OPERATIONS
            ):
                continue
            later_parameters = later.get("parameters")
            if not isinstance(later_parameters, dict):
                continue
            if _same_primitive(primitive, later_parameters.get("tool")):
                consumers[index] = str(later.get("step_id"))
                break
    if not consumers:
        return
    covered = {
        obligation_id
        for index, step in enumerate(steps)
        if index not in consumers
        for obligation_id in _step_obligation_ids(step)
    }
    kept: list[Any] = []
    for index, step in enumerate(steps):
        consumer = consumers.get(index)
        claimed = _step_obligation_ids(step)
        if consumer is None or not claimed.issubset(covered):
            kept.append(step)
            covered |= claimed
            continue
        step_id = str(step.get("step_id")) if isinstance(step, dict) else "?"
        normalizations.append(
            Normalization(
                rule="redundant_primitive_creation",
                path=f"{path}.steps" if path else "steps",
                before=step_id,
                after=None,
                rationale=(
                    f"Step {step_id!r} creates a primitive that step "
                    f"{consumer!r} re-declares as its own boolean tool. A "
                    "boolean builds its tool from that declaration, so the "
                    "creation only publishes a duplicate solid beside the "
                    "boolean's result; it was dropped and every obligation it "
                    "claimed remains covered by another step."
                ),
            )
        )
    if len(kept) != len(steps):
        plan["steps"] = kept


def _step_obligation_ids(step: Any) -> frozenset[str]:
    if not isinstance(step, dict):
        return frozenset()
    declared = step.get("obligation_ids")
    if not isinstance(declared, list):
        return frozenset()
    return frozenset(str(item) for item in declared)


def _same_primitive(left: Any, right: Any) -> bool:
    """Compare two declared primitives exactly, up to numeric representation."""

    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_same_primitive(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _same_primitive(item, other)
            for item, other in zip(left, right, strict=True)
        )
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12)
    return left == right


def _capability_for_name(
    raw_operation: Any,
    catalog: Mapping[Any, Any],
) -> Any | None:
    if not isinstance(raw_operation, str):
        return None
    for key, spec in catalog.items():
        operation = getattr(spec, "operation", key)
        value = getattr(operation, "value", operation)
        if value == raw_operation:
            return spec
    return None


def _normalize_operation_alias(
    step: dict[str, Any],
    path: str,
    snapshot: SceneSnapshot,
    catalog: Mapping[Any, Any],
    normalizations: list[Normalization],
) -> None:
    """Bind one unrecognised operation name to the catalog entry that fits it.

    Two independent pieces of evidence are used, in order. A *lexical* pass
    matches the model-authored name against names derived from each catalog
    entry. When no entry matches lexically, a *fit* pass asks which entries the
    supplied step could actually be: the entry must accept the step's target
    kinds, must declare at least one required parameter, must have every one of
    those parameters present in the step, and must still share a word with the
    model-authored name so an unrelated operation is never substituted.

    Either pass rewrites the name only when it leaves exactly one candidate.
    Zero or several candidates leave the payload untouched and record why.
    """

    before = step.get("operation")
    if not isinstance(before, str):
        return
    if _capability_for_name(before, catalog) is not None:
        return
    normalized_alias = _identifier(before)
    target_kinds = _step_target_kinds(step, snapshot)
    compatible = [
        (spec, canonical)
        for spec, canonical in _catalog_entries(catalog)
        if not target_kinds
        or target_kinds.issubset(frozenset(getattr(spec, "target_kinds", ())))
    ]
    lexical = [
        (spec, canonical)
        for spec, canonical in compatible
        if normalized_alias in _derived_operation_aliases(spec, canonical)
    ]
    if len(lexical) == 1:
        _apply_operation_alias(
            step,
            path,
            before,
            lexical[0][1],
            normalizations,
            rationale=(
                f"Only catalog operation {lexical[0][1]!r} matches alias "
                f"{before!r} and the supplied target kinds "
                f"{sorted(target_kinds)!r}."
            ),
        )
        return
    if len(lexical) > 1:
        _decline_operation_alias(
            path,
            before,
            normalizations,
            reason=(
                f"Alias {before!r} matches "
                f"{sorted(canonical for _, canonical in lexical)!r}; a name that "
                "fits several catalog operations is never resolved by guessing."
            ),
        )
        return
    fitted = [
        (spec, canonical)
        for spec, canonical in compatible
        if _shares_operation_word(normalized_alias, spec, canonical)
        and _declared_parameters_fit(spec, step)
    ]
    if len(fitted) == 1:
        _apply_operation_alias(
            step,
            path,
            before,
            fitted[0][1],
            normalizations,
            rationale=(
                f"No catalog name matches alias {before!r}. Catalog operation "
                f"{fitted[0][1]!r} is the only one that accepts the supplied "
                f"target kinds {sorted(target_kinds)!r}, shares a word with the "
                "authored name, and has every declared parameter "
                f"{sorted(getattr(fitted[0][0], 'required_parameters', ()))!r} "
                "present in this step."
            ),
        )
        return
    _decline_operation_alias(
        path,
        before,
        normalizations,
        reason=(
            f"Alias {before!r} matches no catalog name, and "
            f"{len(fitted)} catalog operations fit the supplied target kinds "
            f"{sorted(target_kinds)!r} and parameters "
            f"{sorted(_step_parameter_names(step))!r}"
            + (
                f" ({sorted(canonical for _, canonical in fitted)!r})."
                if fitted
                else "."
            )
        ),
    )


def _catalog_entries(catalog: Mapping[Any, Any]) -> tuple[tuple[Any, str], ...]:
    entries: list[tuple[Any, str]] = []
    for key, spec in catalog.items():
        operation = getattr(spec, "operation", key)
        canonical = getattr(operation, "value", operation)
        if isinstance(canonical, str):
            entries.append((spec, canonical))
    return tuple(entries)


def _apply_operation_alias(
    step: dict[str, Any],
    path: str,
    before: str,
    after: str,
    normalizations: list[Normalization],
    *,
    rationale: str,
) -> None:
    step["operation"] = after
    normalizations.append(
        Normalization(
            rule="operation_alias",
            path=f"{path}.operation",
            before=before,
            after=after,
            rationale=rationale,
        )
    )


def _decline_operation_alias(
    path: str,
    before: str,
    normalizations: list[Normalization],
    *,
    reason: str,
) -> None:
    """Record an unresolved operation name without touching the payload."""

    normalizations.append(
        Normalization(
            rule="operation_alias_declined",
            path=f"{path}.operation",
            before=before,
            after=before,
            rationale=reason,
        )
    )


def _step_parameter_names(step: dict[str, Any]) -> frozenset[str]:
    parameters = step.get("parameters")
    if not isinstance(parameters, dict):
        return frozenset()
    return frozenset(name for name in parameters if isinstance(name, str))


def _declared_parameters_fit(spec: Any, step: dict[str, Any]) -> bool:
    """Report whether every parameter the capability declares is present.

    The static ``required_parameters`` attribute is read deliberately here, not
    the discriminator-dependent ``capabilities/catalog.required_parameters_for``
    the compiler enforces. This is the last-resort discriminator for an authored
    operation *name* that matches no catalog entry, so the question is which
    capability the name means, and the answer must not depend on how complete the
    step happens to be at this point in the pass. ``normalize_plan_payload`` runs
    this before ``_normalize_parameter_aliases`` and
    ``_lift_bounded_variant_parameter``, so a discriminator-dependent parameter
    may still be spelled in a dialect or nested under ``bounded_variants``; the
    dynamic set is a superset, so reading it here could only narrow a unique fit
    to none and skip every later repair for the step. The rationale
    ``_normalize_operation_alias`` publishes cites this same static set.
    """

    required = frozenset(
        str(name)
        for name in getattr(spec, "required_parameters", ())
        if isinstance(name, str)
    )
    if not required:
        return False
    return required.issubset(_step_parameter_names(step))


def _shares_operation_word(alias: str, spec: Any, canonical: str) -> bool:
    """Report whether the authored name shares a word with the catalog entry."""

    words = set(_identifier(canonical).split("_"))
    family = getattr(spec, "family", None)
    if isinstance(family, str):
        words.update(_identifier(family).split("_"))
    summary = getattr(spec, "summary", "")
    if isinstance(summary, str):
        words.update(_identifier(summary).split("_"))
    words.discard("")
    return bool(set(alias.split("_")) & words)


def _normalize_recipe_primitive(
    parameters: dict[str, Any],
    spec: Any,
    path: str,
    normalizations: list[Normalization],
) -> None:
    """Rename one frozen legacy recipe primitive and the parameters it implies.

    Only a compiled recipe capability is considered, and only an exact entry in
    ``_RECIPE_PRIMITIVE_ALIASES`` is applied, so no name is ever inferred. A
    parameter rename copies the model-authored value unchanged and never
    overwrites a value the planner already supplied under the canonical name.
    """

    if getattr(spec, "compile_mode", None) not in _RECIPE_COMPILE_MODES:
        return
    before = parameters.get("primitive")
    if not isinstance(before, str):
        return
    entry = _RECIPE_PRIMITIVE_ALIASES.get(_identifier(before))
    if entry is None:
        return
    after, parameter_pairs = entry
    if before == after:
        return
    parameters["primitive"] = after
    normalizations.append(
        Normalization(
            rule="recipe_primitive_alias",
            path=f"{path}.primitive",
            before=before,
            after=after,
            rationale=(
                f"The compiler dispatches the legacy recipe on {after!r}; "
                f"normalized the advertised macro name {before!r} without "
                "changing the step's target or any supplied dimension."
            ),
        )
    )
    for alias, canonical in parameter_pairs:
        if alias not in parameters or canonical in parameters:
            continue
        value = parameters.pop(alias)
        parameters[canonical] = value
        normalizations.append(
            Normalization(
                rule="recipe_primitive_parameter",
                path=f"{path}.{canonical}",
                before=alias,
                after=canonical,
                rationale=(
                    f"The {after!r} recipe reads {canonical!r}; renamed model "
                    f"alias {alias!r} and copied its value unchanged."
                ),
            )
        )


def _required_parameter_names(
    spec: Any,
    parameters: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return the parameter names the compiler will actually enforce.

    ``CapabilitySpec.required_parameters`` is only the static half of the
    contract. ``capabilities/catalog.required_parameters_for`` is the function
    ``checker.check_plan``, ``compiler`` and ``certification/review`` all call,
    and it adds the discriminator-dependent half: ``extrude_profile`` with
    ``profile_kind="circle"`` also requires ``radius_mm``, ``sweep_profile`` with
    a rectangular profile also requires ``width_mm`` and ``height_mm``, and
    ``replace_edge_finish`` requires whichever dimension its replacement kind
    names. Repairing a payload against the static attribute alone works against a
    weaker contract than the one that rejects it, so a repair can report itself
    complete while leaving a parameter the compiler is about to demand.

    The injected ``spec`` stays authoritative for the names it declares itself, so
    a catalog injected for a test or a dialect probe is never overruled by the
    shipped registry; only the discriminator-dependent names the shipped catalog
    derives for the same operation are added. The catalog is imported inside the
    function because ``models`` imports this module at runtime, so a module-level
    ``capabilities`` import closes an import cycle through ``capabilities.catalog``.
    """

    declared = tuple(
        name
        for name in getattr(spec, "required_parameters", ())
        if isinstance(name, str)
    )
    operation = getattr(spec, "operation", None)
    if operation is None:
        return declared
    from .capabilities.catalog import capability_for, required_parameters_for

    try:
        static = capability_for(operation).required_parameters
        dynamic = required_parameters_for(
            operation,
            cast("Mapping[str, JsonValue]", parameters),
        )
    except (KeyError, TypeError):
        return declared
    conditional = tuple(name for name in dynamic if name not in static)
    return tuple(dict.fromkeys((*declared, *conditional)))


def _is_bounded_copy(value: Any) -> bool:
    """Report whether one bounded entry states a copy of a parameter.

    An object and a bare value are equally complete statements of one offered
    choice: a planner writing ``radius_mm: 4.3`` inside each variant has named
    the same choice as one writing ``radius_mm: {"value": 4.3}``, and
    ``_flatten_leaves`` reduces both to the leaves ``_central_bounded_index``
    compares. ``None`` is not a copy, and a list is deliberately not accepted --
    no recorded plan nests one and its comparison semantics are untested.
    """

    return isinstance(value, (Mapping, str, int, float))


def _bounded_nested_copies(
    entries: list[dict[str, Any]],
    name: str,
) -> tuple[tuple[Any, ...] | None, str | None]:
    """Return one nested copy per bounded entry, or why the offer is unusable.

    A ``None`` reason means the lift does not apply: no entry nests the name at
    all, so there is nothing out of position to move. A reason string means the
    offer is incomplete and the caller records the refusal.
    """

    nested = [entry.get(name) for entry in entries]
    carried = sum(1 for candidate in nested if _is_bounded_copy(candidate))
    if carried == 0:
        return None, None
    if carried != len(nested):
        return None, (
            f"only {carried} of {len(nested)} bounded variants nest an object or "
            "a bare value under that name"
        )
    return tuple(nested), None


def _decline_bounded_variant_parameter(
    path: str,
    name: str,
    rationale: str,
    normalizations: list[Normalization],
) -> None:
    """Record a nested copy the harness's own rules refuse to choose between."""

    normalizations.append(
        Normalization(
            rule="bounded_variant_parameter_declined",
            path=f"{path}.{name}",
            before=None,
            after=None,
            rationale=rationale,
        )
    )


def _lift_bounded_variant_parameter(
    parameters: dict[str, Any],
    spec: Any,
    path: str,
    normalizations: list[Normalization],
) -> None:
    """Lift a required parameter the planner nested under its bounded variants.

    ``capabilities/catalog`` declares which parameters an operation requires and
    ``compiler`` reads every one of them from ``step.parameters`` directly. A
    planner expressing a bounded design policy sometimes writes one complete copy
    of such a parameter inside each ``bounded_variants`` entry and none at the
    level the compiler reads, so the parameter is present in the payload but out
    of position.

    Which parameters count is read from ``_required_parameter_names``, the
    discriminator-dependent set ``checker`` and ``compiler`` enforce, rather than
    from the static ``required_parameters`` attribute: repairing against the
    weaker set silently leaves behind exactly the parameter that rejects the plan.

    Nothing is invented. The lift runs only when every bounded entry carries the
    parameter -- as an object or as one bare value, which are the same statement
    of one offered choice -- when those copies share one field structure, and when
    they differ only in numeric fields. Which copy to lift is not a free choice
    either: ``intent_router._bounded_median_bonus`` publishes the harness rule for
    bounded numeric design policies -- prefer the value closest to the midpoint of
    the offered choices -- and ``intent_router.select_intent_variant`` breaks a
    tie towards the earliest variant. This applies exactly those two rules to the
    nested copies, in both shapes, and declines with an audit record whenever they
    do not decide.
    """

    variants = parameters.get("bounded_variants")
    if not isinstance(variants, list) or not variants:
        return
    if not all(isinstance(variant, dict) for variant in variants):
        return
    entries = cast("list[dict[str, Any]]", variants)
    handled: set[str] = set()
    while True:
        # The enforced set is re-read after every lift because a discriminator can
        # itself be nested: lifting ``profile_kind`` is what makes the profile
        # dimension that kind selects required in the first place. Each pass adds
        # at least one name to ``handled`` and the catalog is finite, so this ends.
        pending = [
            name
            for name in _required_parameter_names(spec, parameters)
            if name not in handled
        ]
        if not pending:
            return
        handled.update(pending)
        for name in pending:
            if parameters.get(name) is not None:
                continue
            candidates, incomplete = _bounded_nested_copies(entries, name)
            if candidates is None:
                if incomplete is not None:
                    _decline_bounded_variant_parameter(
                        path,
                        name,
                        (
                            f"The capability requires {name!r} at the step "
                            "parameter level, where the planner supplied none, but "
                            f"{incomplete}; a bounded copy is lifted only when "
                            "every variant states the same choice."
                        ),
                        normalizations,
                    )
                continue
            index, reason = _central_bounded_index(candidates)
            if index is None:
                _decline_bounded_variant_parameter(
                    path,
                    name,
                    (
                        f"Every bounded variant nests the required {name!r} "
                        f"parameter, but {reason}; a bounded copy is lifted only "
                        "when the harness's own centrality rule decides which one."
                    ),
                    normalizations,
                )
                continue
            lifted = copy.deepcopy(candidates[index])
            parameters[name] = lifted
            normalizations.append(
                Normalization(
                    rule="bounded_variant_parameter",
                    path=f"{path}.{name}",
                    before=None,
                    after=cast(JsonValue, lifted),
                    rationale=(
                        f"The capability requires {name!r} at the step parameter "
                        "level, where the planner supplied none; every bounded "
                        f"variant nested one complete copy. Lifted the copy from "
                        f"{_bounded_variant_label(entries[index], index)!r} "
                        f"unchanged because {reason}."
                    ),
                )
            )


def _bounded_variant_label(variant: Mapping[str, Any], index: int) -> str:
    for key in ("variant_id", "policy_id", "design_policy", "policy", "name"):
        value = variant.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return f"bounded_variants[{index}]"


def _bounded_leaf_label(field: str) -> str:
    """Name one compared leaf, including the bare value a scalar copy is."""

    return field.lstrip(".") or "the nested value itself"


def _central_bounded_index(
    candidates: tuple[Any, ...],
) -> tuple[int | None, str]:
    """Return the bounded copy the harness's own centrality rule selects.

    A candidate is one authored copy: either an object or one bare value.
    ``_flatten_leaves`` reduces both to the same leaf mapping, so the field
    structure, numeric-difference and centrality rules below read identically in
    either shape, and the selection always returns one whole authored copy rather
    than any mixture of them.
    """

    flattened: list[dict[str, Any]] = []
    for candidate in candidates:
        leaves: dict[str, Any] = {}
        _flatten_leaves(candidate, "", leaves)
        flattened.append(leaves)
    fields = set(flattened[0])
    if any(set(leaves) != fields for leaves in flattened[1:]):
        return None, "the bounded copies do not share one field structure"
    differing = sorted(
        field
        for field in fields
        if any(leaves[field] != flattened[0][field] for leaves in flattened[1:])
    )
    if not differing:
        return 0, "every bounded copy carries the same value"
    scores = [0] * len(candidates)
    for field in differing:
        numbers: list[float] = []
        for leaves in flattened:
            number = _as_number(leaves[field])
            if number is None or isinstance(leaves[field], str):
                return None, (
                    "the bounded copies differ in the non-numeric field "
                    f"{_bounded_leaf_label(field)!r}"
                )
            numbers.append(number)
        ordered = sorted(numbers)
        midpoint = (ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) / 2.0
        distances = [abs(number - midpoint) for number in numbers]
        closest = min(distances)
        for index, distance in enumerate(distances):
            if distance == closest:
                scores[index] += 1
    best = max(range(len(candidates)), key=lambda index: (scores[index], -index))
    named = [_bounded_leaf_label(field) for field in differing]
    return best, (
        "the harness prefers the central numeric choice among bounded design "
        "policies (intent_router._bounded_median_bonus) and breaks a tie towards "
        f"the earliest variant (intent_router.select_intent_variant); the copies "
        f"differ only in {named!r}"
    )


def _flatten_leaves(value: Any, path: str, leaves: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _flatten_leaves(item, f"{path}.{key}", leaves)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _flatten_leaves(item, f"{path}[{index}]", leaves)
        return
    leaves[path] = value


def _normalize_placement_margin_policy(
    value: Any,
    path: str,
    normalizations: list[Normalization],
) -> None:
    """Downgrade a margin policy the placement it belongs to contradicts.

    ``feature_construction.RequestRelativePlacement`` accepts
    ``equal_side_and_vertical`` only with ``horizontal=center`` and an off-centre
    vertical relation, and ``_placement_coordinates`` shows why: the policy
    resolves the margin to half the leftover horizontal span, which drives *any*
    declared horizontal relation to the exact horizontal midpoint of the host
    face. The policy therefore cannot be honoured beside a left or right
    placement, and beside a centred vertical relation it has no vertical gap left
    to equalise.

    The repair downgrades ``margin_policy`` to its schema default ``"none"`` and
    never rewrites ``horizontal`` or ``vertical``. The declared relations are the
    placement the rest of the payload is written against, while the margin policy
    is spacing bookkeeping nothing else refers to; centring the placement instead
    would move the feature to the very position the unhonourable policy would
    have produced. ``feature_contract_compiler.canonicalize_feature_contract``
    already applies this same downgrade for the fully centred case.
    """

    if isinstance(value, list):
        for index, item in enumerate(value):
            _normalize_placement_margin_policy(
                item,
                f"{path}[{index}]",
                normalizations,
            )
        return
    if not isinstance(value, dict):
        return

    if (
        value.get("margin_policy") == _EQUAL_SIDE_AND_VERTICAL
        and "reference_view" in value
    ):
        horizontal = value.get("horizontal", "center")
        vertical = value.get("vertical", "center")
        clauses: list[str] = []
        if horizontal != "center":
            clauses.append(
                f"the declared {horizontal!r} horizontal relation is not the "
                "horizontal centring the policy asserts"
            )
        if vertical == "center":
            clauses.append(
                "a centred vertical relation leaves no vertical gap to equalise"
            )
        if clauses:
            value["margin_policy"] = "none"
            normalizations.append(
                Normalization(
                    rule="placement_margin_policy",
                    path=f"{path}.margin_policy",
                    before=_EQUAL_SIDE_AND_VERTICAL,
                    after="none",
                    rationale=(
                        "equal_side_and_vertical is inapplicable here because "
                        + " and ".join(clauses)
                        + "; downgraded the margin policy to the schema default "
                        "and left the declared horizontal and vertical relations "
                        "untouched."
                    ),
                )
            )

    for key, item in tuple(value.items()):
        _normalize_placement_margin_policy(item, f"{path}.{key}", normalizations)


def _normalize_vector_fields(
    value: Any,
    path: str,
    normalizations: list[Normalization],
) -> None:
    """Canonicalize every single-vector field into three plain numbers.

    Only the field names in ``_SINGLE_VECTOR_FIELDS`` are touched, and only when
    the supplied value is neither absent nor already three finite numbers, so a
    payload the executor can already read is never rewritten. Two-number values
    are declined rather than padded: the missing axis is not derivable from the
    plan payload, and inventing a zero would silently relocate the geometry.
    """

    if isinstance(value, list):
        for index, item in enumerate(value):
            _normalize_vector_fields(item, f"{path}[{index}]", normalizations)
        return
    if not isinstance(value, dict):
        return

    for name in tuple(value):
        if name not in _SINGLE_VECTOR_FIELDS:
            continue
        before = value[name]
        if before is None or _is_canonical_vector(before):
            continue
        vector, reason = _coerce_single_vector(before)
        if vector is None:
            normalizations.append(
                Normalization(
                    rule="vector_shape_declined",
                    path=f"{path}.{name}",
                    before=cast(JsonValue, before),
                    after=cast(JsonValue, before),
                    rationale=(
                        f"{name!r} must carry three numbers, but {reason}; left "
                        "the model-authored value untouched rather than inventing "
                        "a coordinate."
                    ),
                )
            )
            continue
        value[name] = vector
        normalizations.append(
            Normalization(
                rule="vector_shape",
                path=f"{path}.{name}",
                before=cast(JsonValue, before),
                after=cast(JsonValue, vector),
                rationale=(
                    f"{name!r} is read as three numbers; normalized {reason} "
                    "without changing any supplied coordinate."
                ),
            )
        )

    for key, item in tuple(value.items()):
        _normalize_vector_fields(item, f"{path}.{key}", normalizations)


def _is_canonical_vector(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(
            not isinstance(item, bool)
            and isinstance(item, (int, float))
            and math.isfinite(item)
            for item in value
        )
    )


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _coerce_single_vector(value: Any) -> tuple[list[float] | None, str]:
    """Return three numbers plus the shape they were read from, or a refusal."""

    if isinstance(value, Mapping):
        unknown = sorted(set(value) - _VECTOR_COMPONENT_VOCABULARY)
        if unknown:
            return None, f"the object carries unknown component(s) {unknown!r}"
        components: list[float] = []
        for names in _VECTOR_COMPONENT_NAMES:
            present = [name for name in names if name in value]
            if len(present) != 1:
                return None, ("the object must name exactly one of " + "/".join(names))
            number = _as_number(value[present[0]])
            if number is None:
                return None, f"component {present[0]!r} is not a finite number"
            components.append(number)
        return components, "an x/y/z object"
    if isinstance(value, str):
        parts = [part for part in _VECTOR_TEXT_SEPARATOR.split(value.strip()) if part]
        if len(parts) != 3:
            return None, f"the text carries {len(parts)} number(s)"
        numbers = [_as_number(part) for part in parts]
        if any(number is None for number in numbers):
            return None, "a text component is not a finite number"
        return cast("list[float]", numbers), "a three-number text vector"
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            inner, reason = _coerce_single_vector(value[0])
            if inner is None:
                return None, f"the single nested element is not a vector ({reason})"
            return inner, "a single-element nesting of one vector"
        if len(value) == 2:
            return None, (
                "a two-number vector leaves the third axis underivable from the "
                "plan payload"
            )
        if len(value) != 3:
            return None, f"the list carries {len(value)} element(s)"
        numbers = [_as_number(item) for item in value]
        if any(number is None for number in numbers):
            return None, "a list component is not a finite number"
        return cast("list[float]", numbers), "a three-element list"
    return None, f"a {type(value).__name__} is not a vector"


def _normalize_primitive_base_point(
    value: Any,
    path: str,
    normalizations: list[Normalization],
) -> None:
    """Move a declared cylinder or tube base centre to the field that reads it.

    ``parameter_binding._canonical_primitive`` takes a cylinder or tube base
    point from ``primitive.start_xyz_mm`` and, failing that, derives it from
    ``placement.center_xyz_mm`` as ``center - axis * height / 2``. A base centre
    is the base point itself, so it belongs in ``start_xyz_mm``; renaming it to
    ``center_xyz_mm`` instead would displace the primitive by half its height.
    The move runs only for the two kinds whose base point is read this way, and
    only when neither canonical field is already supplied.
    """

    if isinstance(value, list):
        for index, item in enumerate(value):
            _normalize_primitive_base_point(item, f"{path}[{index}]", normalizations)
        return
    if not isinstance(value, dict):
        return

    kind = value.get("kind")
    placement = value.get("placement")
    if (
        isinstance(kind, str)
        and kind.strip().lower() in _PRIMITIVE_BASE_POINT_KINDS
        and isinstance(placement, dict)
        and value.get("start_xyz_mm") is None
        and placement.get("center_xyz_mm") is None
    ):
        for alias in _PRIMITIVE_BASE_POINT_ALIASES:
            base_point = placement.get(alias)
            if not _is_canonical_vector(base_point):
                continue
            del placement[alias]
            value["start_xyz_mm"] = base_point
            normalizations.append(
                Normalization(
                    rule="primitive_base_point",
                    path=f"{path}.start_xyz_mm",
                    before=None,
                    after=cast(JsonValue, base_point),
                    rationale=(
                        f"A {kind!r} primitive reads its base point from "
                        f"'start_xyz_mm'; moved the declared {alias!r} there "
                        "unchanged, because a base centre is the base point and "
                        "reading it as the mid-height centre instead would shift "
                        "the primitive by half its height."
                    ),
                )
            )
            break

    for key, item in tuple(value.items()):
        _normalize_primitive_base_point(item, f"{path}.{key}", normalizations)


def _normalize_tube_outer_measure(
    value: Any,
    path: str,
    normalizations: list[Normalization],
) -> None:
    """Label a tube's unqualified radius as the outer one the binder reads.

    ``parameter_binding._canonical_primitive`` looks a tube's outer measure up
    under ``outer_radius_mm``/``outer_diameter_mm`` only, while both the dialect
    it publishes and the executor that consumes it spell that measure
    ``radius_mm``. This renames the unqualified measure to the name the binder
    reads, and only when the spec has already labelled its inner measure: a tube
    has exactly two radii, so the unqualified one is then unambiguously the
    outer. Nothing is inferred and no value changes.
    """

    if isinstance(value, list):
        for index, item in enumerate(value):
            _normalize_tube_outer_measure(item, f"{path}[{index}]", normalizations)
        return
    if not isinstance(value, dict):
        return

    kind = value.get("kind")
    if (
        isinstance(kind, str)
        and kind.strip().lower() == "tube"
        and all(value.get(name) is None for _, name in _TUBE_OUTER_MEASURE_ALIASES)
        and any(value.get(name) is not None for name in _TUBE_INNER_MEASURE_NAMES)
    ):
        for alias, canonical in _TUBE_OUTER_MEASURE_ALIASES:
            measure = value.get(alias)
            if not isinstance(measure, (int, float)) or isinstance(measure, bool):
                continue
            del value[alias]
            value[canonical] = measure
            normalizations.append(
                Normalization(
                    rule="tube_outer_measure",
                    path=f"{path}.{canonical}",
                    before=None,
                    after=cast(JsonValue, measure),
                    rationale=(
                        f"A 'tube' primitive reads its outer measure from "
                        f"{canonical!r}; the declared {alias!r} was renamed "
                        "unchanged because the spec already labels its inner "
                        "measure, leaving the unqualified one no other meaning."
                    ),
                )
            )
            break

    for key, item in tuple(value.items()):
        _normalize_tube_outer_measure(item, f"{path}.{key}", normalizations)


def _identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _derived_operation_aliases(spec: Any, canonical: str) -> frozenset[str]:
    aliases = {_identifier(canonical)}
    family = getattr(spec, "family", None)
    if isinstance(family, str):
        aliases.add(_identifier(family))
    summary = getattr(spec, "summary", "")
    if isinstance(summary, str) and summary.split():
        aliases.add(_identifier(summary.split()[0]))
    tokens = _identifier(canonical).split("_")
    if len(tokens) > 1:
        aliases.add(tokens[0])
        if tokens[-1] in {
            "edges",
            "end",
            "face",
            "feature",
            "pattern",
            "primitive",
            "profile",
        }:
            aliases.add("_".join(tokens[:-1]))
    return frozenset(aliases)


def _step_target_kinds(
    step: dict[str, Any],
    snapshot: SceneSnapshot,
) -> frozenset[str]:
    kinds: set[str] = set()
    selector = step.get("target_selector")
    if isinstance(selector, dict) and selector.get("kind") in {"solid", "face", "edge"}:
        kinds.add(cast(str, selector["kind"]))
    handles = step.get("target_handles")
    feature_kind_by_handle = {
        feature.handle: feature.kind for feature in snapshot.features
    }
    if isinstance(handles, list):
        for handle in handles:
            if not isinstance(handle, str):
                continue
            prefix = handle.partition(":")[0]
            if prefix in {"solid", "face", "edge"}:
                kinds.add(prefix)
            elif handle in feature_kind_by_handle:
                kinds.add(feature_kind_by_handle[handle])
    return frozenset(kinds)


def _declared_parameter_names(
    spec: Any,
    parameters: Mapping[str, Any],
) -> frozenset[str]:
    """Return every parameter name the capability speaks for this step.

    ``_normalize_units`` and ``_normalize_parameter_aliases`` rewrite a model
    dialect only towards a name the capability itself declares, so this set is
    the whole authority for those two passes. It reads the same
    discriminator-dependent required set the compiler enforces rather than the
    static attribute, because the conditional names are precisely the ones the
    prose contracts leave unspelled: ``extrude_profile`` says "depth_mm and
    profile dimensions" and never names ``radius_mm``, so a circular profile
    authored as ``diameter_mm`` was previously left unconverted and then rejected
    for the missing ``radius_mm``.
    """

    names = set(_required_parameter_names(spec, parameters))
    contract = getattr(spec, "parameter_contract", "")
    if isinstance(contract, str):
        names.update(_MM_NAME.findall(contract))
    return frozenset(names)


def _normalize_parameter_aliases(
    value: Any,
    path: str,
    declared: frozenset[str],
    normalizations: list[Normalization],
) -> None:
    if isinstance(value, list):
        for index, item in enumerate(value):
            _normalize_parameter_aliases(
                item,
                f"{path}[{index}]",
                declared,
                normalizations,
            )
        return
    if not isinstance(value, dict):
        return

    for alias, canonical, factor in _PARAMETER_ALIASES:
        if (
            alias not in value
            or alias in declared
            or canonical not in declared
            or canonical in value
        ):
            continue
        before = value[alias]
        if isinstance(before, bool) or not isinstance(before, (int, float)):
            continue
        numeric = float(before)
        if not math.isfinite(numeric):
            continue
        after = numeric * factor
        del value[alias]
        value[canonical] = after
        conversion = (
            f" and divided the diameter by two ({numeric:g} -> {after:g})"
            if factor == 0.5
            else " without changing its numeric dimension"
        )
        normalizations.append(
            Normalization(
                rule="parameter_alias",
                path=f"{path}.{canonical}",
                before=before,
                after=after,
                rationale=(
                    f"The capability declares {canonical!r}; normalized model alias "
                    f"{alias!r}{conversion}."
                ),
            )
        )

    for key, item in tuple(value.items()):
        _normalize_parameter_aliases(
            item,
            f"{path}.{key}",
            declared,
            normalizations,
        )


def _normalize_units(
    value: Any,
    path: str,
    declared: frozenset[str],
    normalizations: list[Normalization],
) -> None:
    if isinstance(value, list):
        for index, item in enumerate(value):
            _normalize_units(
                item,
                f"{path}[{index}]",
                declared,
                normalizations,
            )
        return
    if not isinstance(value, dict):
        return

    for source_name in tuple(value):
        match = next(
            (
                (suffix, factor, unit_name)
                for suffix, factor, unit_name in _UNIT_SUFFIXES
                if source_name.endswith(suffix)
            ),
            None,
        )
        if match is None:
            continue
        suffix, factor, unit_name = match
        canonical = source_name[: -len(suffix)] + "_mm"
        if canonical not in declared or canonical in value or source_name in declared:
            continue
        before = value[source_name]
        if isinstance(before, bool) or not isinstance(before, (int, float)):
            continue
        numeric = float(before)
        if not math.isfinite(numeric):
            continue
        after = numeric * factor
        del value[source_name]
        value[canonical] = after
        normalizations.append(
            Normalization(
                rule="unit_normalization",
                path=f"{path}.{canonical}",
                before=before,
                after=after,
                rationale=(
                    f"Converted unit-named field {source_name!r} from {unit_name} "
                    f"to catalog-declared {canonical!r} ({numeric:g} -> {after:g})."
                ),
            )
        )

    for key, item in tuple(value.items()):
        _normalize_units(
            item,
            f"{path}.{key}",
            declared,
            normalizations,
        )


def _placement_side_vocabulary(spec: Any) -> frozenset[str] | None:
    contract = getattr(spec, "parameter_contract", "")
    if not isinstance(contract, str):
        return None
    match = _SIDE_VOCABULARY.search(contract)
    if match is None:
        return None
    return frozenset(match.group(1).split("|"))


def _normalize_placement_sides(
    value: Any,
    path: str,
    vocabulary: frozenset[str],
    normalizations: list[Normalization],
) -> None:
    if isinstance(value, list):
        for index, item in enumerate(value):
            _normalize_placement_sides(
                item,
                f"{path}[{index}]",
                vocabulary,
                normalizations,
            )
        return
    if not isinstance(value, dict):
        return

    placement = value.get("placement")
    if isinstance(placement, dict):
        before = placement.get("side")
        after: str | None = None
        if before in _SIGNED_TO_RELATIVE and vocabulary == frozenset(
            _RELATIVE_TO_SIGNED
        ):
            after = _SIGNED_TO_RELATIVE[cast(str, before)]
        elif before in _RELATIVE_TO_SIGNED and vocabulary == frozenset(
            _SIGNED_TO_RELATIVE
        ):
            after = _RELATIVE_TO_SIGNED[cast(str, before)]
        if after is not None:
            placement["side"] = after
            normalizations.append(
                Normalization(
                    rule="placement_side_vocabulary",
                    path=f"{path}.placement.side",
                    before=cast(JsonValue, before),
                    after=after,
                    rationale=(
                        "The capability declares placement.side values "
                        + "/".join(sorted(vocabulary))
                        + f"; normalized the equivalent {before!r} direction."
                    ),
                )
            )

    for key, item in value.items():
        _normalize_placement_sides(
            item,
            f"{path}.{key}",
            vocabulary,
            normalizations,
        )
