"""Compile semantic edit recipes into source-scoped typed plans."""

from __future__ import annotations

import math
from typing import cast

import cadquery as cq
from pydantic import Field, JsonValue, ValidationError

from .capabilities import capability_for, required_parameters_for
from .candidate_groups import (
    CandidateGroupError,
    candidate_group_operation_targets,
    candidate_group_parameters,
    selected_candidate_target_groups,
)
from .feature_construction import FeatureContract
from .feature_contract_compiler import (
    canonicalize_feature_contract,
    expand_host_local_feature_steps,
)
from .intent_router import select_intent_variant
from .level_reconstruction import ReferencePlane, interior_face_witnesses
from .models import (
    CheckIssue,
    EditContract,
    EditPlan,
    EditStep,
    EditTask,
    GeometricFeature,
    IntentDraftProposal,
    IntentProposal,
    Operation,
    ParameterSource,
    PlanDraft,
    PlanDraftStep,
    PlanVariant,
    SceneSnapshot,
    StrictModel,
    TargetSelector,
    VariantAssessment,
)
from .observer import _shape_records
from .obligation_compiler import check_draft_obligations
from .parameter_binding import ParameterBindingError, bind_operation_parameters
from .selection import SelectorResolutionError, resolve_selector
from .semantic_operations import SemanticOperationError, expand_edge_finish_targets


class CompilationError(ValueError):
    """Structured semantic-to-geometric compilation failure."""

    def __init__(self, issues: tuple[CheckIssue, ...]) -> None:
        if not issues:
            raise ValueError("CompilationError needs at least one issue")
        self.issues = issues
        super().__init__("; ".join(issue.message for issue in issues))


class CompiledStepEvidence(StrictModel):
    """Why one semantic target became an exact source handle set."""

    step_id: str
    compiler_rule: str
    semantic_target: str
    target_handles: tuple[str, ...] = ()
    discarded_recipe_parameters: tuple[str, ...] = ()
    parameter_normalizations: tuple[str, ...] = ()
    parameter_field_provenance: dict[str, JsonValue] = Field(default_factory=dict)


class PlanCompilation(StrictModel):
    """Auditable result of compiling one semantic plan variant."""

    source_sha256: str = Field(min_length=64, max_length=64)
    selected_variant_id: str | None = None
    steps: tuple[CompiledStepEvidence, ...] = Field(min_length=1)
    plan: EditPlan
    variants: tuple[PlanVariant, ...] = ()
    variant_assessments: tuple[VariantAssessment, ...] = ()


def compile_semantic_plan(
    task: EditTask,
    snapshot: SceneSnapshot,
    payload: PlanDraft | IntentDraftProposal,
) -> tuple[PlanCompilation, EditContract | None]:
    """Compile the deterministic subset of the semantic recipe vocabulary."""

    if not isinstance(payload, IntentDraftProposal):
        plan, evidence = _compile_draft(task, snapshot, payload, None)
        return (
            PlanCompilation(
                source_sha256=snapshot.source_sha256,
                steps=evidence,
                plan=plan,
            ),
            None,
        )

    contract = payload.contract
    compiled_variants: list[PlanVariant] = []
    evidence_by_variant: dict[str, tuple[CompiledStepEvidence, ...]] = {}
    for variant in payload.variants:
        plan, evidence = _compile_draft(task, snapshot, variant.plan, contract)
        compiled = PlanVariant(
            variant_id=variant.variant_id,
            plan=plan,
            assumptions=variant.assumptions,
            varied_parameters=variant.varied_parameters,
        )
        compiled_variants.append(compiled)
        evidence_by_variant[variant.variant_id] = evidence
    proposal = IntentProposal(
        contract=contract,
        variants=tuple(compiled_variants),
    )
    selection = select_intent_variant(snapshot, proposal)
    if selection.selected is None:
        raise CompilationError(selection.issues)
    selected = selection.selected
    return (
        PlanCompilation(
            source_sha256=snapshot.source_sha256,
            selected_variant_id=selected.variant_id,
            steps=evidence_by_variant[selected.variant_id],
            plan=selected.plan,
            variants=tuple(compiled_variants),
            variant_assessments=selection.assessments,
        ),
        contract,
    )


def _compile_draft(
    task: EditTask,
    snapshot: SceneSnapshot,
    draft: PlanDraft,
    contract: EditContract | None,
) -> tuple[EditPlan, tuple[CompiledStepEvidence, ...]]:
    obligation_issues = check_draft_obligations(task, draft)
    if obligation_issues:
        raise CompilationError(obligation_issues)

    compiled_steps: list[EditStep] = []
    evidence: list[CompiledStepEvidence] = []
    for authored_step in draft.steps:
        for draft_step in expand_host_local_feature_steps(authored_step):
            step, step_evidence = _compile_step(task, snapshot, draft_step, contract)
            compiled_steps.append(
                step.model_copy(update={"obligation_ids": draft_step.obligation_ids})
            )
            evidence.append(step_evidence)

    plan = EditPlan(
        source_sha256=snapshot.source_sha256,
        summary=draft.task_summary,
        obligations=draft.obligations,
        steps=tuple(compiled_steps),
        invariants=draft.constraints,
        success_criteria=draft.success_criteria,
    )
    return plan, tuple(evidence)


def _compile_step(
    task: EditTask,
    snapshot: SceneSnapshot,
    draft: PlanDraftStep,
    contract: EditContract | None,
) -> tuple[EditStep, CompiledStepEvidence]:
    capability = capability_for(draft.operation)
    if capability.compile_mode == "boolean_add_recipe":
        primitive = draft.parameters.get("primitive")
        if primitive == "slot_depth_fill":
            return _compile_spanner_slot_fill(task, snapshot, draft)
        if primitive == "opposite_face_covers":
            return _compile_opposite_face_covers(task, draft)
        if primitive == "face_extrusion":
            return _compile_lever_extension(task, snapshot, draft, contract)
    if draft.target_selector is not None or capability.compile_mode == "catalog":
        return _compile_catalog_step(task, snapshot, draft, contract)
    if capability.compile_mode == "pattern_recipe":
        return _compile_platform_pattern(snapshot, draft)
    if capability.compile_mode == "copy_recipe":
        return _compile_symmetric_button_pair(task, draft, contract)
    if capability.compile_mode == "fillet_recipe":
        return _compile_fillet(task, snapshot, draft, contract)
    raise _unsupported_recipe(draft)


def _compile_catalog_step(
    task: EditTask,
    snapshot: SceneSnapshot,
    draft: PlanDraftStep,
    contract: EditContract | None,
) -> tuple[EditStep, CompiledStepEvidence]:
    """Compile one registry operation through a reusable target selector."""

    capability = capability_for(draft.operation)
    try:
        group_parameters, group_parameter_sources, group_ids = (
            candidate_group_parameters(
                task,
                snapshot,
                draft.target_selector,
                draft.operation,
            )
        )
    except CandidateGroupError as exc:
        raise CompilationError(
            (
                CheckIssue(
                    code="candidate_group_contract_error",
                    message=str(exc),
                    step_id=draft.step_id,
                ),
            )
        ) from exc
    raw_parameters = dict(draft.parameters)
    for name, value in group_parameters.items():
        if name in raw_parameters and raw_parameters[name] != value:
            raise CompilationError(
                (
                    CheckIssue(
                        code="candidate_group_parameter_conflict",
                        message=(
                            f"Planner value for {name!r} conflicts with the "
                            "source-frozen candidate-group value."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        raw_parameters[name] = value
    try:
        parameters, parameter_normalizations = bind_operation_parameters(
            draft.operation,
            raw_parameters,
        )
    except ParameterBindingError as exc:
        raise CompilationError(
            (
                CheckIssue(
                    code="invalid_operation_parameter",
                    message=str(exc),
                    step_id=draft.step_id,
                ),
            )
        ) from exc
    if draft.operation == Operation.CONSTRUCT_FEATURE:
        feature_input, feature_normalizations = canonicalize_feature_contract(
            parameters.get("feature_contract"),
            allow_host_frame_rebind=(
                task.metadata.get("allow_host_frame_rebind") is True
            ),
        )
        try:
            feature_contract = FeatureContract.model_validate(feature_input)
        except ValidationError as exc:
            raise CompilationError(
                (
                    CheckIssue(
                        code="invalid_feature_contract",
                        message=(
                            "construct_feature must match the published feature "
                            f"contract exactly: {exc}"
                        ),
                        step_id=draft.step_id,
                    ),
                )
            ) from exc
        parameters["feature_contract"] = feature_contract.model_dump(
            mode="json", exclude_none=True
        )
        parameter_normalizations = (
            *parameter_normalizations,
            *feature_normalizations,
            "feature_contract validated and canonicalized before execution",
        )
    parameter_field_provenance: dict[str, JsonValue] = {}
    if group_ids:
        parameter_normalizations = (
            *parameter_normalizations,
            "source-frozen candidate groups supplied exact target membership and "
            "declared bound parameters: " + ", ".join(group_ids),
        )
    missing_parameters = [
        name
        for name in required_parameters_for(draft.operation, parameters)
        if name not in parameters
    ]
    if missing_parameters:
        raise CompilationError(
            (
                CheckIssue(
                    code="missing_operation_parameter",
                    message=(
                        f"Operation {draft.operation.value!r} requires parameters: "
                        + ", ".join(missing_parameters)
                    ),
                    step_id=draft.step_id,
                ),
            )
        )

    handles: tuple[str, ...] = ()
    compiler_rule = f"capability_registry::{draft.operation.value}"
    reference_resolution = None
    reference_selector_rule: str | None = None
    finish_relations_compiled = False
    finish_relation_count = 0
    try:
        operation_targets = candidate_group_operation_targets(
            task,
            snapshot,
            draft.target_selector,
            draft.operation,
        )
    except CandidateGroupError as exc:
        raise CompilationError(
            (
                CheckIssue(
                    code="candidate_group_target_projection_error",
                    message=str(exc),
                    step_id=draft.step_id,
                ),
            )
        ) from exc
    if draft.operation == Operation.LEVEL_REGION_TO_REFERENCE:
        reference_selector_raw = parameters.pop("reference_face_selector", None)
        has_reference_plane = "reference_plane" in parameters
        if reference_selector_raw is None and not has_reference_plane:
            raise CompilationError(
                (
                    CheckIssue(
                        code="missing_reference_relation",
                        message=(
                            "level_region_to_reference requires reference_plane or "
                            "reference_face_selector."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        if reference_selector_raw is not None and has_reference_plane:
            raise CompilationError(
                (
                    CheckIssue(
                        code="ambiguous_reference_relation",
                        message=(
                            "level_region_to_reference accepts either reference_plane "
                            "or reference_face_selector, not both."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        if reference_selector_raw is not None:
            try:
                reference_selector = TargetSelector.model_validate(
                    reference_selector_raw
                )
                if reference_selector.kind != "face":
                    raise ValueError("reference_face_selector must select faces")
                reference_resolution = resolve_selector(
                    task,
                    snapshot,
                    reference_selector,
                )
            except (ValueError, SelectorResolutionError) as exc:
                raise CompilationError(
                    (
                        CheckIssue(
                            code="reference_selector_resolution_error",
                            message=str(exc),
                            step_id=draft.step_id,
                        ),
                    )
                ) from exc
            if len(reference_resolution.handles) != 1:
                raise CompilationError(
                    (
                        CheckIssue(
                            code="reference_selector_cardinality",
                            message=(
                                "level_region_to_reference requires exactly one "
                                "reference face."
                            ),
                            step_id=draft.step_id,
                        ),
                    )
                )
            reference_selector_rule = reference_resolution.rule
        else:
            try:
                parameters["reference_plane"] = ReferencePlane.model_validate(
                    parameters["reference_plane"]
                ).model_dump(mode="json")
            except ValueError as exc:
                raise CompilationError(
                    (
                        CheckIssue(
                            code="invalid_reference_plane",
                            message=str(exc),
                            step_id=draft.step_id,
                        ),
                    )
                ) from exc
    if capability.target_required:
        if draft.target_selector is None:
            raise CompilationError(
                (
                    CheckIssue(
                        code="missing_target_selector",
                        message=(
                            f"Operation {draft.operation.value!r} requires a reusable "
                            "target_selector."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        projected_target_kinds = {
            _source_feature(snapshot, handle, "operation target", draft).kind
            for handle in operation_targets or ()
        }
        if operation_targets is None and (
            draft.target_selector.kind not in capability.target_kinds
        ):
            raise CompilationError(
                (
                    CheckIssue(
                        code="wrong_selector_kind",
                        message=(
                            f"Operation {draft.operation.value!r} cannot select "
                            f"{draft.target_selector.kind} features."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        if operation_targets is not None and not projected_target_kinds.issubset(
            capability.target_kinds
        ):
            raise CompilationError(
                (
                    CheckIssue(
                        code="wrong_projected_target_kind",
                        message=(
                            f"Operation {draft.operation.value!r} cannot select the "
                            "operation-projected target kinds: "
                            + ", ".join(sorted(projected_target_kinds))
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        deferred = draft.target_selector.defer_to_runtime
        if deferred and draft.operation in {
            Operation.REMOVE_EDGE_FINISH,
            Operation.LEVEL_REGION_TO_REFERENCE,
        }:
            raise CompilationError(
                (
                    CheckIssue(
                        code="unsupported_deferred_relation",
                        message=(
                            f"Operation {draft.operation.value!r} requires "
                            "compile-time source relation evidence and cannot defer "
                            "its target selector."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        if deferred:
            compiler_rule += "::deferred_to_runtime_reobservation"
        else:
            try:
                resolution = resolve_selector(
                    task,
                    snapshot,
                    draft.target_selector,
                    draft.operation,
                )
            except SelectorResolutionError as exc:
                raise CompilationError(
                    (
                        CheckIssue(
                            code="selector_resolution_error",
                            message=str(exc),
                            step_id=draft.step_id,
                        ),
                    )
                ) from exc
            if operation_targets is None:
                handles = resolution.handles
                compiler_rule += "::" + resolution.rule
            else:
                handles = operation_targets
                compiler_rule += (
                    "::"
                    + resolution.rule
                    + "::candidate_group_operation_target_projection"
                )
        if (
            not deferred
            and not capability.supports_multiple_targets
            and len(handles) != 1
        ):
            raise CompilationError(
                (
                    CheckIssue(
                        code="operation_target_cardinality",
                        message=(
                            f"Operation {draft.operation.value!r} requires one target, "
                            f"selector resolved {len(handles)}."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        if draft.operation == Operation.REMOVE_EDGE_FINISH:
            raw_finish_relations = parameters.pop("reference_rail_relations", None)
            imported = cq.importers.importStep(str(task.step_path)).val()
            if not isinstance(imported, cq.Shape):
                raise CompilationError(
                    (
                        CheckIssue(
                            code="edge_finish_source_import",
                            message="Could not import source B-rep for finish grouping.",
                            step_id=draft.step_id,
                        ),
                    )
                )
            try:
                finish_group = expand_edge_finish_targets(
                    imported,
                    handles,
                    parameters,
                )
            except SemanticOperationError as exc:
                raise CompilationError(
                    (
                        CheckIssue(
                            code="edge_finish_group_error",
                            message=str(exc),
                            step_id=draft.step_id,
                        ),
                    )
                ) from exc
            handles = finish_group.handles
            if raw_finish_relations is not None:
                compiled_finish_relations = _compile_reference_rail_relations(
                    task,
                    snapshot,
                    draft,
                    imported,
                    finish_group.handles,
                    raw_finish_relations,
                )
                parameters["reference_rail_relations"] = compiled_finish_relations
                finish_relations_compiled = True
                finish_relation_count = len(compiled_finish_relations)
                assert isinstance(raw_finish_relations, list)
                parameter_field_provenance["reference_rail_relations"] = {
                    "selector_choice": "explicit",
                    "resolved_face_handles": "geometry_derived",
                    "overlap_mm": [
                        (
                            "explicit"
                            if isinstance(item, dict) and "overlap_mm" in item
                            else "design_policy_default"
                        )
                        for item in raw_finish_relations
                    ],
                }
            compiler_rule += (
                f"::finish_group={finish_group.spec.group_policy};"
                f"seeds={len(finish_group.seed_handles)};faces={len(handles)}"
            )
            if finish_relations_compiled:
                compiler_rule += f"::reference_rail_relations={finish_relation_count}"
                parameter_normalizations = (
                    *parameter_normalizations,
                    "reference_rail_relations: planner selectors explicit; "
                    "resolved handles geometry-derived; omitted overlap_mm uses "
                    "the 0.5 mm design-policy default",
                )
    elif draft.target_selector is not None:
        try:
            resolution = resolve_selector(
                task,
                snapshot,
                draft.target_selector,
                draft.operation,
            )
        except SelectorResolutionError as exc:
            raise CompilationError(
                (
                    CheckIssue(
                        code="selector_resolution_error",
                        message=str(exc),
                        step_id=draft.step_id,
                    ),
                )
            ) from exc
        handles = resolution.handles
        compiler_rule += "::" + resolution.rule

    if reference_resolution is not None:
        assert reference_selector_rule is not None
        reference_handle = reference_resolution.handles[0]
        target_feature = _source_feature(snapshot, handles[0], "level target", draft)
        reference_feature = _source_feature(
            snapshot,
            reference_handle,
            "level reference",
            draft,
        )
        target_owner = _single_face_owner(target_feature, "level target", draft)
        reference_owner = _single_face_owner(
            reference_feature,
            "level reference",
            draft,
        )
        if target_owner != reference_owner:
            raise CompilationError(
                (
                    CheckIssue(
                        code="cross_solid_reference_relation",
                        message=(
                            "level_region_to_reference requires target and reference "
                            "faces on the same source solid."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        if (
            reference_feature.geometry_type != "PLANE"
            or reference_feature.direction_xyz is None
        ):
            raise CompilationError(
                (
                    CheckIssue(
                        code="nonplanar_reference_face",
                        message=(
                            "level_region_to_reference requires the selected "
                            "reference face to be planar."
                        ),
                        step_id=draft.step_id,
                    ),
                )
            )
        reference_plane = ReferencePlane.model_validate(
            {
                "normal_xyz": list(reference_feature.direction_xyz),
                "offset_mm": sum(
                    normal * coordinate
                    for normal, coordinate in zip(
                        reference_feature.direction_xyz,
                        reference_feature.center_xyz_mm,
                        strict=True,
                    )
                ),
            }
        )
        parameters["reference_plane"] = reference_plane.model_dump(mode="json")
        parameters["reference_relation"] = {
            "kind": "source_face_plane",
            "source_reference_face_handle": reference_handle,
            "source_reference_owner_solid_handle": reference_owner,
            "source_target_owner_solid_handle": target_owner,
            "source_reference_selector_rule": reference_selector_rule,
            "source_reference_center_xyz_mm": list(reference_feature.center_xyz_mm),
            "source_reference_witnesses_xyz_mm": [
                list(point)
                for point in _reference_face_witnesses(task, reference_handle)
            ],
            "same_owner_required": True,
        }
        compiler_rule += "::reference_" + reference_selector_rule

    provenance = {
        name: _parameter_source(contract, name, ParameterSource.EXPLICIT)
        for name in parameters
    }
    for name, source in group_parameter_sources.items():
        provenance[name] = ParameterSource(source)
    if reference_resolution is not None:
        provenance["reference_plane"] = ParameterSource.GEOMETRY_DERIVED
        provenance["reference_relation"] = ParameterSource.GEOMETRY_DERIVED
    if finish_relations_compiled:
        provenance["reference_rail_relations"] = ParameterSource.GEOMETRY_DERIVED
    step = EditStep(
        step_id=draft.step_id,
        operation=draft.operation,
        target_handles=handles,
        target_selector=draft.target_selector,
        parameters=parameters,
        parameter_provenance=provenance,
        note=(
            f"Registry operation compiled from semantic target: "
            f"{draft.target_description}"
        ),
    )
    return step, CompiledStepEvidence(
        step_id=draft.step_id,
        compiler_rule=compiler_rule,
        semantic_target=draft.target_description,
        target_handles=handles,
        parameter_normalizations=parameter_normalizations,
        parameter_field_provenance=parameter_field_provenance,
    )


def _source_feature(
    snapshot: SceneSnapshot,
    handle: str,
    role: str,
    draft: PlanDraftStep,
) -> GeometricFeature:
    feature = next(
        (candidate for candidate in snapshot.features if candidate.handle == handle),
        None,
    )
    if feature is None:
        raise CompilationError(
            (
                CheckIssue(
                    code="source_relation_feature_missing",
                    message=f"The {role} handle {handle!r} is absent from the source.",
                    step_id=draft.step_id,
                ),
            )
        )
    return feature


def _reference_face_witnesses(
    task: EditTask,
    reference_handle: str,
) -> tuple[tuple[float, float, float], ...]:
    """Sample verified interior points for re-identifying a bounded planar face."""

    imported = cq.importers.importStep(str(task.step_path.expanduser().resolve())).val()
    if not isinstance(imported, cq.Shape):
        raise ValueError("Could not import the source B-rep for reference witnesses")
    reference_face = next(
        (
            cast(cq.Face, raw_face)
            for handle, _, raw_face in _shape_records("face", list(imported.Faces()))
            if handle == reference_handle
        ),
        None,
    )
    if reference_face is None:
        raise ValueError(f"Unknown source reference face {reference_handle!r}")

    return interior_face_witnesses(reference_face)


def _single_face_owner(
    feature: GeometricFeature,
    role: str,
    draft: PlanDraftStep,
) -> str:
    if feature.kind != "face" or len(feature.owner_solid_handles) != 1:
        raise CompilationError(
            (
                CheckIssue(
                    code="ambiguous_reference_owner",
                    message=(
                        f"The {role} must have exactly one owning source solid; "
                        f"got {len(feature.owner_solid_handles)}."
                    ),
                    step_id=draft.step_id,
                ),
            )
        )
    return feature.owner_solid_handles[0]


def _compile_reference_rail_relations(
    task: EditTask,
    snapshot: SceneSnapshot,
    draft: PlanDraftStep,
    root: cq.Shape,
    finish_handles: tuple[str, ...],
    raw_relations: object,
) -> list[dict[str, JsonValue]]:
    """Resolve planner-facing face relations into source-scoped evidence."""

    if not isinstance(raw_relations, list) or not raw_relations:
        raise CompilationError(
            (
                CheckIssue(
                    code="invalid_reference_rail_relations",
                    message=(
                        "reference_rail_relations must be a non-empty list of "
                        "target/support face selectors."
                    ),
                    step_id=draft.step_id,
                ),
            )
        )
    compiled: list[dict[str, JsonValue]] = []
    seen_targets: set[str] = set()
    records = {
        handle: cast(cq.Face, raw_face)
        for handle, _, raw_face in _shape_records("face", list(root.Faces()))
    }
    allowed_keys = {
        "target_face_selector",
        "reference_support_selector",
        "overlap_mm",
    }
    for index, raw_relation in enumerate(raw_relations, start=1):
        if not isinstance(raw_relation, dict):
            raise _finish_relation_issue(
                draft,
                f"Reference-rail relation {index} must be an object.",
            )
        extra = set(raw_relation) - allowed_keys
        if extra:
            raise _finish_relation_issue(
                draft,
                "Unknown reference-rail relation fields: " + ", ".join(sorted(extra)),
            )
        try:
            target_selector = TargetSelector.model_validate(
                raw_relation.get("target_face_selector")
            )
            support_selector = TargetSelector.model_validate(
                raw_relation.get("reference_support_selector")
            )
        except ValueError as exc:
            raise _finish_relation_issue(draft, str(exc)) from exc
        if target_selector.kind != "face" or support_selector.kind != "face":
            raise _finish_relation_issue(
                draft,
                "Reference-rail relations require two face selectors.",
            )
        try:
            target_resolution = resolve_selector(task, snapshot, target_selector)
            support_resolution = resolve_selector(task, snapshot, support_selector)
        except SelectorResolutionError as exc:
            raise _finish_relation_issue(draft, str(exc)) from exc
        if len(target_resolution.handles) != 1 or len(support_resolution.handles) != 1:
            raise _finish_relation_issue(
                draft,
                "Each reference-rail selector must resolve exactly one face.",
            )
        target_handle = target_resolution.handles[0]
        support_handle = support_resolution.handles[0]
        if target_handle not in finish_handles:
            raise _finish_relation_issue(
                draft,
                f"Relation target {target_handle!r} is not in the selected finish group.",
            )
        if target_handle in seen_targets:
            raise _finish_relation_issue(
                draft,
                f"Finish target {target_handle!r} has more than one rail relation.",
            )
        if support_handle in finish_handles:
            raise _finish_relation_issue(
                draft,
                "A reference support must survive the finish removal.",
            )
        target_feature = _source_feature(
            snapshot, target_handle, "finish target", draft
        )
        support_feature = _source_feature(
            snapshot,
            support_handle,
            "reference support",
            draft,
        )
        target_owner = _single_face_owner(target_feature, "finish target", draft)
        support_owner = _single_face_owner(support_feature, "reference support", draft)
        if target_owner != support_owner:
            raise _finish_relation_issue(
                draft,
                "Finish target and reference support must belong to the same solid.",
            )
        if support_feature.geometry_type != "PLANE":
            raise _finish_relation_issue(
                draft,
                "A reference rail must be selected from a planar support face.",
            )
        target_face = records.get(target_handle)
        support_face = records.get(support_handle)
        if target_face is None or support_face is None:
            raise _finish_relation_issue(
                draft,
                "A reference-rail face is absent from the imported source B-rep.",
            )
        shared_lines = [
            left_edge
            for left_edge in target_face.Edges()
            if left_edge.geomType() == "LINE"
            and any(
                left_edge.wrapped.IsSame(right_edge.wrapped)
                for right_edge in support_face.Edges()
            )
        ]
        if len(shared_lines) != 1:
            raise _finish_relation_issue(
                draft,
                "The selected reference support must share exactly one linear "
                "boundary rail with its finish target.",
            )
        raw_overlap = raw_relation.get("overlap_mm", 0.5)
        if (
            isinstance(raw_overlap, bool)
            or not isinstance(raw_overlap, (int, float))
            or not math.isfinite(float(raw_overlap))
            or float(raw_overlap) <= 0.0
        ):
            raise _finish_relation_issue(
                draft,
                "reference-rail overlap_mm must be positive and finite.",
            )
        seen_targets.add(target_handle)
        compiled.append(
            {
                "target_face_handle": target_handle,
                "reference_support_handle": support_handle,
                "overlap_mm": float(raw_overlap),
            }
        )
    return compiled


def _finish_relation_issue(
    draft: PlanDraftStep,
    message: str,
) -> CompilationError:
    return CompilationError(
        (
            CheckIssue(
                code="reference_rail_relation_error",
                message=message,
                step_id=draft.step_id,
            ),
        )
    )


def _compile_fillet(
    task: EditTask,
    snapshot: SceneSnapshot,
    draft: PlanDraftStep,
    contract: EditContract | None,
) -> tuple[EditStep, CompiledStepEvidence]:
    edge_scope = draft.parameters.get("edge_scope")
    if edge_scope == "all_edges":
        handles = tuple(
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        )
        compiler_rule = "edge_scope=all_edges -> every source edge handle"
        consumed_parameters = {"radius_mm", "edge_scope", "constant_radius"}
    elif (
        edge_scope == "complete_slot_perimeter"
        and draft.parameters.get("exclude_scrolling_wheel_edges") is True
    ):
        handles = _wheel_slot_handles(task)
        compiler_rule = "wheel-slot bbox neighborhood -> host-side slot boundary edges"
        consumed_parameters = {
            "radius_mm",
            "edge_scope",
            "constant_radius",
            "exclude_scrolling_wheel_edges",
        }
    else:
        raise CompilationError(
            (
                CheckIssue(
                    code="unsupported_semantic_recipe",
                    message=(
                        f"No deterministic compiler rule matches operation "
                        f"{draft.operation.value!r} and target {draft.target_description!r}."
                    ),
                    step_id=draft.step_id,
                ),
            )
        )

    if not handles:
        raise CompilationError(
            (
                CheckIssue(
                    code="no_eligible_targets",
                    message="The semantic target compiler found no source edges.",
                    step_id=draft.step_id,
                ),
            )
        )
    radius = draft.parameters.get("radius_mm")
    if not isinstance(radius, (int, float)) or isinstance(radius, bool):
        raise CompilationError(
            (
                CheckIssue(
                    code="missing_compiler_parameter",
                    message="A compiled fillet recipe requires numeric radius_mm.",
                    step_id=draft.step_id,
                ),
            )
        )
    if draft.parameters.get("constant_radius", True) is not True:
        raise CompilationError(
            (
                CheckIssue(
                    code="unsupported_variable_radius",
                    message="Typed fillet execution requires a constant radius.",
                    step_id=draft.step_id,
                ),
            )
        )

    provenance: dict[str, ParameterSource] = {}
    if contract is not None:
        matching = [
            parameter.source
            for parameter in contract.parameters
            if parameter.value == radius
        ]
        if len(set(matching)) == 1:
            provenance["radius_mm"] = matching[0]

    step = EditStep(
        step_id=draft.step_id,
        operation=draft.operation,
        target_handles=handles,
        parameters={
            "radius_mm": float(radius),
            "execution_policy": "record_partial",
        },
        parameter_provenance=provenance,
        note=f"Compiled {compiler_rule} against the immutable source snapshot.",
    )
    return (
        step,
        CompiledStepEvidence(
            step_id=draft.step_id,
            compiler_rule=compiler_rule,
            semantic_target=draft.target_description,
            target_handles=handles,
            discarded_recipe_parameters=tuple(
                sorted(set(draft.parameters) - consumed_parameters)
            ),
        ),
    )


def _compile_platform_pattern(
    snapshot: SceneSnapshot,
    draft: PlanDraftStep,
) -> tuple[EditStep, CompiledStepEvidence]:
    if draft.parameters.get("pattern_kind") != "through_hole_grid":
        raise _unsupported_recipe(draft)
    if draft.parameters.get("target_scope") != "matching_platforms":
        raise _unsupported_recipe(draft)

    solids = sorted(
        (feature for feature in snapshot.features if feature.kind == "solid"),
        key=lambda feature: -(feature.volume_mm3 or 0.0),
    )[:2]
    if len(solids) != 2:
        raise _compilation_issue(
            "platform_targets_not_identifiable",
            "The platform recipe requires two dominant source solids.",
            draft.step_id,
        )
    first_size = solids[0].bbox_size_xyz_mm
    if any(
        not math.isclose(left, right, rel_tol=0.0, abs_tol=1e-4)
        for left, right in zip(
            first_size,
            solids[1].bbox_size_xyz_mm,
            strict=True,
        )
    ):
        raise _compilation_issue(
            "platform_targets_not_matching",
            "The two dominant source solids do not share one bounding-box size.",
            draft.step_id,
        )

    radius = _positive_number(draft, "radius_mm")
    grid_shape = _positive_int_pair(draft, "grid_shape")
    margin_fraction = _fraction_pair(draft, "margin_fraction")
    overshoot = _nonnegative_number(draft, "overshoot_mm", default=1.0)
    axis_index = min(range(3), key=lambda index: first_size[index])
    axis_name = ("x", "y", "z")[axis_index]
    handles = tuple(feature.handle for feature in solids)
    parameters = {
        "pattern_kind": "through_hole_grid",
        "radius_mm": radius,
        "grid_shape": list(grid_shape),
        "margin_fraction": list(margin_fraction),
        "axis_dimension": axis_name,
        "overshoot_mm": overshoot,
    }
    step = EditStep(
        step_id=draft.step_id,
        operation=draft.operation,
        target_handles=handles,
        parameters=parameters,
        parameter_provenance={
            "pattern_kind": ParameterSource.EXPLICIT,
            "radius_mm": ParameterSource.DESIGN_POLICY,
            "grid_shape": ParameterSource.DESIGN_POLICY,
            "margin_fraction": ParameterSource.DESIGN_POLICY,
            "axis_dimension": ParameterSource.GEOMETRY_DERIVED,
            "overshoot_mm": ParameterSource.DESIGN_POLICY,
        },
        note="Compiled the matching-platform recipe against source solid geometry.",
    )
    return step, CompiledStepEvidence(
        step_id=draft.step_id,
        compiler_rule="two dominant matching solids -> through-hole grid targets",
        semantic_target=draft.target_description,
        target_handles=handles,
        discarded_recipe_parameters=tuple(
            sorted(
                set(draft.parameters)
                - {
                    "pattern_kind",
                    "target_scope",
                    "radius_mm",
                    "grid_shape",
                    "margin_fraction",
                    "overshoot_mm",
                }
            )
        ),
    )


def _compile_spanner_slot_fill(
    task: EditTask,
    snapshot: SceneSnapshot,
    draft: PlanDraftStep,
) -> tuple[EditStep, CompiledStepEvidence]:
    reduction = _positive_number(draft, "depth_reduction_mm")
    preserved_gap = _positive_number(draft, "preserve_parallel_gap_mm")
    root = _import_shape(task)
    root_box = root.BoundingBox()
    records = _shape_records("face", list(root.Faces()))
    inward_x_faces: list[tuple[str, cq.Shape, float]] = []
    for handle, data, face in records:
        if face.geomType() != "PLANE":
            continue
        normal = face.normalAt()
        center_x = float(data["center_xyz_mm"][0])
        box = face.BoundingBox()
        if (
            abs(float(normal.x)) > 0.999
            and float(normal.x) * center_x < 0.0
            and math.isclose(box.ylen, root_box.ylen, abs_tol=1e-5)
        ):
            inward_x_faces.append((handle, face, center_x))
    if len(inward_x_faces) != 2:
        raise _compilation_issue(
            "spanner_jaws_not_identifiable",
            f"Expected two inward jaw faces, found {len(inward_x_faces)}.",
            draft.step_id,
        )
    inward_x_faces.sort(key=lambda item: item[2])
    left, right = inward_x_faces
    measured_gap = right[2] - left[2]
    if not math.isclose(measured_gap, preserved_gap, rel_tol=0.0, abs_tol=1e-4):
        raise _compilation_issue(
            "spanner_gap_mismatch",
            (
                f"The source jaw gap is {measured_gap:.6f} mm, not the planned "
                f"{preserved_gap:.6f} mm."
            ),
            draft.step_id,
        )

    side_box = left[1].BoundingBox()
    opening_sign = (
        -1.0
        if abs(side_box.zmin - root_box.zmin) < abs(side_box.zmax - root_box.zmax)
        else 1.0
    )
    closed_side = side_box.zmax if opening_sign < 0.0 else side_box.zmin
    terminal_candidates: list[tuple[float, str, cq.Shape]] = []
    for handle, _, face in records:
        if face.geomType() != "PLANE":
            continue
        normal = face.normalAt()
        box = face.BoundingBox()
        if (
            float(normal.z) * opening_sign > 0.999
            and math.isclose(box.ylen, root_box.ylen, abs_tol=1e-5)
            and box.xlen <= measured_gap + 1e-4
        ):
            terminal_candidates.append(
                (abs(float(face.Center().z) - closed_side), handle, face)
            )
    if not terminal_candidates:
        raise _compilation_issue(
            "spanner_terminal_not_identifiable",
            "No terminal face of the open-jaw slot was identified.",
            draft.step_id,
        )
    _, target_handle, terminal = min(terminal_candidates, key=lambda item: item[0])
    if draft.target_selector is not None:
        try:
            candidate_group_parameters(
                task,
                snapshot,
                draft.target_selector,
                draft.operation,
            )
            resolution = resolve_selector(
                task,
                snapshot,
                draft.target_selector,
                draft.operation,
            )
        except (CandidateGroupError, SelectorResolutionError) as exc:
            raise _compilation_issue(
                "spanner_semantic_target_invalid",
                str(exc),
                draft.step_id,
            ) from exc
        if resolution.handles != (target_handle,):
            raise _compilation_issue(
                "spanner_semantic_target_mismatch",
                (
                    "The selected semantic target is not the source-derived terminal "
                    "of the main open-jaw slot."
                ),
                draft.step_id,
            )
    back_coordinate = float(terminal.Center().z)
    moved_coordinate = back_coordinate + opening_sign * reduction
    minimum = [left[2], float(root_box.ymin), min(back_coordinate, moved_coordinate)]
    size = [measured_gap, float(root_box.ylen), reduction]
    parameters = {
        "primitive": "box",
        "min_xyz_mm": minimum,
        "size_xyz_mm": size,
        "join_to_target": True,
        "semantic_kind": "slot_depth_fill",
        "explicit_depth_reduction_mm": reduction,
        "preserve_parallel_gap_mm": preserved_gap,
    }
    step = EditStep(
        step_id=draft.step_id,
        operation=draft.operation,
        target_handles=(target_handle,),
        target_selector=draft.target_selector,
        parameters=parameters,
        parameter_provenance={
            "primitive": ParameterSource.GEOMETRY_DERIVED,
            "min_xyz_mm": ParameterSource.GEOMETRY_DERIVED,
            "size_xyz_mm": ParameterSource.GEOMETRY_DERIVED,
            "join_to_target": ParameterSource.GEOMETRY_DERIVED,
            "semantic_kind": ParameterSource.EXPLICIT,
            "explicit_depth_reduction_mm": ParameterSource.EXPLICIT,
            "preserve_parallel_gap_mm": ParameterSource.EXPLICIT,
        },
        note=(
            "The requested depth and preserved gap are explicit; the fill box is "
            "derived from the source jaw faces."
        ),
    )
    return step, CompiledStepEvidence(
        step_id=draft.step_id,
        compiler_rule="inward jaw pair + terminal face -> constrained slot fill box",
        semantic_target=draft.target_description,
        target_handles=(target_handle,),
        discarded_recipe_parameters=tuple(
            sorted(
                set(draft.parameters)
                - {
                    "primitive",
                    "depth_reduction_mm",
                    "preserve_parallel_gap_mm",
                }
            )
        ),
    )


def _compile_opposite_face_covers(
    task: EditTask,
    draft: PlanDraftStep,
) -> tuple[EditStep, CompiledStepEvidence]:
    thickness = _positive_number(draft, "thickness_mm")
    if draft.parameters.get("cover_count") != 2:
        raise _compilation_issue(
            "cover_count_mismatch",
            "The opposite-face cover recipe requires cover_count=2.",
            draft.step_id,
        )
    root = _import_shape(task)
    solid_records = _shape_records("solid", list(root.Solids()))
    if not solid_records:
        raise _compilation_issue(
            "central_part_not_identifiable",
            "No source solid is available for the central-part cover recipe.",
            draft.step_id,
        )
    _, _, central = min(
        solid_records,
        key=lambda item: abs(
            math.log(item[2].BoundingBox().xlen / item[2].BoundingBox().zlen)
        ),
    )
    central_box = central.BoundingBox()
    central_faces = list(central.Faces())
    candidates: list[tuple[float, str]] = []
    for handle, _, face in _shape_records("face", list(root.Faces())):
        if not any(item.wrapped.IsSame(face.wrapped) for item in central_faces):
            continue
        if face.geomType() != "PLANE":
            continue
        normal = face.normalAt()
        box = face.BoundingBox()
        if (
            abs(float(normal.y)) > 0.999
            and math.isclose(box.xlen, central_box.xlen, abs_tol=1e-4)
            and math.isclose(box.zlen, central_box.zlen, abs_tol=1e-4)
        ):
            candidates.append((float(face.Center().y), handle))
    if len(candidates) < 2:
        raise _compilation_issue(
            "cover_faces_not_identifiable",
            "Two opposite outer faces of the central part were not identified.",
            draft.step_id,
        )
    candidates.sort()
    handles = (candidates[0][1], candidates[-1][1])
    parameters = {
        "primitive": "face_cover",
        "semantic_kind": "opposite_face_covers",
        "thickness_mm": thickness,
        "outer_wire_only": True,
        "separate_from_source": True,
    }
    step = EditStep(
        step_id=draft.step_id,
        operation=draft.operation,
        target_handles=handles,
        parameters=parameters,
        parameter_provenance={
            "primitive": ParameterSource.GEOMETRY_DERIVED,
            "semantic_kind": ParameterSource.EXPLICIT,
            "thickness_mm": ParameterSource.EXPLICIT,
            "outer_wire_only": ParameterSource.EXPLICIT,
            "separate_from_source": ParameterSource.EXPLICIT,
        },
        note="The two extrusion profiles are derived from opposite source faces.",
    )
    return step, CompiledStepEvidence(
        step_id=draft.step_id,
        compiler_rule="central solid + opposite full-contour faces -> two covers",
        semantic_target=draft.target_description,
        target_handles=handles,
        discarded_recipe_parameters=tuple(
            sorted(set(draft.parameters) - {"primitive", "cover_count", "thickness_mm"})
        ),
    )


def _compile_lever_extension(
    task: EditTask,
    snapshot: SceneSnapshot,
    draft: PlanDraftStep,
    contract: EditContract | None,
) -> tuple[EditStep, CompiledStepEvidence]:
    if draft.parameters.get("target_scope") != "axial_lever_away_from_body":
        raise _unsupported_recipe(draft)
    extension = _positive_number(draft, "extension_mm")
    root = _import_shape(task)
    solid_records = _shape_records("solid", list(root.Solids()))
    selected_rule = False
    target_handle: str
    if draft.target_selector is not None and draft.target_selector.candidate_group_ids:
        try:
            selected_groups = selected_candidate_target_groups(
                task, snapshot, draft.target_selector
            )
        except CandidateGroupError as exc:
            raise _compilation_issue(
                "lever_candidate_group_error", str(exc), draft.step_id
            ) from exc
        if (
            len(selected_groups) != 1
            or len(selected_groups[0].member_handles) != 1
            or Operation.BOOLEAN_ADD not in selected_groups[0].compatible_operations
        ):
            raise _compilation_issue(
                "lever_candidate_group_mismatch",
                "Lever extension requires one Boolean-compatible selected face.",
                draft.step_id,
            )
        target_handle = selected_groups[0].member_handles[0]
        feature_by_handle = {feature.handle: feature for feature in snapshot.features}
        target_feature = feature_by_handle.get(target_handle)
        if (
            target_feature is None
            or target_feature.kind != "face"
            or target_feature.geometry_type != "PLANE"
            or len(target_feature.owner_solid_handles) != 1
        ):
            raise _compilation_issue(
                "lever_terminal_face_not_identifiable",
                "The selected lever terminal must be one planar face on one solid.",
                draft.step_id,
            )
        solid_by_handle = {handle: solid for handle, _, solid in solid_records}
        lever = solid_by_handle[target_feature.owner_solid_handles[0]]
        lever_box = lever.BoundingBox()
        sizes = (float(lever_box.xlen), float(lever_box.ylen), float(lever_box.zlen))
        axis_index = max(range(3), key=sizes.__getitem__)
        face_by_handle = {
            handle: face
            for handle, _, face in _shape_records("face", list(root.Faces()))
        }
        target_face = face_by_handle[target_handle]
        normal = target_face.normalAt()
        normal_components = (float(normal.x), float(normal.y), float(normal.z))
        if abs(normal_components[axis_index]) < 0.999:
            raise _compilation_issue(
                "lever_terminal_face_not_axial",
                "The selected planar face is not normal to its owner's dominant axis.",
                draft.step_id,
            )
        direction_sign = 1.0 if normal_components[axis_index] > 0.0 else -1.0
        coordinate = target_feature.center_xyz_mm[axis_index]
        owner_extreme = (
            _axis_max(lever_box, axis_index)
            if direction_sign > 0.0
            else _axis_min(lever_box, axis_index)
        )
        profile_to_extreme = direction_sign * (owner_extreme - coordinate)
        if profile_to_extreme < -1e-4:
            raise _compilation_issue(
                "lever_terminal_face_outside_owner",
                "The selected face lies beyond its owner's outward support extent.",
                draft.step_id,
            )
        if profile_to_extreme > 0.5 * _axis_size(lever_box, axis_index):
            raise _compilation_issue(
                "lever_profile_too_deep",
                "The selected cross-section lies too deep inside the lever owner.",
                draft.step_id,
            )
        profile_to_extreme = max(0.0, profile_to_extreme)
        selected_rule = True
    else:
        lever_candidates: list[tuple[float, str, cq.Shape, int]] = []
        for handle, _, solid in solid_records:
            box = solid.BoundingBox()
            sizes = (float(box.xlen), float(box.ylen), float(box.zlen))
            axis_index = max(range(3), key=sizes.__getitem__)
            cross = [sizes[index] for index in range(3) if index != axis_index]
            aspect = sizes[axis_index] / max(cross)
            cross_match = math.isclose(cross[0], cross[1], rel_tol=0.08, abs_tol=0.5)
            has_axial_cylinder = any(
                face.geomType() == "CYLINDER"
                and _axis_size(face.BoundingBox(), axis_index)
                >= 0.4 * sizes[axis_index]
                for face in solid.Faces()
            )
            if (
                3.0 <= aspect <= 8.0
                and 8.0 <= min(cross)
                and max(cross) <= 60.0
                and cross_match
                and len(solid.Faces()) <= 12
                and has_axial_cylinder
            ):
                lever_candidates.append(
                    (float(solid.Volume()), handle, solid, axis_index)
                )
        if len(lever_candidates) != 1:
            raise _compilation_issue(
                "axial_lever_not_identifiable",
                (
                    "Expected one moderate-aspect axial lever solid, found "
                    f"{len(lever_candidates)}."
                ),
                draft.step_id,
            )
        _, _, lever, axis_index = lever_candidates[0]
        lever_box = lever.BoundingBox()
        root_center = _axis_center(root.BoundingBox(), axis_index)
        minimum = _axis_min(lever_box, axis_index)
        maximum = _axis_max(lever_box, axis_index)
        direction_sign = (
            1.0 if abs(maximum - root_center) >= abs(minimum - root_center) else -1.0
        )
        terminal_coordinate = maximum if direction_sign > 0.0 else minimum
        lever_faces = list(lever.Faces())
        terminal_faces: list[tuple[float, str, cq.Shape]] = []
        for handle, _, face in _shape_records("face", list(root.Faces())):
            if not any(item.wrapped.IsSame(face.wrapped) for item in lever_faces):
                continue
            if face.geomType() != "PLANE":
                continue
            center = face.Center()
            coordinate = (float(center.x), float(center.y), float(center.z))[axis_index]
            normal = face.normalAt()
            normal_component = (float(normal.x), float(normal.y), float(normal.z))[
                axis_index
            ]
            if math.isclose(coordinate, terminal_coordinate, abs_tol=1e-4) and (
                normal_component * direction_sign > 0.999
            ):
                terminal_faces.append((float(face.Area()), handle, face))
        if not terminal_faces:
            raise _compilation_issue(
                "lever_terminal_face_not_identifiable",
                "The outward planar terminal face of the axial lever was not found.",
                draft.step_id,
            )
        _, target_handle, _ = max(terminal_faces, key=lambda item: item[0])
        profile_to_extreme = 0.0
    direction = [0.0, 0.0, 0.0]
    direction[axis_index] = direction_sign
    axis_name = ("x", "y", "z")[axis_index]
    parameters = {
        "primitive": "face_extrusion",
        "semantic_kind": "lever_extension",
        "extension_mm": extension,
        "extrusion_distance_mm": extension + profile_to_extreme,
        "profile_to_owner_extreme_mm": profile_to_extreme,
        "direction_xyz": direction,
        "axis_dimension": axis_name,
        "join_to_target": True,
    }
    step = EditStep(
        step_id=draft.step_id,
        operation=draft.operation,
        target_handles=(target_handle,),
        target_selector=draft.target_selector,
        parameters=parameters,
        parameter_provenance={
            "primitive": ParameterSource.GEOMETRY_DERIVED,
            "semantic_kind": ParameterSource.EXPLICIT,
            "extension_mm": _parameter_source(
                contract,
                "extension_mm",
                ParameterSource.EXPLICIT,
            ),
            "extrusion_distance_mm": ParameterSource.GEOMETRY_DERIVED,
            "profile_to_owner_extreme_mm": ParameterSource.GEOMETRY_DERIVED,
            "direction_xyz": ParameterSource.GEOMETRY_DERIVED,
            "axis_dimension": ParameterSource.GEOMETRY_DERIVED,
            "join_to_target": ParameterSource.GEOMETRY_DERIVED,
        },
        note=(
            "The extension distance is explicit; the terminal face and outward "
            "axis are derived from source geometry."
        ),
    )
    return step, CompiledStepEvidence(
        step_id=draft.step_id,
        compiler_rule=(
            "selected axial terminal -> joined extrusion"
            if selected_rule
            else "moderate-aspect axial solid + outward terminal face -> joined extrusion"
        ),
        semantic_target=draft.target_description,
        target_handles=(target_handle,),
        discarded_recipe_parameters=tuple(
            sorted(
                set(draft.parameters) - {"primitive", "target_scope", "extension_mm"}
            )
        ),
    )


def _compile_symmetric_button_pair(
    task: EditTask,
    draft: PlanDraftStep,
    contract: EditContract | None,
) -> tuple[EditStep, CompiledStepEvidence]:
    if draft.parameters.get("copy_kind") != "symmetric_button_pair":
        raise _unsupported_recipe(draft)
    if draft.parameters.get("target_scope") != "unique_horizontal_panel_button":
        raise _unsupported_recipe(draft)
    if draft.parameters.get("copy_count") != 2:
        raise _compilation_issue(
            "button_copy_count_mismatch",
            "The symmetric button recipe requires copy_count=2.",
            draft.step_id,
        )
    spacing = _positive_number(draft, "spacing_mm")
    root = _import_shape(task)
    root_box = root.BoundingBox()
    candidates: list[tuple[str, cq.Shape]] = []
    for handle, _, solid in _shape_records("solid", list(root.Solids())):
        box = solid.BoundingBox()
        if (
            20.0 <= box.xlen <= 80.0
            and 2.0 <= box.ylen <= 20.0
            and 1.0 <= box.zlen <= 12.0
            and box.xlen >= 2.0 * box.ylen
            and float(solid.Center().z) > float(root_box.center.z)
            and 4 <= len(solid.Faces()) <= 12
        ):
            candidates.append((handle, solid))
    if len(candidates) != 1:
        raise _compilation_issue(
            "horizontal_button_not_identifiable",
            f"Expected one horizontal panel-button solid, found {len(candidates)}.",
            draft.step_id,
        )
    target_handle, target = candidates[0]
    target_box = target.BoundingBox()
    if (
        target_box.ymin - spacing < root_box.ymin
        or target_box.ymax + spacing > root_box.ymax
    ):
        raise _compilation_issue(
            "button_spacing_outside_panel",
            "The selected spacing moves a button copy outside the source bounds.",
            draft.step_id,
        )
    translations = [[0.0, -spacing, 0.0], [0.0, spacing, 0.0]]
    parameters = {
        "copy_kind": "symmetric_button_pair",
        "semantic_kind": "symmetric_button_pair",
        "copy_count": 2,
        "spacing_mm": spacing,
        "translations_xyz_mm": translations,
    }
    step = EditStep(
        step_id=draft.step_id,
        operation=draft.operation,
        target_handles=(target_handle,),
        parameters=parameters,
        parameter_provenance={
            "copy_kind": ParameterSource.EXPLICIT,
            "semantic_kind": ParameterSource.EXPLICIT,
            "copy_count": ParameterSource.EXPLICIT,
            "spacing_mm": _parameter_source(
                contract,
                "spacing_mm",
                ParameterSource.DESIGN_POLICY,
            ),
            "translations_xyz_mm": ParameterSource.GEOMETRY_DERIVED,
        },
        note=(
            "The existing horizontal button is source-derived; two translations "
            "apply the selected symmetric spacing."
        ),
    )
    return step, CompiledStepEvidence(
        step_id=draft.step_id,
        compiler_rule=(
            "unique thin horizontal top control -> symmetric translated copies"
        ),
        semantic_target=draft.target_description,
        target_handles=(target_handle,),
        discarded_recipe_parameters=tuple(
            sorted(
                set(draft.parameters)
                - {
                    "copy_kind",
                    "target_scope",
                    "copy_count",
                    "spacing_mm",
                }
            )
        ),
    )


def _parameter_source(
    contract: EditContract | None,
    name: str,
    default: ParameterSource,
) -> ParameterSource:
    if contract is None:
        return default
    matching = [item.source for item in contract.parameters if item.name == name]
    return matching[0] if len(matching) == 1 else default


def _axis_size(box: cq.BoundBox, axis_index: int) -> float:
    return (float(box.xlen), float(box.ylen), float(box.zlen))[axis_index]


def _axis_min(box: cq.BoundBox, axis_index: int) -> float:
    return (float(box.xmin), float(box.ymin), float(box.zmin))[axis_index]


def _axis_max(box: cq.BoundBox, axis_index: int) -> float:
    return (float(box.xmax), float(box.ymax), float(box.zmax))[axis_index]


def _axis_center(box: cq.BoundBox, axis_index: int) -> float:
    center = box.center
    return (float(center.x), float(center.y), float(center.z))[axis_index]


def _import_shape(task: EditTask) -> cq.Shape:
    imported = cq.importers.importStep(str(task.step_path.expanduser().resolve()))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise _compilation_issue(
            "invalid_source_shape",
            "Semantic compilation requires an imported CAD shape.",
            None,
        )
    return root


def _positive_number(draft: PlanDraftStep, name: str) -> float:
    value = draft.parameters.get(name)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise _compilation_issue(
            "invalid_recipe_parameter",
            f"Recipe parameter {name!r} must be a positive number.",
            draft.step_id,
        )
    return float(value)


def _nonnegative_number(
    draft: PlanDraftStep,
    name: str,
    *,
    default: float,
) -> float:
    value = draft.parameters.get(name, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise _compilation_issue(
            "invalid_recipe_parameter",
            f"Recipe parameter {name!r} must be a non-negative number.",
            draft.step_id,
        )
    return float(value)


def _positive_int_pair(draft: PlanDraftStep, name: str) -> tuple[int, int]:
    value = draft.parameters.get(name)
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item <= 0
            for item in value
        )
    ):
        raise _compilation_issue(
            "invalid_recipe_parameter",
            f"Recipe parameter {name!r} must contain two positive integers.",
            draft.step_id,
        )
    return int(value[0]), int(value[1])


def _fraction_pair(draft: PlanDraftStep, name: str) -> tuple[float, float]:
    value = draft.parameters.get(name)
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(
            not isinstance(item, (int, float))
            or isinstance(item, bool)
            or not 0.0 < float(item) < 0.5
            for item in value
        )
    ):
        raise _compilation_issue(
            "invalid_recipe_parameter",
            f"Recipe parameter {name!r} must contain two fractions between 0 and 0.5.",
            draft.step_id,
        )
    return float(value[0]), float(value[1])


def _unsupported_recipe(draft: PlanDraftStep) -> CompilationError:
    return _compilation_issue(
        "unsupported_semantic_recipe",
        (
            f"No deterministic compiler rule matches operation "
            f"{draft.operation.value!r} and target {draft.target_description!r}."
        ),
        draft.step_id,
    )


def _compilation_issue(
    code: str,
    message: str,
    step_id: str | None,
) -> CompilationError:
    return CompilationError((CheckIssue(code=code, message=message, step_id=step_id),))


def _wheel_slot_handles(task: EditTask) -> tuple[str, ...]:
    imported = cq.importers.importStep(str(task.step_path.expanduser().resolve()))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise CompilationError(
            (
                CheckIssue(
                    code="invalid_source_shape",
                    message="Wheel-slot compilation requires an imported CAD shape.",
                ),
            )
        )
    solids = list(root.Solids())
    if len(solids) != 2:
        raise CompilationError(
            (
                CheckIssue(
                    code="unsupported_wheel_slot_assembly",
                    message=(
                        "Wheel-slot compilation currently requires one dominant host "
                        "solid and one smaller wheel solid."
                    ),
                ),
            )
        )
    host = max(solids, key=lambda solid: float(solid.Volume()))
    wheel = min(solids, key=lambda solid: float(solid.Volume()))
    if float(wheel.Volume()) >= 0.25 * float(host.Volume()):
        raise CompilationError(
            (
                CheckIssue(
                    code="wheel_host_not_identifiable",
                    message="The two solids do not expose one dominant host and smaller wheel.",
                ),
            )
        )

    wheel_box = wheel.BoundingBox()
    threshold = 1.1 * min(wheel_box.xlen, wheel_box.ylen, wheel_box.zlen)
    handles = tuple(
        handle
        for handle, _, edge in _shape_records("edge", list(root.Edges()))
        if _solid_contains_edge(host, edge)
        and _bbox_distance(edge.BoundingBox(), wheel_box) <= threshold
    )
    if not 4 <= len(handles) <= 14:
        raise CompilationError(
            (
                CheckIssue(
                    code="wheel_slot_boundary_not_identifiable",
                    message=(
                        "Wheel-slot geometry did not yield a compact 4-14 edge "
                        f"host-side boundary; found {len(handles)} candidates."
                    ),
                ),
            )
        )
    return handles


def _solid_contains_edge(solid: cq.Shape, edge: cq.Shape) -> bool:
    return any(item.wrapped.IsSame(edge.wrapped) for item in solid.Edges())


def _bbox_distance(left: cq.BoundBox, right: cq.BoundBox) -> float:
    left_min = (left.xmin, left.ymin, left.zmin)
    left_max = (left.xmax, left.ymax, left.zmax)
    right_min = (right.xmin, right.ymin, right.zmin)
    right_max = (right.xmax, right.ymax, right.zmax)
    squared = 0.0
    for a_min, a_max, b_min, b_max in zip(
        left_min,
        left_max,
        right_min,
        right_max,
        strict=True,
    ):
        gap = max(b_min - a_max, a_min - b_max, 0.0)
        squared += gap * gap
    return math.sqrt(squared)
