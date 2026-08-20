"""Request-level semantic certification behind :class:`Harness.run`.

Execution proves that a CAD kernel produced valid geometry.  This module answers a
different question: whether fresh candidate evidence proves every declared request
clause.  Unsupported or absent evidence yields an explicit uncertified candidate;
it never erases a geometrically useful output and never upgrades one silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cadquery as cq
from pydantic import JsonValue

from ..models import (
    CertificationIssue,
    CertificationResult,
    CertificationStatus,
    EditObligation,
    EditPlan,
    EditStep,
    EditTask,
    ExecutionResult,
    CapabilityEvidence,
    GeometricFeature,
    ObligationCertification,
    ObligationStatus,
    PredicateEvidence,
    PredicateOutcome,
    PredicateRequirement,
    SceneSnapshot,
    SemanticPredicate,
    Vector3,
)
from ..observer import inspect_step
from .review import verify_execution_contract

_VOLUME_TOLERANCE_MM3 = 1e-5
_GEOMETRY_TOLERANCE_MM = 1e-5


class CertificationEvidenceError(ValueError):
    """The declared predicate lacks enough typed evidence to be evaluated."""


@dataclass
class _GeometryDelta:
    removed: cq.Shape
    added: cq.Shape
    removed_volume_mm3: float
    added_volume_mm3: float

    @property
    def total_volume_mm3(self) -> float:
        return self.removed_volume_mm3 + self.added_volume_mm3


@dataclass
class _Context:
    task: EditTask
    source_snapshot: SceneSnapshot
    candidate_snapshot: SceneSnapshot
    plan: EditPlan
    execution: ExecutionResult
    _delta: _GeometryDelta | None = None

    def geometry_delta(self) -> _GeometryDelta:
        if self._delta is None:
            source = _import_root(self.task.step_path)
            candidate = _import_root(Path(self.execution.output_step_path))
            try:
                removed = source.cut(candidate)
                added = candidate.cut(source)
            except Exception as exc:  # noqa: BLE001 - becomes missing evidence
                raise CertificationEvidenceError(
                    f"Could not compute the source/candidate B-rep difference: {exc}"
                ) from exc
            self._delta = _GeometryDelta(
                removed=removed,
                added=added,
                removed_volume_mm3=max(0.0, float(removed.Volume())),
                added_volume_mm3=max(0.0, float(added.Volume())),
            )
        return self._delta


class CertificationEngine:
    """Evaluate a small registry of reusable semantic proof obligations."""

    def evaluate(
        self,
        task: EditTask,
        source_snapshot: SceneSnapshot,
        plan: EditPlan,
        execution: ExecutionResult,
    ) -> CertificationResult:
        issues: list[CertificationIssue] = []
        candidate_snapshot = self._candidate_snapshot(task, execution, issues)
        if candidate_snapshot is None:
            return CertificationResult(
                status=CertificationStatus.UNCERTIFIED,
                request_complete=False,
                candidate_sha256=execution.output_step_sha256,
                issues=tuple(issues),
            )

        context = _Context(
            task=task,
            source_snapshot=source_snapshot,
            candidate_snapshot=candidate_snapshot,
            plan=plan,
            execution=execution,
        )
        deterministic_checks = verify_execution_contract(plan, execution)
        deterministic_failures = [
            check for check in deterministic_checks if not check.passed
        ]
        global_ok = (
            execution.valid and execution.complete and not deterministic_failures
        )
        if not execution.valid or not execution.complete:
            issues.append(
                CertificationIssue(
                    code="execution_incomplete",
                    message=(
                        "Request certification requires a valid, complete typed "
                        "execution trace."
                    ),
                )
            )
        if deterministic_failures:
            issues.append(
                CertificationIssue(
                    code="deterministic_execution_contract_failed",
                    message=(
                        "Typed execution failed deterministic contract checks: "
                        + ", ".join(check.code for check in deterministic_failures)
                    ),
                )
            )

        obligations = plan.obligations
        if not obligations:
            global_ok = False
            issues.append(
                CertificationIssue(
                    code="missing_obligation_ledger",
                    message=(
                        "The candidate executed, but the plan declares no request "
                        "obligations to certify."
                    ),
                )
            )

        obligation_ids = [item.obligation_id for item in obligations]
        if len(obligation_ids) != len(set(obligation_ids)):
            global_ok = False
            issues.append(
                CertificationIssue(
                    code="duplicate_obligation",
                    message="Request certification requires unique obligation IDs.",
                )
            )

        unclaimed_steps = [
            step.step_id for step in plan.steps if not step.obligation_ids
        ]
        if unclaimed_steps:
            global_ok = False
            issues.append(
                CertificationIssue(
                    code="unclaimed_plan_step",
                    message=(
                        "Every executed edit must be claimed by a request obligation; "
                        "unclaimed steps: " + ", ".join(unclaimed_steps)
                    ),
                )
            )
        declared_obligations = set(obligation_ids)
        unknown_claims = sorted(
            {
                obligation_id
                for step in plan.steps
                for obligation_id in step.obligation_ids
                if obligation_id not in declared_obligations
            }
        )
        if unknown_claims:
            global_ok = False
            issues.append(
                CertificationIssue(
                    code="unknown_obligation_claim",
                    message=(
                        "Plan steps claim undeclared obligation IDs: "
                        + ", ".join(unknown_claims)
                    ),
                )
            )

        certifications = tuple(
            self._certify_obligation(obligation, context, issues)
            for obligation in obligations
        )
        request_complete = (
            global_ok
            and bool(certifications)
            and all(item.certified for item in certifications)
        )
        return CertificationResult(
            status=(
                CertificationStatus.CERTIFIED
                if request_complete
                else CertificationStatus.UNCERTIFIED
            ),
            request_complete=request_complete,
            candidate_sha256=execution.output_step_sha256,
            candidate_snapshot_sha256=candidate_snapshot.source_sha256,
            deterministic_checks=deterministic_checks,
            obligations=certifications,
            issues=tuple(issues),
        )

    def _candidate_snapshot(
        self,
        task: EditTask,
        execution: ExecutionResult,
        issues: list[CertificationIssue],
    ) -> SceneSnapshot | None:
        try:
            snapshot = inspect_step(
                EditTask(
                    request_id=f"{task.request_id}:certification",
                    instruction=task.instruction,
                    step_path=Path(execution.output_step_path),
                )
            )
        except Exception as exc:  # noqa: BLE001 - candidate remains recoverable
            issues.append(
                CertificationIssue(
                    code="candidate_reobservation_failed",
                    message=f"Fresh candidate observation failed: {type(exc).__name__}: {exc}",
                )
            )
            return None
        if snapshot.source_sha256 != execution.output_step_sha256:
            issues.append(
                CertificationIssue(
                    code="candidate_hash_mismatch",
                    message=(
                        "Fresh certification observation does not match the executed "
                        "candidate hash."
                    ),
                )
            )
            return None
        return snapshot

    def _certify_obligation(
        self,
        obligation: EditObligation,
        context: _Context,
        issues: list[CertificationIssue],
    ) -> ObligationCertification:
        mapped = tuple(
            step
            for step in context.plan.steps
            if obligation.obligation_id in step.obligation_ids
        )
        executed_by_id = {step.step_id: step for step in context.execution.steps}
        executed = tuple(
            executed_by_id[step.step_id]
            for step in mapped
            if step.step_id in executed_by_id
            and obligation.obligation_id in executed_by_id[step.step_id].obligation_ids
        )
        mapping_ok = (
            bool(mapped)
            and len(executed) == len(mapped)
            and all(step.complete for step in executed)
        )
        if obligation.status != ObligationStatus.PLANNED:
            mapping_ok = False
            issues.append(
                CertificationIssue(
                    code="blocked_obligation_reached_certification",
                    message="A blocked obligation cannot be certified by execution.",
                    obligation_id=obligation.obligation_id,
                )
            )
        elif not mapped:
            issues.append(
                CertificationIssue(
                    code="unmapped_obligation",
                    message="No plan step claims this request obligation.",
                    obligation_id=obligation.obligation_id,
                )
            )
        elif len(executed) != len(mapped):
            issues.append(
                CertificationIssue(
                    code="execution_obligation_trace_missing",
                    message=(
                        "Not every mapped step completed with the obligation ID "
                        "preserved in its execution trace."
                    ),
                    obligation_id=obligation.obligation_id,
                )
            )

        if not obligation.required_predicates:
            issues.append(
                CertificationIssue(
                    code="missing_predicate_contract",
                    message=(
                        "The obligation has no declared semantic post-condition; "
                        "execution alone cannot prove request completion."
                    ),
                    obligation_id=obligation.obligation_id,
                )
            )

        evidence = tuple(
            self._evaluate_predicate(requirement, mapped, executed, context)
            for requirement in obligation.required_predicates
        )
        for item in evidence:
            if item.hard and item.outcome != PredicateOutcome.PASS:
                issues.append(
                    CertificationIssue(
                        code=(
                            "predicate_evidence_missing"
                            if item.outcome == PredicateOutcome.MISSING
                            else "predicate_failed"
                        ),
                        message=item.message,
                        obligation_id=obligation.obligation_id,
                        predicate_id=item.predicate_id,
                    )
                )
        certified = (
            mapping_ok
            and bool(obligation.required_predicates)
            and all(
                item.outcome == PredicateOutcome.PASS for item in evidence if item.hard
            )
        )
        return ObligationCertification(
            obligation_id=obligation.obligation_id,
            requirement=obligation.requirement,
            mapped_step_ids=tuple(step.step_id for step in mapped),
            executed_step_ids=tuple(step.step_id for step in executed),
            predicate_evidence=evidence,
            certified=certified,
        )

    def _evaluate_predicate(
        self,
        requirement: PredicateRequirement,
        planned: tuple[EditStep, ...],
        executed: tuple[CapabilityEvidence, ...],
        context: _Context,
    ) -> PredicateEvidence:
        evaluators = {
            SemanticPredicate.FEATURE_EXISTS_IN_REGION: _feature_exists_in_region,
            SemanticPredicate.REFERENCE_RELATION: _reference_relation,
            SemanticPredicate.BOUNDED_SEMANTIC_DIFF: _bounded_semantic_diff,
            SemanticPredicate.COMPONENT_IDENTITY: _component_identity,
        }
        try:
            outcome, message, expected, observed = evaluators[requirement.predicate](
                requirement,
                planned,
                executed,
                context,
            )
        except CertificationEvidenceError as exc:
            outcome = PredicateOutcome.MISSING
            message = str(exc)
            expected = requirement.parameters
            observed = None
        return PredicateEvidence(
            predicate_id=requirement.predicate_id,
            predicate=requirement.predicate,
            outcome=outcome,
            hard=requirement.hard,
            message=message,
            expected=expected,
            observed=observed,
            candidate_sha256=context.candidate_snapshot.source_sha256,
        )


def _feature_exists_in_region(
    requirement: PredicateRequirement,
    planned: tuple[EditStep, ...],
    executed: tuple[CapabilityEvidence, ...],
    context: _Context,
) -> tuple[PredicateOutcome, str, JsonValue, JsonValue]:
    feature_kind = _required_string(requirement.parameters, "feature_kind")
    directions = {
        "opening": "removed",
        "slot": "removed",
        "groove": "removed",
        "boss": "added",
        "rib": "added",
        "flange": "added",
        "attached_ring": "added",
    }
    direction = directions.get(feature_kind)
    if direction is None:
        raise CertificationEvidenceError(
            f"feature_exists_in_region does not support feature_kind={feature_kind!r}."
        )
    pairs = _paired_steps(planned, executed)
    matching: list[CapabilityEvidence] = []
    actual_kinds: list[str | None] = []
    postconditions: list[bool] = []
    for planned_step, executed_step in pairs:
        operation = planned_step.operation.value
        if operation not in {"construct_feature", "construct_and_attach"}:
            continue
        if operation == "construct_feature":
            contract = _object(executed_step.applied_parameters.get("feature_contract"))
            actual_kind = contract.get("feature_kind")
            semantic_postcondition = (
                executed_step.applied_parameters.get("semantic_postcondition_passed")
                is True
            )
        else:
            feature = _object(executed_step.applied_parameters.get("feature"))
            actual_kind = "attached_ring" if feature.get("kind") == "ring" else None
            semantic_postcondition = (
                executed_step.applied_parameters.get("connected_host_solid") is True
                and executed_step.applied_parameters.get(
                    "ring_opening_preserved_by_embedding_bound"
                )
                is True
            )
        actual_kinds.append(actual_kind if isinstance(actual_kind, str) else None)
        if actual_kind == feature_kind:
            matching.append(executed_step)
            postconditions.append(semantic_postcondition)
    if not actual_kinds:
        raise CertificationEvidenceError(
            "No mapped feature-construction step supplies semantic feature evidence."
        )

    minimum = _number(requirement.parameters.get("minimum_volume_mm3", 1e-5))
    regions = _optional_regions(requirement.parameters)
    if regions:
        delta = context.geometry_delta()
        total_direction_volume = (
            delta.removed_volume_mm3
            if direction == "removed"
            else delta.added_volume_mm3
        )
        shape = delta.removed if direction == "removed" else delta.added
        outside = _outside_regions_volume(shape, regions)
        in_region_volume = max(0.0, total_direction_volume - outside)
        volume_evidence = "fresh_brep_difference"
    else:
        signed_deltas = [
            _number(step.applied_parameters.get("operation_volume_delta_mm3"))
            for step in matching
        ]
        total_direction_volume = sum(
            -value if direction == "removed" else value for value in signed_deltas
        )
        in_region_volume = total_direction_volume
        volume_evidence = "mapped_step_volume_delta_plus_fresh_candidate_hash"
    passed = bool(matching) and all(postconditions) and in_region_volume >= minimum
    observed: JsonValue = {
        "mapped_construct_feature_count": len(actual_kinds),
        "matching_feature_count": len(matching),
        "actual_feature_kinds": actual_kinds,
        "semantic_postconditions": postconditions,
        "material_direction": direction,
        "direction_volume_mm3": round(total_direction_volume, 6),
        "in_declared_region_volume_mm3": round(in_region_volume, 6),
        "volume_evidence": volume_evidence,
        "fresh_candidate_sha256": context.candidate_snapshot.source_sha256,
    }
    expected: JsonValue = {
        "feature_kind": feature_kind,
        "material_direction": direction,
        "minimum_volume_mm3": minimum,
        "regions": regions,
    }
    return (
        PredicateOutcome.PASS if passed else PredicateOutcome.FAIL,
        (
            "The requested typed feature exists and its fresh material change is "
            "present in the declared region."
            if passed
            else "The executed candidate does not prove the requested feature exists."
        ),
        expected,
        observed,
    )


def _reference_relation(
    requirement: PredicateRequirement,
    planned: tuple[EditStep, ...],
    executed: tuple[CapabilityEvidence, ...],
    context: _Context,
) -> tuple[PredicateOutcome, str, JsonValue, JsonValue]:
    relation = _required_string(requirement.parameters, "relation")
    if relation != "reference_plane_reached":
        raise CertificationEvidenceError(
            f"reference_relation does not yet support relation={relation!r}."
        )
    require_source_relation = requirement.parameters.get(
        "require_source_relation", True
    )
    if not isinstance(require_source_relation, bool):
        raise CertificationEvidenceError("require_source_relation must be boolean.")
    evidence_rows: list[dict[str, JsonValue]] = []
    relation_passed = False
    for planned_step, executed_step in _paired_steps(planned, executed):
        if planned_step.operation.value != "level_region_to_reference":
            continue
        applied = executed_step.applied_parameters
        plane = _plane(applied.get("reference_plane"))
        coincident_faces = _coincident_candidate_plane_count(
            context.candidate_snapshot,
            plane,
        )
        flags = {
            "source_relation_verified": applied.get("source_relation_verified"),
            "reference_region_anchored": applied.get("reference_region_anchored"),
            "same_owner_reference": applied.get("same_owner_reference"),
            "reference_plane_created": applied.get("reference_plane_created"),
            "target_footprint_reaches_reference": applied.get(
                "target_footprint_reaches_reference"
            ),
            "old_target_region_absent": applied.get("old_target_region_absent"),
            "locality_bounded": applied.get("locality_bounded"),
            "non_host_collision_free": applied.get("non_host_collision_free"),
        }
        required_flags = [
            flags["reference_region_anchored"],
            flags["same_owner_reference"],
            flags["reference_plane_created"],
            flags["target_footprint_reaches_reference"],
            flags["old_target_region_absent"],
            flags["locality_bounded"],
            flags["non_host_collision_free"],
        ]
        if require_source_relation:
            required_flags.append(flags["source_relation_verified"])
        row_passed = all(value is True for value in required_flags)
        relation_passed = relation_passed or (row_passed and coincident_faces > 0)
        evidence_rows.append(
            {
                "step_id": planned_step.step_id,
                "reference_plane": {
                    "normal_xyz": list(plane[0]),
                    "offset_mm": plane[1],
                },
                "coincident_candidate_face_count": coincident_faces,
                "flags": flags,
            }
        )
    if not evidence_rows:
        raise CertificationEvidenceError(
            "No mapped level_region_to_reference step supplies relation evidence."
        )
    passed = relation_passed
    return (
        PredicateOutcome.PASS if passed else PredicateOutcome.FAIL,
        (
            "The changed target reaches the source-grounded reference plane in the "
            "fresh candidate."
            if passed
            else "The fresh candidate does not prove the declared reference relation."
        ),
        {
            "relation": relation,
            "require_source_relation": require_source_relation,
        },
        {"relations": evidence_rows},
    )


def _bounded_semantic_diff(
    requirement: PredicateRequirement,
    _planned: tuple[EditStep, ...],
    _executed: tuple[CapabilityEvidence, ...],
    context: _Context,
) -> tuple[PredicateOutcome, str, JsonValue, JsonValue]:
    regions = _required_regions(requirement.parameters)
    tolerance = _number(
        requirement.parameters.get("outside_tolerance_mm3", _VOLUME_TOLERANCE_MM3)
    )
    minimum = _number(requirement.parameters.get("minimum_change_mm3", 1e-5))
    if tolerance < 0.0 or minimum <= 0.0:
        raise CertificationEvidenceError(
            "Diff tolerances must be non-negative and minimum_change_mm3 positive."
        )
    delta = context.geometry_delta()
    outside_removed = _outside_regions_volume(delta.removed, regions)
    outside_added = _outside_regions_volume(delta.added, regions)
    outside = outside_removed + outside_added
    passed = delta.total_volume_mm3 >= minimum and outside <= tolerance
    return (
        PredicateOutcome.PASS if passed else PredicateOutcome.FAIL,
        (
            "All changed material is bounded by the declared request regions."
            if passed
            else "Material changed outside the declared request regions."
        ),
        {
            "regions": regions,
            "outside_tolerance_mm3": tolerance,
            "minimum_change_mm3": minimum,
        },
        {
            "removed_volume_mm3": round(delta.removed_volume_mm3, 6),
            "added_volume_mm3": round(delta.added_volume_mm3, 6),
            "outside_removed_volume_mm3": round(outside_removed, 9),
            "outside_added_volume_mm3": round(outside_added, 9),
            "outside_total_volume_mm3": round(outside, 9),
            "fresh_candidate_sha256": context.candidate_snapshot.source_sha256,
        },
    )


def _component_identity(
    requirement: PredicateRequirement,
    planned: tuple[EditStep, ...],
    executed: tuple[CapabilityEvidence, ...],
    context: _Context,
) -> tuple[PredicateOutcome, str, JsonValue, JsonValue]:
    action = _required_string(requirement.parameters, "action")
    if action not in {"copy", "delete"}:
        raise CertificationEvidenceError(
            "component_identity currently supports copy and delete actions."
        )
    expected_count = _positive_int(requirement.parameters.get("expected_count"))
    source_solids = [
        feature
        for feature in context.source_snapshot.features
        if feature.kind == "solid"
    ]
    candidate_solids = [
        feature
        for feature in context.candidate_snapshot.features
        if feature.kind == "solid"
    ]
    source_by_handle = {feature.handle: feature for feature in source_solids}
    target_features: list[GeometricFeature] = []
    trace_counts: list[int] = []
    matching_steps: list[str] = []
    for planned_step, executed_step in _paired_steps(planned, executed):
        if action == "copy" and planned_step.operation.value not in {"copy", "pattern"}:
            continue
        if action == "delete" and planned_step.operation.value != "delete":
            continue
        if action == "copy" and not isinstance(
            executed_step.applied_parameters.get("translations_xyz_mm"), list
        ):
            raise CertificationEvidenceError(
                "The first component-identity implementation certifies translated "
                "copies only."
            )
        for handle in planned_step.target_handles:
            feature = source_by_handle.get(handle)
            if feature is None:
                raise CertificationEvidenceError(
                    f"Component target {handle!r} is not a source solid."
                )
            target_features.append(feature)
        count_key = "created_copy_count" if action == "copy" else "removed_solid_count"
        raw_count = executed_step.applied_parameters.get(count_key)
        if not isinstance(raw_count, int) or isinstance(raw_count, bool):
            raise CertificationEvidenceError(
                f"Execution trace lacks integer {count_key!r} evidence."
            )
        trace_counts.append(raw_count)
        matching_steps.append(planned_step.step_id)
    if not matching_steps or not target_features:
        raise CertificationEvidenceError(
            f"No mapped {action} step supplies component identity evidence."
        )

    representatives = _unique_components(target_features)
    source_match_count = sum(
        sum(_same_translated_component(item, representative) for item in source_solids)
        for representative in representatives
    )
    candidate_match_count = sum(
        sum(
            _same_translated_component(item, representative)
            for item in candidate_solids
        )
        for representative in representatives
    )
    observed_delta = candidate_match_count - source_match_count
    expected_delta = expected_count if action == "copy" else -expected_count
    passed = sum(trace_counts) == expected_count and observed_delta == expected_delta
    return (
        PredicateOutcome.PASS if passed else PredicateOutcome.FAIL,
        (
            "The fresh assembly contains the requested translated component identity "
            "and count change."
            if passed
            else "The fresh assembly does not contain the requested component count change."
        ),
        {
            "action": action,
            "expected_count": expected_count,
            "identity_mode": "translation_preserves_topology_volume_and_bbox",
        },
        {
            "mapped_steps": matching_steps,
            "trace_count": sum(trace_counts),
            "source_matching_component_count": source_match_count,
            "candidate_matching_component_count": candidate_match_count,
            "observed_count_delta": observed_delta,
            "fresh_candidate_sha256": context.candidate_snapshot.source_sha256,
        },
    )


def _paired_steps(
    planned: tuple[EditStep, ...],
    executed: tuple[CapabilityEvidence, ...],
) -> tuple[tuple[EditStep, CapabilityEvidence], ...]:
    executed_by_id = {step.step_id: step for step in executed}
    return tuple(
        (step, executed_by_id[step.step_id])
        for step in planned
        if step.step_id in executed_by_id
    )


def _import_root(path: Path) -> cq.Shape:
    imported = cq.importers.importStep(str(path.expanduser().resolve()))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise CertificationEvidenceError(
            f"Expected a CadQuery Shape, got {type(root).__name__}."
        )
    return root


def _required_string(parameters: dict[str, JsonValue], name: str) -> str:
    value = parameters.get(name)
    if not isinstance(value, str) or not value:
        raise CertificationEvidenceError(f"Predicate parameter {name!r} is required.")
    return value


def _number(value: JsonValue | None) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CertificationEvidenceError("Expected a numeric predicate parameter.")
    return float(value)


def _positive_int(value: JsonValue | None) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise CertificationEvidenceError("expected_count must be a positive integer.")
    return value


def _object(value: JsonValue | None) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise CertificationEvidenceError("Expected an object in execution evidence.")
    return cast(dict[str, JsonValue], value)


def _vector(value: JsonValue | None, name: str) -> Vector3:
    if not isinstance(value, list) or len(value) != 3:
        raise CertificationEvidenceError(f"{name} must contain three coordinates.")
    coordinates = tuple(_number(item) for item in value)
    return cast(Vector3, coordinates)


def _plane(value: JsonValue | None) -> tuple[Vector3, float]:
    payload = _object(value)
    normal = _vector(payload.get("normal_xyz"), "normal_xyz")
    offset = _number(payload.get("offset_mm"))
    norm = math.sqrt(sum(item * item for item in normal))
    if norm <= 1e-12:
        raise CertificationEvidenceError("Reference-plane normal cannot be zero.")
    return (
        cast(Vector3, tuple(item / norm for item in normal)),
        offset / norm,
    )


def _coincident_candidate_plane_count(
    snapshot: SceneSnapshot,
    plane: tuple[Vector3, float],
) -> int:
    normal, offset = plane
    count = 0
    for feature in snapshot.features:
        if feature.kind != "face" or feature.geometry_type != "PLANE":
            continue
        candidate_normal = feature.direction_xyz
        if candidate_normal is None:
            continue
        alignment = sum(
            left * right for left, right in zip(normal, candidate_normal, strict=True)
        )
        if abs(alignment) < 1.0 - 1e-6:
            continue
        candidate_offset = sum(
            component * coordinate
            for component, coordinate in zip(
                candidate_normal,
                feature.center_xyz_mm,
                strict=True,
            )
        )
        if alignment < 0.0:
            candidate_offset *= -1.0
        if math.isclose(candidate_offset, offset, rel_tol=0.0, abs_tol=1e-5):
            count += 1
    return count


def _optional_regions(parameters: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    if "region" not in parameters and "regions" not in parameters:
        return []
    return _required_regions(parameters)


def _required_regions(parameters: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    single = parameters.get("region")
    multiple = parameters.get("regions")
    if single is not None and multiple is not None:
        raise CertificationEvidenceError("Declare region or regions, not both.")
    raw_regions: list[JsonValue]
    if single is not None:
        raw_regions = [single]
    elif isinstance(multiple, list) and multiple:
        raw_regions = list(multiple)
    else:
        raise CertificationEvidenceError(
            "bounded_semantic_diff requires one or more declared regions."
        )
    regions: list[dict[str, JsonValue]] = []
    for raw in raw_regions:
        payload = _object(raw)
        minimum = _vector(payload.get("min_xyz_mm"), "min_xyz_mm")
        maximum = _vector(payload.get("max_xyz_mm"), "max_xyz_mm")
        if any(high <= low for low, high in zip(minimum, maximum, strict=True)):
            raise CertificationEvidenceError(
                "Every region maximum must exceed its minimum."
            )
        regions.append(
            {
                "min_xyz_mm": list(minimum),
                "max_xyz_mm": list(maximum),
            }
        )
    return regions


def _outside_regions_volume(
    changed: cq.Shape,
    regions: list[dict[str, JsonValue]],
) -> float:
    if float(changed.Volume()) <= _VOLUME_TOLERANCE_MM3:
        return 0.0
    outside = changed
    for region in regions:
        minimum = _vector(region["min_xyz_mm"], "min_xyz_mm")
        maximum = _vector(region["max_xyz_mm"], "max_xyz_mm")
        padding = _GEOMETRY_TOLERANCE_MM
        origin = cq.Vector(
            minimum[0] - padding,
            minimum[1] - padding,
            minimum[2] - padding,
        )
        box = cq.Solid.makeBox(
            maximum[0] - minimum[0] + 2.0 * padding,
            maximum[1] - minimum[1] + 2.0 * padding,
            maximum[2] - minimum[2] + 2.0 * padding,
            origin,
        )
        outside = outside.cut(box)
    return max(0.0, float(outside.Volume()))


def _unique_components(
    features: list[GeometricFeature],
) -> list[GeometricFeature]:
    representatives: list[GeometricFeature] = []
    for feature in features:
        if not any(
            _same_translated_component(feature, representative)
            for representative in representatives
        ):
            representatives.append(feature)
    return representatives


def _same_translated_component(
    left: GeometricFeature,
    right: GeometricFeature,
) -> bool:
    if left.kind != "solid" or right.kind != "solid":
        return False
    if left.geometry_type != right.geometry_type or left.face_count != right.face_count:
        return False
    if left.volume_mm3 is None or right.volume_mm3 is None:
        return False
    if not math.isclose(
        left.volume_mm3,
        right.volume_mm3,
        rel_tol=1e-8,
        abs_tol=1e-5,
    ):
        return False
    return all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=1e-5)
        for a, b in zip(
            left.bbox_size_xyz_mm,
            right.bbox_size_xyz_mm,
            strict=True,
        )
    )


def certify_candidate(
    task: EditTask,
    source_snapshot: SceneSnapshot,
    plan: EditPlan,
    execution: ExecutionResult,
) -> CertificationResult:
    """Return Certification evidence without discarding valid geometry on errors."""

    try:
        return CertificationEngine().evaluate(task, source_snapshot, plan, execution)
    except Exception as exc:  # noqa: BLE001 - valid geometry remains evidence
        return CertificationResult(
            status=CertificationStatus.UNCERTIFIED,
            request_complete=False,
            candidate_sha256=execution.output_step_sha256,
            issues=(
                CertificationIssue(
                    code="certification_engine_error",
                    message=(
                        "Certification failed without invalidating the Candidate: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                ),
            ),
        )
