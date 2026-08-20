"""Certification-owned execution proof and optional Visual Review evidence."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol, TypeGuard, cast

from ..capabilities import capability_for, required_parameters_for
from ..feature_construction import ReferenceView, reference_view_frame
from ..focused_views import target_camera_set
from ..grounded_views import (
    CameraSpec,
    GroundedViewPacket,
    MatchedViewPair,
    build_grounded_view_packet,
    build_matched_view_pair,
    canonical_camera_set,
    select_feature_markers,
)
from ..models import (
    CandidateTargetGroup,
    CandidateReview,
    CheckIssue,
    DeterministicCheck,
    EditPlan,
    EditStep,
    EditTask,
    ExecutionResult,
    CapabilityEvidence,
    Operation,
    SceneSnapshot,
    StrictModel,
    Vector3,
)
from ..trace import file_sha256

REVIEW_VIEW_SIZE_PX = 768


class CandidateReviewPacket(StrictModel):
    """Source-only evidence supplied to a candidate reviewer."""

    request_id: str
    instruction: str
    source_snapshot: SceneSnapshot
    plan: EditPlan
    execution: ExecutionResult
    deterministic_checks: tuple[DeterministicCheck, ...]
    camera_policy: str
    source_views: GroundedViewPacket
    candidate_views: GroundedViewPacket


class CrossRouteImagePair(StrictModel):
    """One route-neutral, source-fitted image pair for portfolio review."""

    camera_policy: str
    images: MatchedViewPair


class CandidateReviewer(Protocol):
    """Adapter seam for deterministic or model-backed candidate review."""

    name: str

    def review(self, packet: CandidateReviewPacket) -> CandidateReview: ...


class ExecutionGuardedReviewer:
    """Reject machine-detectable incompleteness before visual judgment."""

    name: str

    def __init__(self, visual_reviewer: CandidateReviewer) -> None:
        self._visual_reviewer = visual_reviewer
        self.name = f"execution-guard+{visual_reviewer.name}"

    def review(self, packet: CandidateReviewPacket) -> CandidateReview:
        failures = tuple(
            check for check in packet.deterministic_checks if not check.passed
        )
        if failures:
            invalid = any(
                check.code == "invalid_candidate_geometry" for check in failures
            )
            return CandidateReview(
                decision="reject" if invalid else "retry",
                summary=(
                    "The candidate failed deterministic geometry validation."
                    if invalid
                    else "The candidate failed a deterministic edit-contract check."
                ),
                issues=tuple(
                    CheckIssue(code=check.code, message=check.message)
                    for check in failures
                ),
            )
        return self._visual_reviewer.review(packet)

    def drain_call_records(self) -> tuple[StrictModel, ...]:
        drain = getattr(self._visual_reviewer, "drain_call_records", None)
        if not callable(drain):
            return ()
        return tuple(drain())


def build_candidate_review_packet(
    task: EditTask,
    snapshot: SceneSnapshot,
    plan: EditPlan,
    execution: ExecutionResult,
    output_dir: Path,
) -> CandidateReviewPacket:
    """Render matched operation-aware evidence without opening a reference edit."""

    cameras, camera_policy = _review_camera_set(task, snapshot, plan, execution)
    source_views = build_grounded_view_packet(
        task,
        cameras,
        output_dir / "source_views",
        marker_mode="none",
        width=REVIEW_VIEW_SIZE_PX,
        height=REVIEW_VIEW_SIZE_PX,
        snapshot=snapshot,
    )
    candidate_task = EditTask(
        request_id=f"{task.request_id}-candidate",
        instruction=task.instruction,
        step_path=Path(execution.output_step_path),
    )
    candidate_views = build_grounded_view_packet(
        candidate_task,
        cameras,
        output_dir / "candidate_views",
        marker_mode="none",
        width=REVIEW_VIEW_SIZE_PX,
        height=REVIEW_VIEW_SIZE_PX,
    )
    return CandidateReviewPacket(
        request_id=task.request_id,
        instruction=task.instruction,
        source_snapshot=snapshot,
        plan=plan,
        execution=execution,
        deterministic_checks=verify_execution_contract(plan, execution),
        camera_policy=camera_policy,
        source_views=source_views,
        candidate_views=candidate_views,
    )


def build_cross_route_review_pair(
    task: EditTask,
    snapshot: SceneSnapshot,
    candidate_step: Path,
    output_dir: Path,
) -> CrossRouteImagePair:
    """Render one instruction-weighted pair with a shared camera matrix."""

    markers = select_feature_markers(snapshot.features, task.instruction, limit=1)
    groups = (
        (
            CandidateTargetGroup(
                group_id="TG01",
                source_sha256=snapshot.source_sha256,
                member_kind=markers[0].kind,
                member_handles=(markers[0].handle,),
                marker_handles=(markers[0].handle,),
                compatible_operations=(Operation.PYTHON_FALLBACK,),
                semantic_summary=(
                    "Instruction-weighted source feature used only to choose a review "
                    "camera."
                ),
            ),
        )
        if markers
        else ()
    )
    cameras = target_camera_set(task, groups)
    camera = min(cameras, key=lambda item: item.sequence_index)
    images = build_matched_view_pair(
        task,
        snapshot,
        candidate_step,
        camera,
        output_dir,
        width=REVIEW_VIEW_SIZE_PX,
        height=REVIEW_VIEW_SIZE_PX,
    )
    return CrossRouteImagePair(
        camera_policy=(
            f"instruction_feature::{markers[0].kind}"
            if markers
            else "target_camera_fallback"
        ),
        images=images,
    )


def _review_camera_set(
    task: EditTask,
    snapshot: SceneSnapshot,
    plan: EditPlan,
    execution: ExecutionResult,
) -> tuple[tuple[CameraSpec, ...], str]:
    """Choose matched views that expose the operation's actual target relation."""

    for planned, executed in zip(plan.steps, execution.steps, strict=False):
        if planned.operation == Operation.CONSTRUCT_FEATURE:
            raw_contract = planned.parameters.get("feature_contract")
            placement = (
                raw_contract.get("placement")
                if isinstance(raw_contract, dict)
                else None
            )
            reference_view = executed.applied_parameters.get(
                "resolved_reference_view"
            ) or (
                placement.get("reference_view") if isinstance(placement, dict) else None
            )
            if isinstance(reference_view, str) and reference_view in {
                "front",
                "back",
                "top",
                "bottom",
                "left",
                "right",
            }:
                return (
                    _request_relative_camera_set(reference_view),
                    f"request_relative_feature::{reference_view}",
                )
        if (
            planned.operation
            in {
                Operation.REPLACE_EDGE_FINISH,
                Operation.EXTRUDE_PROFILE,
                Operation.CONSTRUCT_AND_ATTACH,
            }
            and executed.applied_target_handles
        ):
            group = CandidateTargetGroup(
                group_id="TG01",
                source_sha256=snapshot.source_sha256,
                member_kind="face",
                member_handles=executed.applied_target_handles,
                marker_handles=executed.applied_target_handles[:14],
                compatible_operations=(planned.operation,),
                semantic_summary="Executed target used for matched review cameras.",
            )
            cameras = target_camera_set(task, (group,))
            ordered = sorted(
                cameras,
                key=lambda camera: (
                    0 if "oblique" in camera.name else 1,
                    camera.sequence_index,
                ),
            )
            return (
                tuple(
                    camera.model_copy(update={"sequence_index": index})
                    for index, camera in enumerate(ordered)
                ),
                f"source_target_geometry::{planned.operation.value}",
            )
    return canonical_camera_set(), "canonical_fallback"


def _request_relative_camera_set(reference_view: str) -> tuple[CameraSpec, ...]:
    eye, up, right = reference_view_frame(cast(ReferenceView, reference_view))
    directions = (
        (f"request_{reference_view}", eye),
        (f"request_{reference_view}_right_oblique", _sum_unit(eye, right, 0.35)),
        (f"request_{reference_view}_left_oblique", _sum_unit(eye, right, -0.35)),
        (f"request_{reference_view}_upper_oblique", _sum_unit(eye, up, 0.35)),
        (f"request_{reference_view}_lower_oblique", _sum_unit(eye, up, -0.35)),
        (f"request_{reference_view}_opposite", _scale_vector(eye, -1.0)),
        (
            f"request_{reference_view}_corner_oblique",
            _unit_vector(
                (
                    eye[0] + 0.28 * right[0] + 0.28 * up[0],
                    eye[1] + 0.28 * right[1] + 0.28 * up[1],
                    eye[2] + 0.28 * right[2] + 0.28 * up[2],
                )
            ),
        ),
    )
    return tuple(
        CameraSpec(
            name=name,
            family="target",
            sequence_index=index,
            eye_offset_direction_xyz=direction,
            up_xyz=up if abs(_dot_vector(direction, up)) < 0.95 else right,
        )
        for index, (name, direction) in enumerate(directions)
    )


def _sum_unit(left: Vector3, right: Vector3, scale: float) -> Vector3:
    return _unit_vector(
        (
            left[0] + scale * right[0],
            left[1] + scale * right[1],
            left[2] + scale * right[2],
        )
    )


def _unit_vector(vector: Vector3) -> Vector3:
    length = math.sqrt(_dot_vector(vector, vector))
    return vector[0] / length, vector[1] / length, vector[2] / length


def _scale_vector(vector: Vector3, scale: float) -> Vector3:
    return vector[0] * scale, vector[1] * scale, vector[2] * scale


def _dot_vector(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def verify_execution_contract(
    plan: EditPlan,
    execution: ExecutionResult,
) -> tuple[DeterministicCheck, ...]:
    """Check numerical and topological facts without consulting rendered pixels."""

    checks = [
        _check(
            "invalid_candidate_geometry",
            execution.valid,
            "Fresh STEP geometry must be valid.",
            True,
            execution.valid,
        ),
        _check(
            "partial_execution_requires_repair",
            execution.complete,
            "Every requested typed target must execute completely.",
            True,
            execution.complete,
        ),
        _check(
            "execution_step_count",
            len(execution.steps) == len(plan.steps),
            "The executed and planned step counts must match.",
            len(plan.steps),
            len(execution.steps),
        ),
    ]
    if (
        execution.pre_export_volume_mm3 is not None
        and execution.roundtrip_volume_drift_mm3 is not None
    ):
        relative_drift = abs(execution.roundtrip_volume_drift_mm3) / max(
            abs(execution.pre_export_volume_mm3),
            1.0,
        )
        checks.append(
            _check(
                "roundtrip_volume_drift_bound",
                relative_drift <= 1e-5,
                "STEP round-trip volume drift must remain below 0.001%.",
                "<= 1e-5 relative",
                relative_drift,
            )
        )
    if len(execution.steps) != len(plan.steps):
        return tuple(checks)

    for step_index, (planned, executed) in enumerate(
        zip(plan.steps, execution.steps, strict=True),
        start=1,
    ):
        targets_match = (
            bool(executed.target_handles)
            if planned.target_selector is not None
            else executed.target_handles == planned.target_handles
        )
        expected_targets: object = (
            "non-empty runtime selector resolution"
            if planned.target_selector is not None
            else list(planned.target_handles)
        )
        checks.extend(
            (
                _check(
                    f"{planned.step_id}.operation",
                    executed.operation == planned.operation,
                    "The executed operation must match the planned operation.",
                    planned.operation.value,
                    executed.operation.value,
                ),
                _check(
                    f"{planned.step_id}.targets",
                    targets_match,
                    (
                        "The runtime selector must resolve a non-empty target set."
                        if planned.target_selector is not None
                        else "The executed target set must match the compiled target set."
                    ),
                    expected_targets,
                    list(executed.target_handles),
                ),
            )
        )
        proof_mode = capability_for(planned.operation).proof_mode
        if (
            proof_mode == "pattern"
            and planned.parameters.get("pattern_kind") == "through_hole_grid"
        ):
            checks.extend(
                _pattern_checks(
                    planned.step_id, planned.parameters, executed, execution
                )
            )
        elif proof_mode == "boolean_add":
            primitive = planned.parameters.get("primitive")
            if primitive == "box":
                checks.extend(
                    _box_add_checks(
                        planned.step_id,
                        planned.parameters,
                        executed,
                        execution,
                    )
                )
            elif primitive == "face_cover":
                checks.extend(
                    _cover_checks(
                        planned.step_id,
                        planned.parameters,
                        len(planned.target_handles),
                        executed,
                        execution,
                    )
                )
            elif primitive == "face_extrusion":
                checks.extend(
                    _face_extension_checks(
                        planned.step_id,
                        planned.parameters,
                        executed,
                        execution,
                    )
                )
        elif (
            proof_mode == "copy"
            and planned.parameters.get("copy_kind") == "symmetric_button_pair"
        ):
            checks.extend(
                _copy_checks(
                    planned.step_id,
                    planned.parameters,
                    executed,
                    execution,
                )
            )
        elif proof_mode == "pin":
            checks.extend(_pin_checks(planned.step_id, executed, execution))
        elif proof_mode == "construct_and_attach":
            checks.extend(_construct_and_attach_checks(planned, executed, execution))
        elif proof_mode == "construct_feature":
            checks.extend(_construct_feature_checks(planned, executed, execution))
        elif proof_mode == "remove_edge_finish":
            checks.extend(_remove_edge_finish_checks(planned, executed, execution))
        elif proof_mode == "copy_edge_finish":
            checks.extend(_copy_edge_finish_checks(planned, executed, execution))
        elif proof_mode == "level_region":
            checks.extend(
                _level_region_to_reference_checks(planned, executed, execution)
            )
        elif proof_mode == "fillet":
            checks.extend(
                _fillet_checks(
                    planned,
                    executed,
                    execution,
                    step_index=step_index,
                )
            )
        elif proof_mode == "replace_edge_finish":
            checks.extend(_replace_edge_finish_checks(planned, executed))
        elif proof_mode == "sweep_profile":
            checks.extend(_sweep_profile_checks(planned, executed))
        elif proof_mode == "extrude_profile":
            checks.extend(_extrude_profile_checks(planned, executed))
        else:
            checks.extend(_catalog_checks(planned, executed))
    return tuple(checks)


def _catalog_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
) -> list[DeterministicCheck]:
    checks: list[DeterministicCheck] = []
    for name in required_parameters_for(planned.operation, planned.parameters):
        checks.append(
            _check(
                f"{planned.step_id}.{name}",
                name in executed.applied_parameters
                and executed.applied_parameters[name] == planned.parameters.get(name),
                "A required operation parameter must survive planning and execution exactly.",
                planned.parameters.get(name),
                executed.applied_parameters.get(name),
            )
        )
    return checks


def _replace_edge_finish_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
) -> list[DeterministicCheck]:
    replacement_kind = planned.parameters.get("replacement_kind")
    amount_name = "distance_mm" if replacement_kind == "chamfer" else "radius_mm"
    applied = executed.applied_parameters
    return [
        *_catalog_checks(planned, executed),
        _check(
            f"{planned.step_id}.target_partition",
            executed.applied_target_handles == executed.target_handles
            and len(executed.target_handles) == 1
            and not executed.excluded_target_handles
            and not executed.induced_resolved_target_handles,
            "Atomic finish replacement must directly apply to its one resolved face.",
            "one direct target; no exclusions",
            {
                "targets": list(executed.target_handles),
                "direct": list(executed.applied_target_handles),
                "excluded": list(executed.excluded_target_handles),
            },
        ),
        _check(
            f"{planned.step_id}.analytic_support_reconstruction",
            applied.get("source_support_count") == 2
            and applied.get("support_case") in {"plane_plane", "plane_cone"}
            and applied.get("healed_valid") is True
            and applied.get("healed_connected") is True,
            "The selected fillet must heal through exactly two supported analytic faces.",
            "two plane-plane or plane-cone supports; valid connected heal",
            {
                "support_count": applied.get("source_support_count"),
                "support_case": applied.get("support_case"),
                "healed_valid": applied.get("healed_valid"),
                "healed_connected": applied.get("healed_connected"),
            },
        ),
        _check(
            f"{planned.step_id}.exact_replacement",
            applied.get("replacement_kind") == replacement_kind
            and applied.get(amount_name) == planned.parameters.get(amount_name)
            and applied.get("replacement_surface_verified") is True
            and applied.get("replacement_valid") is True
            and applied.get("replacement_connected") is True,
            "The reconstructed successor must receive the requested exact finish.",
            {
                "kind": replacement_kind,
                amount_name: planned.parameters.get(amount_name),
            },
            {
                "kind": applied.get("replacement_kind"),
                amount_name: applied.get(amount_name),
                "surface_verified": applied.get("replacement_surface_verified"),
            },
        ),
    ]


def _sweep_profile_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    mode = planned.parameters.get("mode")
    delta = applied.get("operation_volume_delta_mm3")
    return [
        *_catalog_checks(planned, executed),
        _check(
            f"{planned.step_id}.path_complete",
            executed.applied_target_handles == executed.target_handles
            and applied.get("path_edge_count") == len(executed.target_handles)
            and not executed.excluded_target_handles,
            "Every resolved source path edge must participate in the sweep.",
            len(executed.target_handles),
            applied.get("path_edge_count"),
        ),
        _check(
            f"{planned.step_id}.source_intersection",
            _is_positive_number(applied.get("source_intersection_volume_mm3")),
            "The swept tool must intersect its source owner before boolean execution.",
            "positive",
            applied.get("source_intersection_volume_mm3"),
        ),
        _check(
            f"{planned.step_id}.volume_direction",
            _is_number(delta)
            and (float(delta) > 0.0 if mode == "add" else float(delta) < 0.0),
            "The local volume direction must match sweep add or cut mode.",
            "positive" if mode == "add" else "negative",
            delta,
        ),
    ]


def _extrude_profile_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    mode = planned.parameters.get("mode")
    delta = applied.get("operation_volume_delta_mm3")
    intersection = applied.get("tool_intersection_volume_mm3")
    intersection_ok = (
        mode == "separate"
        and _is_number(intersection)
        or (mode in {"add", "cut"} and _is_positive_number(intersection))
    )
    direction_ok = _is_number(delta) and (
        float(delta) < 0.0 if mode == "cut" else float(delta) > 0.0
    )
    return [
        *_catalog_checks(planned, executed),
        _check(
            f"{planned.step_id}.host_frame",
            applied.get("host_surface_type") is not None
            and applied.get("anchor_kind")
            in {"face_center", "uv_fraction", "explicit_point"},
            "Profile placement must record its host surface and bounded anchor.",
            "host surface plus bounded anchor",
            {
                "host_surface_type": applied.get("host_surface_type"),
                "anchor_kind": applied.get("anchor_kind"),
            },
        ),
        _check(
            f"{planned.step_id}.tool_intersection",
            intersection_ok,
            "Joined or cut profiles must establish deterministic host intersection.",
            "positive for add/cut; recorded for separate",
            intersection,
        ),
        _check(
            f"{planned.step_id}.volume_direction",
            direction_ok,
            "The local volume direction must match profile add, cut, or separate mode.",
            "negative" if mode == "cut" else "positive",
            delta,
        ),
    ]


def _is_number(value: object) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_positive_number(value: object) -> bool:
    return _is_number(value) and float(value) > 0.0


def _fillet_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
    *,
    step_index: int,
) -> list[DeterministicCheck]:
    """Require every resolved fillet target at the requested constant radius."""

    requested_radius = planned.parameters.get("radius_mm")
    applied_radius = executed.applied_parameters.get("radius_mm")
    radii_match = (
        isinstance(requested_radius, (int, float))
        and not isinstance(requested_radius, bool)
        and isinstance(applied_radius, (int, float))
        and not isinstance(applied_radius, bool)
        and math.isclose(
            float(requested_radius),
            float(applied_radius),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    )
    policy = planned.parameters.get("execution_policy")
    exact_policy = policy in {"exact", "exact_topology_complete"}
    direct = executed.applied_target_handles
    induced = executed.induced_resolved_target_handles
    target_set = set(executed.target_handles)
    target_partition_matches = (
        len(target_set) == len(executed.target_handles)
        and not set(direct).intersection(induced)
        and set(direct).union(induced) == target_set
        and not executed.excluded_target_handles
        and executed.applied_parameters.get("applied_edge_count")
        == len(executed.target_handles)
        and executed.applied_parameters.get("direct_applied_edge_count") == len(direct)
        and executed.applied_parameters.get("induced_resolved_edge_count")
        == len(induced)
        and executed.applied_parameters.get("excluded_edge_count") == 0
    )
    if policy != "exact_topology_complete":
        target_partition_matches = (
            target_partition_matches
            and direct == executed.target_handles
            and not induced
        )

    checkpoint = (
        Path(execution.output_step_path).parent
        / "checkpoints"
        / f"step_{step_index:02d}.step"
    )
    checkpoint_sha256 = file_sha256(checkpoint) if checkpoint.is_file() else None
    topology_postcondition_matches = policy != "exact_topology_complete" or (
        executed.applied_parameters.get("completion_postcondition")
        == "no_exterior_sharp_planar_edges"
        and executed.applied_parameters.get("topology_completion_verified") is True
        and executed.applied_parameters.get("remaining_eligible_edge_count") == 0
        and executed.postcondition_observation_sha256 is not None
        and executed.postcondition_observation_sha256 == checkpoint_sha256
        and executed.applied_parameters.get("postcondition_observation_sha256")
        == checkpoint_sha256
    )
    return [
        *_catalog_checks(planned, executed),
        _check(
            f"{planned.step_id}.constant_radius",
            radii_match,
            "Every target must receive the requested constant fillet radius.",
            requested_radius,
            applied_radius,
        ),
        _check(
            f"{planned.step_id}.all_resolved_targets_applied",
            target_partition_matches and executed.complete,
            "Every runtime-resolved edge must be directly or topology-indirectly resolved with zero exclusions.",
            list(executed.target_handles),
            {
                "direct": list(direct),
                "induced_resolved": list(induced),
                "excluded": list(executed.excluded_target_handles),
                "complete": executed.complete,
            },
        ),
        _check(
            f"{planned.step_id}.exact_policy_no_repair",
            not exact_policy or not executed.repair_applied,
            "An exact fillet policy must never publish a repaired radius.",
            False if exact_policy else "not required",
            executed.repair_applied,
        ),
        _check(
            f"{planned.step_id}.fresh_topology_postcondition",
            topology_postcondition_matches,
            "Topology-complete fillets require a zero-target postcondition from the fresh STEP checkpoint.",
            (
                "fresh checkpoint has zero exterior sharp planar-line edges"
                if policy == "exact_topology_complete"
                else "not required"
            ),
            {
                "checkpoint_sha256": checkpoint_sha256,
                "recorded_sha256": executed.postcondition_observation_sha256,
                "verified": executed.applied_parameters.get(
                    "topology_completion_verified"
                ),
                "remaining": executed.applied_parameters.get(
                    "remaining_eligible_edge_count"
                ),
            },
        ),
    ]


def _construct_and_attach_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    overlap = applied.get("attachment_overlap_volume_mm3")
    return [
        *_catalog_checks(planned, executed),
        _check(
            f"{planned.step_id}.host_overlap",
            isinstance(overlap, (int, float))
            and not isinstance(overlap, bool)
            and float(overlap) > 0.0,
            "An attached feature must establish positive material overlap with its host.",
            "positive",
            overlap,
        ),
        _check(
            f"{planned.step_id}.connected_host",
            applied.get("connected_host_solid") is True,
            "The new feature and host must become one connected solid.",
            True,
            applied.get("connected_host_solid"),
        ),
        _check(
            f"{planned.step_id}.opening_preserved",
            applied.get("ring_opening_preserved_geometrically") is True
            and applied.get("ring_opening_obstruction_volume_mm3") == 0.0,
            "The attached ring's inner opening must remain geometrically empty.",
            True,
            {
                "preserved": applied.get("ring_opening_preserved_geometrically"),
                "obstruction_mm3": applied.get("ring_opening_obstruction_volume_mm3"),
            },
        ),
        _check(
            f"{planned.step_id}.solid_count",
            execution.output_solids == execution.source_solids,
            "Fusing one attached feature must preserve the assembly solid count.",
            execution.source_solids,
            execution.output_solids,
        ),
        _check(
            f"{planned.step_id}.volume_direction",
            _operation_volume_delta(execution) > 0.0,
            "A constructed attachment must add material.",
            "positive",
            _operation_volume_delta(execution),
        ),
    ]


def _construct_feature_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    """Require request-relative grounding and an operation-level semantic result."""

    applied = executed.applied_parameters
    raw_contract = planned.parameters.get("feature_contract")
    contract = raw_contract if isinstance(raw_contract, dict) else {}
    feature_kind = contract.get("feature_kind")
    extent = contract.get("extent")
    expected_scope = (
        extent.get("affected_owner_scope") if isinstance(extent, dict) else None
    )
    affected_count = applied.get("affected_owner_count")
    alignment = applied.get("host_reference_view_alignment_cosine")
    placement = contract.get("placement")
    frame_policy = (
        placement.get("frame_policy") if isinstance(placement, dict) else "strict"
    )
    frame_rebound = applied.get("host_frame_rebound") is True
    declared_view = applied.get("declared_reference_view")
    resolved_view = applied.get("resolved_reference_view")
    authorized_rebind = not frame_rebound or (
        frame_policy == "host_normal"
        and isinstance(declared_view, str)
        and isinstance(resolved_view, str)
        and declared_view != resolved_view
    )
    additive = feature_kind in {"boss", "rib", "flange", "attached_ring"}
    delta = applied.get("operation_volume_delta_mm3")
    return [
        *_catalog_checks(planned, executed),
        _check(
            f"{planned.step_id}.visible_host_relation",
            _is_number(alignment) and float(alignment) >= 0.8,
            "The selected host must face the resolved request-relative frame.",
            ">= 0.8 cosine",
            alignment,
        ),
        _check(
            f"{planned.step_id}.authorized_frame_rebind",
            authorized_rebind,
            "A host-normal frame rebind must be explicitly enabled by policy.",
            True,
            {
                "frame_policy": frame_policy,
                "frame_rebound": frame_rebound,
                "declared_reference_view": declared_view,
                "resolved_reference_view": resolved_view,
            },
        ),
        _check(
            f"{planned.step_id}.bounded_profile_placement",
            applied.get("profile_footprint_inside_host") is True,
            "The resolved feature footprint must remain inside its bounded host face.",
            True,
            applied.get("profile_footprint_inside_host"),
        ),
        _check(
            f"{planned.step_id}.semantic_postcondition",
            applied.get("semantic_postcondition_passed") is True,
            "The constructed result must satisfy its request-level semantic predicate.",
            True,
            {
                "name": applied.get("semantic_postcondition"),
                "passed": applied.get("semantic_postcondition_passed"),
            },
        ),
        _check(
            f"{planned.step_id}.owner_scope",
            feature_kind == "attached_ring"
            or (
                expected_scope == applied.get("affected_owner_scope")
                and isinstance(affected_count, int)
                and not isinstance(affected_count, bool)
                and affected_count >= 1
                and (expected_scope != "host" or affected_count == 1)
            ),
            "Only assembly owners declared by the extent contract may change.",
            expected_scope or "selected ring host",
            {
                "scope": applied.get("affected_owner_scope"),
                "count": affected_count,
            },
        ),
        _check(
            f"{planned.step_id}.volume_direction",
            _is_number(delta)
            and (float(delta) > 0.0 if additive else float(delta) < 0.0),
            "Feature material direction must match additive or subtractive intent.",
            "positive" if additive else "negative",
            delta,
        ),
        _check(
            f"{planned.step_id}.solid_count",
            execution.output_solids == execution.source_solids,
            "A host-attached feature must preserve assembly solid count.",
            execution.source_solids,
            execution.output_solids,
        ),
    ]


def _remove_edge_finish_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    source_faces = applied.get("source_owner_face_count")
    output_faces = applied.get("output_owner_face_count")
    face_count_reduced = (
        isinstance(source_faces, int)
        and not isinstance(source_faces, bool)
        and isinstance(output_faces, int)
        and not isinstance(output_faces, bool)
        and output_faces < source_faces
    )
    transition_counts = applied.get("transition_class_counts")
    bridge_count = (
        transition_counts.get("planar_bridge")
        if isinstance(transition_counts, dict)
        else 0
    )
    topology_reconstruction_valid = face_count_reduced or (
        isinstance(bridge_count, int)
        and not isinstance(bridge_count, bool)
        and bridge_count > 0
        and applied.get("planar_bridge_planes_verified") == bridge_count
    )
    bridge_relations = applied.get("planar_bridge_relations")
    bridge_policy = applied.get("opposite_support_policy")
    declared_relations = applied.get("declared_reference_rail_relation_count")
    completion_mode = applied.get("source_completion_mode")
    completion_added_handles = applied.get("completion_added_face_handles")
    completion_added_count = applied.get("completion_added_face_count")
    relation_reconstruction_complete = (
        isinstance(bridge_count, int)
        and not isinstance(bridge_count, bool)
        and isinstance(bridge_relations, list)
        and len(bridge_relations) == bridge_count
        and (
            bridge_count == 0
            or (
                bridge_policy == "require_relation"
                and declared_relations == bridge_count
                and all(item == "reference_rail_plane" for item in bridge_relations)
            )
            or (
                bridge_policy == "chord"
                and declared_relations == 0
                and all(item == "chord" for item in bridge_relations)
            )
        )
    )
    completion_audit_consistent = (
        completion_mode == planned.parameters.get("source_completion_mode", "none")
        and isinstance(completion_added_handles, list)
        and isinstance(completion_added_count, int)
        and not isinstance(completion_added_count, bool)
        and completion_added_count == len(completion_added_handles)
        and all(
            isinstance(handle, str) and handle in executed.applied_target_handles
            for handle in completion_added_handles
        )
    )
    return [
        *_catalog_checks(planned, executed),
        _check(
            f"{planned.step_id}.healed_valid",
            applied.get("healed_valid") is True,
            "The inverse edge-finish operation must heal to a valid B-rep.",
            True,
            applied.get("healed_valid"),
        ),
        _check(
            f"{planned.step_id}.topology_reconstructed",
            topology_reconstruction_valid,
            (
                "Removing an edge finish must either reduce the face count or "
                "verify every classified planar bridge in the output."
            ),
            "face count reduced or every planar bridge verified",
            {
                "source_faces": source_faces,
                "output_faces": output_faces,
                "classified_bridges": bridge_count,
                "created_bridges": applied.get("planar_bridge_planes_created"),
                "verified_bridges": applied.get("planar_bridge_planes_verified"),
            },
        ),
        _check(
            f"{planned.step_id}.solid_count",
            execution.output_solids == execution.source_solids,
            "Defeaturing must preserve the assembly solid count.",
            execution.source_solids,
            execution.output_solids,
        ),
        _check(
            f"{planned.step_id}.opposite_support_relations",
            relation_reconstruction_complete,
            (
                "Every opposite-support finish must use its declared reference "
                "rail relation or an explicitly requested legacy chord policy."
            ),
            "one auditable reconstruction relation per planar bridge",
            {
                "policy": bridge_policy,
                "declared_relations": declared_relations,
                "classified_bridges": bridge_count,
                "applied_relations": bridge_relations,
            },
        ),
        _check(
            f"{planned.step_id}.support_planes_preserved",
            applied.get("support_planes_preserved") is True,
            "Every surviving planar support adjacent to the removed finish must remain.",
            True,
            applied.get("support_planes_preserved"),
        ),
        _check(
            f"{planned.step_id}.completion_audit",
            completion_audit_consistent,
            "Completion evidence must match the requested mode and cite only applied targets.",
            {
                "mode": planned.parameters.get("source_completion_mode", "none"),
                "added_count": "matches added handle list",
            },
            {
                "mode": completion_mode,
                "added_handles": completion_added_handles,
                "added_count": completion_added_count,
            },
        ),
    ]


def _copy_edge_finish_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    removed = applied.get("mirrored_reference_removal_volume_mm3")
    return [
        *_catalog_checks(planned, executed),
        _check(
            f"{planned.step_id}.reference_side_preserved",
            applied.get("reference_side_preserved") is True,
            "The declared reference side must remain unchanged.",
            True,
            applied.get("reference_side_preserved"),
        ),
        _check(
            f"{planned.step_id}.target_matches_mirrored_reference",
            applied.get("target_matches_mirrored_reference") is True,
            "The bounded target region must match the mirrored reference geometry.",
            True,
            applied.get("target_matches_mirrored_reference"),
        ),
        _check(
            f"{planned.step_id}.material_removed",
            isinstance(removed, (int, float))
            and not isinstance(removed, bool)
            and float(removed) > 0.0,
            "Copying a fillet or chamfer family must remove positive material.",
            "positive",
            removed,
        ),
        _check(
            f"{planned.step_id}.solid_count",
            execution.output_solids == execution.source_solids,
            "Copying an edge finish must preserve the assembly solid count.",
            execution.source_solids,
            execution.output_solids,
        ),
    ]


def _level_region_to_reference_checks(
    planned: EditStep,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    """Gate level edits on their current relation and bounded material delta."""

    applied = executed.applied_parameters
    expected_plane = planned.parameters.get("reference_plane")
    observed_plane = applied.get("reference_plane")
    expected_normalized_plane = _normalized_plane(expected_plane)
    observed_normalized_plane = _normalized_plane(observed_plane)
    planes_match = (
        expected_normalized_plane is not None
        and observed_normalized_plane is not None
        and all(
            math.isclose(left, right, rel_tol=0.0, abs_tol=1e-9)
            for left, right in zip(
                expected_normalized_plane[0],
                observed_normalized_plane[0],
                strict=True,
            )
        )
        and math.isclose(
            expected_normalized_plane[1],
            observed_normalized_plane[1],
            rel_tol=0.0,
            abs_tol=1e-6,
        )
    )
    count = applied.get("current_reference_face_count")
    mismatch = applied.get("locality_mismatch_volume_mm3")
    tolerance = applied.get("locality_tolerance_mm3")
    locality_evidence_is_numeric = (
        isinstance(mismatch, (int, float))
        and not isinstance(mismatch, bool)
        and isinstance(tolerance, (int, float))
        and not isinstance(tolerance, bool)
    )
    return [
        _check(
            f"{planned.step_id}.reference_plane",
            planes_match,
            "The execution reference plane must match the compiled plane geometrically.",
            expected_plane,
            observed_plane,
        ),
        _check(
            f"{planned.step_id}.current_reference_face",
            applied.get("current_reference_face_verified") is True
            and isinstance(count, int)
            and not isinstance(count, bool)
            and count > 0,
            "A coincident current reference face must exist on the target owner.",
            "at least one coincident owner face",
            count,
        ),
        _check(
            f"{planned.step_id}.reference_region_anchor",
            applied.get("reference_region_anchored") is True,
            (
                "A face-derived reference must still contain its immutable source "
                "witness point after topology reobservation."
            ),
            True,
            applied.get("reference_region_anchored"),
        ),
        _check(
            f"{planned.step_id}.same_owner_reference",
            applied.get("same_owner_reference") is True,
            "The current reference face must belong to the target owner solid.",
            True,
            applied.get("same_owner_reference"),
        ),
        _check(
            f"{planned.step_id}.reference_plane_created",
            applied.get("reference_plane_created") is True
            and applied.get("target_footprint_reaches_reference") is True
            and applied.get("old_target_region_absent") is True,
            (
                "The changed target footprint must reach the reference plane and "
                "leave no local face on its old plane."
            ),
            True,
            {
                "reference_plane_created": applied.get("reference_plane_created"),
                "target_footprint_reaches_reference": applied.get(
                    "target_footprint_reaches_reference"
                ),
                "old_target_region_absent": applied.get("old_target_region_absent"),
            },
        ),
        _check(
            f"{planned.step_id}.locality_bounded",
            applied.get("locality_bounded") is True
            and locality_evidence_is_numeric
            and float(mismatch) <= float(tolerance),
            "Material change must remain inside the swept target region.",
            "zero outside swept region within tolerance",
            {
                "mismatch_volume_mm3": mismatch,
                "tolerance_mm3": tolerance,
            },
        ),
        _check(
            f"{planned.step_id}.connected_host",
            applied.get("connected_host_solid") is True
            and execution.output_solids == execution.source_solids,
            "Levelling must preserve one connected host and assembly solid count.",
            execution.source_solids,
            execution.output_solids,
        ),
        _check(
            f"{planned.step_id}.openings_preserved",
            applied.get("openings_preserved_by_face_sweep") is True,
            "Inner wires in the selected face sweep must remain empty.",
            True,
            applied.get("openings_preserved_by_face_sweep"),
        ),
        _check(
            f"{planned.step_id}.non_host_collision",
            applied.get("non_host_collision_free") is True,
            "Added levelling material must not intersect another assembly solid.",
            True,
            {
                "collision_free": applied.get("non_host_collision_free"),
                "overlap_volume_mm3": applied.get("non_host_collision_volume_mm3"),
            },
        ),
    ]


def _normalized_plane(value: object) -> tuple[tuple[float, float, float], float] | None:
    """Normalize a JSON plane for physical rather than representational comparison."""

    if not isinstance(value, dict):
        return None
    normal = value.get("normal_xyz")
    offset = value.get("offset_mm")
    if (
        not isinstance(normal, (list, tuple))
        or len(normal) != 3
        or isinstance(offset, bool)
        or not isinstance(offset, (int, float))
        or any(
            isinstance(component, bool) or not isinstance(component, (int, float))
            for component in normal
        )
    ):
        return None
    raw_x, raw_y, raw_z = normal
    components: tuple[float, float, float] = (
        float(cast(float | int, raw_x)),
        float(cast(float | int, raw_y)),
        float(cast(float | int, raw_z)),
    )
    length = math.sqrt(sum(component * component for component in components))
    if not math.isfinite(length) or length <= 1e-12 or not math.isfinite(offset):
        return None
    unit: tuple[float, float, float] = (
        components[0] / length,
        components[1] / length,
        components[2] / length,
    )
    plane_offset = float(offset) / length
    for component in unit:
        if abs(component) <= 1e-12:
            continue
        if component < 0.0:
            unit = (-unit[0], -unit[1], -unit[2])
            plane_offset *= -1.0
        break
    return (unit, plane_offset)


def _pattern_checks(
    step_id: str,
    requested: dict,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    grid = requested.get("grid_shape")
    expected_holes = (
        int(grid[0]) * int(grid[1])
        if isinstance(grid, list) and len(grid) == 2
        else None
    )
    return [
        _value_check(step_id, "radius_mm", requested, applied),
        _value_check(step_id, "grid_shape", requested, applied),
        _check(
            f"{step_id}.holes_per_target",
            expected_holes is not None
            and applied.get("holes_per_target") == expected_holes,
            "The deterministic hole count per target must match the selected grid.",
            expected_holes,
            applied.get("holes_per_target"),
        ),
        _check(
            f"{step_id}.solid_count",
            execution.output_solids == execution.source_solids,
            "A subtractive platform pattern must preserve the source solid count.",
            execution.source_solids,
            execution.output_solids,
        ),
        _check(
            f"{step_id}.volume_direction",
            _operation_volume_delta(execution) < 0.0,
            "A through-hole pattern must remove material.",
            "negative",
            _operation_volume_delta(execution),
        ),
    ]


def _box_add_checks(
    step_id: str,
    requested: dict,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    return [
        _value_check(step_id, "explicit_depth_reduction_mm", requested, applied),
        _value_check(step_id, "preserve_parallel_gap_mm", requested, applied),
        _check(
            f"{step_id}.solid_count",
            execution.output_solids == execution.source_solids,
            "A joined slot fill must preserve one connected source solid.",
            execution.source_solids,
            execution.output_solids,
        ),
        _check(
            f"{step_id}.volume_direction",
            _operation_volume_delta(execution) > 0.0,
            "A slot-depth fill must add material.",
            "positive",
            _operation_volume_delta(execution),
        ),
    ]


def _cover_checks(
    step_id: str,
    requested: dict,
    target_count: int,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    covers = applied.get("covers")
    cover_count = len(covers) if isinstance(covers, list) else 0
    overlaps = (
        [item.get("overlap_volume_mm3") for item in covers if isinstance(item, dict)]
        if isinstance(covers, list)
        else []
    )
    return [
        _value_check(step_id, "thickness_mm", requested, applied),
        _check(
            f"{step_id}.cover_count",
            cover_count == target_count,
            "One deterministic cover must be created for each compiled target face.",
            target_count,
            cover_count,
        ),
        _check(
            f"{step_id}.solid_count",
            execution.output_solids == execution.source_solids + target_count,
            "Separate covers must increase solid count by the number of covers.",
            execution.source_solids + target_count,
            execution.output_solids,
        ),
        _check(
            f"{step_id}.source_overlap",
            bool(overlaps) and all(value == 0.0 for value in overlaps),
            "Separate covers must not overlap the source geometry.",
            [0.0] * target_count,
            overlaps,
        ),
    ]


def _face_extension_checks(
    step_id: str,
    requested: dict,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    requested_distance = requested.get("extension_mm")
    observed_extent = applied.get("axis_extent_delta_mm")
    extent_matches = (
        isinstance(requested_distance, (int, float))
        and not isinstance(requested_distance, bool)
        and isinstance(observed_extent, (int, float))
        and not isinstance(observed_extent, bool)
        and math.isclose(
            float(requested_distance),
            float(observed_extent),
            rel_tol=0.0,
            abs_tol=1e-5,
        )
    )
    return [
        _value_check(step_id, "extension_mm", requested, applied),
        _value_check(step_id, "direction_xyz", requested, applied),
        _check(
            f"{step_id}.axis_extent_delta_mm",
            extent_matches,
            "Axial extent must increase by the explicit extension distance.",
            requested_distance,
            observed_extent,
        ),
        _check(
            f"{step_id}.solid_count",
            execution.output_solids == execution.source_solids,
            "A joined lever extension must preserve assembly solid count.",
            execution.source_solids,
            execution.output_solids,
        ),
        _check(
            f"{step_id}.volume_direction",
            _operation_volume_delta(execution) > 0.0,
            "A lever extension must add material.",
            "positive",
            _operation_volume_delta(execution),
        ),
    ]


def _copy_checks(
    step_id: str,
    requested: dict,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    applied = executed.applied_parameters
    copy_volumes = applied.get("copy_volumes_mm3")
    source_volume = applied.get("source_solid_volume_mm3")
    volumes_match = (
        isinstance(source_volume, (int, float))
        and not isinstance(source_volume, bool)
        and isinstance(copy_volumes, list)
        and len(copy_volumes) == 2
        and all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isclose(
                float(value),
                float(source_volume),
                rel_tol=0.0,
                abs_tol=1e-5,
            )
            for value in copy_volumes
        )
    )
    expected_volume_delta = (
        2.0 * float(source_volume)
        if isinstance(source_volume, (int, float))
        and not isinstance(source_volume, bool)
        else None
    )
    volume_delta_matches = expected_volume_delta is not None and math.isclose(
        _operation_volume_delta(execution),
        expected_volume_delta,
        rel_tol=0.0,
        abs_tol=1e-4,
    )
    return [
        _value_check(step_id, "copy_count", requested, applied),
        _value_check(step_id, "spacing_mm", requested, applied),
        _value_check(step_id, "translations_xyz_mm", requested, applied),
        _check(
            f"{step_id}.solid_count",
            execution.output_solids == execution.source_solids + 2,
            "Two separate button copies must add exactly two solids.",
            execution.source_solids + 2,
            execution.output_solids,
        ),
        _check(
            f"{step_id}.copy_geometry",
            volumes_match,
            "Each copied button must preserve source-button volume.",
            [source_volume, source_volume],
            copy_volumes,
        ),
        _check(
            f"{step_id}.copy_pair_overlap",
            applied.get("copy_pair_overlap_mm3") == 0.0,
            "The two new button copies must not overlap each other.",
            0.0,
            applied.get("copy_pair_overlap_mm3"),
        ),
        _check(
            f"{step_id}.volume_delta",
            volume_delta_matches,
            "Assembly volume sum must increase by two exact button copies.",
            expected_volume_delta,
            _operation_volume_delta(execution),
        ),
    ]


def _pin_checks(
    step_id: str,
    executed: CapabilityEvidence,
    execution: ExecutionResult,
) -> list[DeterministicCheck]:
    return [
        _check(
            f"{step_id}.solid_count",
            execution.output_solids == execution.source_solids + 1,
            "A separate bearing pin must add exactly one solid.",
            execution.source_solids + 1,
            execution.output_solids,
        ),
        _check(
            f"{step_id}.source_overlap",
            executed.applied_parameters.get("overlap_volume_mm3") == 0.0,
            "A rotating clearance pin must not overlap the source geometry.",
            0.0,
            executed.applied_parameters.get("overlap_volume_mm3"),
        ),
    ]


def _value_check(
    step_id: str,
    name: str,
    requested: dict,
    applied: dict,
) -> DeterministicCheck:
    expected = requested.get(name)
    observed = applied.get(name)
    return _check(
        f"{step_id}.{name}",
        expected == observed,
        f"Applied {name} must exactly match the compiled value.",
        expected,
        observed,
    )


def _check(
    code: str,
    passed: bool,
    message: str,
    expected,
    observed,
) -> DeterministicCheck:
    return DeterministicCheck(
        code=code,
        passed=passed,
        message=message,
        expected=expected,
        observed=observed,
    )


def _operation_volume_delta(execution: ExecutionResult) -> float:
    value = execution.pre_export_volume_delta_mm3
    return execution.volume_delta_mm3 if value is None else value
