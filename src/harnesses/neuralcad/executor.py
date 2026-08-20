"""Narrow typed CAD execution hidden behind :class:`Harness`."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cylinder  # ty: ignore[unresolved-import]
from OCP.TopAbs import TopAbs_REVERSED  # ty: ignore[unresolved-import]

from src.utils.mesh_export import export_stl as export_candidate_stl

from .capabilities import capability_for
from .capabilities.runtime import (
    CatalogExecutionError,
    ExecutionRefusal,
    execute_catalog_operation,
    execute_generic_boolean_add,
    execute_generic_copy,
    execute_generic_pattern,
)
from .edge_semantics import resolve_line_edge_semantics
from .models import (
    EditPlan,
    EditStep,
    EditTask,
    ExecutionResult,
    CapabilityEvidence,
    JsonValue,
    KernelAttempt,
    Operation,
    SceneSnapshot,
    TargetResolution,
    Vector3,
)
from .observer import _shape_records, inspect_step
from .selection import SelectorResolutionError, resolve_selector
from .target_rebinding import (
    SolidLineage,
    rebind_target_handles,
    solid_succession,
)
from .trace import file_sha256

_FILLET_REPAIR_FACTORS = (1.0, 0.99999, 0.9999, 0.999, 0.99)

#: Hard cap on how far a bounded retry may move an *explicitly requested* fillet
#: radius under an exact execution policy.  The project rule this encodes was
#: written after a 0.2 mm request shipped as 0.05 mm — a 75 % cut.  At 0.1 %
#: that same request can only ever become 0.1998 mm, and the request-10 blade
#: edge needs 0.001 % (6.35 mm -> 6.3499365 mm).  The band is a cap, not a
#: search range: the ladder below is fixed and finite, and exhausting it refuses.
_EXACT_FILLET_RELATIVE_BAND = 1.0e-3

#: Radii tried under an exact policy, as fractions of the requested value and
#: ordered by increasing deviation, so the first accepted rung is always the
#: closest feasible value to the request.  A ladder rather than a single retry
#: because kernel feasibility is not monotone in the radius near a degenerate
#: blend.  Measured on request 10's 381 mm blade edge, where 6.35 mm equals the
#: adjacent wall height: the exact value raises ``StdFail_NotDone``; relative
#: offsets of 1e-9 and 1e-8 build but return shapes that fail ``isValid``; 1e-7
#: raises ``StdFail_NotDone`` again; 1e-6 builds but is still invalid; and 1e-5
#: is the first offset that both builds and validates.  One decade per rung
#: therefore spans the whole non-monotone region in four retries.  Every rung
#: stays inside :data:`_EXACT_FILLET_RELATIVE_BAND`, which
#: :func:`_bounded_exact_radii` enforces rather than assumes.
_EXACT_FILLET_REPAIR_FACTORS = (
    1.0,
    1.0 - 1.0e-6,
    1.0 - 1.0e-5,
    1.0 - 1.0e-4,
    1.0 - _EXACT_FILLET_RELATIVE_BAND,
)

#: Execution policies that treat the stated radius as a contract term.
_EXACT_FILLET_POLICIES = frozenset(
    {"exact", "record_partial", "exact_topology_complete"}
)


class ExecutionError(RuntimeError):
    """Controlled failure at the typed geometry boundary."""

    def __init__(
        self,
        message: str,
        *,
        kernel_attempts: Sequence[KernelAttempt] = (),
    ) -> None:
        self.kernel_attempts = tuple(kernel_attempts)
        super().__init__(message)


def execute_plan(
    task: EditTask,
    snapshot: SceneSnapshot,
    plan: EditPlan,
    output_dir: Path,
) -> ExecutionResult:
    """Execute a typed plan transactionally, re-resolving every later selector."""

    output_dir.mkdir(parents=True, exist_ok=True)
    source_root = _import_root(task.step_path)
    source_solids = list(source_root.Solids())
    source_volume = sum(float(solid.Volume()) for solid in source_solids)
    source_signature = _geometry_signature(source_root)
    current_root = source_root
    current_snapshot = snapshot
    step_outputs: dict[str, tuple[str, ...]] = {}
    lineage = SolidLineage.identity(snapshot)
    previous_step_id: str | None = None
    step_results: list[CapabilityEvidence] = []
    unmet_requirements: list[str] = []
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for index, planned_step in enumerate(plan.steps, start=1):
        try:
            advance = _advance_one_step(
                task=task,
                snapshot=snapshot,
                current_snapshot=current_snapshot,
                current_root=current_root,
                planned_step=planned_step,
                index=index,
                step_outputs=step_outputs,
                previous_step_id=previous_step_id,
                checkpoint_dir=checkpoint_dir,
                output_dir=output_dir,
                lineage=lineage,
            )
        except Exception as exc:  # noqa: BLE001 - a later-step fault is evidence
            if index == 1:
                raise
            advance = _refusal_from_exception(planned_step, index, exc)

        if isinstance(advance, ExecutionRefusal):
            _write_refusal_evidence(output_dir, index, advance)
            if index == 1:
                raise ExecutionError(
                    advance.describe(),
                    kernel_attempts=advance.kernel_attempts,
                )
            unmet_requirements.extend(
                _partial_checkpoint_notes(plan, index, advance, step_results)
            )
            break

        current_root = advance.root
        current_snapshot = advance.snapshot
        lineage = advance.lineage
        step_outputs[advance.step.step_id] = advance.created_solid_handles
        previous_step_id = advance.step.step_id
        step_results.append(advance.evidence)
        if not advance.evidence.complete:
            unmet_requirements.extend(advance.evidence.unmet_requirements)
            remaining = len(plan.steps) - index
            if remaining:
                unmet_requirements.append(
                    "Skipped "
                    f"{remaining} later steps after partial step "
                    f"{advance.step.step_id!r}."
                )
            break

    if not step_results:
        raise ExecutionError("Typed execution produced no step results.")
    if _geometry_signature(current_root) == source_signature:
        raise ExecutionError("Typed plan produced an overall geometric no-op.")

    complete = len(step_results) == len(plan.steps) and all(
        result.complete for result in step_results
    )
    suffix = "" if complete else ".partial"
    pending_path = output_dir / f"candidate{suffix}.pending.step"
    final_step_path = output_dir / f"candidate{suffix}.step"
    final_stl_path = output_dir / f"candidate{suffix}.stl"
    pre_export_volume = sum(float(solid.Volume()) for solid in current_root.Solids())
    cq.exporters.export(current_root, str(pending_path))

    fresh = _import_root(pending_path)
    output_solids = list(fresh.Solids())
    if not fresh.isValid():
        raise ExecutionError("Fresh final STEP re-import is not a valid B-rep.")
    if len(output_solids) != len(current_root.Solids()):
        raise ExecutionError(
            f"Expected {len(current_root.Solids())} final solids, got "
            f"{len(output_solids)}."
        )

    output_volume = sum(float(solid.Volume()) for solid in output_solids)
    pre_export_volume_delta = pre_export_volume - source_volume
    roundtrip_volume_drift = output_volume - pre_export_volume
    pending_path.replace(final_step_path)
    export_candidate_stl(fresh, final_stl_path)
    return ExecutionResult(
        output_step_path=str(final_step_path.resolve()),
        output_step_sha256=file_sha256(final_step_path),
        output_stl_path=str(final_stl_path.resolve()),
        output_stl_sha256=file_sha256(final_stl_path),
        valid=True,
        source_solids=len(source_solids),
        output_solids=len(output_solids),
        source_volume_mm3=round(source_volume, 6),
        pre_export_volume_mm3=round(pre_export_volume, 6),
        pre_export_volume_delta_mm3=round(pre_export_volume_delta, 6),
        output_volume_mm3=round(output_volume, 6),
        volume_delta_mm3=round(output_volume - source_volume, 6),
        roundtrip_volume_drift_mm3=round(roundtrip_volume_drift, 6),
        steps=tuple(step_results),
        complete=complete,
        unmet_requirements=tuple(unmet_requirements),
    )


@dataclass(frozen=True)
class _StepAdvance:
    """One committed step: its rebound form, fresh geometry, and evidence."""

    step: EditStep
    root: cq.Shape
    snapshot: SceneSnapshot
    evidence: CapabilityEvidence
    created_solid_handles: tuple[str, ...]
    lineage: SolidLineage


def _advance_one_step(
    *,
    task: EditTask,
    snapshot: SceneSnapshot,
    current_snapshot: SceneSnapshot,
    current_root: cq.Shape,
    planned_step: EditStep,
    index: int,
    step_outputs: dict[str, tuple[str, ...]],
    previous_step_id: str | None,
    checkpoint_dir: Path,
    output_dir: Path,
    lineage: SolidLineage,
) -> _StepAdvance | ExecutionRefusal:
    """Execute, export, re-import, and re-observe exactly one planned step."""

    step, target_resolution = _rebind_step(
        task,
        snapshot,
        current_snapshot,
        planned_step,
        lineage,
    )
    step = _bind_step_output_reference(
        step,
        step_outputs,
        previous_step_id=previous_step_id,
    )
    before_root = current_root
    before_snapshot = current_snapshot
    before_signature = _geometry_signature(current_root)
    outcome = _execute_one(current_root, step, task, output_dir)
    if isinstance(outcome, ExecutionRefusal):
        return outcome
    candidate, step_result, expected_solids = outcome
    if not candidate.isValid():
        raise ExecutionError(
            f"Step {step.step_id!r} produced invalid in-memory geometry."
        )
    if _geometry_signature(candidate) == before_signature:
        raise ExecutionError(f"Step {step.step_id!r} produced a geometric no-op.")

    pending_checkpoint = checkpoint_dir / f"step_{index:02d}.pending.step"
    checkpoint = checkpoint_dir / f"step_{index:02d}.step"
    cq.exporters.export(candidate, str(pending_checkpoint))
    fresh_step = _import_root(pending_checkpoint)
    fresh_solids = list(fresh_step.Solids())
    if not fresh_step.isValid():
        raise ExecutionError(f"Step {step.step_id!r} failed fresh STEP validity.")
    if len(fresh_solids) != expected_solids:
        raise ExecutionError(
            f"Step {step.step_id!r} expected {expected_solids} solids, "
            f"got {len(fresh_solids)} after STEP re-import."
        )
    pending_checkpoint.replace(checkpoint)
    fresh_snapshot = inspect_step(
        EditTask(
            request_id=f"{task.request_id}:step-{index:02d}",
            instruction=task.instruction,
            step_path=checkpoint,
            metadata=task.metadata,
        )
    )
    step_result = _finalize_topology_complete_fillet(
        step,
        step_result,
        before_root=before_root,
        fresh_root=fresh_step,
        observation_sha256=fresh_snapshot.source_sha256,
    )
    step_result = step_result.model_copy(
        update={
            "obligation_ids": step.obligation_ids,
            "target_resolution": target_resolution,
        }
    )
    return _StepAdvance(
        step=step,
        root=fresh_step,
        snapshot=fresh_snapshot,
        evidence=step_result,
        created_solid_handles=_new_solid_handles(before_snapshot, fresh_snapshot),
        lineage=lineage.advance(before_snapshot, fresh_snapshot),
    )


def _refusal_from_exception(
    planned_step: EditStep,
    index: int,
    exc: BaseException,
) -> ExecutionRefusal:
    """Convert a later-step fault into evidence that keeps the prior checkpoint."""

    kernel_attempts = exc.kernel_attempts if isinstance(exc, ExecutionError) else ()
    return ExecutionRefusal(
        code=(
            "step_execution_failed"
            if isinstance(exc, ExecutionError)
            else "step_kernel_exception"
        ),
        message=f"{type(exc).__name__}: {exc}",
        measurements={
            "step_id": planned_step.step_id,
            "operation": planned_step.operation.value,
            "step_index": index,
            "exception_type": type(exc).__name__,
            "obligation_ids": list(planned_step.obligation_ids),
        },
        kernel_attempts=kernel_attempts,
    )


def _partial_checkpoint_notes(
    plan: EditPlan,
    index: int,
    refusal: ExecutionRefusal,
    committed: Sequence[CapabilityEvidence],
) -> list[str]:
    """State what the retained step ``index - 1`` checkpoint does and does not cover."""

    planned_step = plan.steps[index - 1]
    claimed_by_obligation: dict[str, set[str]] = {
        obligation.obligation_id: set() for obligation in plan.obligations
    }
    for step in plan.steps:
        for obligation_id in step.obligation_ids:
            claimed_by_obligation.setdefault(obligation_id, set()).add(step.step_id)
    completed_step_ids = {
        evidence.step_id for evidence in committed if evidence.complete
    }
    covered = sorted(
        obligation_id
        for obligation_id, step_ids in claimed_by_obligation.items()
        if step_ids and step_ids <= completed_step_ids
    )
    uncovered = sorted(set(claimed_by_obligation) - set(covered))
    return [
        f"Step {planned_step.step_id!r} (index {index}) refused: {refusal.describe()}",
        f"Retained the step {index - 1:02d} checkpoint as a PARTIAL candidate "
        f"covering {len(committed)} of {len(plan.steps)} planned steps.",
        f"Checkpoint covers obligations: {', '.join(covered) if covered else 'none'}.",
        "Checkpoint does not cover obligations: "
        f"{', '.join(uncovered) if uncovered else 'none'}.",
        f"Did not execute {len(plan.steps) - index + 1} of {len(plan.steps)} "
        f"planned steps after the refusal at step {planned_step.step_id!r}.",
    ]


def _write_refusal_evidence(
    output_dir: Path,
    index: int,
    refusal: ExecutionRefusal,
) -> None:
    """Persist one refusal so no measured stop disappears from the trace."""

    path = output_dir / f"step_{index:02d}.refusal.json"
    path.write_text(
        json.dumps(refusal.as_json(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


#: The ``pattern_kind`` vocabulary the typed macro executor implements; every
#: other advertised kind is dispatched to :func:`execute_generic_pattern`.
TYPED_PATTERN_KINDS: tuple[str, ...] = ("through_hole_grid",)


def _execute_one(
    root: cq.Shape,
    step: EditStep,
    task: EditTask,
    output_dir: Path,
) -> tuple[cq.Shape, CapabilityEvidence, int] | ExecutionRefusal:
    """Dispatch one rebound step through legacy macros or the operation catalog.

    A hand that cannot proceed returns an :class:`ExecutionRefusal` carrying its
    measured evidence; only contract violations still raise.
    """

    source_solids = list(root.Solids())
    mode = capability_for(step.operation).execution_mode
    if mode == "fillet":
        fillet = _execute_fillet(root, step)
        if isinstance(fillet, ExecutionRefusal):
            return fillet
        candidate, step_result = fillet
        expected_solids = len(source_solids)
    elif mode == "coaxial_pin":
        candidate, step_result = _execute_coaxial_pin(root, step)
        expected_solids = len(source_solids) + 1
    elif mode == "pattern":
        if step.parameters.get("pattern_kind") in TYPED_PATTERN_KINDS:
            candidate, step_result = _execute_pattern(root, step)
            expected_solids = len(source_solids)
        else:
            result = execute_generic_pattern(root, step)
            return result.candidate, result.step_result, result.expected_solids
    elif mode == "boolean_add":
        if isinstance(step.parameters.get("tool"), dict) or isinstance(
            step.parameters.get("tool_solid_handles"), list
        ):
            result = execute_generic_boolean_add(root, step)
            return result.candidate, result.step_result, result.expected_solids
        candidate, step_result, expected_solids = _execute_boolean_add(root, step)
    elif mode == "copy":
        if step.parameters.get("copy_kind") == "symmetric_button_pair":
            candidate, step_result, expected_solids = _execute_copy(root, step)
        else:
            result = execute_generic_copy(root, step)
            return result.candidate, result.step_result, result.expected_solids
    elif mode == "catalog":
        try:
            catalog = execute_catalog_operation(root, step, task, output_dir)
        except CatalogExecutionError as exc:
            raise ExecutionError(str(exc)) from exc
        if isinstance(catalog, ExecutionRefusal):
            return catalog
        return catalog.candidate, catalog.step_result, catalog.expected_solids
    else:
        raise ExecutionError(
            f"Typed execution does not support {step.operation.value!r}."
        )
    return candidate, step_result, expected_solids


def _rebind_step(
    task: EditTask,
    source_snapshot: SceneSnapshot,
    current_snapshot: SceneSnapshot,
    step: EditStep,
    lineage: SolidLineage,
) -> tuple[EditStep, TargetResolution]:
    """Point one planned step at the geometry the previous steps actually left.

    Three named routes, tried in order and recorded on the step's evidence.
    ``exact`` proves the planned topology survived unchanged.  ``lineage`` proves
    the planned solid was itself edited earlier and follows it to its measured
    successor.  ``selector`` re-runs the query, and is the only route whose
    answer is not anchored to the handle the planner wrote: a source ref is an
    ordinal over the *current* inventory, so it can name a different solid than
    it named at plan time once an edit has reordered that inventory.
    """

    if step.target_selector is None:
        return step, TargetResolution.EXACT
    deferred_relation = step.operation == Operation.REMOVE_EDGE_FINISH
    persistent = (
        ()
        if deferred_relation
        else rebind_target_handles(
            source_snapshot,
            current_snapshot,
            step.target_handles,
        )
    )
    if persistent:
        return (
            step.model_copy(update={"target_handles": persistent}),
            TargetResolution.EXACT,
        )
    carried = (
        ()
        if deferred_relation
        else lineage.resolve(step.target_handles, current_snapshot)
    )
    if carried:
        return (
            step.model_copy(update={"target_handles": carried}),
            TargetResolution.LINEAGE,
        )
    try:
        resolution = resolve_selector(
            task,
            current_snapshot,
            step.target_selector,
            step.operation,
        )
    except SelectorResolutionError as exc:
        raise ExecutionError(
            f"Runtime selector failed for step {step.step_id!r}: {exc}"
        ) from exc
    return (
        step.model_copy(update={"target_handles": resolution.handles}),
        TargetResolution.SELECTOR,
    )


def _bind_step_output_reference(
    step: EditStep,
    outputs: dict[str, tuple[str, ...]],
    *,
    previous_step_id: str | None,
) -> EditStep:
    raw = step.parameters.get("tool_solids_from_step_id")
    if raw is None:
        return step
    if not isinstance(raw, str) or not raw:
        raise ExecutionError("tool_solids_from_step_id must be a non-empty string.")
    if raw != previous_step_id:
        raise ExecutionError(
            "Step-output tools currently require the immediately preceding step."
        )
    handles = outputs.get(raw, ())
    if not handles:
        raise ExecutionError(f"Step {raw!r} produced no new solid outputs.")
    parameters = dict(step.parameters)
    parameters["tool_solid_handles"] = list(handles)
    return step.model_copy(update={"parameters": parameters})


def _new_solid_handles(
    before: SceneSnapshot,
    after: SceneSnapshot,
) -> tuple[str, ...]:
    return solid_succession(before, after).produced


def _geometry_signature(root: cq.Shape) -> str:
    payload = [record for _, record, _ in _shape_records("solid", list(root.Solids()))]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _bounded_exact_radii(requested_radius_mm: float) -> tuple[float, ...]:
    """Return the exact-policy radius ladder, hard-capped at the relative band.

    The ladder starts at the requested value and never leaves
    ``[requested*(1-band), requested]``: it can neither exceed the request nor
    seek downwards for any radius that happens to build.  A caller therefore
    cannot turn 0.2 mm into 0.05 mm through this path, whatever the kernel says.
    The cap is checked here rather than assumed, so editing the factor tuple
    outside the band fails loudly instead of silently widening the licence.
    """

    if not math.isfinite(requested_radius_mm) or requested_radius_mm <= 0.0:
        raise ExecutionError(
            f"Fillet radius_mm must be a positive number, got {requested_radius_mm!r}."
        )
    floor_mm = requested_radius_mm * (1.0 - _EXACT_FILLET_RELATIVE_BAND)
    radii = tuple(
        requested_radius_mm * factor for factor in _EXACT_FILLET_REPAIR_FACTORS
    )
    if any(radius > requested_radius_mm or radius < floor_mm for radius in radii):
        raise ExecutionError(
            "Bounded exact fillet radii must stay within "
            f"{_EXACT_FILLET_RELATIVE_BAND:.4%} of the requested "
            f"{requested_radius_mm} mm, i.e. inside "
            f"[{floor_mm}, {requested_radius_mm}] mm."
        )
    return radii


def _execute_fillet(
    root: cq.Shape,
    step: EditStep,
) -> tuple[cq.Shape, CapabilityEvidence] | ExecutionRefusal:
    """Fillet one owner solid, or refuse with every kernel attempt as evidence.

    An explicitly requested radius is never *silently* reduced.  Under an exact
    policy the request is tried first and then, only if the kernel refuses it,
    a fixed ladder of values inside
    :data:`_EXACT_FILLET_RELATIVE_BAND` of the request (see
    :func:`_bounded_exact_radii`).  Every value attempted is kept in the
    :class:`~.models.KernelAttempt` evidence, the value actually applied is
    published separately from the requested one as ``applied_radius_mm``, and
    any deviation at all sets ``repair_applied``.  When the whole ladder and any
    compatible subset fail, the requested value is reported unchanged inside an
    :class:`ExecutionRefusal` instead of terminating the run; the band is never
    widened in response to a failure.
    """

    requested_radius = _positive_float(step.parameters, "radius_mm")
    execution_policy = step.parameters.get("execution_policy", "fail")
    if execution_policy not in {
        "fail",
        "exact",
        "record_partial",
        "exact_topology_complete",
    }:
        raise ExecutionError(
            f"Unsupported fillet execution_policy {execution_policy!r}."
        )
    if (
        execution_policy == "exact_topology_complete"
        and step.parameters.get("completion_postcondition")
        != "no_exterior_sharp_planar_edges"
    ):
        raise ExecutionError(
            "exact_topology_complete requires completion_postcondition="
            "'no_exterior_sharp_planar_edges'."
        )
    edge_by_handle = {
        handle: shape for handle, _, shape in _shape_records("edge", list(root.Edges()))
    }
    try:
        targets = [edge_by_handle[handle] for handle in step.target_handles]
    except KeyError as exc:
        raise ExecutionError(
            f"Unknown edge handle during execution: {exc.args[0]}"
        ) from exc

    source_solids = list(root.Solids())
    owner_indices = {
        index
        for index, solid in enumerate(source_solids)
        if any(_contains_subshape(solid, target) for target in targets)
    }
    if len(owner_indices) != 1:
        raise ExecutionError(
            "All v1 fillet targets must belong to exactly one source solid."
        )
    owner_index = owner_indices.pop()
    owner = source_solids[owner_index]
    if not all(_contains_subshape(owner, target) for target in targets):
        raise ExecutionError("Selected fillet edges do not share one owner solid.")

    attempts: list[KernelAttempt] = []
    edited: cq.Shape | None = None
    applied_radius: float | None = None
    exact_policy = execution_policy in _EXACT_FILLET_POLICIES
    candidate_radii = (
        _bounded_exact_radii(requested_radius)
        if exact_policy
        else tuple(requested_radius * factor for factor in _FILLET_REPAIR_FACTORS)
    )
    radius_band = (
        _EXACT_FILLET_RELATIVE_BAND
        if exact_policy
        else 1.0 - _FILLET_REPAIR_FACTORS[-1]
    )
    for radius in candidate_radii:
        attempt_parameters: dict[str, JsonValue] = {
            "radius_mm": radius,
            "requested_radius_mm": requested_radius,
            "radius_relative_deviation": (requested_radius - radius) / requested_radius,
            "radius_relative_band": radius_band,
        }
        try:
            attempt = owner.fillet(radius, targets)
            if not attempt.isValid():
                raise ExecutionError("Kernel returned an invalid fillet shape.")
        except Exception as exc:  # noqa: BLE001 - every kernel attempt is evidence
            attempts.append(
                KernelAttempt(
                    parameters=attempt_parameters,
                    passed=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        attempts.append(KernelAttempt(parameters=attempt_parameters, passed=True))
        edited = attempt
        applied_radius = radius
        break

    complete = True
    tolerance_repair_radius: float | None = None
    tolerance_repair_edge_count = 0
    applied_handles = step.target_handles
    excluded_handles: tuple[str, ...] = ()
    unmet_requirements: tuple[str, ...] = ()
    if edited is None or applied_radius is None:
        subset_available = (
            execution_policy
            in {
                "record_partial",
                "exact_topology_complete",
            }
            and len(targets) >= 2
        )
        if not subset_available:
            return _fillet_refusal(
                code="fillet_radius_infeasible",
                message=(
                    f"Fillet failed after {len(attempts)} bounded radius attempts."
                ),
                step=step,
                requested_radius=requested_radius,
                execution_policy=execution_policy,
                target_count=len(targets),
                subset_available=False,
                attempts=attempts,
            )
        try:
            (
                edited,
                applied_handles,
                excluded_handles,
                partial_attempts,
            ) = _build_compatible_fillet_subset(
                owner,
                requested_radius,
                tuple(zip(step.target_handles, targets, strict=True)),
            )
        except ExecutionError as exc:
            return _fillet_refusal(
                code="fillet_subset_infeasible",
                message=str(exc),
                step=step,
                requested_radius=requested_radius,
                execution_policy=execution_policy,
                target_count=len(targets),
                subset_available=True,
                attempts=[*attempts, *exc.kernel_attempts],
            )
        attempts.extend(partial_attempts)
        applied_radius = requested_radius
        complete = False
        if execution_policy == "record_partial":
            unmet_requirements = (
                f"Excluded {len(excluded_handles)} of {len(step.target_handles)} "
                "requested edges because the exact-radius joint fillet was infeasible.",
            )
        else:
            unmet_requirements = (
                "Exact-radius direct targets await fresh topology-completion review.",
            )
    if (
        execution_policy == "exact_topology_complete"
        and step.parameters.get("allow_tolerance_repair") is True
    ):
        (
            edited,
            tolerance_repair_radius,
            tolerance_repair_edge_count,
            tolerance_attempts,
        ) = _repair_remaining_fillet_topology(
            edited,
            requested_radius,
        )
        attempts.extend(tolerance_attempts)
    rebuilt: list[cq.Shape] = list(source_solids)
    rebuilt[owner_index] = edited
    candidate = _pack_solids(rebuilt)
    radius_deviation = (requested_radius - applied_radius) / requested_radius
    applied_parameters: dict[str, JsonValue] = {
        "radius_mm": applied_radius,
        "requested_radius_mm": requested_radius,
        "applied_radius_mm": applied_radius,
        "radius_relative_deviation": radius_deviation,
        "radius_relative_band": radius_band,
        # The ladder is capped in _bounded_exact_radii; this republishes the
        # invariant as evidence, with slack only for float round-off.
        "radius_within_relative_band": radius_deviation <= radius_band * (1.0 + 1e-9),
        "applied_edge_count": len(applied_handles),
        "direct_applied_edge_count": len(applied_handles),
        "induced_resolved_edge_count": 0,
        "excluded_edge_count": len(excluded_handles),
    }
    if execution_policy == "exact_topology_complete":
        applied_parameters.update(
            {
                "completion_postcondition": "no_exterior_sharp_planar_edges",
                "topology_completion_verified": False,
                "remaining_eligible_edge_count": None,
            }
        )
    if tolerance_repair_radius is not None:
        applied_parameters.update(
            {
                "tolerance_repair_radius_mm": tolerance_repair_radius,
                "tolerance_repair_edge_count": tolerance_repair_edge_count,
            }
        )
    return candidate, CapabilityEvidence(
        step_id=step.step_id,
        operation=step.operation,
        target_handles=step.target_handles,
        requested_parameters=step.parameters,
        applied_parameters=applied_parameters,
        applied_target_handles=applied_handles,
        excluded_target_handles=excluded_handles,
        complete=complete,
        unmet_requirements=unmet_requirements,
        repair_applied=(
            tolerance_repair_radius is not None
            or not math.isclose(
                requested_radius,
                applied_radius,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ),
        kernel_attempts=tuple(attempts),
    )


def _fillet_refusal(
    *,
    code: str,
    message: str,
    step: EditStep,
    requested_radius: float,
    execution_policy: object,
    target_count: int,
    subset_available: bool,
    attempts: Sequence[KernelAttempt],
) -> ExecutionRefusal:
    """Package an infeasible fillet as evidence without altering the request."""

    attempted_radii = [
        attempt.parameters.get("radius_mm")
        for attempt in attempts
        if "radius_mm" in attempt.parameters
    ]
    return ExecutionRefusal(
        code=code,
        message=message,
        measurements={
            "step_id": step.step_id,
            "operation": step.operation.value,
            "requested_radius_mm": requested_radius,
            "execution_policy": str(execution_policy),
            "target_edge_count": target_count,
            "kernel_attempt_count": len(attempts),
            "attempted_radii_mm": attempted_radii,
            "radius_relative_band": (
                _EXACT_FILLET_RELATIVE_BAND
                if execution_policy in _EXACT_FILLET_POLICIES
                else 1.0 - _FILLET_REPAIR_FACTORS[-1]
            ),
            "subset_fallback_available": subset_available,
            "requested_radius_preserved": True,
        },
        kernel_attempts=tuple(attempts),
    )


def _repair_remaining_fillet_topology(
    shape: cq.Shape,
    requested_radius: float,
) -> tuple[cq.Shape, float | None, int, list[KernelAttempt]]:
    """Try two microscopic radius reductions on fresh remaining exterior edges."""

    remaining = tuple(
        item
        for item in resolve_line_edge_semantics(shape, exterior_only=True)
        if item.corner_kind in {"convex", "concave"}
    )
    if not remaining:
        return shape, None, 0, []
    edge_by_handle = {
        handle: edge for handle, _, edge in _shape_records("edge", list(shape.Edges()))
    }
    edges = [edge_by_handle[item.handle] for item in remaining]
    attempts: list[KernelAttempt] = []
    for factor in _FILLET_REPAIR_FACTORS[1:3]:
        radius = requested_radius * factor
        candidate, error = _try_fillet(shape, radius, edges)
        attempts.append(
            KernelAttempt(
                parameters={
                    "phase": "bounded_tolerance_completion",
                    "radius_mm": radius,
                    "target_handles": [item.handle for item in remaining],
                },
                passed=candidate is not None,
                error=error,
            )
        )
        if candidate is not None:
            return candidate, radius, len(remaining), attempts
    return shape, None, 0, attempts


def _finalize_topology_complete_fillet(
    step: EditStep,
    result: CapabilityEvidence,
    *,
    before_root: cq.Shape,
    fresh_root: cq.Shape,
    observation_sha256: str,
) -> CapabilityEvidence:
    """Close an exact fillet obligation only from a fresh STEP observation."""

    if (
        step.operation != Operation.FILLET_EDGES
        or step.parameters.get("execution_policy") != "exact_topology_complete"
    ):
        return result

    remaining = tuple(
        item
        for item in resolve_line_edge_semantics(fresh_root, exterior_only=True)
        if item.corner_kind in {"convex", "concave"}
    )
    if remaining:
        raise ExecutionError(
            "Exact topology-complete fillet left "
            f"{len(remaining)} eligible exterior sharp planar-line edges.",
            kernel_attempts=result.kernel_attempts,
        )

    direct = result.applied_target_handles
    direct_set = set(direct)
    original_set = set(result.target_handles)
    pending_induced = result.excluded_target_handles
    induced = tuple(
        handle for handle in result.target_handles if handle not in direct_set
    )
    if (
        len(original_set) != len(result.target_handles)
        or direct_set.intersection(induced)
        or direct_set.union(induced) != original_set
        or set(pending_induced) != set(induced)
    ):
        raise ExecutionError(
            "Topology-complete fillet target accounting is inconsistent.",
            kernel_attempts=result.kernel_attempts,
        )

    if induced:
        classified_handles: set[str] = set()
        for attempt in result.kernel_attempts:
            if attempt.parameters.get("phase") != "individual_feasibility":
                continue
            handles = attempt.parameters.get("target_handles")
            if isinstance(handles, list):
                classified_handles.update(
                    handle for handle in handles if isinstance(handle, str)
                )
        if classified_handles != original_set:
            raise ExecutionError(
                "Topology-complete fallback lacks individual feasibility evidence "
                "for every reviewed target.",
                kernel_attempts=result.kernel_attempts,
            )

    requested_radius = _positive_float(step.parameters, "radius_mm")
    before_cylinders = _cylinder_radius_counts(before_root)
    after_cylinders = _cylinder_radius_counts(fresh_root)
    new_cylinders: list[float] = []
    for radius, count in after_cylinders.items():
        new_cylinders.extend([radius] * max(0, count - before_cylinders.get(radius, 0)))
    tolerance_radius = result.applied_parameters.get("tolerance_repair_radius_mm")
    allowed_radii = [requested_radius]
    if isinstance(tolerance_radius, (int, float)):
        allowed_radii.append(float(tolerance_radius))
    non_requested = [
        radius
        for radius in new_cylinders
        if not any(
            math.isclose(
                radius,
                allowed,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
            for allowed in allowed_radii
        )
    ]
    if non_requested:
        raise ExecutionError(
            "Exact topology-complete fillet introduced cylindrical blends at "
            f"unexpected radii: {non_requested}.",
            kernel_attempts=result.kernel_attempts,
        )

    applied = {
        **result.applied_parameters,
        "applied_edge_count": len(result.target_handles),
        "direct_applied_edge_count": len(direct),
        "induced_resolved_edge_count": len(induced),
        "excluded_edge_count": 0,
        "topology_completion_verified": True,
        "remaining_eligible_edge_count": 0,
        "new_exact_radius_cylindrical_surface_count": len(new_cylinders),
        "postcondition_observation_sha256": observation_sha256,
    }
    return result.model_copy(
        update={
            "applied_parameters": applied,
            "induced_resolved_target_handles": induced,
            "excluded_target_handles": (),
            "postcondition_observation_sha256": observation_sha256,
            "complete": True,
            "unmet_requirements": (),
        }
    )


def _cylinder_radius_counts(shape: cq.Shape) -> Counter[float]:
    radii: Counter[float] = Counter()
    for face in shape.Faces():
        adaptor = BRepAdaptor_Surface(face.wrapped)
        if adaptor.GetType() == GeomAbs_Cylinder:
            radii[round(float(adaptor.Cylinder().Radius()), 6)] += 1
    return radii


def _build_compatible_fillet_subset(
    owner: cq.Shape,
    radius: float,
    targets: tuple[tuple[str, cq.Shape], ...],
) -> tuple[cq.Shape, tuple[str, ...], tuple[str, ...], list[KernelAttempt]]:
    """Return a transparent partial candidate without changing the radius."""

    attempts: list[KernelAttempt] = []
    individually_feasible: list[tuple[str, cq.Shape]] = []
    for handle, edge in targets:
        candidate, error = _try_fillet(owner, radius, [edge])
        attempts.append(
            KernelAttempt(
                parameters={
                    "phase": "individual_feasibility",
                    "radius_mm": radius,
                    "target_handles": [handle],
                },
                passed=candidate is not None,
                error=error,
            )
        )
        if candidate is not None:
            individually_feasible.append((handle, edge))

    if not individually_feasible:
        raise ExecutionError(
            "No requested edge accepts the exact fillet radius individually.",
            kernel_attempts=attempts,
        )

    group_handles = [handle for handle, _ in individually_feasible]
    group_edges = [edge for _, edge in individually_feasible]
    grouped, error = _try_fillet(owner, radius, group_edges)
    attempts.append(
        KernelAttempt(
            parameters={
                "phase": "joint_feasibility",
                "radius_mm": radius,
                "target_handles": group_handles,
            },
            passed=grouped is not None,
            error=error,
        )
    )
    if grouped is not None:
        applied = tuple(group_handles)
        excluded = tuple(handle for handle, _ in targets if handle not in applied)
        return grouped, applied, excluded, attempts

    applied_pairs: list[tuple[str, cq.Shape]] = []
    best: cq.Shape | None = None
    for handle, edge in individually_feasible:
        trial_pairs = [*applied_pairs, (handle, edge)]
        trial, error = _try_fillet(
            owner,
            radius,
            [candidate_edge for _, candidate_edge in trial_pairs],
        )
        attempts.append(
            KernelAttempt(
                parameters={
                    "phase": "greedy_joint_feasibility",
                    "radius_mm": radius,
                    "target_handles": [item_handle for item_handle, _ in trial_pairs],
                },
                passed=trial is not None,
                error=error,
            )
        )
        if trial is not None:
            applied_pairs = trial_pairs
            best = trial

    if best is None:
        raise ExecutionError(
            "Exact-radius partial fillet could not retain one compatible edge.",
            kernel_attempts=attempts,
        )
    applied = tuple(handle for handle, _ in applied_pairs)
    excluded = tuple(handle for handle, _ in targets if handle not in applied)
    return best, applied, excluded, attempts


def _try_fillet(
    owner: cq.Shape,
    radius: float,
    edges: Sequence[cq.Shape],
) -> tuple[cq.Shape | None, str | None]:
    try:
        candidate = owner.fillet(radius, list(edges))  # ty: ignore[unresolved-attribute]
        if not candidate.isValid():
            return None, "Kernel returned an invalid fillet shape."
    except Exception as exc:  # noqa: BLE001 - kernel evidence is retained
        return None, f"{type(exc).__name__}: {exc}"
    return candidate, None


def _execute_coaxial_pin(
    root: cq.Shape,
    step: EditStep,
) -> tuple[cq.Shape, CapabilityEvidence]:
    face_by_handle = {
        handle: shape for handle, _, shape in _shape_records("face", list(root.Faces()))
    }
    try:
        faces = [face_by_handle[handle] for handle in step.target_handles]
    except KeyError as exc:
        raise ExecutionError(
            f"Unknown face handle during execution: {exc.args[0]}"
        ) from exc
    if len(faces) < 2:
        raise ExecutionError(
            "A coaxial pin requires at least two bore-surface handles."
        )

    cylinders = [_inward_cylinder(face) for face in faces]
    radius, anchor, direction = cylinders[0]
    for other_radius, other_anchor, other_direction in cylinders[1:]:
        if not math.isclose(radius, other_radius, rel_tol=0.0, abs_tol=1e-5):
            raise ExecutionError("Pin target bores do not share one radius.")
        if _distance(anchor, other_anchor) > 1e-4:
            raise ExecutionError("Pin target bores are not coaxial.")
        if abs(_dot(direction, other_direction)) < 1.0 - 1e-6:
            raise ExecutionError("Pin target bore axes are not parallel.")

    clearance = _nonnegative_float(step.parameters, "clearance_mm", default=0.1)
    pin_radius = _optional_positive_float(step.parameters, "pin_radius_mm")
    if pin_radius is None:
        pin_radius = radius - clearance
    if pin_radius <= 0.0 or pin_radius >= radius:
        raise ExecutionError(
            "Pin radius must be positive and smaller than the selected bore radius."
        )

    minimum, maximum = _bbox_axis_span(root, direction)
    explicit_length = _optional_positive_float(step.parameters, "length_mm")
    if explicit_length is None:
        extension = _nonnegative_float(
            step.parameters,
            "axial_extension_mm",
            default=1.0,
        )
        length = maximum - minimum + 2.0 * extension
        start_projection = minimum - extension
    else:
        length = explicit_length
        start_projection = (minimum + maximum - length) / 2.0
    start = _add(anchor, _scale(direction, start_projection))
    pin = cq.Solid.makeCylinder(
        pin_radius,
        length,
        cq.Vector(*start),
        cq.Vector(*direction),
    )
    if not pin.isValid():
        raise ExecutionError("Kernel returned an invalid pin solid.")
    overlap_volume = float(root.intersect(pin).Volume())
    if overlap_volume > 1e-5:
        raise ExecutionError(
            f"Separate pin overlaps the source by {overlap_volume:.6f} mm^3."
        )

    parameters: dict[str, JsonValue] = {
        "bore_radius_mm": radius,
        "pin_radius_mm": pin_radius,
        "length_mm": length,
        "start_xyz_mm": list(start),
        "axis_direction_xyz": list(direction),
        "overlap_volume_mm3": overlap_volume,
        "separate_solid": True,
    }
    attempts = (KernelAttempt(parameters=parameters, passed=True),)
    candidate = _pack_solids([*root.Solids(), pin])
    return candidate, CapabilityEvidence(
        step_id=step.step_id,
        operation=step.operation,
        target_handles=step.target_handles,
        requested_parameters=step.parameters,
        applied_parameters=parameters,
        repair_applied=False,
        kernel_attempts=attempts,
    )


def _execute_pattern(
    root: cq.Shape,
    step: EditStep,
) -> tuple[cq.Shape, CapabilityEvidence]:
    pattern_kind = _string_parameter(step.parameters, "pattern_kind")
    if pattern_kind not in TYPED_PATTERN_KINDS:
        raise ExecutionError(f"Unsupported pattern_kind {pattern_kind!r}.")

    radius = _positive_float(step.parameters, "radius_mm")
    columns, rows = _positive_int_pair(step.parameters, "grid_shape")
    margin_u, margin_v = _fraction_pair(step.parameters, "margin_fraction")
    axis_name = _axis_name(step.parameters, "axis_dimension")
    overshoot = _nonnegative_float(step.parameters, "overshoot_mm", default=1.0)
    if not step.target_handles:
        raise ExecutionError("A through-hole grid requires target solids.")

    source_solids = list(root.Solids())
    solid_records = _shape_records("solid", source_solids)
    solid_by_handle = {handle: solid for handle, _, solid in solid_records}
    index_by_handle = {
        handle: _shape_index(source_solids, solid) for handle, _, solid in solid_records
    }
    try:
        targets = [solid_by_handle[handle] for handle in step.target_handles]
        target_indices = [index_by_handle[handle] for handle in step.target_handles]
    except KeyError as exc:
        raise ExecutionError(
            f"Unknown solid handle during pattern execution: {exc.args[0]}"
        ) from exc
    if len(set(target_indices)) != len(target_indices):
        raise ExecutionError("Pattern target solids must be distinct.")

    axis_index = {"x": 0, "y": 1, "z": 2}[axis_name]
    plane_indices = [index for index in range(3) if index != axis_index]
    replacements: dict[int, cq.Shape] = {}
    centers_by_target: dict[str, JsonValue] = {}
    total_removed = 0.0
    for handle, target, target_index in zip(
        step.target_handles,
        targets,
        target_indices,
        strict=True,
    ):
        box = target.BoundingBox()
        minimum = [float(box.xmin), float(box.ymin), float(box.zmin)]
        maximum = [float(box.xmax), float(box.ymax), float(box.zmax)]
        center = [float(box.center.x), float(box.center.y), float(box.center.z)]
        size = [float(box.xlen), float(box.ylen), float(box.zlen)]
        fractions_u = _grid_fractions(columns, margin_u)
        fractions_v = _grid_fractions(rows, margin_v)
        edited = target
        centers: list[list[float]] = []
        for fraction_u in fractions_u:
            for fraction_v in fractions_v:
                point = list(center)
                point[plane_indices[0]] += size[plane_indices[0]] * fraction_u
                point[plane_indices[1]] += size[plane_indices[1]] * fraction_v
                point[axis_index] = minimum[axis_index] - overshoot
                direction = [0.0, 0.0, 0.0]
                direction[axis_index] = 1.0
                cutter = cq.Solid.makeCylinder(
                    radius,
                    maximum[axis_index] - minimum[axis_index] + 2.0 * overshoot,
                    cq.Vector(*point),
                    cq.Vector(*direction),
                )
                edited = edited.cut(cutter)
                display_center = list(point)
                display_center[axis_index] = center[axis_index]
                centers.append([round(value, 6) for value in display_center])
        if not edited.isValid() or len(edited.Solids()) != 1:
            raise ExecutionError(
                f"Hole grid made target {handle!r} invalid or disconnected."
            )
        removed = float(target.Volume()) - float(edited.Volume())
        if removed <= 1e-8:
            raise ExecutionError(f"Hole grid did not cut target {handle!r}.")
        total_removed += removed
        replacements[target_index] = edited
        centers_by_target[handle] = centers

    candidate = _pack_solids(
        [replacements.get(index, solid) for index, solid in enumerate(source_solids)]
    )
    applied: dict[str, JsonValue] = {
        "pattern_kind": pattern_kind,
        "radius_mm": radius,
        "grid_shape": [columns, rows],
        "axis_dimension": axis_name,
        "margin_fraction": [margin_u, margin_v],
        "overshoot_mm": overshoot,
        "centers_xyz_mm": centers_by_target,
        "holes_per_target": columns * rows,
        "removed_volume_mm3": round(total_removed, 6),
    }
    return candidate, CapabilityEvidence(
        step_id=step.step_id,
        operation=step.operation,
        target_handles=step.target_handles,
        requested_parameters=step.parameters,
        applied_parameters=applied,
        kernel_attempts=(KernelAttempt(parameters=applied, passed=True),),
    )


def _execute_boolean_add(
    root: cq.Shape,
    step: EditStep,
) -> tuple[cq.Shape, CapabilityEvidence, int]:
    primitive = _string_parameter(step.parameters, "primitive")
    if primitive == "box":
        return _execute_box_add(root, step)
    if primitive == "face_cover":
        return _execute_face_covers(root, step)
    if primitive == "face_extrusion":
        return _execute_face_extrusion(root, step)
    raise ExecutionError(f"Unsupported boolean-add primitive {primitive!r}.")


def _execute_box_add(
    root: cq.Shape,
    step: EditStep,
) -> tuple[cq.Shape, CapabilityEvidence, int]:
    if len(step.target_handles) != 1:
        raise ExecutionError("A box addition requires exactly one target handle.")
    minimum = _vector_parameter(step.parameters, "min_xyz_mm", positive=False)
    size = _vector_parameter(step.parameters, "size_xyz_mm", positive=True)
    join = _bool_parameter(step.parameters, "join_to_target")
    if not join:
        raise ExecutionError("Typed box addition currently requires join_to_target.")

    source_solids = list(root.Solids())
    owner_index = _owner_index(root, step.target_handles[0])
    owner = source_solids[owner_index]
    additive = cq.Solid.makeBox(
        size[0],
        size[1],
        size[2],
        cq.Vector(*minimum),
    )
    overlap = float(owner.intersect(additive).Volume())
    if overlap <= 1e-8:
        raise ExecutionError("Box addition does not contact the target solid.")
    edited = owner.fuse(additive)
    if not edited.isValid() or len(edited.Solids()) != 1:
        raise ExecutionError("Joined box is invalid or disconnected.")
    added_volume = float(edited.Volume()) - float(owner.Volume())
    if added_volume <= 1e-8:
        raise ExecutionError("Joined box produced no added volume.")
    rebuilt: list[cq.Shape] = list(source_solids)
    rebuilt[owner_index] = edited
    candidate = _pack_solids(rebuilt)
    applied: dict[str, JsonValue] = {
        "primitive": "box",
        "min_xyz_mm": list(minimum),
        "size_xyz_mm": list(size),
        "join_to_target": True,
        "overlap_volume_mm3": round(overlap, 6),
        "added_volume_mm3": round(added_volume, 6),
    }
    for name in (
        "semantic_kind",
        "explicit_depth_reduction_mm",
        "preserve_parallel_gap_mm",
    ):
        if name in step.parameters:
            applied[name] = step.parameters[name]
    return (
        candidate,
        CapabilityEvidence(
            step_id=step.step_id,
            operation=step.operation,
            target_handles=step.target_handles,
            requested_parameters=step.parameters,
            applied_parameters=applied,
            kernel_attempts=(KernelAttempt(parameters=applied, passed=True),),
        ),
        len(source_solids),
    )


def _execute_face_extrusion(
    root: cq.Shape,
    step: EditStep,
) -> tuple[cq.Shape, CapabilityEvidence, int]:
    if len(step.target_handles) != 1:
        raise ExecutionError("A joined face extrusion requires one target face.")
    distance = _positive_float(step.parameters, "extension_mm")
    extrusion_distance = (
        _positive_float(step.parameters, "extrusion_distance_mm")
        if "extrusion_distance_mm" in step.parameters
        else distance
    )
    direction = _vector_parameter(
        step.parameters,
        "direction_xyz",
        positive=False,
    )
    direction_length = math.sqrt(sum(value * value for value in direction))
    if not math.isclose(direction_length, 1.0, abs_tol=1e-8):
        raise ExecutionError("Face-extrusion direction must be a unit vector.")
    if not _bool_parameter(step.parameters, "join_to_target"):
        raise ExecutionError("Typed face extrusion must join to its target solid.")

    face_by_handle = {
        handle: face for handle, _, face in _shape_records("face", list(root.Faces()))
    }
    target_face = face_by_handle.get(step.target_handles[0])
    if target_face is None:
        raise ExecutionError(
            f"Unknown face handle during extrusion: {step.target_handles[0]}"
        )
    if target_face.geomType() != "PLANE":
        raise ExecutionError("Joined face extrusion requires a planar target face.")
    source_solids = list(root.Solids())
    owner_index = _owner_index(root, step.target_handles[0])
    owner = source_solids[owner_index]
    source_min, source_max = _bbox_axis_span(owner, direction)
    extension = cq.Solid.extrudeLinear(
        target_face.outerWire(),
        list(target_face.innerWires()),
        cq.Vector(*(value * extrusion_distance for value in direction)),
    )
    edited = owner.fuse(extension)
    if not edited.isValid() or len(edited.Solids()) != 1:
        raise ExecutionError("Joined face extrusion is invalid or disconnected.")
    output_min, output_max = _bbox_axis_span(edited, direction)
    extent_delta = (output_max - output_min) - (source_max - source_min)
    if not math.isclose(extent_delta, distance, rel_tol=0.0, abs_tol=1e-5):
        raise ExecutionError(
            "Joined face extrusion did not change axial extent by the requested value."
        )
    added_volume = float(edited.Volume()) - float(owner.Volume())
    if added_volume <= 1e-8:
        raise ExecutionError("Joined face extrusion produced no added volume.")
    rebuilt: list[cq.Shape] = list(source_solids)
    rebuilt[owner_index] = edited
    candidate = _pack_solids(rebuilt)
    applied: dict[str, JsonValue] = {
        "primitive": "face_extrusion",
        "semantic_kind": step.parameters.get("semantic_kind", "lever_extension"),
        "extension_mm": distance,
        "extrusion_distance_mm": extrusion_distance,
        "profile_to_owner_extreme_mm": step.parameters.get(
            "profile_to_owner_extreme_mm", 0.0
        ),
        "direction_xyz": list(direction),
        "axis_dimension": step.parameters.get("axis_dimension"),
        "join_to_target": True,
        "axis_extent_delta_mm": round(extent_delta, 6),
        "added_volume_mm3": round(added_volume, 6),
    }
    return (
        candidate,
        CapabilityEvidence(
            step_id=step.step_id,
            operation=step.operation,
            target_handles=step.target_handles,
            requested_parameters=step.parameters,
            applied_parameters=applied,
            applied_target_handles=step.target_handles,
            kernel_attempts=(KernelAttempt(parameters=applied, passed=True),),
        ),
        len(source_solids),
    )


def _execute_copy(
    root: cq.Shape,
    step: EditStep,
) -> tuple[cq.Shape, CapabilityEvidence, int]:
    if len(step.target_handles) != 1:
        raise ExecutionError("A symmetric copy requires exactly one source solid.")
    if _string_parameter(step.parameters, "copy_kind") != "symmetric_button_pair":
        raise ExecutionError("Typed copy only supports symmetric_button_pair.")
    copy_count = step.parameters.get("copy_count")
    if copy_count != 2:
        raise ExecutionError("A symmetric button pair requires copy_count=2.")
    spacing = _positive_float(step.parameters, "spacing_mm")
    translations_raw = step.parameters.get("translations_xyz_mm")
    if not isinstance(translations_raw, list) or len(translations_raw) != 2:
        raise ExecutionError("translations_xyz_mm must contain exactly two vectors.")
    translations: list[Vector3] = []
    for raw in translations_raw:
        translations.append(
            _vector_parameter(
                {"translation": raw},
                "translation",
                positive=False,
            )
        )
    if any(
        not math.isclose(left, -right, abs_tol=1e-8)
        for left, right in zip(translations[0], translations[1], strict=True)
    ):
        raise ExecutionError("Button-copy translations must be symmetric.")

    source_solids = list(root.Solids())
    owner_index = _owner_index(root, step.target_handles[0])
    owner = source_solids[owner_index]
    copies = [
        owner.moved(cq.Location(cq.Vector(*translation)))
        for translation in translations
    ]
    pair_overlap = float(copies[0].intersect(copies[1]).Volume())
    if pair_overlap > 1e-8:
        raise ExecutionError("The two button copies overlap each other.")
    candidate = _pack_solids([*source_solids, *copies])
    copy_volumes = [round(float(copy.Volume()), 6) for copy in copies]
    applied: dict[str, JsonValue] = {
        "copy_kind": "symmetric_button_pair",
        "semantic_kind": step.parameters.get("semantic_kind", "symmetric_button_pair"),
        "copy_count": 2,
        "spacing_mm": spacing,
        "translations_xyz_mm": [list(item) for item in translations],
        "source_solid_volume_mm3": round(float(owner.Volume()), 6),
        "copy_volumes_mm3": copy_volumes,
        "copy_pair_overlap_mm3": round(pair_overlap, 6),
    }
    return (
        candidate,
        CapabilityEvidence(
            step_id=step.step_id,
            operation=step.operation,
            target_handles=step.target_handles,
            requested_parameters=step.parameters,
            applied_parameters=applied,
            applied_target_handles=step.target_handles,
            kernel_attempts=(KernelAttempt(parameters=applied, passed=True),),
        ),
        len(source_solids) + 2,
    )


def _execute_face_covers(
    root: cq.Shape,
    step: EditStep,
) -> tuple[cq.Shape, CapabilityEvidence, int]:
    if not step.target_handles:
        raise ExecutionError("Face-cover addition requires target faces.")
    thickness = _positive_float(step.parameters, "thickness_mm")
    outer_only = _bool_parameter(step.parameters, "outer_wire_only")
    separate = _bool_parameter(step.parameters, "separate_from_source")
    if not outer_only or not separate:
        raise ExecutionError(
            "Typed face covers require outer_wire_only and separate_from_source."
        )

    faces = list(root.Faces())
    face_by_handle = {handle: face for handle, _, face in _shape_records("face", faces)}
    try:
        targets = [face_by_handle[handle] for handle in step.target_handles]
    except KeyError as exc:
        raise ExecutionError(
            f"Unknown face handle during cover execution: {exc.args[0]}"
        ) from exc

    covers: list[cq.Shape] = []
    details: list[JsonValue] = []
    for handle, face in zip(step.target_handles, targets, strict=True):
        if face.geomType() != "PLANE":
            raise ExecutionError("Face covers require planar target faces.")
        normal = face.normalAt()
        direction = (float(normal.x), float(normal.y), float(normal.z))
        cover = cq.Solid.extrudeLinear(
            face.outerWire(),
            [],
            cq.Vector(*(value * thickness for value in direction)),
        )
        if not cover.isValid() or len(cover.Solids()) != 1:
            raise ExecutionError(f"Cover generated from {handle!r} is invalid.")
        overlap = float(root.intersect(cover).Volume())
        if overlap > 1e-5:
            raise ExecutionError(
                f"Cover generated from {handle!r} overlaps the source by "
                f"{overlap:.6f} mm^3."
            )
        covers.append(cover)
        details.append(
            {
                "target_handle": handle,
                "normal_xyz": [round(value, 6) for value in direction],
                "volume_mm3": round(float(cover.Volume()), 6),
                "overlap_volume_mm3": round(overlap, 6),
            }
        )

    candidate = _pack_solids([*root.Solids(), *covers])
    applied: dict[str, JsonValue] = {
        "primitive": "face_cover",
        "semantic_kind": step.parameters.get("semantic_kind", "opposite_face_covers"),
        "thickness_mm": thickness,
        "outer_wire_only": True,
        "separate_from_source": True,
        "covers": details,
    }
    return (
        candidate,
        CapabilityEvidence(
            step_id=step.step_id,
            operation=step.operation,
            target_handles=step.target_handles,
            requested_parameters=step.parameters,
            applied_parameters=applied,
            kernel_attempts=(KernelAttempt(parameters=applied, passed=True),),
        ),
        len(root.Solids()) + len(covers),
    )


def _import_root(step_path: Path) -> cq.Shape:
    imported = cq.importers.importStep(str(step_path.expanduser().resolve()))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise ExecutionError(f"Expected CadQuery Shape, got {type(root).__name__}.")
    return root


def _pack_solids(solids: Sequence[cq.Shape]) -> cq.Shape:
    if not solids:
        raise ExecutionError("Cannot export a candidate without solids.")
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _contains_subshape(owner: cq.Shape, target: cq.Shape) -> bool:
    return any(edge.wrapped.IsSame(target.wrapped) for edge in owner.Edges())


def _shape_index(shapes: Sequence[cq.Shape], target: cq.Shape) -> int:
    for index, shape in enumerate(shapes):
        if shape.wrapped.IsSame(target.wrapped):
            return index
    raise ExecutionError("Target shape has no source owner.")


def _owner_index(root: cq.Shape, handle: str) -> int:
    solids = list(root.Solids())
    solid_by_handle = {
        item_handle: solid for item_handle, _, solid in _shape_records("solid", solids)
    }
    if handle in solid_by_handle:
        return _shape_index(solids, solid_by_handle[handle])

    face_by_handle = {
        item_handle: face
        for item_handle, _, face in _shape_records("face", list(root.Faces()))
    }
    face = face_by_handle.get(handle)
    if face is None:
        raise ExecutionError(f"Unknown solid or face handle {handle!r}.")
    owners = [
        index
        for index, solid in enumerate(solids)
        if any(item.wrapped.IsSame(face.wrapped) for item in solid.Faces())
    ]
    if len(owners) != 1:
        raise ExecutionError(f"Face handle {handle!r} has {len(owners)} owners.")
    return owners[0]


def _inward_cylinder(face: cq.Shape) -> tuple[float, Vector3, Vector3]:
    adaptor = BRepAdaptor_Surface(face.wrapped)
    if adaptor.GetType() != GeomAbs_Cylinder:
        raise ExecutionError("Coaxial pin targets must be cylindrical faces.")
    if face.wrapped.Orientation() != TopAbs_REVERSED:
        raise ExecutionError("Coaxial pin targets must be inward-facing bore surfaces.")
    cylinder = adaptor.Cylinder()
    axis = cylinder.Axis()
    location = (
        float(axis.Location().X()),
        float(axis.Location().Y()),
        float(axis.Location().Z()),
    )
    direction = _canonical_direction(
        (
            float(axis.Direction().X()),
            float(axis.Direction().Y()),
            float(axis.Direction().Z()),
        )
    )
    projection = _dot(location, direction)
    anchor = _add(location, _scale(direction, -projection))
    return float(cylinder.Radius()), anchor, direction


def _bbox_axis_span(shape: cq.Shape, direction: Vector3) -> tuple[float, float]:
    box = shape.BoundingBox()
    projections = [
        _dot((x, y, z), direction)
        for x in (float(box.xmin), float(box.xmax))
        for y in (float(box.ymin), float(box.ymax))
        for z in (float(box.zmin), float(box.zmax))
    ]
    return min(projections), max(projections)


def _positive_float(parameters: dict[str, JsonValue], name: str) -> float:
    value = _optional_positive_float(parameters, name)
    if value is None:
        raise ExecutionError(f"Missing positive numeric parameter {name!r}.")
    return value


def _optional_positive_float(
    parameters: dict[str, JsonValue],
    name: str,
) -> float | None:
    value = parameters.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExecutionError(f"Parameter {name!r} must be numeric.")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ExecutionError(f"Parameter {name!r} must be positive and finite.")
    return number


def _nonnegative_float(
    parameters: dict[str, JsonValue],
    name: str,
    *,
    default: float,
) -> float:
    value = parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExecutionError(f"Parameter {name!r} must be numeric.")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ExecutionError(f"Parameter {name!r} must be non-negative and finite.")
    return number


def _string_parameter(parameters: dict[str, JsonValue], name: str) -> str:
    value = parameters.get(name)
    if not isinstance(value, str) or not value:
        raise ExecutionError(f"Parameter {name!r} must be a non-empty string.")
    return value


def _bool_parameter(parameters: dict[str, JsonValue], name: str) -> bool:
    value = parameters.get(name)
    if not isinstance(value, bool):
        raise ExecutionError(f"Parameter {name!r} must be boolean.")
    return value


def _vector_parameter(
    parameters: dict[str, JsonValue],
    name: str,
    *,
    positive: bool,
) -> Vector3:
    value = parameters.get(name)
    if not isinstance(value, list) or len(value) != 3:
        raise ExecutionError(f"Parameter {name!r} must contain three numbers.")
    output: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ExecutionError(f"Parameter {name!r} must contain three numbers.")
        number = float(item)
        if not math.isfinite(number) or (positive and number <= 0.0):
            qualifier = "positive finite" if positive else "finite"
            raise ExecutionError(
                f"Parameter {name!r} must contain three {qualifier} numbers."
            )
        output.append(number)
    return (output[0], output[1], output[2])


def _positive_int_pair(
    parameters: dict[str, JsonValue],
    name: str,
) -> tuple[int, int]:
    value = parameters.get(name)
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(item < 1 for item in value)
    ):
        raise ExecutionError(f"Parameter {name!r} must contain two positive integers.")
    return (value[0], value[1])


def _fraction_pair(
    parameters: dict[str, JsonValue],
    name: str,
) -> tuple[float, float]:
    value = parameters.get(name)
    if not isinstance(value, list) or len(value) != 2:
        raise ExecutionError(f"Parameter {name!r} must contain two fractions.")
    output: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ExecutionError(f"Parameter {name!r} must contain two fractions.")
        number = float(item)
        if not math.isfinite(number) or not 0.0 < number < 0.5:
            raise ExecutionError(
                f"Parameter {name!r} fractions must lie between 0 and 0.5."
            )
        output.append(number)
    return (output[0], output[1])


def _axis_name(parameters: dict[str, JsonValue], name: str) -> str:
    value = _string_parameter(parameters, name)
    if value not in {"x", "y", "z"}:
        raise ExecutionError(f"Parameter {name!r} must be x, y, or z.")
    return value


def _grid_fractions(count: int, margin: float) -> tuple[float, ...]:
    if count == 1:
        return (0.0,)
    start = -0.5 + margin
    extent = 1.0 - 2.0 * margin
    return tuple(start + extent * index / (count - 1) for index in range(count))


def _canonical_direction(direction: Vector3) -> Vector3:
    length = math.sqrt(_dot(direction, direction))
    if length < 1e-12:
        raise ExecutionError("Cylinder axis direction must be non-zero.")
    normalized = tuple(value / length for value in direction)
    for value in normalized:
        if abs(value) < 1e-9:
            continue
        if value < 0.0:
            normalized = tuple(-item for item in normalized)
        break
    return (normalized[0], normalized[1], normalized[2])


def _distance(left: Vector3, right: Vector3) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _add(left: Vector3, right: Vector3) -> Vector3:
    return (left[0] + right[0], left[1] + right[1], left[2] + right[2])


def _scale(vector: Vector3, factor: float) -> Vector3:
    return (vector[0] * factor, vector[1] * factor, vector[2] * factor)
