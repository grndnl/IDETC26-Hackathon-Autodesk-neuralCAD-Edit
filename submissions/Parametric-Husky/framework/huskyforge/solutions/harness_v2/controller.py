from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .candidate_store import CandidateStore, atomic_json_write
from .capture_observation import FrozenSourceObservation
from .contracts import (
    CODE_RESPONSE_CONTRACT,
    SUPPORTED_RESPONSE_CONTRACTS,
    TYPED_EDIT_BLUEPRINT_CONTRACT,
    TYPED_FEATURE_SELECTION_CONTRACT,
    CompletionStatus,
    EquivalenceStatus,
    ProviderResult,
    TaskRecord,
    ValidationReport,
    jsonable,
)
from .features import feature_annotations
from .hashing import file_manifest, sha256_file, sha256_json, sha256_text
from .observer import (
    DEFAULT_SOURCE_OBSERVATION_TIMEOUT_SECONDS,
    MAX_SOURCE_OBSERVATION_TIMEOUT_SECONDS,
    compact_prompt_report,
    inspect_step,
    inspect_step_bounded,
)
from .plan_compiler import compile_semantic_plan
from .plan_ranker import DecisionStatus, decision_payload, rank_hypotheses
from .primitives import compile_edit_blueprint, compile_feature_selection_blueprint
from .request_parameters import (
    ParameterExtraction,
    extract_request_parameters,
    extraction_payload,
)
from .renderer import DEFAULT_STARTER_VIEWS, export_step_roundtrip, render_step_views
from .semantic_grounding import (
    SemanticGroundingBundle,
    build_semantic_grounding,
    grounded_selectable_feature_kinds,
    grounding_payload,
)
from .semantic_ir import (
    CardinalityMode,
    ContainmentMode,
    MaterialMode,
    ProfileTransition,
    ReferenceKind,
    ReferencePlacement,
    SEMANTIC_EDIT_HYPOTHESES_CONTRACT,
    TopologyClass,
    parse_hypothesis_response,
)


SYSTEM_PROMPT = """You are the CAD code generator in a safety-gated editing pipeline.
Generate a Python function named my_cad_function(args) that edits the existing STEP
at args["input_file"] with CadQuery. Return the resulting CadQuery Workplane, Shape,
or Assembly. Preserve the source coordinate frame and all geometry not implicated by
the request. Do not create files, access the network, inspect the host, or hard-code
paths. The controller—not you—decides whether a candidate is complete. The structured
response field complete is only your recommendation, and my_cad_function must always
contain an executable candidate. Use import cadquery as cq inside the function.
"""

TYPED_BLUEPRINT_SYSTEM_PROMPT = """You are the feature-selection component in a
safety-gated CAD editing pipeline. Use only the provided source observation and
labeled source images. Return exactly the typed edit blueprint required by the
structured response schema. Select an existing feature_id and copy its declared
through_axis; do not invent coordinates, dimensions, geometry, or executable code.
The controller owns the deterministic CAD operation and independently decides
whether the result is complete. The complete field is only your recommendation.
"""

TYPED_SELECTION_SYSTEM_PROMPT = """You are the feature-selection component in a
safety-gated CAD editing pipeline. Use only the supplied instruction, exact source
observation, and labeled source images. Return the requested typed operation and the
smallest complete set of existing feature_ids it applies to. Never invent coordinates,
dimensions, entities, or executable code. The controller extracts explicit request
parameters, compiles the deterministic CAD operation, and decides completion. The
complete field is only your recommendation.
"""

SEMANTIC_PLAN_SYSTEM_PROMPT = """You are the source-grounded semantic planning
component in a safety-gated CAD editing pipeline. Use only the supplied natural-
language instruction, exact source observation, controller-owned request-parameter
ledger, source capability catalog, and labeled source images. Return exactly the
semantic_edit_hypotheses_v1 structured response. Propose zero to three hypotheses;
each step may reference only listed feature, source-datum, prior-step, and parameter
identifiers. Never author a geometry number or string literal in a plan. Do not
write executable code or infer unavailable geometry. If the request does not have a
safe source-grounded interpretation, explicitly abstain. The controller hard-ranks,
compiles, executes, and independently decides completion.
"""


def system_prompt_for_pipeline(pipeline_config: dict[str, Any]) -> str:
    response_contract = pipeline_config.get(
        "response_contract", CODE_RESPONSE_CONTRACT
    )
    if response_contract == CODE_RESPONSE_CONTRACT:
        return SYSTEM_PROMPT
    if response_contract == TYPED_EDIT_BLUEPRINT_CONTRACT:
        return TYPED_BLUEPRINT_SYSTEM_PROMPT
    if response_contract == TYPED_FEATURE_SELECTION_CONTRACT:
        return TYPED_SELECTION_SYSTEM_PROMPT
    if response_contract == SEMANTIC_EDIT_HYPOTHESES_CONTRACT:
        return SEMANTIC_PLAN_SYSTEM_PROMPT
    raise ValueError(f"Unsupported response_contract {response_contract!r}")


def semantic_source_preflight_issues(
    response_contract: str,
    semantic_grounding: SemanticGroundingBundle | None,
) -> tuple[str, ...]:
    """Return controller-owned issues that make a provider call non-actionable.

    This check deliberately runs before prompt construction, cost reservation, or
    provider invocation.  A model cannot repair an incomplete numeric ledger or
    manufacture a source capability that the trusted observer did not expose.
    """

    if response_contract != SEMANTIC_EDIT_HYPOTHESES_CONTRACT:
        return ()
    if semantic_grounding is None:
        raise ValueError(
            "semantic_edit_hypotheses_v1 requires controller-owned grounding"
        )
    issues = [str(issue) for issue in semantic_grounding.critical_issues]
    # The semantic ranker rejects every non-abstaining hypothesis whenever the
    # controller-owned evidence exposes more than one possible feature scope.
    # A provider cannot add the missing source/request discriminator, so paying
    # it to choose one of those scopes would be both non-actionable and unsafe.
    # Deliberately inspect the normalized scopes themselves here: multiple
    # feature kinds or catalog entries are not sufficient reason to abstain when
    # grounding has already resolved them to one exact scope.
    if len(semantic_grounding.context.grounded_evidence.feature_scopes) > 1:
        issues.append("ambiguous_grounded_scope")
    return tuple(sorted(set(issues)))


def _prompt_packet(
    task: TaskRecord,
    observation: dict[str, Any],
    *,
    iteration: int,
    prior: dict[str, Any] | None,
    response_contract: str = CODE_RESPONSE_CONTRACT,
    parameter_extraction: ParameterExtraction | None = None,
    semantic_grounding: SemanticGroundingBundle | None = None,
) -> str:
    if response_contract not in SUPPORTED_RESPONSE_CONTRACTS:
        raise ValueError(f"Unsupported response_contract {response_contract!r}")
    prompt_observation = observation
    if response_contract == SEMANTIC_EDIT_HYPOTHESES_CONTRACT:
        # Defensive prompt firewall and compaction for observations captured by
        # older typed pipelines or supplied by a test double.  Feature IDs,
        # capabilities, and equivalence groups are supplied once in the
        # controller-owned capability catalog below; full compiler descriptors
        # and ranked B-rep entities remain private to deterministic execution.
        # This keeps the provider packet bounded without disclosing a configured
        # expected operation/filter or weakening controller-side grounding.
        semantic_observation_keys = {
            "schema_version",
            "units",
            "valid",
            "counts",
            "bounding_box",
            "mass_properties",
            "surface_type_histogram",
            "curve_type_histogram",
            "warnings",
            "id_scope",
        }
        prompt_observation = {
            key: value
            for key, value in observation.items()
            if key in semantic_observation_keys
        }
    packet: dict[str, Any] = {
        "task": task.generator_payload(),
        "source_observation": prompt_observation,
        "iteration": iteration,
        "response_contract": response_contract,
    }
    if response_contract == SEMANTIC_EDIT_HYPOTHESES_CONTRACT:
        if parameter_extraction is None or semantic_grounding is None:
            raise ValueError(
                "semantic_edit_hypotheses_v1 requires controller-owned grounding"
            )
        # These values are the closed, source/request-derived vocabulary.  In
        # particular, no experiment label or task-configured answer hint enters
        # this packet.
        packet["request_parameter_ledger"] = extraction_payload(
            parameter_extraction
        )
        packet["source_capability_catalog"] = {
            "features": list(semantic_grounding.feature_catalog),
            "source_datum_ids": sorted(
                semantic_grounding.context.source_datum_ids
            ),
            "selection_provenance": semantic_grounding.selection_provenance,
        }
        packet["semantic_plan_contract"] = {
            "contract": SEMANTIC_EDIT_HYPOTHESES_CONTRACT,
            "hypotheses": "zero_to_three",
            "selection_cardinality": [item.value for item in CardinalityMode],
            "material_modes": [item.value for item in MaterialMode],
            "reference_kinds": [item.value for item in ReferenceKind],
            "reference_placements": [item.value for item in ReferencePlacement],
            "topology_classes": [item.value for item in TopologyClass],
            "profile_transitions": [item.value for item in ProfileTransition],
            "containment_modes": [item.value for item in ContainmentMode],
            "parameter_rule": (
                "Use only parameter_id values from request_parameter_ledger; "
                "never copy their literal values into a hypothesis."
            ),
        }
        packet["requirements"] = [
            "Return only source-grounded feature and parameter identifiers.",
            "Represent alternative safe interpretations as separate hypotheses.",
            "Declare uncertainties instead of resolving ambiguity by guessing.",
            "Explicitly abstain when no safe hypothesis is available.",
        ]
    elif response_contract == TYPED_EDIT_BLUEPRINT_CONTRACT:
        packet["typed_primitive_contract"] = {
            "allowed_operation": "make_through_all",
            "feature_id_source": "source_observation.feature_candidates[].feature_id",
            "axis_rule": "through_axis must exactly match the selected feature",
            "controller_ownership": "The controller compiles and executes the CAD operation.",
        }
        packet["requirements"] = [
            "Interpret which localized source feature the instruction refers to.",
            "Select exactly one listed feature_id; never invent an entity or coordinate.",
            "Copy the selected feature's declared through_axis exactly.",
            "Return no Python code and no free-form geometry parameters.",
        ]
    elif response_contract == TYPED_FEATURE_SELECTION_CONTRACT:
        packet["typed_primitive_contract"] = {
            "allowed_operation": observation.get("expected_operation"),
            "feature_id_source": "source_observation.feature_candidates[].feature_id",
            "selection_rule": "Choose the smallest complete set of listed source features implicated by the request.",
            "controller_ownership": "Dimensions come from the request; the controller compiles and executes the CAD operation.",
        }
        packet["requirements"] = [
            "Use exactly the expected_operation declared in the source observation.",
            "Select only listed feature_ids; never invent an entity, coordinate, or dimension.",
            "Include every source feature clearly covered by plural request wording.",
            "Return no Python code and no free-form geometry parameters.",
        ]
    else:
        packet["requirements"] = [
            "Load only args['input_file']; do not reconstruct unrelated source geometry.",
            "Make the smallest robust edit that satisfies the natural-language request.",
            "Return every source body/component unless the request explicitly removes one.",
            "Avoid selectors that depend only on unstable face or edge ordering.",
            "Always return executable my_cad_function code, even when complete=true.",
        ]
    if prior is not None:
        packet["prior_candidate"] = prior
        packet["repair_instruction"] = (
            "Repair only the evidenced failure. Reuse a valid prior approach when possible; "
            "do not broaden the requested edit."
        )
    return json.dumps(packet, indent=2, sort_keys=True)


def semantic_prompt_context(
    task: TaskRecord,
    observation: dict[str, Any],
    *,
    response_contract: str,
) -> tuple[ParameterExtraction | None, SemanticGroundingBundle | None]:
    """Build the deterministic semantic context shared by capture and replay.

    Returning ``(None, None)`` for legacy contracts keeps their prompt bytes and
    behavior unchanged.  Semantic capture, replay verification, and execution
    must all call this helper over the same task instruction and compact source
    observation so the sealed prompt is reproducible byte for byte.
    """

    if response_contract != SEMANTIC_EDIT_HYPOTHESES_CONTRACT:
        return None, None
    parameter_extraction = extract_request_parameters(task.instruction)
    semantic_grounding = build_semantic_grounding(
        task.instruction,
        observation.get("feature_candidates", []),
        parameter_extraction,
    )
    return parameter_extraction, semantic_grounding


def _validation_from_dict(value: dict[str, Any]) -> ValidationReport:
    return ValidationReport(
        generic_gates=dict(value["generic_gates"]),
        equivalence=EquivalenceStatus(value["equivalence"]),
        equivalence_evidence=dict(value["equivalence_evidence"]),
        blocking_assertions=list(value["blocking_assertions"]),
        advisory_assertions=list(value.get("advisory_assertions", [])),
        issues=list(value.get("issues", [])),
        geometry=dict(value.get("geometry", {})),
    )


def _failed_postprocess_validation(execution, reason: str) -> ValidationReport:
    return ValidationReport(
        generic_gates={
            "execution_success": execution.succeeded,
            "source_immutable": execution.sandbox_report.get("source_immutable") is True,
            "isolated_postprocess_success": False,
            "step_reopens": False,
            "nonempty_brep": False,
            "brep_valid": False,
            "finite_geometry": False,
            "derived_artifacts_present": False,
        },
        equivalence=EquivalenceStatus.UNCLEAR,
        equivalence_evidence={"reason": reason},
        blocking_assertions=[
            {
                "assertion_id": "A_CONTROLLER_REAL_EDIT",
                "statement": "An edit request must produce a real geometric change.",
                "class": "generic_hard",
                "enforcement": "blocking",
                "provenance": "controller task policy no_op_allowed=false",
                "executor": "isolated postprocessor unavailable",
                "status": "unclear",
            },
            {
                "assertion_id": "A_REQUEST_INTENT_PENDING",
                "statement": "The specific requested CAD change is complete.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "request text",
                "executor": "not implemented in vertical slice 0.1",
                "status": "unclear",
            },
        ],
        advisory_assertions=[],
        issues=[reason],
        geometry={},
    )


class V2Controller:
    def __init__(
        self,
        *,
        provider,
        sandbox,
        store: CandidateStore,
        pipeline_config: dict[str, Any],
        frozen_source_observation: FrozenSourceObservation | None = None,
    ) -> None:
        self.provider = provider
        self.sandbox = sandbox
        self.store = store
        self.config = pipeline_config
        self.max_iterations = int(pipeline_config.get("max_iterations", 2))
        self.max_cost_usd = float(pipeline_config.get("max_cost_usd", 0.05))
        self.starter_views = tuple(pipeline_config.get("starter_views", DEFAULT_STARTER_VIEWS))
        self.image_size = int(pipeline_config.get("image_size", 640))
        raw_observation_timeout = pipeline_config.get(
            "source_observation_timeout_seconds",
            DEFAULT_SOURCE_OBSERVATION_TIMEOUT_SECONDS,
        )
        if isinstance(raw_observation_timeout, bool):
            raise ValueError(
                "source_observation_timeout_seconds must be a finite number"
            )
        try:
            self.source_observation_timeout_seconds = float(raw_observation_timeout)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "source_observation_timeout_seconds must be a finite number"
            ) from error
        if (
            not math.isfinite(self.source_observation_timeout_seconds)
            or self.source_observation_timeout_seconds <= 0
            or self.source_observation_timeout_seconds
            > MAX_SOURCE_OBSERVATION_TIMEOUT_SECONDS
        ):
            raise ValueError(
                "source_observation_timeout_seconds must be within (0, 600]"
            )
        self.response_contract = pipeline_config.get(
            "response_contract", CODE_RESPONSE_CONTRACT
        )
        if self.response_contract not in SUPPORTED_RESPONSE_CONTRACTS:
            raise ValueError(
                f"Unsupported response_contract {self.response_contract!r}"
            )
        if (
            self.response_contract == SEMANTIC_EDIT_HYPOTHESES_CONTRACT
            and self.max_iterations != 1
        ):
            raise ValueError(
                "semantic_edit_hypotheses_v1 requires max_iterations=1; "
                "within-sweep repairs are not permitted"
            )
        self.system_prompt = system_prompt_for_pipeline(pipeline_config)
        provider_contract = getattr(provider, "response_contract", self.response_contract)
        if provider is not None and provider_contract != self.response_contract:
            raise ValueError("Provider and pipeline response contracts differ")
        self.entity_overlay = bool(pipeline_config.get("entity_overlay", False))
        self.frozen_source_observation = frozen_source_observation
        if frozen_source_observation is not None:
            if self.starter_views != frozen_source_observation.starter_views:
                raise ValueError("Frozen source views differ from the pipeline view contract")
            if self.max_iterations != 1:
                raise ValueError("A captured provider response can be replayed for one iteration only")

    def _provider_content(
        self,
        prompt: str,
        source_views: dict[str, Path],
        candidate_views: dict[str, Path] | None = None,
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        content.append({"type": "input_text", "text": "Labeled source views follow."})
        for view_name in self.starter_views:
            content.append(self.provider.image_content(source_views[view_name]))
        if candidate_views:
            content.append({"type": "input_text", "text": "Labeled prior candidate views follow."})
            for view_name in self.starter_views:
                path = candidate_views.get(view_name)
                if path is not None and path.exists():
                    content.append(self.provider.image_content(path))
        return content

    def prepare_observation(
        self, task: TaskRecord
    ) -> tuple[dict[str, Any], dict[str, Path], Path]:
        observation_dir = self.store.observations_dir / "source"
        observation_dir.mkdir(parents=True, exist_ok=True)
        if self.frozen_source_observation is not None:
            if any(observation_dir.iterdir()):
                raise RuntimeError("Frozen source observation destination is not empty")
            frozen = self.frozen_source_observation
            for source in sorted(frozen.root.iterdir()):
                if not source.is_file() or source.is_symlink():
                    raise RuntimeError("Frozen source observation changed after verification")
                destination = observation_dir / source.name
                shutil.copy2(source, destination)
            if file_manifest(observation_dir) != file_manifest(frozen.root):
                raise RuntimeError("Copied frozen source observation differs from its bundle")
            for path in observation_dir.iterdir():
                path.chmod(0o444)
            observation_dir.chmod(0o555)
            source_views = {
                view: observation_dir / f"source_{view}.png"
                for view in self.starter_views
            }
            return (
                json.loads(json.dumps(frozen.compact_observation)),
                source_views,
                observation_dir / "controller_source_roundtrip.step",
            )
        full_report = inspect_step_bounded(
            task.source_step,
            timeout_seconds=self.source_observation_timeout_seconds,
        )
        semantic_pipeline = (
            self.response_contract == SEMANTIC_EDIT_HYPOTHESES_CONTRACT
        )
        # The legacy typed-operation experiments intentionally filtered their
        # detector catalog with task-configured feature kinds.  Semantic plans
        # must see a balanced, source-only catalog instead: a configured feature
        # kind would disclose the expected answer before the model interprets the
        # request.
        feature_kinds_config = (
            None if semantic_pipeline else self.config.get("feature_kinds")
        )
        feature_kinds = (
            tuple(str(value) for value in feature_kinds_config)
            if isinstance(feature_kinds_config, list)
            else None
        )
        compact_observation = compact_prompt_report(
            full_report,
            max_features=int(self.config.get("max_feature_candidates", 12)),
            feature_kinds=feature_kinds,
            balance_feature_kinds=semantic_pipeline,
            selection_feature_kinds=(
                grounded_selectable_feature_kinds(task.instruction)
                if semantic_pipeline
                else None
            ),
        )
        if self.response_contract == TYPED_FEATURE_SELECTION_CONTRACT:
            expected_operation = self.config.get("expected_operation")
            if not isinstance(expected_operation, str) or not expected_operation:
                raise ValueError(
                    "typed_feature_selection_v1 requires pipeline.expected_operation"
                )
            compact_observation["expected_operation"] = expected_operation
        atomic_json_write(observation_dir / "brep_report.json", jsonable(full_report))
        units = full_report.units.get("length", "unknown")
        render_kwargs: dict[str, Any] = {
            "views": self.starter_views,
            "role": "source",
            "units": units,
            "image_size": self.image_size,
        }
        if self.entity_overlay:
            render_kwargs.update(
                {
                    "annotations": feature_annotations(
                        compact_observation["feature_candidates"]
                    ),
                    "trihedron": True,
                }
            )
        source_views = render_step_views(
            task.source_step,
            observation_dir,
            **render_kwargs,
        )
        roundtrip_reference = export_step_roundtrip(
            task.source_step,
            observation_dir / "controller_source_roundtrip.step",
        )
        return compact_observation, source_views, roundtrip_reference

    @staticmethod
    def _accumulate_tokens(total: dict[str, int], result: ProviderResult) -> None:
        for key, value in result.token_usage.items():
            total[key] = total.get(key, 0) + int(value)

    @staticmethod
    def _seal_attempt(attempt_dir: Path, manifest: dict[str, Any]) -> None:
        artifacts = file_manifest(attempt_dir, exclude={"attempt_manifest.json"})
        atomic_json_write(
            attempt_dir / "attempt_manifest.json",
            {**manifest, "artifact_hashes": artifacts},
        )
        for path in attempt_dir.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
        attempt_dir.chmod(0o555)

    def run(self, task: TaskRecord) -> dict[str, Any]:
        observation, source_views, roundtrip_reference = self.prepare_observation(task)
        parameter_extraction, semantic_grounding = semantic_prompt_context(
            task,
            observation,
            response_contract=self.response_contract,
        )
        if parameter_extraction is not None and semantic_grounding is not None:
            atomic_json_write(
                self.store.run_dir / "request_parameters.json",
                extraction_payload(parameter_extraction),
            )
            atomic_json_write(
                self.store.run_dir / "semantic_grounding.json",
                grounding_payload(semantic_grounding),
            )
        accumulated_cost = 0.0
        accumulated_tokens: dict[str, int] = {}
        parent_candidate_id: str | None = None
        best_recoverable: dict[str, Any] | None = None
        prior_feedback: dict[str, Any] | None = None
        prior_candidate_views: dict[str, Path] | None = None
        candidates: list[dict[str, Any]] = []
        cost_reservations: list[dict[str, Any]] = []
        termination_reason = "iteration_budget_exhausted"
        last_plan_sha256: str | None = None
        last_plan_decision_sha256: str | None = None

        source_preflight_issues = semantic_source_preflight_issues(
            self.response_contract,
            semantic_grounding,
        )
        if source_preflight_issues:
            decision_record = {
                "schema_version": "semantic-source-preflight-decision-0.1",
                "decision_stage": "source_preflight",
                "status": "abstained",
                "reason": "no_safe_hypothesis",
                "selected_plan_sha256": None,
                "assessments": [],
                "controller_critical_issues": list(source_preflight_issues),
                "compile_error": None,
                "effective_status": "abstained",
                "effective_reason": "no_safe_hypothesis",
                "provider_called": False,
            }
            atomic_json_write(
                self.store.run_dir / "plan_decision.json",
                decision_record,
            )
            last_plan_decision_sha256 = sha256_json(decision_record)
            termination_reason = "plan_abstained:no_safe_hypothesis"
            failed_assertions = [
                {
                    "assertion_id": f"A_SOURCE_PREFLIGHT_{index:03d}",
                    "statement": issue,
                    "class": "request_hard",
                    "enforcement": "blocking",
                    "provenance": "controller_source_preflight",
                    "executor": "semantic_source_preflight",
                    "status": "fail",
                }
                for index, issue in enumerate(source_preflight_issues, start=1)
            ]
            final_manifest = {
                "schema_version": "controller-final-0.1",
                "completion_status": CompletionStatus.NO_VALID_CANDIDATE.value,
                "termination_reason": termination_reason,
                "selected_candidate_id": None,
                "selected_candidate_dir": None,
                "failed_or_unresolved_assertions": failed_assertions,
                "no_op_allowed": False,
                "candidate_count": 0,
                "candidates": [],
                "tokens": accumulated_tokens,
                "cost_usd": accumulated_cost,
                "cost_reservations": cost_reservations,
                "plan_sha256": None,
                "plan_decision_sha256": last_plan_decision_sha256,
            }
            atomic_json_write(
                self.store.run_dir / "final_manifest.json",
                final_manifest,
            )
            return final_manifest

        for iteration in range(1, self.max_iterations + 1):
            if accumulated_cost >= self.max_cost_usd:
                termination_reason = "dollar_budget_exhausted"
                break
            if self.frozen_source_observation is not None and iteration == 1:
                prompt = self.frozen_source_observation.prompt
            else:
                prompt = _prompt_packet(
                    task,
                    observation,
                    iteration=iteration,
                    prior=prior_feedback,
                    response_contract=self.response_contract,
                    parameter_extraction=parameter_extraction,
                    semantic_grounding=semantic_grounding,
                )
            content = self._provider_content(prompt, source_views, prior_candidate_views)
            reservation = self.provider.maximum_request_cost_usd(self.system_prompt, content)
            if accumulated_cost + float(reservation["reserved_cost_usd"]) > self.max_cost_usd:
                termination_reason = "pre_call_cost_reservation_exceeds_budget"
                break
            cost_reservations.append({"iteration": iteration, **reservation})
            attempt_dir = self.store.run_dir / "attempts" / f"attempt_{iteration:03d}"
            attempt_dir.mkdir(parents=True, exist_ok=False)
            (attempt_dir / "system_prompt.txt").write_text(self.system_prompt, encoding="utf-8")
            (attempt_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            atomic_json_write(
                attempt_dir / "request_evidence.json",
                {
                    "iteration": iteration,
                    "system_prompt_sha256": sha256_text(self.system_prompt),
                    "prompt_sha256": sha256_text(prompt),
                    "request_fingerprint_sha256": (
                        self.frozen_source_observation.request_fingerprint_sha256
                        if self.frozen_source_observation is not None
                        else None
                    ),
                    "source_view_hashes": {
                        name: sha256_file(path) for name, path in source_views.items()
                    },
                    "candidate_view_hashes": {
                        name: sha256_file(path)
                        for name, path in (prior_candidate_views or {}).items()
                    },
                },
            )
            try:
                provider_result = self.provider.generate(self.system_prompt, content)
            except Exception as error:
                diagnostics = getattr(error, "diagnostics", None)
                failure: dict[str, Any] = {
                    "error_type": type(error).__name__,
                    "message": str(error)[:4000],
                    "billing_observation": "unknown_before_response",
                }
                if isinstance(diagnostics, dict) and diagnostics:
                    failure["provider_diagnostics"] = diagnostics
                    failure["billing_observation"] = diagnostics.get(
                        "billing_observation", "usage_unavailable"
                    )
                atomic_json_write(attempt_dir / "provider_failure.json", failure)
                self._seal_attempt(
                    attempt_dir,
                    {
                        "schema_version": "provider-attempt-0.1",
                        "iteration": iteration,
                        "outcome": "failed",
                    },
                )
                raise

            atomic_json_write(
                attempt_dir / "provider_success.json",
                {
                    "response": provider_result.response_json,
                    "response_text": provider_result.response_text,
                    "reasoning_summary": provider_result.reasoning_summary,
                    "metadata": provider_result.metadata,
                    "token_usage": provider_result.token_usage,
                    "cost_usd": provider_result.cost_usd,
                },
            )
            self._seal_attempt(
                attempt_dir,
                {
                    "schema_version": "provider-attempt-0.1",
                    "iteration": iteration,
                    "outcome": "completed",
                },
            )
            accumulated_cost += provider_result.cost_usd
            self._accumulate_tokens(accumulated_tokens, provider_result)

            semantic_compiled = None
            if self.response_contract == SEMANTIC_EDIT_HYPOTHESES_CONTRACT:
                assert parameter_extraction is not None
                assert semantic_grounding is not None
                parsed_response = parse_hypothesis_response(
                    provider_result.response_json
                )
                plan_decision = rank_hypotheses(
                    parsed_response, semantic_grounding.context
                )
                effective_abstention_reason: str | None = None
                compile_error: str | None = None
                if parsed_response.abstention.requested:
                    effective_abstention_reason = (
                        parsed_response.abstention.reason.value
                    )
                elif semantic_grounding.critical_issues:
                    # Unresolved request literals and an empty capability catalog
                    # are controller-owned hard failures, even if one authored
                    # hypothesis would otherwise survive ranker invariants.
                    effective_abstention_reason = "no_safe_hypothesis"
                elif plan_decision.status == DecisionStatus.ABSTAINED:
                    effective_abstention_reason = plan_decision.reason.value
                else:
                    selected_assessment = next(
                        item
                        for item in plan_decision.assessments
                        if item.plan_sha256
                        == plan_decision.selected_plan_sha256
                    )
                    try:
                        semantic_compiled = compile_semantic_plan(
                            selected_assessment.representative,
                            observation.get("feature_candidates", []),
                            parameter_extraction,
                            source_solid_count=int(
                                observation["counts"]["solids"]
                            ),
                            source_datum_ids=tuple(
                                sorted(
                                    semantic_grounding.context.source_datum_ids
                                )
                            ),
                        )
                    except Exception as error:
                        compile_error = f"{type(error).__name__}: {error}"
                        effective_abstention_reason = "compile_rejected"

                decision_record = {
                    **decision_payload(plan_decision),
                    "controller_critical_issues": list(
                        semantic_grounding.critical_issues
                    ),
                    "compile_error": compile_error,
                    "effective_status": (
                        "abstained"
                        if effective_abstention_reason is not None
                        else "selected"
                    ),
                    "effective_reason": (
                        effective_abstention_reason
                        or plan_decision.reason.value
                    ),
                }
                atomic_json_write(
                    self.store.run_dir / "plan_decision.json",
                    decision_record,
                )
                last_plan_sha256 = plan_decision.selected_plan_sha256
                last_plan_decision_sha256 = sha256_json(decision_record)

                if effective_abstention_reason is not None:
                    termination_reason = (
                        f"plan_abstained:{effective_abstention_reason}"
                    )
                    final_manifest = {
                        "schema_version": "controller-final-0.1",
                        "completion_status": (
                            CompletionStatus.NO_VALID_CANDIDATE.value
                        ),
                        "termination_reason": termination_reason,
                        "selected_candidate_id": None,
                        "selected_candidate_dir": None,
                        "failed_or_unresolved_assertions": [],
                        "no_op_allowed": False,
                        "candidate_count": 0,
                        "candidates": [],
                        "tokens": accumulated_tokens,
                        "cost_usd": accumulated_cost,
                        "cost_reservations": cost_reservations,
                        "plan_sha256": last_plan_sha256,
                        "plan_decision_sha256": (
                            last_plan_decision_sha256
                        ),
                    }
                    atomic_json_write(
                        self.store.run_dir / "final_manifest.json",
                        final_manifest,
                    )
                    return final_manifest

            candidate_id = f"candidate_{iteration:03d}"
            stage = self.store.create_stage(candidate_id)
            request_assertions: dict[str, Any] | None = None
            blueprint_compile_error: str | None = None
            if self.response_contract == SEMANTIC_EDIT_HYPOTHESES_CONTRACT:
                assert semantic_compiled is not None
                code = semantic_compiled.code
                request_assertions = semantic_compiled.request_assertions
                atomic_json_write(
                    stage / "semantic_plan.json",
                    {
                        "response_contract": self.response_contract,
                        "normalized_plan": semantic_compiled.normalized_plan,
                        "plan_sha256": semantic_compiled.plan_sha256,
                        "plan_decision_sha256": last_plan_decision_sha256,
                        "request_assertions": request_assertions,
                    },
                )
            elif self.response_contract in {
                TYPED_EDIT_BLUEPRINT_CONTRACT,
                TYPED_FEATURE_SELECTION_CONTRACT,
            }:
                blueprint = provider_result.response_json["edit_blueprint"]
                try:
                    if self.response_contract == TYPED_EDIT_BLUEPRINT_CONTRACT:
                        compiled = compile_edit_blueprint(
                            blueprint,
                            observation.get("feature_candidates", []),
                            source_solid_count=int(observation["counts"]["solids"]),
                        )
                    else:
                        compiled = compile_feature_selection_blueprint(
                            blueprint,
                            observation.get("feature_candidates", []),
                            expected_operation=str(observation["expected_operation"]),
                            instruction=task.instruction,
                            source_solid_count=int(observation["counts"]["solids"]),
                        )
                except Exception as error:
                    blueprint_compile_error = f"{type(error).__name__}: {error}"
                    code = (
                        "def my_cad_function(args):\n"
                        "    raise RuntimeError('Typed edit blueprint was rejected by the controller')\n"
                    )
                else:
                    code = compiled.code
                    request_assertions = compiled.request_assertions
                atomic_json_write(
                    stage / "edit_blueprint.json",
                    {
                        "response_contract": self.response_contract,
                        "provider_blueprint": blueprint,
                        "compile_error": blueprint_compile_error,
                        "request_assertions": request_assertions,
                    },
                )
            else:
                code = provider_result.response_json["my_cad_function"]
            (stage / "generated.py").write_text(code, encoding="utf-8")
            atomic_json_write(
                stage / "provider_response.json",
                {
                    "response": provider_result.response_json,
                    "response_text": provider_result.response_text,
                    "reasoning_summary": provider_result.reasoning_summary,
                    "token_usage": provider_result.token_usage,
                    "cost_usd": provider_result.cost_usd,
                    "metadata": provider_result.metadata,
                },
            )

            execution_started = time.time()
            execution = self.sandbox.execute(code, task.source_step, stage)
            atomic_json_write(stage / "execution.json", jsonable(execution))
            candidate_step = stage / "candidate.step"
            postprocess_execution = None
            if candidate_step.is_file():
                try:
                    postprocess_kwargs: dict[str, Any] = {
                        "source_step": task.source_step,
                        "candidate_step": candidate_step,
                        "roundtrip_reference_step": roundtrip_reference,
                        "execution": execution,
                        "execution_started_epoch": execution_started,
                        "expected_source_sha256": task.source_sha256,
                        "instruction": task.instruction,
                        "output_dir": stage,
                        "starter_views": self.starter_views,
                        "image_size": self.image_size,
                    }
                    if request_assertions is not None:
                        postprocess_kwargs["request_assertions"] = request_assertions
                    postprocess_execution = self.sandbox.postprocess_candidate(
                        **postprocess_kwargs
                    )
                except Exception as error:
                    postprocess_error = f"{type(error).__name__}: {error}"
                else:
                    postprocess_error = (
                        None
                        if postprocess_execution.succeeded
                        else "Isolated candidate postprocessor failed closed: "
                        + postprocess_execution.stderr[-1000:]
                    )
                if postprocess_execution is not None:
                    atomic_json_write(
                        stage / "postprocess_execution.json",
                        jsonable(postprocess_execution),
                    )
            else:
                postprocess_error = "Generated-code sandbox produced no candidate STEP."

            validation_path = stage / "validation.json"
            validation: ValidationReport | None = None
            validation_dict: dict[str, Any] | None = None
            if postprocess_error is None and (
                not validation_path.is_file()
                or validation_path.is_symlink()
                or not (0 < validation_path.stat().st_size <= 5 * 1024 * 1024)
            ):
                postprocess_error = "Isolated postprocessor returned no bounded validation report."
            if postprocess_error is None:
                try:
                    validation_dict = json.loads(validation_path.read_text(encoding="utf-8"))
                    validation = _validation_from_dict(validation_dict)
                except Exception as error:
                    postprocess_error = f"Invalid isolated validation report: {type(error).__name__}"
            if postprocess_error is not None:
                validation = _failed_postprocess_validation(execution, postprocess_error)
                validation_dict = jsonable(validation)
                atomic_json_write(validation_path, validation_dict)
            assert validation is not None and validation_dict is not None

            candidate_views = {
                name: stage / f"candidate_{name}.png"
                for name in self.starter_views
                if (stage / f"candidate_{name}.png").is_file()
            }

            prompt_hash = sha256_json(
                {
                    "system": self.system_prompt,
                    "prompt": prompt,
                    "source_view_hashes": {name: sha256_file(path) for name, path in source_views.items()},
                    "candidate_view_hashes": {
                        name: sha256_file(path) for name, path in (prior_candidate_views or {}).items()
                    },
                }
            )
            summary = {
                "schema_version": "sealed-candidate-0.1",
                "candidate_id": candidate_id,
                "parent_candidate_id": parent_candidate_id,
                "iteration": iteration,
                "mutation_reason": "initial_generation" if iteration == 1 else "validator_evidenced_repair",
                "response_contract": self.response_contract,
                "blueprint_compile_error": blueprint_compile_error,
                "model_recommends_complete": provider_result.response_json.get(
                    "complete"
                ),
                "plan_sha256": (
                    semantic_compiled.plan_sha256
                    if semantic_compiled is not None
                    else None
                ),
                "plan_decision_sha256": (
                    last_plan_decision_sha256
                    if semantic_compiled is not None
                    else None
                ),
                "prompt_sha256": prompt_hash,
                "generated_code_sha256": sha256_text(code),
                "provider": {
                    "metadata": provider_result.metadata,
                    "token_usage": provider_result.token_usage,
                    "cost_usd": provider_result.cost_usd,
                },
                "execution": jsonable(execution),
                "postprocess_execution": (
                    jsonable(postprocess_execution) if postprocess_execution else None
                ),
                "validation": validation_dict,
                "terminal_candidate_state": "rejected",
            }
            if validation.eligible_for_completion:
                summary["terminal_candidate_state"] = CompletionStatus.ACCEPTED_COMPLETE.value
            elif validation.generic_valid and validation.has_real_change:
                summary["terminal_candidate_state"] = CompletionStatus.BEST_EFFORT_FAILED.value
            sealed = self.store.seal(stage, summary)
            verified, verification_errors = self.store.verify(sealed)
            if not verified:
                raise RuntimeError(f"Sealed candidate verification failed: {verification_errors}")
            record = {**summary, "candidate_dir": str(sealed)}
            candidates.append(record)

            if validation.eligible_for_completion:
                terminal = CompletionStatus.ACCEPTED_COMPLETE
                termination_reason = "all_blocking_assertions_passed"
                best_recoverable = record
                break
            if validation.generic_valid and validation.has_real_change:
                # Until a calibrated semantic/preservation selector exists,
                # later changed candidates cannot be shown to dominate an
                # earlier one.  Retain the first recoverable incumbent.
                if best_recoverable is None:
                    best_recoverable = record
                request_executor_unavailable = any(
                    assertion.get("class") == "request_hard"
                    and assertion.get("status") != "pass"
                    and assertion.get("executor") == "not implemented in vertical slice 0.1"
                    for assertion in validation.blocking_assertions
                )
                if request_executor_unavailable:
                    terminal = CompletionStatus.BEST_EFFORT_FAILED
                    termination_reason = "request_assertion_executor_unavailable"
                    break

            parent_candidate_id = candidate_id
            prior_candidate_views = {
                name: sealed / f"candidate_{name}.png"
                for name in self.starter_views
                if (sealed / f"candidate_{name}.png").exists()
            }
            prior_feedback = {
                "candidate_id": candidate_id,
                "model_recommended_complete": provider_result.response_json.get(
                    "complete"
                ),
                "generic_gates": validation_dict["generic_gates"],
                "equivalence": validation_dict["equivalence"],
                "blocking_assertions": validation_dict["blocking_assertions"],
                "issues": validation_dict["issues"],
                "geometry": validation_dict["geometry"],
                "sandbox_stdout": execution.stdout[-4000:],
                "sandbox_stderr": execution.stderr[-4000:],
                "previous_function": code,
            }
        else:
            terminal = (
                CompletionStatus.BEST_EFFORT_FAILED
                if best_recoverable is not None
                else CompletionStatus.NO_VALID_CANDIDATE
            )

        if "terminal" not in locals():
            terminal = (
                CompletionStatus.BEST_EFFORT_FAILED
                if best_recoverable is not None
                else CompletionStatus.NO_VALID_CANDIDATE
            )
        selected = best_recoverable
        failed_or_unresolved = []
        if selected:
            failed_or_unresolved = [
                assertion
                for assertion in selected["validation"]["blocking_assertions"]
                if assertion.get("status") != "pass"
            ]
        final_manifest = {
            "schema_version": "controller-final-0.1",
            "completion_status": terminal.value,
            "termination_reason": termination_reason,
            "selected_candidate_id": selected["candidate_id"] if selected else None,
            "selected_candidate_dir": (
                Path(selected["candidate_dir"])
                .relative_to(self.store.run_dir)
                .as_posix()
                if selected
                else None
            ),
            "failed_or_unresolved_assertions": failed_or_unresolved,
            "no_op_allowed": False,
            "candidate_count": len(candidates),
            "candidates": [
                {
                    "candidate_id": item["candidate_id"],
                    "terminal_candidate_state": item["terminal_candidate_state"],
                    "generic_valid": all(item["validation"]["generic_gates"].values()),
                    "equivalence": item["validation"]["equivalence"],
                    "plan_sha256": item.get("plan_sha256"),
                    "plan_decision_sha256": item.get(
                        "plan_decision_sha256"
                    ),
                }
                for item in candidates
            ],
            "tokens": accumulated_tokens,
            "cost_usd": accumulated_cost,
            "cost_reservations": cost_reservations,
            "plan_sha256": (
                selected.get("plan_sha256") if selected else last_plan_sha256
            ),
            "plan_decision_sha256": (
                selected.get("plan_decision_sha256")
                if selected
                else last_plan_decision_sha256
            ),
        }
        atomic_json_write(self.store.run_dir / "final_manifest.json", final_manifest)
        return final_manifest
