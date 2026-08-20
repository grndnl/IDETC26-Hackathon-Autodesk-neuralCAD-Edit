"""Stateful OpenAI Responses loop for the interactive CAD workbench."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from openai import OpenAI

from .contracts import WorkbenchFailure
from .critic_session import CriticSession
from .decision_critic_session import DecisionCriticSession
from .interpretation_session import ScoutSession
from .late_commitment_runtime import LateCommitmentRuntime
from .late_commitment_store import LateCommitmentArtifactStore
from .minimal_candidate_critic import MinimalCandidateCriticSession
from .openai_config import OpenAIOrchestratorConfig, UsageTotals
from .openai_media import RenderAttachmentBuilder
from .openai_prompt import (
    build_initial_input,
    prompt_for_profile,
)
from .openai_tools import OpenAIToolRouter, openai_workbench_tools
from .portfolio_selection_review import PortfolioSelectionReviewSession
from .run_ledger import RunLedger, redact_secrets
from .runtime import WorkbenchRuntime
from .run_budget import (
    estimate_input_tokens,
    estimated_next_request_cost,
    phase_warnings,
)
from .trial_verification_review import TrialVerificationReviewSession


class ResponsesTransport(Protocol):
    def create_response(self, **kwargs: object) -> object: ...


class OpenAIResponsesTransport:
    def __init__(self, config: OpenAIOrchestratorConfig) -> None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise WorkbenchFailure("missing_api_key", "OPENAI_API_KEY is not set")
        self.client = OpenAI(
            timeout=config.api_timeout_seconds,
            max_retries=config.api_max_retries,
        )

    def create_response(self, **kwargs: object) -> object:
        return self.client.responses.create(**kwargs)


class _SelectionRunner:
    def __init__(self, owner: "OpenAIOrchestrator") -> None:
        self.owner = owner

    def run(self, portfolio_id: str):
        started = time.monotonic()
        result = PortfolioSelectionReviewSession(
            self.owner.runtime.service,
            self.owner.late_store,
            self.owner.config,
            self.owner.ledger,
            self.owner.transport,
            initial_usage=self.owner.usage,
        ).run(portfolio_id)
        self.owner._record_late_review(
            "portfolio_selection", result.protocol, time.monotonic() - started
        )
        return result


class _VerificationRunner:
    def __init__(self, owner: "OpenAIOrchestrator") -> None:
        self.owner = owner

    def run(
        self,
        selection_id: str,
        *,
        repair_trial_id: str | None = None,
        inherited_selection_id: str | None = None,
    ):
        started = time.monotonic()
        result = TrialVerificationReviewSession(
            self.owner.runtime.service,
            self.owner.late_store,
            self.owner.config,
            self.owner.ledger,
            self.owner.transport,
            initial_usage=self.owner.usage,
        ).run(
            selection_id,
            repair_trial_id=repair_trial_id,
            inherited_selection_id=inherited_selection_id,
        )
        self.owner._record_late_review(
            "trial_verification", result.protocol, time.monotonic() - started
        )
        return result


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    success: bool
    stop_reason: str
    run_mode: str
    submission_compatible: bool
    usage: UsageTotals
    estimated_cost_usd: float
    case_root: str
    selected_snapshot_id: str | None
    final_paths: dict[str, object]
    response_count: int
    trial_count: int
    render_count: int
    stage_usage: dict[str, dict[str, int]]
    agent_usage: dict[str, dict[str, int]]
    stage_metrics: dict[str, dict[str, object]]
    critic_contract_corrections: int
    critic_correction_signatures: tuple[str, ...]
    finalization_state_history: tuple[dict[str, object], ...]
    last_progress_event: dict[str, object] | None
    recovery_budget: dict[str, object]
    responsible_terminal_phase: str
    strict_outcome: str
    submission_outcome: str
    error: dict[str, object] | None = None

    def to_data(self) -> dict[str, object]:
        return {
            "success": self.success,
            "stop_reason": self.stop_reason,
            "run_mode": self.run_mode,
            "submission_compatible": self.submission_compatible,
            "usage": self.usage.to_data(),
            "estimated_cost_usd": self.estimated_cost_usd,
            "case_root": self.case_root,
            "selected_snapshot_id": self.selected_snapshot_id,
            "final_paths": self.final_paths,
            "response_count": self.response_count,
            "trial_count": self.trial_count,
            "render_count": self.render_count,
            "stage_usage": self.stage_usage,
            "agent_usage": self.agent_usage,
            "stage_metrics": self.stage_metrics,
            "critic_contract_corrections": self.critic_contract_corrections,
            "critic_correction_signatures": list(self.critic_correction_signatures),
            "finalization_state_history": [
                dict(item) for item in self.finalization_state_history
            ],
            "last_progress_event": self.last_progress_event,
            "recovery_budget": self.recovery_budget,
            "responsible_terminal_phase": self.responsible_terminal_phase,
            "strict_outcome": self.strict_outcome,
            "submission_outcome": self.submission_outcome,
            "error": self.error,
        }


class OpenAIOrchestrator:
    def __init__(
        self,
        runtime: WorkbenchRuntime,
        config: OpenAIOrchestratorConfig,
        ledger: RunLedger,
        *,
        transport: ResponsesTransport | None = None,
    ) -> None:
        if runtime.service.run_mode != config.run_mode:
            raise WorkbenchFailure(
                "run_mode_mismatch",
                "runtime service and orchestrator must use the same run mode",
                details={
                    "service_run_mode": runtime.service.run_mode,
                    "config_run_mode": config.run_mode,
                },
            )
        if runtime.service.architecture_profile != config.architecture_profile:
            raise WorkbenchFailure(
                "architecture_profile_mismatch",
                "runtime service and orchestrator must use the same architecture profile",
                details={
                    "service_architecture_profile": runtime.service.architecture_profile,
                    "config_architecture_profile": config.architecture_profile,
                },
            )
        self.runtime = runtime
        self.config = config
        self.ledger = ledger
        self.transport = transport or OpenAIResponsesTransport(config)
        self.prompt_version, self.system_prompt = prompt_for_profile(
            config.architecture_profile
        )
        self.tools = openai_workbench_tools(config.architecture_profile)
        self.media = RenderAttachmentBuilder(runtime.service)
        self.usage = UsageTotals()
        self.stage_usage = {
            stage: UsageTotals()
            for stage in ("scout", "solver", "critic", "recovery", "render", "finalize")
        }
        self.agent_usage = {
            role: UsageTotals()
            for role in (
                "scout",
                "solver",
                "decision_critic",
                "candidate_critic",
                "selection_reviewer",
                "verification_reviewer",
            )
        }
        self.stage_metrics: dict[str, dict[str, object]] = {
            stage: {"count": 0, "elapsed_seconds": 0.0}
            for stage in ("scout", "solver", "critic", "recovery", "render", "finalize")
        }
        self.response_count = 0
        self._protocol_errors = 0
        self._pending_input_estimate_tokens = 0
        self._recovery_turns_remaining = 0
        self._emitted_phase_warning_keys: set[tuple[str, float]] = set()
        self._critic_contract_corrections = 0
        self._critic_correction_signatures: list[str] = []
        self._finalization_state_history: list[dict[str, object]] = []
        self._last_progress_event: dict[str, object] | None = None
        self._responsible_terminal_phase = "solver"
        self._ran = False
        self.late_store = LateCommitmentArtifactStore(
            runtime.controller.store.root,
            repair_limit=config.portfolio_repair_limit,
            expansion_limit=config.portfolio_expansion_limit,
        )
        self.late_runtime = (
            LateCommitmentRuntime(
                runtime.service,
                self.late_store,
                _SelectionRunner(self),
                _VerificationRunner(self),
                expansion_enabled=config.portfolio_expansion_enabled,
            )
            if config.architecture_profile == "late_commitment_portfolio_v2"
            else None
        )
        self.router = OpenAIToolRouter(
            runtime,
            ledger,
            max_output_chars=config.max_tool_output_chars,
            architecture_profile=config.architecture_profile,
            late_commitment_runtime=self.late_runtime,
        )

    def run(self) -> OrchestrationResult:
        if self._ran:
            raise WorkbenchFailure(
                "orchestrator_already_run", "an orchestrator instance can run only once"
            )
        self._ran = True
        scout_artifact: dict[str, object] | None = None
        try:
            if (
                self.config.interpretation_scout_enabled
                and self.runtime.service.semantic_gates_enabled
            ):
                scout_session = ScoutSession(
                    self.runtime.service,
                    self.config,
                    self.ledger,
                    self.transport,
                    initial_usage=self.usage,
                )
                scout_started = time.monotonic()
                try:
                    scout_result = scout_session.run()
                except BaseException:
                    self.usage = self.usage.add(**scout_session.usage.to_data())
                    self.record_usage("scout", scout_session.usage)
                    self.record_agent_usage("scout", scout_session.usage)
                    self._record_stage_activity(
                        "scout", elapsed_seconds=time.monotonic() - scout_started
                    )
                    raise
                self.usage = self.usage.add(**scout_result.usage.to_data())
                self.record_usage("scout", scout_result.usage)
                self.record_agent_usage("scout", scout_result.usage)
                self._record_stage_activity(
                    "scout", elapsed_seconds=time.monotonic() - scout_started
                )
                scout_artifact = self.runtime.service.read_evidence(
                    scout_result.evidence_id
                )
            render_started = time.monotonic()
            initial_render = self.runtime.service.viewport.standard("toprightiso")
            self._record_stage_activity(
                "render", count=1, elapsed_seconds=time.monotonic() - render_started
            )
            pending_input = build_initial_input(
                self.runtime.controller.store.task,
                self.runtime.controller.current,
                initial_render,
                self.media.for_render_ids((initial_render.render_id,)),
                self._budget_status(),
                shared_start_context=(
                    self.runtime.service.shared_start_context().to_agent_data()
                ),
                interpretation_scout=scout_artifact,
                request_contract_shadow=(
                    None
                    if self.config.architecture_profile
                    in {"minimal_adaptive", "late_commitment_portfolio_v2"}
                    else self.runtime.service.shadow_contract_projection()
                ),
                architecture_profile=self.config.architecture_profile,
            )
        except WorkbenchFailure as error:
            if error.code == "estimated_cost_budget_exhausted":
                return self._stop("estimated_cost_budget_exhausted", error)
            if error.code == "wall_time_budget_exhausted":
                return self._stop("wall_time_budget_exhausted", error)
            if error.code.startswith("scout_"):
                return self._stop("scout_failed", error)
            return self._stop("initialization_failed", error)

        attached_render_ids = {initial_render.render_id}
        previous_response_id: str | None = None
        reminder_sent = False

        while True:
            self._pending_input_estimate_tokens = estimate_input_tokens(pending_input)
            budget_stop = self._before_request_stop()
            if budget_stop is not None:
                return budget_stop
            max_output_tokens = self._bounded_max_output_tokens()
            if max_output_tokens <= 0:
                return self._stop("estimated_cost_budget_exhausted")

            request: dict[str, object] = {
                "model": self.config.model,
                "reasoning": {
                    "effort": self.config.reasoning_effort,
                    "summary": self.config.reasoning_summary,
                },
                "instructions": self.system_prompt,
                "input": pending_input,
                "tools": self.tools,
                "parallel_tool_calls": self.config.parallel_tool_calls,
                "store": self.config.store,
                "max_output_tokens": max_output_tokens,
                "metadata": {
                    "task_id": self.runtime.controller.store.task.task_id,
                    "prompt_version": self.prompt_version,
                    "run_mode": self.config.run_mode,
                    "architecture_profile": self.config.architecture_profile,
                },
            }
            if previous_response_id is not None:
                request["previous_response_id"] = previous_response_id
            self.ledger.append(
                {
                    "kind": "api_request",
                    "turn": self.response_count + 1,
                    "previous_response_id": previous_response_id,
                    "max_output_tokens": max_output_tokens,
                    "input_shape": self._input_shape(pending_input),
                }
            )
            self.ledger.record_api_request("solver", request)

            self.response_count += 1
            request_stage = (
                "recovery" if self._recovery_turns_remaining > 0 else "solver"
            )
            started = time.monotonic()
            try:
                api_response = self.transport.create_response(**request)
            except KeyboardInterrupt:
                return self._stop("interrupted")
            except Exception as error:
                failure = WorkbenchFailure(
                    "api_error", f"{type(error).__name__}: {error}"
                )
                return self._stop("api_error", failure)
            self.ledger.record_api_response("solver", api_response)
            latency = max(0.0, time.monotonic() - started)

            try:
                increment = self._response_usage(api_response)
                self.usage = self.usage.add(**increment)
                self.record_usage(request_stage, UsageTotals(**increment))
                self.record_agent_usage("solver", UsageTotals(**increment))
                self._record_stage_activity(request_stage, elapsed_seconds=latency)
                if request_stage == "recovery":
                    self._recovery_turns_remaining -= 1
            except (TypeError, ValueError) as error:
                return self._stop(
                    "api_incomplete",
                    WorkbenchFailure("invalid_api_usage", str(error)),
                )
            self.ledger.append(
                self._response_event(api_response, latency_seconds=latency)
            )

            status = getattr(api_response, "status", None)
            if status != "completed":
                return self._stop(
                    "api_incomplete",
                    WorkbenchFailure(
                        "api_incomplete",
                        "Responses API returned a non-completed status",
                        details={"status": status},
                    ),
                )
            if self._has_refusal(api_response):
                return self._stop("api_refusal")
            if self._estimated_cost() >= self.config.max_estimated_cost_usd:
                return self._stop("estimated_cost_budget_exhausted")

            response_id = getattr(api_response, "id", None)
            output = list(getattr(api_response, "output", None) or [])
            calls = [item for item in output if getattr(item, "type", None) == "function_call"]
            if calls:
                if not isinstance(response_id, str) or not response_id:
                    return self._stop("api_incomplete")
                next_input: list[dict[str, object]] = []
                new_render_ids: list[str] = []
                new_review_ids: list[str] = []
                new_comparison_ids: list[str] = []
                new_atlas_ids: list[str] = []
                checkpoint_reason: str | None = None
                checkpoint_evidence: dict[str, object] = {}
                for call in calls:
                    call_id = getattr(call, "call_id", None)
                    name = getattr(call, "name", None)
                    arguments = getattr(call, "arguments", None)
                    replayed = (
                        self.router.is_replay(call_id)
                        if hasattr(self.router, "is_replay")
                        else False
                    )
                    tool_started = time.monotonic()
                    try:
                        if (
                            name == "finish_snapshot"
                            and self.config.run_mode != "off"
                            and self.config.critic_enabled
                            and self.router.finish_requires_critic(arguments)
                        ):
                            execution = self.router.defer_finish(
                                call_id, arguments, self._run_critic
                            )
                        else:
                            execution = self.router.execute(call_id, name, arguments)
                    except KeyboardInterrupt:
                        return self._stop("interrupted")
                    except WorkbenchFailure as error:
                        tool_elapsed = max(0.0, time.monotonic() - tool_started)
                        if name == "finish_snapshot":
                            self._record_stage_activity(
                                "finalize", count=1, elapsed_seconds=tool_elapsed
                            )
                        if not isinstance(call_id, str) or not call_id:
                            return self._stop("tool_protocol_error", error)
                        terminal = self._tool_failure_stop(name, error)
                        if terminal is not None:
                            return terminal
                        if error.code == "tool_protocol_error":
                            self._protocol_errors += 1
                            if self._protocol_errors >= 2:
                                return self._stop("tool_protocol_error", error)
                        next_input.append(
                            self._tool_error_output(call_id, error)
                        )
                        self.ledger.append(
                            {
                                "kind": "tool_error_returned",
                                "call_id": call_id,
                                "name": name,
                                "error": error.to_data(),
                            }
                        )
                        continue
                    tool_elapsed = max(0.0, time.monotonic() - tool_started)
                    if not replayed:
                        reminder_sent = False
                        self._last_progress_event = {
                            "call_id": call_id,
                            "name": execution.name,
                            "source_response_id": response_id,
                            "response_count": self.response_count,
                        }
                        self.ledger.append(
                            {
                                "kind": "meaningful_tool_progress",
                                "call_id": call_id,
                                "name": execution.name,
                                "source_response_id": response_id,
                            }
                        )
                    if execution.name == "finish_snapshot" and isinstance(
                        execution.output.get("state"), str
                    ):
                        self._finalization_state_history.append(
                            {
                                "state": execution.output["state"],
                                "candidate_snapshot_id": execution.output.get(
                                    "candidate_snapshot_id"
                                ),
                                "critic_evidence_id": execution.output.get(
                                    "critic_evidence_id"
                                ),
                                "call_id": call_id,
                            }
                        )
                        if (
                            self.config.architecture_profile == "minimal_adaptive"
                            and execution.output["state"] == "REVIEW_UNAVAILABLE"
                        ):
                            return self._stop(
                                "critic_failed",
                                WorkbenchFailure(
                                    "critic_review_unavailable",
                                    "strict mode cannot finalize after the bounded review outage",
                                ),
                            )
                        result_payload = execution.output.get("result")
                        if (
                            self.config.architecture_profile == "minimal_adaptive"
                            and execution.output["state"] == "REVISION_REQUIRED"
                            and isinstance(result_payload, dict)
                            and result_payload.get("repair_remaining") == 0
                        ):
                            return self._stop(
                                "critic_failed",
                                WorkbenchFailure(
                                    "critic_confirmed_candidate_defect",
                                    "Critic confirmed a candidate defect after the allowed repair",
                                ),
                            )
                    if (
                        execution.created_render_ids
                        or execution.created_review_ids
                        or execution.created_comparison_ids
                        or execution.created_atlas_ids
                    ):
                        self._record_stage_activity(
                            "render", elapsed_seconds=tool_elapsed
                        )
                    if execution.finalized_snapshot_id is not None:
                        self._record_stage_activity(
                            "finalize", count=1, elapsed_seconds=tool_elapsed
                        )
                    next_input.append(execution.response_item())
                    if execution.name == "record_edit_decision":
                        result = execution.output.get("result")
                        if (
                            isinstance(result, dict)
                            and result.get("interpretation_challenge_required") is True
                        ):
                            revision_id = result.get("revision_id")
                            if not isinstance(revision_id, str):
                                return self._stop(
                                    "tool_protocol_error",
                                    WorkbenchFailure(
                                        "tool_protocol_error",
                                        "decision tool returned no revision identity",
                                    ),
                                )
                            decision_review = self._run_decision_critic(revision_id)
                            next_input.append(
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "input_text",
                                            "text": json.dumps(
                                                {
                                                    "observation_type": (
                                                        "decision_critic_feedback"
                                                    ),
                                                    "result": decision_review,
                                                    "instruction": (
                                                        "Continue with the accepted decision, "
                                                        "or revise it before editing when the "
                                                        "review requires revision."
                                                    ),
                                                },
                                                ensure_ascii=False,
                                                sort_keys=True,
                                                separators=(",", ":"),
                                            ),
                                        }
                                    ],
                                }
                            )
                    for render_id in execution.created_render_ids:
                        if render_id not in attached_render_ids:
                            attached_render_ids.add(render_id)
                            new_render_ids.append(render_id)
                    for review_id in execution.created_review_ids:
                        new_review_ids.append(review_id)
                    for comparison_id in execution.created_comparison_ids:
                        new_comparison_ids.append(comparison_id)
                    for atlas_id in execution.created_atlas_ids:
                        new_atlas_ids.append(atlas_id)
                    if (
                        self.config.phase_checkpoints_enabled
                        and execution.created_snapshot_ids
                    ):
                        checkpoint_reason = "accepted_candidate"
                        checkpoint_evidence = {
                            "snapshot_ids": list(execution.created_snapshot_ids)
                        }
                    if (
                        self.config.phase_checkpoints_enabled
                        and execution.name == "finish_snapshot"
                        and execution.output.get("executed") is True
                        and execution.output.get("finalized") is False
                    ):
                        result = execution.output.get("result")
                        if isinstance(result, dict) and result.get(
                            "finalization_deferred"
                        ):
                            review = result.get("critic_review")
                            recommendation = (
                                review.get("recommendation")
                                if isinstance(review, dict)
                                else None
                            )
                            if recommendation != "finalize" or result.get(
                                "open_blocking_findings"
                            ) or result.get("open_material_questions"):
                                checkpoint_reason = "adverse_critic"
                                checkpoint_evidence = {
                                    "critic_evidence_id": result.get(
                                        "critic_evidence_id"
                                    ),
                                    "recommendation": recommendation,
                                    "open_blocking_findings": result.get(
                                        "open_blocking_findings", []
                                    ),
                                    "open_material_questions": result.get(
                                        "open_material_questions", []
                                    ),
                                }
                    if execution.finalized_snapshot_id is not None:
                        return self._success(
                            execution.finalized_snapshot_id,
                            execution.final_paths or {},
                        )
                    if (
                        self.config.architecture_profile
                        == "late_commitment_portfolio_v2"
                        and execution.output.get("state") == "FAILED"
                    ):
                        result_payload = execution.output.get("result")
                        reason = (
                            result_payload.get("reason")
                            if isinstance(result_payload, dict)
                            else "late-commitment review failed"
                        )
                        return self._stop(
                            str(reason),
                            WorkbenchFailure("late_commitment_failed", str(reason)),
                        )
                    if (
                        self.config.architecture_profile
                        == "late_commitment_portfolio_v2"
                        and execution.output.get("state")
                        in {"EXPANSION_REQUIRED", "REPAIR_REQUIRED"}
                    ):
                        self._recovery_turns_remaining = max(
                            self._recovery_turns_remaining, 1
                        )
                    if execution.name == "finish_snapshot" and execution.output.get(
                        "state"
                    ) in {"REVISION_REQUIRED", "UNVERIFIED_SELECTION_REQUIRED"}:
                        self._recovery_turns_remaining = max(
                            self._recovery_turns_remaining, 1
                        )
                if new_render_ids:
                    next_input.append(
                        {
                            "role": "user",
                            "content": self.media.for_render_ids(tuple(new_render_ids)),
                        }
                    )
                if new_review_ids:
                    next_input.append(
                        {
                            "role": "user",
                            "content": self.media.for_review_ids(
                                tuple(dict.fromkeys(new_review_ids))
                            ),
                        }
                    )
                if new_comparison_ids:
                    next_input.append(
                        {
                            "role": "user",
                            "content": self.media.for_comparison_ids(
                                tuple(dict.fromkeys(new_comparison_ids))
                            ),
                        }
                    )
                if new_atlas_ids:
                    next_input.append(
                        {
                            "role": "user",
                            "content": self.media.for_atlas_ids(
                                tuple(dict.fromkeys(new_atlas_ids))
                            ),
                        }
                    )
                if checkpoint_reason is None:
                    pending_input = next_input
                    previous_response_id = response_id
                else:
                    media_items = [
                        item for item in next_input if item.get("role") == "user"
                    ]
                    pending_input = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": json.dumps(
                                        {
                                            "observation_type": "phase_checkpoint",
                                            "reason": checkpoint_reason,
                                            "evidence": checkpoint_evidence,
                                            "workbench_status": self.router._status(),
                                            "instruction": (
                                                "Continue autonomously from registered "
                                                "evidence. Read full artifacts explicitly "
                                                "when needed."
                                            ),
                                        },
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ),
                                }
                            ],
                        },
                        *media_items,
                    ]
                    previous_response_id = None
                    reminder_sent = False
                    self.ledger.append(
                        {
                            "kind": "phase_checkpoint_started",
                            "reason": checkpoint_reason,
                            "source_response_id": response_id,
                            "evidence": checkpoint_evidence,
                        }
                    )
                continue

            if not isinstance(response_id, str) or not response_id:
                return self._stop("api_incomplete")
            if reminder_sent:
                return self._stop(self._no_progress_stop_reason())
            reminder_sent = True
            previous_response_id = response_id
            pending_input = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                (
                                    "The CAD task is not complete until you submit "
                                    "a retained candidate portfolio or requested repair."
                                    if self.config.architecture_profile
                                    == "late_commitment_portfolio_v2"
                                    else "The CAD task is not complete until you call "
                                    "finish_snapshot with the accepted snapshot ID."
                                )
                            ),
                        }
                    ],
                }
            ]

    def _no_progress_stop_reason(self) -> str:
        if self.config.architecture_profile == "late_commitment_portfolio_v2":
            return "model_stopped_without_portfolio_submission"
        snapshot = self.runtime.controller.current
        record = self.runtime.service.latest_critic_evidence(
            snapshot.snapshot_id, snapshot.intent_revision_id
        )
        if record is None:
            return "model_stopped_without_finalizing"
        if self.config.run_mode == "submission" and any(
            item.status in {"OPEN", "UNVERIFIED_SELECTION"}
            and item.materiality == "GEOMETRY_CHANGING"
            for item in self.runtime.controller.obligations.current
        ):
            return "submission_selection_required"
        state = record.get("finding_state")
        if isinstance(state, dict) and state.get("open_blocking_findings"):
            return "strict_blocked_by_critic"
        review = record.get("review")
        if isinstance(review, dict) and review.get("recommendation") != "finalize":
            return "strict_blocked_by_critic"
        if record.get("status") == "REVISION_REQUIRED":
            return "strict_blocked_by_critic"
        model_review = record.get("model_review")
        if isinstance(model_review, dict) and model_review.get("verdict") == "REVISE":
            return "strict_blocked_by_critic"
        return "model_stopped_without_finalizing"

    def _run_critic(self, snapshot_id: str) -> dict[str, object]:
        if self.config.architecture_profile == "minimal_adaptive":
            revision_id = self.runtime.service.edit_decisions.current_revision_id()
            session = MinimalCandidateCriticSession(
                self.runtime.service,
                self.config,
                self.ledger,
                self.transport,
                initial_usage=self.usage,
            )
            started = time.monotonic()
            try:
                result = session.run(snapshot_id, revision_id)
            except BaseException:
                self.usage = self.usage.add(**session.usage.to_data())
                self.record_usage("critic", session.usage)
                self.record_agent_usage("candidate_critic", session.usage)
                self._record_stage_activity(
                    "critic", count=1, elapsed_seconds=time.monotonic() - started
                )
                raise
            self.usage = self.usage.add(**result.usage.to_data())
            self._critic_contract_corrections += result.correction_count
            self.record_usage("critic", result.usage)
            self.record_agent_usage("candidate_critic", result.usage)
            self._record_stage_activity(
                "critic", count=1, elapsed_seconds=time.monotonic() - started
            )
            return {
                "evidence_id": result.evidence_id,
                "status": result.status,
                "model_review": result.model_review,
                "decision_revision_id": result.decision_revision_id,
                "limitation": result.limitation,
            }
        session = CriticSession(
            self.runtime.service,
            self.config,
            self.ledger,
            self.transport,
            initial_usage=self.usage,
        )
        started = time.monotonic()
        try:
            result = session.run(snapshot_id)
        except BaseException:
            self._critic_contract_corrections += session.contract_correction_count
            self._critic_correction_signatures.extend(
                session.contract_correction_signatures
            )
            self.usage = self.usage.add(**session.usage.to_data())
            self.record_usage("critic", session.usage)
            self.record_agent_usage("candidate_critic", session.usage)
            self._record_stage_activity(
                "critic", elapsed_seconds=time.monotonic() - started
            )
            raise
        self.usage = self.usage.add(**result.usage.to_data())
        self._critic_contract_corrections += session.contract_correction_count
        self._critic_correction_signatures.extend(
            session.contract_correction_signatures
        )
        self.record_usage("critic", result.usage)
        self.record_agent_usage("candidate_critic", result.usage)
        self._record_stage_activity(
            "critic", elapsed_seconds=time.monotonic() - started
        )
        artifact = self.runtime.service.read_evidence(result.evidence_id)
        return {
            "evidence_id": result.evidence_id,
            "review": result.review,
            "finding_state": artifact.get("finding_state"),
        }

    def _run_decision_critic(self, revision_id: str) -> dict[str, object]:
        session = DecisionCriticSession(
            self.runtime.service,
            self.config,
            self.ledger,
            self.transport,
            initial_usage=self.usage,
        )
        started = time.monotonic()
        try:
            result = session.run(revision_id)
        except BaseException:
            self.usage = self.usage.add(**session.usage.to_data())
            self.record_usage("critic", session.usage)
            self.record_agent_usage("decision_critic", session.usage)
            self._record_stage_activity(
                "critic", count=1, elapsed_seconds=time.monotonic() - started
            )
            raise
        self.usage = self.usage.add(**result.usage.to_data())
        self.record_usage("critic", result.usage)
        self.record_agent_usage("decision_critic", result.usage)
        self._record_stage_activity(
            "critic", count=1, elapsed_seconds=time.monotonic() - started
        )
        return result.feedback()

    def _before_request_stop(self) -> OrchestrationResult | None:
        guard = self.runtime.service.budget_guard
        if guard is not None:
            try:
                guard.require_time_remaining()
            except WorkbenchFailure as error:
                return self._stop("wall_time_budget_exhausted", error)
        if (
            self.config.max_model_turns is not None
            and self.response_count >= self.config.max_model_turns
        ):
            return self._stop("model_turn_budget_exhausted")
        if self._estimated_cost() >= self.config.max_estimated_cost_usd:
            return self._stop("estimated_cost_budget_exhausted")
        remaining = self.config.max_estimated_cost_usd - self._estimated_cost()
        reserve = self.reserve_finalization_budget()
        input_cost = estimated_next_request_cost(
            self.config.prices,
            input_tokens=self._pending_input_estimate_tokens,
            cached_input_tokens=0,
            output_tokens=0,
        )
        if self._recovery_turns_remaining > 0:
            recovery_cost = estimated_next_request_cost(
                self.config.prices,
                input_tokens=self._pending_input_estimate_tokens,
                cached_input_tokens=0,
                output_tokens=self.config.recovery_max_output_tokens,
            )
            if remaining <= reserve + recovery_cost:
                return self._stop(
                    "recovery_budget_exhausted",
                    WorkbenchFailure(
                        "recovery_budget_exhausted",
                        "the aggregate ceiling cannot fit one recovery turn and re-review",
                        details={
                            "remaining_usd": remaining,
                            "recovery_estimate_usd": recovery_cost,
                            "critic_reserve_usd": reserve,
                        },
                    ),
                )
            return None
        if (
            self.config.run_mode != "off"
            and self.config.critic_enabled
            and remaining <= reserve + input_cost
        ):
            return self._stop("finalization_reserve_exhausted")
        return None

    def _bounded_max_output_tokens(self) -> int:
        remaining = (
            self.config.max_estimated_cost_usd
            - self._estimated_cost()
            - self.reserve_finalization_budget()
        )
        input_cost = estimated_next_request_cost(
            self.config.prices,
            input_tokens=self._pending_input_estimate_tokens,
            cached_input_tokens=0,
            output_tokens=0,
        )
        remaining -= input_cost
        output_price = self.config.prices.output_per_million
        affordable = math.floor(remaining * 1_000_000 / output_price)
        configured = (
            self.config.recovery_max_output_tokens
            if self._recovery_turns_remaining > 0
            else self.config.max_output_tokens_per_turn
        )
        return min(configured, max(0, affordable))

    def _response_usage(self, response: object) -> dict[str, int]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        details = getattr(usage, "input_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0)
        return {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached,
            "output_tokens": output_tokens,
        }

    def _response_event(
        self, response: object, *, latency_seconds: float
    ) -> dict[str, object]:
        return {
            "kind": "api_response",
            "turn": self.response_count,
            "response_id": getattr(response, "id", None),
            "status": getattr(response, "status", None),
            "latency_seconds": latency_seconds,
            "usage": self.usage.to_data(),
            "estimated_cost_usd": self._estimated_cost(),
            "output": [
                self._selected_item_data(item)
                for item in (getattr(response, "output", None) or [])
            ],
        }

    def _selected_item_data(self, item: object) -> dict[str, object]:
        result: dict[str, object] = {"type": getattr(item, "type", None)}
        for name in ("id", "call_id", "name", "arguments", "role", "status"):
            value = getattr(item, name, None)
            if value is not None:
                result[name] = value
        content = getattr(item, "content", None)
        if content is not None:
            result["content"] = [
                {
                    key: getattr(part, key)
                    for key in ("type", "text", "refusal")
                    if getattr(part, key, None) is not None
                }
                for part in content
            ]
        summary = getattr(item, "summary", None)
        if summary is not None:
            result["summary"] = [
                getattr(part, "text", str(part)) for part in summary
            ]
        return result

    def _has_refusal(self, response: object) -> bool:
        for item in getattr(response, "output", None) or []:
            if getattr(item, "type", None) == "refusal":
                return True
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    return True
        return False

    def _tool_failure_stop(
        self, name: object, error: WorkbenchFailure
    ) -> OrchestrationResult | None:
        if error.code == "worker_timeout":
            return self._stop("worker_timeout", error)
        if error.code == "worker_timeout_recovered":
            return None
        if error.code == "worker_restart_failed":
            return self._stop("worker_restart_failed", error)
        if error.code == "wall_time_budget_exhausted":
            return self._stop("wall_time_budget_exhausted", error)
        if error.code == "estimated_cost_budget_exhausted":
            return self._stop("estimated_cost_budget_exhausted", error)
        if error.code in {
            "intent_override_required",
            "critic_snapshot_mismatch",
            "unresolved_critic_findings",
            "critic_revision_required",
        }:
            return None
        if error.code.startswith("critic_"):
            return self._stop("critic_failed", error)
        if name == "finish_snapshot":
            return self._stop("finalization_failed", error)
        if error.code != "tool_protocol_error":
            return self._stop("tool_execution_failed", error)
        return None

    @staticmethod
    def _tool_error_output(
        call_id: object, error: WorkbenchFailure
    ) -> dict[str, object]:
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": json.dumps(
                {"ok": False, "result": None, "error": error.to_data()},
                sort_keys=True,
                separators=(",", ":"),
            ),
        }

    def _input_shape(self, items: list[dict[str, object]]) -> list[dict[str, object]]:
        shape: list[dict[str, object]] = []
        for item in items:
            content = item.get("content")
            shape.append(
                {
                    "type": item.get("type"),
                    "role": item.get("role"),
                    "call_id": item.get("call_id"),
                    "content_types": (
                        [part.get("type") for part in content]
                        if isinstance(content, list)
                        else []
                    ),
                }
            )
        return shape

    def _budget_status(self) -> dict[str, object] | None:
        guard = self.runtime.service.budget_guard
        return None if guard is None else guard.status()

    def _estimated_cost(self) -> float:
        return self.usage.estimated_cost_usd(self.config.prices)

    def reserve_finalization_budget(self) -> float:
        if self.config.run_mode == "off" or not self.config.critic_enabled:
            return 0.0
        if self.config.architecture_profile == "late_commitment_portfolio_v2":
            compact_packet = {
                "request_text": self.runtime.controller.store.task.request_text,
                "start_summary": self.runtime.controller.snapshots[0].summary.to_data(),
                "trial_count": len(self.runtime.controller.trials),
            }
            input_tokens = estimate_input_tokens(compact_packet)
            return 2.0 * self.config.measured_critic_reserve_usd(input_tokens)
        snapshot_id = self.runtime.controller.current.snapshot_id
        try:
            if not self.router.finish_requires_critic(
                json.dumps({"snapshot_id": snapshot_id})
            ):
                return 0.0
        except WorkbenchFailure:
            # Invalid or incomplete semantic state still requires a fresh review.
            pass
        if self.config.architecture_profile == "minimal_adaptive":
            try:
                decision = self.runtime.service.edit_decisions.read().to_data()
            except WorkbenchFailure:
                decision = None
            compact_packet = {
                "request_text": self.runtime.controller.store.task.request_text,
                "candidate_summary": self.runtime.controller.current.summary.to_data(),
                "edit_decision": decision,
            }
        else:
            compact_packet = {
                "request_text": self.runtime.controller.store.task.request_text,
                "candidate_summary": self.runtime.controller.current.summary.to_data(),
                "questions": self.runtime.controller.questions.current_state(),
                "obligations": [
                    item.to_data()
                    for item in self.runtime.controller.obligations.current
                ],
            }
        input_tokens = estimate_input_tokens(compact_packet)
        return self.config.measured_critic_reserve_usd(input_tokens)

    def record_usage(self, stage: str, usage: UsageTotals) -> None:
        current = self.stage_usage[stage]
        self.stage_usage[stage] = current.add(**usage.to_data())
        self.ledger.record_usage(stage, usage)
        costs = {
            name: value.estimated_cost_usd(self.config.prices)
            for name, value in self.stage_usage.items()
        }
        for warning in phase_warnings(
            costs, aggregate_limit_usd=self.config.max_estimated_cost_usd
        ):
            key = (str(warning["phase"]), float(warning["soft_target_usd"]))
            if key not in self._emitted_phase_warning_keys:
                self._emitted_phase_warning_keys.add(key)
                self.ledger.append({"kind": "phase_budget_warning", **warning})

    def record_agent_usage(self, agent_role: str, usage: UsageTotals) -> None:
        current = self.agent_usage[agent_role]
        self.agent_usage[agent_role] = current.add(**usage.to_data())
        self.ledger.record_agent_usage(agent_role, usage)

    def _record_late_review(self, phase: str, protocol, elapsed: float) -> None:
        role = (
            "selection_reviewer"
            if phase == "portfolio_selection"
            else "verification_reviewer"
        )
        self.usage = self.usage.add(**protocol.usage.to_data())
        self.record_usage("critic", protocol.usage)
        self.agent_usage[role] = self.agent_usage[role].add(
            **protocol.usage.to_data()
        )
        self._critic_contract_corrections += protocol.correction_count
        self._record_stage_activity("critic", count=1, elapsed_seconds=elapsed)

    def _record_stage_activity(
        self, stage: str, *, count: int = 0, elapsed_seconds: float = 0.0
    ) -> None:
        metrics = self.stage_metrics[stage]
        metrics["count"] = int(metrics["count"]) + count
        metrics["elapsed_seconds"] = float(metrics["elapsed_seconds"]) + max(
            0.0, elapsed_seconds
        )

    def _success(
        self, snapshot_id: str, final_paths: dict[str, object]
    ) -> OrchestrationResult:
        self._responsible_terminal_phase = "finalize"
        if self.config.run_mode == "off":
            self.ledger.append(
                {
                    "kind": "orchestration_stop",
                    "stop_reason": "development_mode_not_submittable",
                    "selected_snapshot_id": snapshot_id,
                    "final_paths": final_paths,
                    "submission_compatible": False,
                }
            )
            return self._result(
                success=False,
                stop_reason="development_mode_not_submittable",
                snapshot_id=snapshot_id,
                final_paths=final_paths,
            )
        self.ledger.append(
            {
                "kind": "orchestration_stop",
                "stop_reason": "finalized",
                "selected_snapshot_id": snapshot_id,
                "final_paths": final_paths,
            }
        )
        return self._result(
            success=True,
            stop_reason="finalized",
            snapshot_id=snapshot_id,
            final_paths=final_paths,
        )

    def _stop(
        self, reason: str, error: WorkbenchFailure | None = None
    ) -> OrchestrationResult:
        raw_error = None if error is None else error.to_data()
        sanitized_error = redact_secrets(raw_error)
        safe_error = sanitized_error if isinstance(sanitized_error, dict) else None
        self._responsible_terminal_phase = self._terminal_phase(reason)
        self.ledger.append(
            {
                "kind": "orchestration_stop",
                "stop_reason": reason,
                "error": safe_error,
            }
        )
        packet_started = time.monotonic()
        self._record_stage_activity("finalize", count=1)
        final_paths: dict[str, object] = {}
        if self.late_runtime is not None:
            try:
                fallback = self.late_runtime.promote_best_effort(reason)
                if fallback is not None:
                    final_paths = dict(fallback)
                    self.ledger.append(
                        {
                            "kind": "best_effort_submission",
                            "strict_outcome": reason,
                            "submission_outcome": "BEST_EFFORT",
                            "trial_id": fallback.get("trial_id"),
                            "snapshot_id": fallback.get("snapshot_id"),
                        }
                    )
                    self._record_stage_activity(
                        "finalize",
                        elapsed_seconds=time.monotonic() - packet_started,
                    )
                    return self._result(
                        success=True,
                        stop_reason=reason,
                        snapshot_id=str(fallback["snapshot_id"]),
                        final_paths=final_paths,
                        error=safe_error,
                        strict_outcome=reason,
                        submission_outcome="BEST_EFFORT",
                    )
            except BaseException as fallback_error:
                self.ledger.append(
                    {
                        "kind": "best_effort_submission_failed",
                        "strict_outcome": reason,
                        "error": f"{type(fallback_error).__name__}: {fallback_error}",
                    }
                )
        try:
            final_paths = self.runtime.controller.finalizer.materialize_failed_packet(
                reason,
                safe_error,
                audit={
                    "estimated_cost_usd": self._estimated_cost(),
                    "last_accepted_snapshot_id": (
                        self.runtime.controller.current.snapshot_id
                    ),
                    "stage_metrics": self.stage_metrics,
                    "stage_usage": {
                        stage: usage.to_data()
                        for stage, usage in self.stage_usage.items()
                    },
                    "agent_usage": {
                        role: usage.to_data()
                        for role, usage in self.agent_usage.items()
                    },
                    "usage": self.usage.to_data(),
                },
            )
        except WorkbenchFailure as packet_error:
            self.ledger.append(
                {
                    "kind": "failed_packet_error",
                    "stop_reason": reason,
                    "error": packet_error.to_data(),
                }
            )
        self._record_stage_activity(
            "finalize",
            elapsed_seconds=time.monotonic() - packet_started,
        )
        return self._result(
            success=False,
            stop_reason=reason,
            snapshot_id=self.runtime.controller.current.snapshot_id,
            final_paths=final_paths,
            error=safe_error,
        )

    def _result(
        self,
        *,
        success: bool,
        stop_reason: str,
        snapshot_id: str | None = None,
        final_paths: dict[str, object] | None = None,
        error: dict[str, object] | None = None,
        strict_outcome: str | None = None,
        submission_outcome: str | None = None,
    ) -> OrchestrationResult:
        case_root = self.runtime.controller.store.root
        rendered_paths = {
            path.resolve() for path in case_root.rglob("*.png") if path.is_file()
        }
        if final_paths is not None:
            views = final_paths.get("views")
            if isinstance(views, dict):
                rendered_paths.update(
                    Path(str(path)).resolve()
                    for path in views.values()
                    if Path(str(path)).is_file()
                )
        self.stage_metrics["render"]["count"] = max(
            int(self.stage_metrics["render"]["count"]), len(rendered_paths)
        )
        result = OrchestrationResult(
            success=success,
            stop_reason=stop_reason,
            run_mode=self.config.run_mode,
            submission_compatible=(
                success and self.config.run_mode in {"strict", "submission"}
            ),
            usage=self.usage,
            estimated_cost_usd=self._estimated_cost(),
            case_root=str(case_root),
            selected_snapshot_id=snapshot_id,
            final_paths=final_paths or {},
            response_count=self.response_count,
            trial_count=len(self.runtime.controller.trials),
            render_count=len(list((case_root / "renders").glob("r-*.png"))),
            stage_usage={
                stage: usage.to_data() for stage, usage in self.stage_usage.items()
            },
            agent_usage={
                role: usage.to_data() for role, usage in self.agent_usage.items()
            },
            stage_metrics={
                stage: dict(metrics) for stage, metrics in self.stage_metrics.items()
            },
            critic_contract_corrections=self._critic_contract_corrections,
            critic_correction_signatures=tuple(
                dict.fromkeys(self._critic_correction_signatures)
            ),
            finalization_state_history=tuple(self._finalization_state_history),
            last_progress_event=(
                None
                if self._last_progress_event is None
                else dict(self._last_progress_event)
            ),
            recovery_budget={
                "max_output_tokens": self.config.recovery_max_output_tokens,
                "turns_remaining": self._recovery_turns_remaining,
                "critic_reserve_usd": self.reserve_finalization_budget(),
            },
            responsible_terminal_phase=self._responsible_terminal_phase,
            strict_outcome=("VERIFIED" if success else stop_reason)
            if strict_outcome is None
            else strict_outcome,
            submission_outcome=("VERIFIED" if success else "NO_VALID_MODIFICATION")
            if submission_outcome is None
            else submission_outcome,
            error=error,
        )
        self.ledger.append(
            {
                "kind": "orchestration_stage_metrics",
                "metrics": result.stage_metrics,
            }
        )
        return result

    @staticmethod
    def _terminal_phase(reason: str) -> str:
        if reason.startswith("scout_"):
            return "scout"
        if reason.startswith("critic_") or reason in {
            "strict_blocked_by_critic",
            "submission_selection_required",
        }:
            return "critic"
        if reason.startswith("recovery_"):
            return "recovery"
        if reason.startswith("final") or reason == "finalized":
            return "finalize"
        if reason.startswith("render") or reason == "initialization_failed":
            return "render"
        return "solver"
