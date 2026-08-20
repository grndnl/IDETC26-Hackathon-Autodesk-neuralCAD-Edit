"""Fresh read-only Responses session for interpretation and design intent."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .context import WorkbenchService
from .contracts import WorkbenchFailure
from .critic import _image_part
from .critic_tools import OPENAI_CRITIC_TOOLS, CriticToolRouter
from .interpretation import (
    SCOUT_FORMAT,
    SCOUT_PROMPT,
    SCOUT_PROMPT_VERSION,
    parse_scout_response,
)
from .openai_config import OpenAIOrchestratorConfig, UsageTotals
from .rendering import render_step_views
from .run_ledger import RunLedger


class ScoutTransport(Protocol):
    def create_response(self, **kwargs: object) -> object: ...


@dataclass(frozen=True, slots=True)
class ScoutSessionResult:
    evidence_id: str
    report: dict[str, object]
    response_ids: tuple[str, ...]
    tool_call_count: int
    usage: UsageTotals
    evidence_manifest: dict[str, object]
    artifact_path: Path


def build_scout_input(
    service: WorkbenchService,
    *,
    scout_root: Path,
    views: tuple[str, ...],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    controller = service.controller
    start = controller.snapshots[0]
    guard = service.budget_guard
    if guard is not None:
        for _ in views:
            guard.reserve_dispatch("critic_render")
    start_render_root = scout_root / "start"
    start_render_root.mkdir(parents=True, exist_ok=True)
    paths = render_step_views(
        start.step_path,
        start_render_root,
        views=views,
        size=controller.finalizer.render_size,
        python_executable=controller.finalizer.python_executable,
        timeout_seconds=controller.finalizer.render_timeout_seconds,
        failure_code="scout_render_failure",
    )
    evidence = {
        "observation_type": "cad_interpretation_scout",
        "request_text": controller.store.task.request_text,
        "request_type": controller.store.task.request_type,
        "start_snapshot_id": start.snapshot_id,
        "start_summary": start.summary.to_data(),
        "start_validation": start.validation.to_data(),
        "available_start_evidence_ids": {
            "xcaf_metadata": service.start_metadata_evidence()["evidence_id"],
        },
        "views": list(views),
        "tool_guidance": (
            "Use START for geometry tools. START and CANDIDATE are deliberately "
            "bound to the same immutable starting snapshot in this read-only session."
        ),
    }
    content: list[dict[str, object]] = [
        {
            "type": "input_text",
            "text": json.dumps(evidence, sort_keys=True, separators=(",", ":")),
        }
    ]
    for view in views:
        content.append(
            {
                "type": "input_text",
                "text": json.dumps(
                    {"image_role": "starting", "view": view},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
        )
        content.append(_image_part(paths[view]))
    (scout_root / "evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return [{"role": "user", "content": content}], evidence


class ScoutSession:
    def __init__(
        self,
        service: WorkbenchService,
        config: OpenAIOrchestratorConfig,
        ledger: RunLedger,
        transport: ScoutTransport,
        *,
        initial_usage: UsageTotals,
    ) -> None:
        self.service = service
        self.config = config
        self.ledger = ledger
        self.transport = transport
        self.initial_usage = initial_usage
        self.usage = UsageTotals()

    def run(self) -> ScoutSessionResult:
        controller = self.service.controller
        start = controller.snapshots[0]
        evidence_id = self.service.allocate_scout_evidence_id()
        scout_root = controller.store.root / "interpretation" / evidence_id
        scout_root.mkdir(parents=True)
        scout_input, initial_evidence = build_scout_input(
            self.service,
            scout_root=scout_root,
            views=self.config.scout_views,
        )
        router = CriticToolRouter(
            self.service,
            start_snapshot_id=start.snapshot_id,
            candidate_snapshot_id=start.snapshot_id,
            max_output_chars=self.config.max_tool_output_chars,
            artifact_root=scout_root,
        )
        pending_input = scout_input
        previous_response_id: str | None = None
        response_ids: list[str] = []
        tool_call_count = 0
        interactive_evidence: list[dict[str, object]] = []
        parse_diagnostics: list[dict[str, object]] = []
        correction_attempt_count = 0

        while True:
            guard = self.service.budget_guard
            if guard is not None:
                guard.require_time_remaining()
            max_output_tokens = self._max_output_tokens()
            if max_output_tokens <= 0:
                raise WorkbenchFailure(
                    "estimated_cost_budget_exhausted",
                    "no cost budget remains for the interpretation scout",
                )
            request: dict[str, object] = {
                "model": self.config.model,
                "reasoning": {
                    "effort": self.config.scout_reasoning_effort,
                    "summary": self.config.reasoning_summary,
                },
                "instructions": SCOUT_PROMPT,
                "input": pending_input,
                "tools": OPENAI_CRITIC_TOOLS,
                "parallel_tool_calls": False,
                "text": {"format": SCOUT_FORMAT},
                "store": self.config.store,
                "max_output_tokens": max_output_tokens,
                "metadata": {
                    "task_id": controller.store.task.task_id,
                    "scout_prompt_version": SCOUT_PROMPT_VERSION,
                    "start_snapshot_id": start.snapshot_id,
                },
            }
            if previous_response_id is not None:
                request["previous_response_id"] = previous_response_id
            self.ledger.append(
                {
                    "kind": "scout_api_request",
                    "previous_response_id": previous_response_id,
                    "model": self.config.model,
                    "reasoning_effort": self.config.scout_reasoning_effort,
                    "max_output_tokens": max_output_tokens,
                    "input_item_count": len(pending_input),
                }
            )
            self.ledger.record_api_request("scout", request)
            started = time.monotonic()
            try:
                response = self.transport.create_response(**request)
            except KeyboardInterrupt:
                raise
            except Exception as error:
                raise WorkbenchFailure(
                    "scout_api_error", f"{type(error).__name__}: {error}"
                ) from error
            self.ledger.record_api_response("scout", response)
            latency = max(0.0, time.monotonic() - started)
            if getattr(response, "status", None) != "completed":
                raise WorkbenchFailure(
                    "scout_api_incomplete",
                    "scout Responses API call did not complete",
                    details={"status": getattr(response, "status", None)},
                )
            if self._has_refusal(response):
                raise WorkbenchFailure("scout_refusal", "scout refused interpretation")
            increment = self._response_usage(response)
            try:
                self.usage = self.usage.add(**increment)
            except ValueError as error:
                raise WorkbenchFailure("invalid_api_usage", str(error)) from error
            response_id = getattr(response, "id", None)
            if not isinstance(response_id, str) or not response_id:
                raise WorkbenchFailure(
                    "scout_api_incomplete", "scout response has no response ID"
                )
            response_ids.append(response_id)
            output = list(getattr(response, "output", None) or [])
            calls = [
                item for item in output if getattr(item, "type", None) == "function_call"
            ]
            self.ledger.append(
                {
                    "kind": "scout_api_response",
                    "response_id": response_id,
                    "status": getattr(response, "status", None),
                    "latency_seconds": latency,
                    "function_call_count": len(calls),
                    "usage_increment": increment,
                    "scout_usage": self.usage.to_data(),
                    "estimated_cost_usd": self._combined_usage().estimated_cost_usd(
                        self.config.prices
                    ),
                }
            )
            if calls:
                next_input: list[dict[str, object]] = []
                image_paths: list[Path] = []
                for call in calls:
                    execution = router.execute(
                        getattr(call, "call_id", None),
                        getattr(call, "name", None),
                        getattr(call, "arguments", None),
                    )
                    tool_call_count += 1
                    next_input.append(execution.response_item())
                    image_paths.extend(execution.image_paths)
                    record = {
                        "call_id": execution.call_id,
                        "name": execution.name,
                        "output": execution.output,
                        "images": [str(path) for path in execution.image_paths],
                    }
                    interactive_evidence.append(record)
                    self.ledger.append({"kind": "scout_tool_execution", **record})
                    self.ledger.append_transcript(
                        "scout", {"kind": "tool_execution", **record}
                    )
                if image_paths:
                    content: list[dict[str, object]] = [
                        {
                            "type": "input_text",
                            "text": json.dumps(
                                {
                                    "observation_type": "scout_tool_images",
                                    "paths": [str(path) for path in image_paths],
                                },
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                        }
                    ]
                    content.extend(_image_part(path) for path in image_paths)
                    next_input.append({"role": "user", "content": content})
                pending_input = next_input
                previous_response_id = response_id
                continue

            fallback = False
            try:
                report = parse_scout_response(response)
            except WorkbenchFailure as error:
                if error.code != "scout_invalid_response":
                    raise
                diagnostic = {
                    "response_id": response_id,
                    "error": error.to_data(),
                }
                parse_diagnostics.append(diagnostic)
                self.ledger.append({"kind": "scout_response_rejected", **diagnostic})
                if correction_attempt_count >= self.config.scout_correction_limit:
                    report = _fallback_report(controller.store.task.request_text)
                    fallback = True
                    self.ledger.append(
                        {
                            "kind": "scout_contract_fallback",
                            "response_id": response_id,
                            "correction_attempt_count": correction_attempt_count,
                            "parse_diagnostic_count": len(parse_diagnostics),
                        }
                    )
                else:
                    correction_attempt_count += 1
                    pending_input = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": json.dumps(
                                        {
                                            "observation_type": "scout_contract_correction",
                                            "error": error.to_data(),
                                            "instruction": (
                                                "Return a complete corrected scout JSON object. "
                                                "Preserve materially distinct interpretation "
                                                "coverage, factorize independent questions, and "
                                                "make every reference internally consistent."
                                            ),
                                        },
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ),
                                }
                            ],
                        }
                    ]
                    previous_response_id = response_id
                    continue
            artifact_path = scout_root / "report.json"
            evidence_manifest = {
                "initial": initial_evidence,
                "interactive": interactive_evidence,
            }
            artifact = {
                "evidence_id": evidence_id,
                "path": str(artifact_path),
                "scout_prompt_version": SCOUT_PROMPT_VERSION,
                "model": self.config.model,
                "reasoning_effort": self.config.scout_reasoning_effort,
                "start_snapshot_id": start.snapshot_id,
                "response_ids": response_ids,
                "tool_call_count": tool_call_count,
                "evidence_manifest": evidence_manifest,
                "report": report,
                "request_text": controller.store.task.request_text,
                "fallback": fallback,
                "correction_attempt_count": correction_attempt_count,
                "parse_diagnostics": parse_diagnostics,
                "usage": self.usage.to_data(),
                "estimated_run_cost_usd": self._combined_usage().estimated_cost_usd(
                    self.config.prices
                ),
            }
            content = json.dumps(
                artifact, indent=2, sort_keys=True, ensure_ascii=False
            ) + "\n"
            _write_new_text(artifact_path, content)
            content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
            self.service.register_scout_evidence(
                evidence_id, artifact, artifact_path, content_sha256
            )
            material_questions = report["material_questions"]
            if material_questions:
                controller.questions.register_questions(
                    evidence_id,
                    material_questions,
                    evidence_exists=self.service.evidence_exists,
                )
            self.service.refresh_shadow_contract(report)
            controller.store.append_event(
                {
                    "kind": "scout_registered",
                    "evidence_id": evidence_id,
                    "start_snapshot_id": start.snapshot_id,
                    "material_ambiguity": report["ambiguity"]["material"],
                    "fallback": fallback,
                    "path": str(artifact_path),
                    "content_sha256": content_sha256,
                }
            )
            return ScoutSessionResult(
                evidence_id=evidence_id,
                report=report,
                response_ids=tuple(response_ids),
                tool_call_count=tool_call_count,
                usage=self.usage,
                evidence_manifest=evidence_manifest,
                artifact_path=artifact_path,
            )

    def _combined_usage(self) -> UsageTotals:
        return self.initial_usage.add(**self.usage.to_data())

    def _max_output_tokens(self) -> int:
        remaining = (
            self.config.max_estimated_cost_usd
            - self._combined_usage().estimated_cost_usd(self.config.prices)
            - self.config.final_critic_reserve_usd()
        )
        affordable = math.floor(
            remaining * 1_000_000 / self.config.prices.output_per_million
        )
        return min(self.config.scout_max_output_tokens, max(0, affordable))

    @staticmethod
    def _response_usage(response: object) -> dict[str, int]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
        details = getattr(usage, "input_tokens_details", None)
        return {
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "cached_input_tokens": int(getattr(details, "cached_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        }

    @staticmethod
    def _has_refusal(response: object) -> bool:
        for item in getattr(response, "output", None) or []:
            if getattr(item, "type", None) == "refusal":
                return True
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    return True
        return False


def _fallback_report(request_text: str) -> dict[str, object]:
    return {
        "ambiguity": {
            "material": True,
            "dimensions": ["UNKNOWN"],
            "rationale": (
                "The interpretation scout did not produce a valid complete report "
                "within the bounded correction allowance."
            ),
        },
        "referent_hypotheses": [],
        "geometric_hypotheses": [],
        "intent_model": {
            "intended_outcome": request_text,
            "claims": [],
            "must_be_true": [],
            "must_not_happen": [],
            "whole_object_considerations": [],
            "uncertainties": [
                "No validated interpretation report is available."
            ],
        },
        "behavioral_predictions": [],
        "discriminating_evidence_needed": [],
        "material_questions": [
            {
                "dimension": "UNKNOWN",
                "intent_strength": "SPECULATIVE",
                "decision_materiality": "GEOMETRY_CHANGING",
                "statement": (
                    "The interpretation scout did not produce a valid complete report."
                ),
                "blocking": True,
                "related_hypothesis_ids": [],
                "alternatives": [],
            }
        ],
    }


def _write_new_text(path: Path, content: str) -> None:
    if path.exists():
        raise WorkbenchFailure(
            "artifact_exists",
            "refusing to overwrite an existing scout artifact",
            details={"path": str(path)},
        )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)
