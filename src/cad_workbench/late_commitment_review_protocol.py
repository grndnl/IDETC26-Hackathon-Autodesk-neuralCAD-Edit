"""Bounded fresh-context protocol shared by late-commitment Reviewer phases."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Mapping, Protocol, Sequence

from .critic import _image_part
from .critic_tools import CriticToolRouter
from .openai_config import OpenAIOrchestratorConfig, UsageTotals
from .run_budget import estimate_input_tokens, estimated_next_request_cost
from .run_ledger import RunLedger, redact_secrets

ReviewPhase = Literal["portfolio_selection", "trial_verification"]
_PHASES = frozenset({"portfolio_selection", "trial_verification"})
_PROMPTS = {
    "portfolio_selection": (
        "Independently compare the anonymous immutable CAD alternatives against "
        "the literal request and starting model. Use only read-only tools and "
        "return the required closed-schema selection disposition."
    ),
    "trial_verification": (
        "Independently verify the one exact immutable CAD trial against the "
        "literal request, selected semantic signature, and inherited issues. "
        "Use only read-only tools and return the required closed-schema verdict."
    ),
}


def allocate_review_artifact_root(
    case_root: Path, phase: ReviewPhase
) -> Path:
    """Allocate one create-only artifact namespace per fresh review session."""

    if phase not in _PHASES:
        raise ValueError("review phase is invalid")
    phase_root = Path(case_root) / "critic" / phase
    phase_root.mkdir(parents=True, exist_ok=True)
    for sequence in range(1_000_000):
        session_id = f"session-{sequence:06d}"
        session_root = phase_root / session_id
        try:
            session_root.mkdir()
        except FileExistsError:
            continue
        record = {
            "schema_version": 1,
            "session_id": session_id,
            "review_phase": phase,
        }
        with (session_root / "session.json").open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        return session_root
    raise RuntimeError("review artifact session namespace is exhausted")


class ReviewTransport(Protocol):
    def create_response(self, **kwargs: object) -> object: ...


@dataclass(frozen=True, slots=True)
class ReviewProtocolResult:
    phase: ReviewPhase
    status: str
    payload: Mapping[str, object] | None
    response_ids: tuple[str, ...]
    usage: UsageTotals
    tool_call_count: int
    tool_calls: tuple[Mapping[str, object], ...]
    correction_count: int
    infrastructure_retry_count: int
    limitation_code: str | None
    limitation: str | None


class ReviewProtocol:
    def __init__(
        self,
        config: OpenAIOrchestratorConfig,
        ledger: RunLedger,
        transport: ReviewTransport,
        *,
        initial_usage: UsageTotals | None = None,
    ) -> None:
        self.config = config
        self.ledger = ledger
        self.transport = transport
        self.initial_usage = initial_usage or UsageTotals()

    def run(
        self,
        *,
        phase: ReviewPhase,
        packet: Mapping[str, object],
        tools: Sequence[Mapping[str, object]],
        router: CriticToolRouter,
        validator: Callable[[object], Mapping[str, object]],
        response_format: Mapping[str, object] | None = None,
        instructions: str | None = None,
        input_parts: Sequence[Mapping[str, object]] = (),
    ) -> ReviewProtocolResult:
        if phase not in _PHASES:
            raise ValueError("review phase is invalid")
        agent_role = (
            "selection_reviewer"
            if phase == "portfolio_selection"
            else "verification_reviewer"
        )
        immutable_packet = json.loads(
            json.dumps(packet, ensure_ascii=False, sort_keys=True)
        )
        tool_specs = [dict(tool) for tool in tools]
        immutable_parts = json.loads(
            json.dumps(list(input_parts), ensure_ascii=False, sort_keys=True)
        )
        usage = UsageTotals()
        response_ids: list[str] = []
        tool_records: list[dict[str, object]] = []
        correction_count = 0
        infrastructure_retry_count = 0
        pending_input = _packet_input(immutable_packet, immutable_parts)
        previous_response_id: str | None = None

        def result(
            status: str,
            payload: Mapping[str, object] | None,
            limitation_code: str | None = None,
            limitation: str | None = None,
        ) -> ReviewProtocolResult:
            return ReviewProtocolResult(
                phase,
                status,
                payload,
                tuple(response_ids),
                usage,
                len(tool_records),
                tuple(tool_records),
                correction_count,
                infrastructure_retry_count,
                limitation_code,
                limitation,
            )

        try:
            while True:
                max_output_tokens = self._max_output_tokens(usage, pending_input)
                if max_output_tokens <= 0:
                    return result(
                        "UNAVAILABLE",
                        None,
                        "COST_BUDGET_EXHAUSTED",
                        "No estimated Reviewer output-token budget remains.",
                    )
                request: dict[str, object] = {
                    "model": self.config.model,
                    "reasoning": {
                        "effort": self.config.critic_reasoning_effort,
                        "summary": self.config.reasoning_summary,
                    },
                    "instructions": instructions or _PROMPTS[phase],
                    "input": pending_input,
                    "tools": [
                        spec
                        for spec in tool_specs
                        if getattr(router, "analysis_tools_available", True)
                        or spec.get("name")
                        not in {"critic_python_exec", "critic_python_eval"}
                    ],
                    "parallel_tool_calls": False,
                    "store": self.config.store,
                    "max_output_tokens": max_output_tokens,
                    "metadata": {
                        "review_phase": phase,
                        "architecture_profile": self.config.architecture_profile,
                    },
                }
                if response_format is not None:
                    request["text"] = {"format": dict(response_format)}
                if previous_response_id is not None:
                    request["previous_response_id"] = previous_response_id
                self.ledger.append(
                    {
                        "kind": "late_commitment_review_api_request",
                        "review_phase": phase,
                        "previous_response_id": previous_response_id,
                        "correction_count": correction_count,
                        "infrastructure_retry_count": infrastructure_retry_count,
                    }
                )
                self.ledger.record_api_request(agent_role, request)
                started = time.monotonic()
                try:
                    response = self.transport.create_response(**request)
                except KeyboardInterrupt:
                    raise
                except Exception as error:
                    if (
                        infrastructure_retry_count
                        < self.config.review_protocol_retry_limit
                    ):
                        infrastructure_retry_count += 1
                        pending_input = _packet_input(immutable_packet, immutable_parts)
                        previous_response_id = None
                        self._record_infrastructure_retry(phase, error)
                        continue
                    return result(
                        "UNAVAILABLE",
                        None,
                        "REVIEW_INFRASTRUCTURE_UNAVAILABLE",
                        _sanitized_limitation(error),
                    )
                self.ledger.record_api_response(agent_role, response)
                usage = _add_response_usage(usage, response)
                response_id = getattr(response, "id", None)
                if isinstance(response_id, str) and response_id:
                    response_ids.append(response_id)
                self.ledger.append(
                    {
                        "kind": "late_commitment_review_api_response",
                        "review_phase": phase,
                        "response_id": response_id,
                        "status": getattr(response, "status", None),
                        "latency_seconds": max(0.0, time.monotonic() - started),
                        "usage_total": usage.to_data(),
                        "agent_role": agent_role,
                    }
                )
                protocol_error: Exception | None = None
                if getattr(response, "status", None) != "completed":
                    protocol_error = ValueError(
                        f"review response status was {getattr(response, 'status', None)!r}"
                    )
                elif not isinstance(response_id, str) or not response_id:
                    protocol_error = ValueError("review response has no ID")
                elif _has_refusal(response):
                    protocol_error = ValueError("Reviewer refused the required review")
                if protocol_error is not None:
                    if correction_count >= 1:
                        return result(
                            "UNAVAILABLE",
                            None,
                            "REVIEW_PROTOCOL_UNAVAILABLE",
                            _sanitized_limitation(protocol_error),
                        )
                    correction_count += 1
                    pending_input = _correction_input(
                        immutable_packet, protocol_error, immutable_parts
                    )
                    previous_response_id = None
                    continue

                calls = [
                    item
                    for item in (getattr(response, "output", None) or [])
                    if getattr(item, "type", None) == "function_call"
                ]
                if calls:
                    next_input: list[dict[str, object]] = []
                    image_paths: list[Path] = []
                    try:
                        for call in calls:
                            execution = router.execute(
                                getattr(call, "call_id", None),
                                getattr(call, "name", None),
                                getattr(call, "arguments", None),
                            )
                            next_input.append(execution.response_item())
                            image_paths.extend(execution.image_paths)
                            record = {
                                "call_id": execution.call_id,
                                "name": execution.name,
                                "arguments": json.loads(
                                    execution.canonical_arguments
                                ),
                                "output": execution.output,
                                "images": [str(path) for path in execution.image_paths],
                            }
                            tool_records.append(record)
                            self.ledger.append_transcript(
                                agent_role,
                                {
                                    "kind": "tool_execution",
                                    "review_phase": phase,
                                    **record,
                                },
                            )
                            self.ledger.append(
                                {
                                    "kind": "late_commitment_review_tool_execution",
                                    "review_phase": phase,
                                    "agent_role": agent_role,
                                    **record,
                                }
                            )
                    except KeyboardInterrupt:
                        raise
                    except Exception as error:
                        if (
                            infrastructure_retry_count
                            < self.config.review_protocol_retry_limit
                        ):
                            infrastructure_retry_count += 1
                            pending_input = _packet_input(
                                immutable_packet, immutable_parts
                            )
                            previous_response_id = None
                            self._record_infrastructure_retry(phase, error)
                            continue
                        return result(
                            "UNAVAILABLE",
                            None,
                            "REVIEW_INFRASTRUCTURE_UNAVAILABLE",
                            _sanitized_limitation(error),
                        )
                    if image_paths:
                        next_input.append(
                            {
                                "role": "user",
                                "content": [_image_part(path) for path in image_paths],
                            }
                        )
                    pending_input = next_input
                    previous_response_id = response_id
                    continue

                try:
                    validated = dict(validator(response))
                except (TypeError, ValueError) as error:
                    if correction_count >= 1:
                        return result(
                            "UNAVAILABLE",
                            None,
                            "REVIEW_PROTOCOL_UNAVAILABLE",
                            _sanitized_limitation(error),
                        )
                    correction_count += 1
                    pending_input = _correction_input(
                        immutable_packet, error, immutable_parts
                    )
                    previous_response_id = None
                    continue
                return result("VALIDATED", validated)
        finally:
            self.ledger.record_agent_usage(agent_role, usage, review_phase=phase)
            router.close()

    def _max_output_tokens(
        self,
        usage: UsageTotals,
        pending_input: list[dict[str, object]],
    ) -> int:
        combined = self.initial_usage.add(**usage.to_data())
        remaining = self.config.max_estimated_cost_usd - combined.estimated_cost_usd(
            self.config.prices
        )
        remaining -= estimated_next_request_cost(
            self.config.prices,
            input_tokens=estimate_input_tokens(pending_input),
            cached_input_tokens=0,
            output_tokens=0,
        )
        affordable = math.floor(
            remaining * 1_000_000 / self.config.prices.output_per_million
        )
        return min(self.config.critic_max_output_tokens, max(0, affordable))

    def _record_infrastructure_retry(
        self, phase: ReviewPhase, error: BaseException
    ) -> None:
        self.ledger.append(
            {
                "kind": "late_commitment_review_infrastructure_retry",
                "review_phase": phase,
                "limitation": _sanitized_limitation(error),
            }
        )


def _packet_input(
    packet: Mapping[str, object],
    input_parts: Sequence[Mapping[str, object]] = (),
) -> list[dict[str, object]]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": json.dumps(
                        {"review_packet": packet},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
                *[dict(part) for part in input_parts],
            ],
        }
    ]


def _correction_input(
    packet: Mapping[str, object],
    error: BaseException,
    input_parts: Sequence[Mapping[str, object]] = (),
) -> list[dict[str, object]]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": json.dumps(
                        {
                            "review_packet": packet,
                            "contract_correction": {
                                "error": _sanitized_limitation(error),
                                "instruction": (
                                    "Re-review the same immutable packet and return one "
                                    "valid closed-schema response."
                                ),
                            },
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
                *[dict(part) for part in input_parts],
            ],
        }
    ]


def _add_response_usage(usage: UsageTotals, response: object) -> UsageTotals:
    response_usage = getattr(response, "usage", None)
    if response_usage is None:
        return usage
    details = getattr(response_usage, "input_tokens_details", None)
    return usage.add(
        input_tokens=int(getattr(response_usage, "input_tokens", 0) or 0),
        cached_input_tokens=int(getattr(details, "cached_tokens", 0) or 0),
        output_tokens=int(getattr(response_usage, "output_tokens", 0) or 0),
    )


def _has_refusal(response: object) -> bool:
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) == "refusal":
            return True
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "refusal":
                return True
    return False


def response_text(response: object) -> str:
    value = getattr(response, "output_text", None)
    if isinstance(value, str) and value.strip():
        return value
    pieces: list[str] = []
    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "output_text":
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    pieces.append(text)
    return "".join(pieces)


def _sanitized_limitation(error: BaseException) -> str:
    raw = f"{type(error).__name__}: {error}"
    sanitized = redact_secrets({"limitation": raw})["limitation"]
    return str(sanitized)[:2000]
