"""Provider-independent aggregation of persisted model-call evidence."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .models import TokenUsage


def token_usage_from_trace(output_dir: Path) -> TokenUsage | None:
    """Aggregate every secret-free ``*model_call*.json`` beneath a trace."""

    calls = []
    for path in sorted(output_dir.rglob("*model_call*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            calls.append(value)
    return token_usage_from_payloads(calls) if calls else None


def token_usage_from_payloads(calls: Iterable[dict[str, Any]]) -> TokenUsage:
    records = tuple(calls)
    return TokenUsage(
        model_calls=len(records),
        input_tokens=sum(
            _usage_value(record, "input_tokens", "prompt_tokens") for record in records
        ),
        output_tokens=sum(
            _usage_value(record, "output_tokens", "completion_tokens")
            for record in records
        ),
        duration_ms=sum(_integer(record.get("duration_ms")) for record in records),
        errors=sum(record.get("error") is not None for record in records),
        cost_estimate=None,
    )


def sum_token_usage(usages: Iterable[TokenUsage | None]) -> TokenUsage | None:
    present = tuple(usage for usage in usages if usage is not None)
    if not present:
        return None
    return TokenUsage(
        model_calls=sum(usage.model_calls for usage in present),
        input_tokens=sum(usage.input_tokens for usage in present),
        output_tokens=sum(usage.output_tokens for usage in present),
        duration_ms=sum(usage.duration_ms for usage in present),
        errors=sum(usage.errors for usage in present),
        cost_estimate=None,
    )


def _usage_value(record: dict[str, Any], *names: str) -> int:
    usage = record.get("usage")
    if not isinstance(usage, dict):
        return 0
    for name in names:
        value = usage.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def _integer(value: object) -> int:
    return (
        int(value)
        if isinstance(value, int | float) and not isinstance(value, bool)
        else 0
    )
