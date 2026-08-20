"""Measured request estimates and soft phase targets for autonomous runs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence

from .openai_config import PriceSchedule, UsageTotals

PHASE_BUDGET_SHARES: Mapping[str, float] = {
    "scout": 0.15,
    "solver": 0.50,
    "critic": 0.20,
    "recovery": 0.15,
}


def estimated_next_request_cost(
    prices: PriceSchedule,
    *,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate one request using the same cached-input semantics as usage."""

    return UsageTotals(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
    ).estimated_cost_usd(prices)


def estimate_input_tokens(
    items: Sequence[Mapping[str, object]] | Mapping[str, object],
    *,
    tokens_per_text_character: float = 0.25,
    image_token_allowance: int = 1024,
) -> int:
    """Conservatively estimate text plus image inputs without billing claims."""

    if not math.isfinite(tokens_per_text_character) or tokens_per_text_character <= 0:
        raise ValueError("tokens_per_text_character must be positive and finite")
    text_characters = 0
    image_count = 0

    def visit(value: object) -> None:
        nonlocal text_characters, image_count
        if isinstance(value, str):
            if value.startswith("data:image/"):
                image_count += 1
            else:
                text_characters += len(value)
        elif isinstance(value, Mapping):
            if value.get("type") in {"input_image", "image_url"}:
                image_count += 1
                for key, item in value.items():
                    if key not in {"image_url", "url"}:
                        visit(item)
            else:
                for item in value.values():
                    visit(item)
        elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
            for item in value:
                visit(item)

    visit(items)
    structural = len(json.dumps(items, default=str, separators=(",", ":"))) // 32
    return max(
        1,
        math.ceil(text_characters * tokens_per_text_character)
        + image_count * image_token_allowance
        + structural,
    )


def phase_warnings(
    stage_costs: Mapping[str, float], *, aggregate_limit_usd: float
) -> tuple[dict[str, object], ...]:
    """Return advisory overshare records; these never authorize a hard stop."""

    warnings: list[dict[str, object]] = []
    for stage, share in PHASE_BUDGET_SHARES.items():
        cost = float(stage_costs.get(stage, 0.0))
        target = aggregate_limit_usd * share
        if cost > target:
            warnings.append(
                {"phase": stage, "cost_usd": cost, "soft_target_usd": target}
            )
    return tuple(warnings)
