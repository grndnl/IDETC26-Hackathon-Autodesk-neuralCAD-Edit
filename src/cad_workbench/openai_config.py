"""Immutable configuration and token accounting for OpenAI workbench runs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Mapping

SUPPORTED_OPENAI_MODELS = ("gpt-5.6-terra", "gpt-5.6-sol")
RUN_MODES = ("strict", "submission", "off")
ARCHITECTURE_PROFILES = (
    "legacy",
    "minimal_adaptive",
    "late_commitment_portfolio_v2",
)
RunMode = Literal["strict", "submission", "off"]
ArchitectureProfile = Literal[
    "legacy", "minimal_adaptive", "late_commitment_portfolio_v2"
]
SCORE_FIRST_MODEL = "gpt-5.6-sol"
SCORE_FIRST_ARCHITECTURE_PROFILE = "late_commitment_portfolio_v2"
SCORE_FIRST_MAX_ESTIMATED_COST_USD = 10.0
SCORE_FIRST_CAMPAIGN_CONCURRENCY = 5


def _require_positive(name: str, value: int | float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    if not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


@dataclass(frozen=True, slots=True)
class PriceSchedule:
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float
    effective_date: str

    def __post_init__(self) -> None:
        for name in (
            "input_per_million",
            "cached_input_per_million",
            "output_per_million",
        ):
            _require_positive(name, getattr(self, name))
        if not isinstance(self.effective_date, str) or not self.effective_date.strip():
            raise ValueError("effective_date must be a non-empty string")

    @classmethod
    def terra_2026_08_14(cls) -> "PriceSchedule":
        return cls(2.50, 0.25, 15.00, "2026-08-14")

    @classmethod
    def sol_2026_08_15(cls) -> "PriceSchedule":
        return cls(5.00, 0.50, 30.00, "2026-08-15")

    def to_data(self) -> dict[str, object]:
        return {
            "input_per_million": self.input_per_million,
            "cached_input_per_million": self.cached_input_per_million,
            "output_per_million": self.output_per_million,
            "effective_date": self.effective_date,
        }


@dataclass(frozen=True, slots=True)
class OpenAIOrchestratorConfig:
    architecture_profile: ArchitectureProfile = SCORE_FIRST_ARCHITECTURE_PROFILE
    model: str = SCORE_FIRST_MODEL
    reasoning_effort: str = "high"
    reasoning_summary: str = "auto"
    run_mode: RunMode = "strict"
    critic_enabled: bool = True
    interpretation_scout_enabled: bool = False
    phase_checkpoints_enabled: bool = False
    scout_reasoning_effort: str = "high"
    scout_max_output_tokens: int = 16384
    scout_correction_limit: int = 3
    scout_views: tuple[str, ...] = ("toprightiso", "front", "top")
    critic_reasoning_effort: str = "high"
    critic_max_output_tokens: int = 16384
    critic_correction_limit: int = 2
    final_critic_input_token_allowance: int = 32768
    compact_critic_input_token_floor: int = 2048
    recovery_max_output_tokens: int = 4096
    max_model_turns: int | None = None
    max_candidate_trials: int | None = 64
    max_interactive_renders: int | None = None
    max_wall_time_seconds: float | None = None
    max_estimated_cost_usd: float = SCORE_FIRST_MAX_ESTIMATED_COST_USD
    max_output_tokens_per_turn: int = 16384
    max_tool_output_chars: int = 65536
    api_timeout_seconds: float = 300.0
    api_max_retries: int = 2
    worker_timeout_seconds: float = 120.0
    store: bool = True
    parallel_tool_calls: bool = False
    portfolio_expansion_enabled: bool = False
    portfolio_candidate_limit: int = 2
    portfolio_expansion_limit: int = 1
    portfolio_repair_limit: int = 3
    review_protocol_retry_limit: int = 1
    prices: PriceSchedule = field(default_factory=PriceSchedule.sol_2026_08_15)

    def __post_init__(self) -> None:
        if self.architecture_profile not in ARCHITECTURE_PROFILES:
            raise ValueError(
                f"architecture_profile must be one of {ARCHITECTURE_PROFILES}"
            )
        for name in (
            "model",
            "reasoning_effort",
            "reasoning_summary",
            "scout_reasoning_effort",
            "critic_reasoning_effort",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.run_mode not in RUN_MODES:
            raise ValueError(f"run_mode must be one of {RUN_MODES}")
        for name in (
            "max_model_turns",
            "max_candidate_trials",
            "max_interactive_renders",
            "max_wall_time_seconds",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_positive(name, value)
        for name in (
            "max_estimated_cost_usd",
            "max_output_tokens_per_turn",
            "max_tool_output_chars",
            "api_timeout_seconds",
            "critic_max_output_tokens",
            "final_critic_input_token_allowance",
            "compact_critic_input_token_floor",
            "recovery_max_output_tokens",
            "scout_max_output_tokens",
            "worker_timeout_seconds",
        ):
            _require_positive(name, getattr(self, name))
        if type(self.api_max_retries) is not int or self.api_max_retries < 0:
            raise ValueError("api_max_retries must be a nonnegative integer")
        if (
            type(self.scout_correction_limit) is not int
            or self.scout_correction_limit <= 0
        ):
            raise ValueError("scout_correction_limit must be a positive integer")
        if (
            type(self.critic_correction_limit) is not int
            or self.critic_correction_limit <= 0
        ):
            raise ValueError("critic_correction_limit must be a positive integer")
        if type(self.store) is not bool:
            raise ValueError("store must be a boolean")
        if type(self.parallel_tool_calls) is not bool:
            raise ValueError("parallel_tool_calls must be a boolean")
        if type(self.portfolio_expansion_enabled) is not bool:
            raise ValueError("portfolio_expansion_enabled must be a boolean")
        for name in (
            "portfolio_candidate_limit",
            "portfolio_expansion_limit",
            "portfolio_repair_limit",
            "review_protocol_retry_limit",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.portfolio_candidate_limit > 2:
            raise ValueError("portfolio_candidate_limit cannot exceed two")
        if type(self.critic_enabled) is not bool:
            raise ValueError("critic_enabled must be a boolean")
        if self.run_mode in {"strict", "submission"} and not self.critic_enabled:
            raise ValueError(
                "critic_enabled cannot be false in strict or submission mode"
            )
        if type(self.interpretation_scout_enabled) is not bool:
            raise ValueError("interpretation_scout_enabled must be a boolean")
        if (
            self.architecture_profile
            in {"minimal_adaptive", "late_commitment_portfolio_v2"}
            and self.interpretation_scout_enabled
        ):
            raise ValueError(
                "interpretation_scout_enabled must be false for this architecture profile"
            )
        if type(self.phase_checkpoints_enabled) is not bool:
            raise ValueError("phase_checkpoints_enabled must be a boolean")
        if (
            type(self.scout_views) is not tuple
            or not self.scout_views
            or not all(isinstance(view, str) and view for view in self.scout_views)
        ):
            raise ValueError("scout_views must be a non-empty tuple of view names")
        if not isinstance(self.prices, PriceSchedule):
            raise ValueError("prices must be a PriceSchedule")

    @classmethod
    def live_one_case(
        cls,
        model: str = SCORE_FIRST_MODEL,
        *,
        run_mode: RunMode = "strict",
        architecture_profile: ArchitectureProfile = SCORE_FIRST_ARCHITECTURE_PROFILE,
    ) -> "OpenAIOrchestratorConfig":
        schedules = {
            "gpt-5.6-terra": PriceSchedule.terra_2026_08_14(),
            "gpt-5.6-sol": PriceSchedule.sol_2026_08_15(),
        }
        try:
            prices = schedules[model]
        except KeyError as error:
            raise ValueError(f"unsupported OpenAI model profile: {model}") from error
        return cls(
            architecture_profile=architecture_profile,
            model=model,
            run_mode=run_mode,
            interpretation_scout_enabled=architecture_profile == "legacy",
            max_candidate_trials=(
                64
                if architecture_profile
                in {"minimal_adaptive", "late_commitment_portfolio_v2"}
                else None
            ),
            prices=prices,
        )

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "OpenAIOrchestratorConfig":
        """Read current configuration or upgrade the legacy intent switch."""

        values = dict(data)
        values.setdefault("architecture_profile", "legacy")
        legacy_intent = values.pop("design_intent_enabled", None)
        if "run_mode" not in values:
            if type(legacy_intent) is not bool:
                raise ValueError(
                    "configuration requires run_mode or boolean design_intent_enabled"
                )
            values["run_mode"] = "strict" if legacy_intent else "off"
        elif legacy_intent is not None:
            if type(legacy_intent) is not bool:
                raise ValueError("design_intent_enabled must be a boolean")
            legacy_mode = "strict" if legacy_intent else "off"
            if values["run_mode"] != legacy_mode:
                raise ValueError("legacy design_intent_enabled conflicts with run_mode")
        prices = values.get("prices")
        if isinstance(prices, Mapping):
            values["prices"] = PriceSchedule(**dict(prices))
        scout_views = values.get("scout_views")
        if isinstance(scout_views, list):
            values["scout_views"] = tuple(scout_views)
        try:
            return cls(**values)
        except TypeError as error:
            raise ValueError(
                f"invalid OpenAI orchestrator configuration: {error}"
            ) from error

    def to_data(self) -> dict[str, object]:
        return {
            "architecture_profile": self.architecture_profile,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_summary": self.reasoning_summary,
            "run_mode": self.run_mode,
            "critic_enabled": self.critic_enabled,
            "interpretation_scout_enabled": self.interpretation_scout_enabled,
            "phase_checkpoints_enabled": self.phase_checkpoints_enabled,
            "scout_reasoning_effort": self.scout_reasoning_effort,
            "scout_max_output_tokens": self.scout_max_output_tokens,
            "scout_correction_limit": self.scout_correction_limit,
            "scout_views": list(self.scout_views),
            "critic_reasoning_effort": self.critic_reasoning_effort,
            "critic_max_output_tokens": self.critic_max_output_tokens,
            "critic_correction_limit": self.critic_correction_limit,
            "final_critic_input_token_allowance": (
                self.final_critic_input_token_allowance
            ),
            "compact_critic_input_token_floor": self.compact_critic_input_token_floor,
            "recovery_max_output_tokens": self.recovery_max_output_tokens,
            "max_model_turns": self.max_model_turns,
            "max_candidate_trials": self.max_candidate_trials,
            "max_interactive_renders": self.max_interactive_renders,
            "max_wall_time_seconds": self.max_wall_time_seconds,
            "max_estimated_cost_usd": self.max_estimated_cost_usd,
            "max_output_tokens_per_turn": self.max_output_tokens_per_turn,
            "max_tool_output_chars": self.max_tool_output_chars,
            "api_timeout_seconds": self.api_timeout_seconds,
            "api_max_retries": self.api_max_retries,
            "worker_timeout_seconds": self.worker_timeout_seconds,
            "store": self.store,
            "parallel_tool_calls": self.parallel_tool_calls,
            "portfolio_expansion_enabled": self.portfolio_expansion_enabled,
            "portfolio_candidate_limit": self.portfolio_candidate_limit,
            "portfolio_expansion_limit": self.portfolio_expansion_limit,
            "portfolio_repair_limit": self.portfolio_repair_limit,
            "review_protocol_retry_limit": self.review_protocol_retry_limit,
            "prices": self.prices.to_data(),
        }

    def final_critic_reserve_usd(self) -> float:
        """Worst-case uncached input plus configured critic output allowance."""

        return UsageTotals(
            input_tokens=self.final_critic_input_token_allowance,
            output_tokens=self.critic_max_output_tokens,
        ).estimated_cost_usd(self.prices)

    def measured_critic_reserve_usd(self, input_tokens: int) -> float:
        """Reserve a compact review from a measured packet estimate."""

        if type(input_tokens) is not int or input_tokens < 0:
            raise ValueError("input_tokens must be a nonnegative integer")
        bounded_input = min(
            self.final_critic_input_token_allowance,
            max(self.compact_critic_input_token_floor, input_tokens),
        )
        return UsageTotals(
            input_tokens=bounded_input,
            output_tokens=self.critic_max_output_tokens,
        ).estimated_cost_usd(self.prices)


@dataclass(frozen=True, slots=True)
class UsageTotals:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        for name in ("input_tokens", "cached_input_tokens", "output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("cached_input_tokens cannot exceed input_tokens")

    def add(
        self,
        *,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> "UsageTotals":
        increment = UsageTotals(
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
        )
        return UsageTotals(
            input_tokens=self.input_tokens + increment.input_tokens,
            cached_input_tokens=(
                self.cached_input_tokens + increment.cached_input_tokens
            ),
            output_tokens=self.output_tokens + increment.output_tokens,
        )

    def estimated_cost_usd(self, prices: PriceSchedule) -> float:
        uncached_input_tokens = self.input_tokens - self.cached_input_tokens
        return (
            uncached_input_tokens * prices.input_per_million
            + self.cached_input_tokens * prices.cached_input_per_million
            + self.output_tokens * prices.output_per_million
        ) / 1_000_000

    def to_data(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
        }
