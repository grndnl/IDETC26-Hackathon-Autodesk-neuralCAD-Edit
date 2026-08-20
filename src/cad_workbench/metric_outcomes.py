"""Typed metric outcomes that never conflate computation failure with zero."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum


class MetricStatus(str, Enum):
    COMPUTED = "COMPUTED"
    FAILED_CASE_ZERO = "FAILED_CASE_ZERO"
    NO_CANDIDATE_ZERO = "NO_CANDIDATE_ZERO"
    UNCOMPUTED_GRID_CAP = "UNCOMPUTED_GRID_CAP"
    EVALUATOR_ERROR = "EVALUATOR_ERROR"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True, slots=True)
class MetricOutcome:
    status: MetricStatus
    raw_value: float | None
    reported_value: float | None
    failure: dict[str, object] | None
    config: dict[str, object]

    def __post_init__(self) -> None:
        if self.raw_value is not None and not math.isfinite(self.raw_value):
            raise ValueError("raw metric value must be finite or null")
        if self.reported_value is not None and not math.isfinite(self.reported_value):
            raise ValueError("reported metric value must be finite or null")
        if self.status == MetricStatus.COMPUTED:
            if self.raw_value is None or self.reported_value != self.raw_value:
                raise ValueError("computed metrics retain their raw numeric value")
        elif self.status in {
            MetricStatus.FAILED_CASE_ZERO,
            MetricStatus.NO_CANDIDATE_ZERO,
        }:
            if self.raw_value is not None or self.reported_value != 0.0:
                raise ValueError("only official case failures produce synthetic zero")
        elif self.reported_value is not None:
            raise ValueError("uncomputed/error/cancelled outcomes have no reported value")

    def to_data(self) -> dict[str, object]:
        value = asdict(self)
        value["status"] = self.status.value
        return value

    @classmethod
    def computed(cls, value: float, *, config: dict[str, object]) -> "MetricOutcome":
        return cls(MetricStatus.COMPUTED, float(value), float(value), None, config)

    @classmethod
    def official_zero(
        cls,
        status: MetricStatus,
        *,
        failure: dict[str, object],
        config: dict[str, object],
    ) -> "MetricOutcome":
        if status not in {MetricStatus.FAILED_CASE_ZERO, MetricStatus.NO_CANDIDATE_ZERO}:
            raise ValueError("official zero requires a failure-zero status")
        return cls(status, None, 0.0, failure, config)

    @classmethod
    def unavailable(
        cls,
        status: MetricStatus,
        *,
        failure: dict[str, object],
        config: dict[str, object],
    ) -> "MetricOutcome":
        if status in {
            MetricStatus.COMPUTED,
            MetricStatus.FAILED_CASE_ZERO,
            MetricStatus.NO_CANDIDATE_ZERO,
        }:
            raise ValueError("unavailable requires an uncomputed status")
        return cls(status, None, None, failure, config)
