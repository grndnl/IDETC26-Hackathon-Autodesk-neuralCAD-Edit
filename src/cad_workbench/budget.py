"""Parent-owned operation and wall-time limits for autonomous CAD runs."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

from .contracts import WorkbenchFailure


class BudgetGuard:
    TRIAL_METHODS = frozenset({"workspace_try_code", "workspace_try_action"})
    RENDER_METHODS = frozenset(
        {
            "view_standard",
            "view_orbit",
            "view_zoom",
            "view_render",
            "view_mark",
            "workspace_review_trial",
            "workspace_compare_trials",
            "workspace_review_trial_atlas",
            "workspace_compare_atlas",
            "view_atlas",
            "critic_render",
        }
    )

    def __init__(
        self,
        *,
        max_trials: int | None,
        max_renders: int | None,
        max_wall_time_seconds: float | None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        for name, value in (
            ("max_trials", max_trials),
            ("max_renders", max_renders),
        ):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if max_wall_time_seconds is not None and (
            isinstance(max_wall_time_seconds, bool)
            or not isinstance(max_wall_time_seconds, (int, float))
            or not math.isfinite(float(max_wall_time_seconds))
            or max_wall_time_seconds <= 0
        ):
            raise ValueError("max_wall_time_seconds must be positive and finite")
        self.max_trials = max_trials
        self.max_renders = max_renders
        self.max_wall_time_seconds = (
            None
            if max_wall_time_seconds is None
            else float(max_wall_time_seconds)
        )
        self._clock = clock
        self._started_at = float(clock())
        self._used_trials = 0
        self._used_renders = 0
        self._lock = threading.Lock()

    def reserve_dispatch(self, method: str) -> None:
        with self._lock:
            self._require_time_remaining_unlocked()
            if method in self.TRIAL_METHODS:
                self._used_trials = self._reserve(
                    kind="trial",
                    used=self._used_trials,
                    limit=self.max_trials,
                    code="trial_budget_exhausted",
                )
            if method in self.RENDER_METHODS:
                self._used_renders = self._reserve(
                    kind="interactive render",
                    used=self._used_renders,
                    limit=self.max_renders,
                    code="render_budget_exhausted",
                )

    def require_time_remaining(self) -> None:
        with self._lock:
            self._require_time_remaining_unlocked()

    def status(self) -> dict[str, object]:
        with self._lock:
            elapsed = max(0.0, float(self._clock()) - self._started_at)
            return {
                "trials": {
                    "used": self._used_trials,
                    "limit": self.max_trials,
                    "remaining": (
                        None
                        if self.max_trials is None
                        else self.max_trials - self._used_trials
                    ),
                },
                "interactive_renders": {
                    "used": self._used_renders,
                    "limit": self.max_renders,
                    "remaining": (
                        None
                        if self.max_renders is None
                        else self.max_renders - self._used_renders
                    ),
                },
                "wall_time_seconds": {
                    "elapsed": elapsed,
                    "limit": self.max_wall_time_seconds,
                    "remaining": (
                        None
                        if self.max_wall_time_seconds is None
                        else max(0.0, self.max_wall_time_seconds - elapsed)
                    ),
                },
            }

    def _require_time_remaining_unlocked(self) -> None:
        elapsed = max(0.0, float(self._clock()) - self._started_at)
        if (
            self.max_wall_time_seconds is not None
            and elapsed >= self.max_wall_time_seconds
        ):
            raise WorkbenchFailure(
                "wall_time_budget_exhausted",
                "autonomous workbench wall-time budget is exhausted",
                details={
                    "elapsed_seconds": elapsed,
                    "limit_seconds": self.max_wall_time_seconds,
                },
            )

    @staticmethod
    def _reserve(
        *, kind: str, used: int, limit: int | None, code: str
    ) -> int:
        if limit is not None and used >= limit:
            raise WorkbenchFailure(
                code,
                f"{kind} budget is exhausted",
                details={"used": used, "limit": limit},
            )
        return used + 1
