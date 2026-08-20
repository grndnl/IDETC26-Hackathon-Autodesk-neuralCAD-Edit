"""Exception-safe base class for independent candidate routes."""

from __future__ import annotations

import time
import traceback
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, final

from ..models import (
    CandidateDisposition,
    EditTask,
    RouteStatus,
    RouteTrial,
)


class Route(ABC):
    """Run one candidate strategy while preserving every escaped exception."""

    name: str
    requires_snapshot: bool = False
    requires_canonical_views: bool = False

    @final
    def attempt(
        self,
        task: EditTask,
        output_dir: Path,
        observation: Any | None = None,
    ) -> RouteTrial:
        started = time.monotonic()
        try:
            trial = self.run_route(task, output_dir, observation)
            if not isinstance(trial, RouteTrial):
                raise TypeError(
                    f"Route body returned {type(trial).__name__}, expected RouteTrial"
                )
            return trial.model_copy(
                update={
                    "duration_ms": max(
                        trial.duration_ms,
                        round((time.monotonic() - started) * 1000),
                    )
                }
            )
        except Exception:  # noqa: BLE001 - route failures are required evidence
            error = traceback.format_exc()
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "error.txt").write_text(error, encoding="utf-8")
            except Exception:  # noqa: BLE001 - evidence writing must not re-raise
                pass
            route_name = getattr(self, "name", "")
            if not isinstance(route_name, str) or not route_name.strip():
                route_name = type(self).__name__
            return RouteTrial(
                route=route_name,
                status=RouteStatus.ERROR,
                disposition=CandidateDisposition.NONE,
                error=error,
                duration_ms=max(0, round((time.monotonic() - started) * 1000)),
                artifact_dir=str(output_dir.resolve()),
            )

    @abstractmethod
    def run_route(
        self,
        task: EditTask,
        output_dir: Path,
        observation: Any | None,
    ) -> RouteTrial:
        """Implement one route body; :meth:`attempt` owns exception capture."""
