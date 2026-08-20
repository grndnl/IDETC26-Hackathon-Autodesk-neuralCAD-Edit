"""Detached visual review of validated trial candidates."""

from __future__ import annotations

import json
from pathlib import Path

from .artifacts import SnapshotStore
from .contracts import ShapeSummary, TrialReviewRecord, WorkbenchFailure
from .render_runner import VIEW_DIRECTIONS
from .rendering import render_step_views
from .trials import TrialExecutor


class TrialReviewer:
    def __init__(
        self,
        store: SnapshotStore,
        trials: TrialExecutor,
        *,
        python_executable: Path,
        render_size: tuple[int, int],
        timeout_seconds: float = 120.0,
    ) -> None:
        self.store = store
        self.trials = trials
        self.python_executable = python_executable
        self.render_size = render_size
        self.timeout_seconds = timeout_seconds
        self._sequence = 0
        self._reviews: dict[str, TrialReviewRecord] = {}

    @property
    def reviews(self) -> tuple[TrialReviewRecord, ...]:
        return tuple(self._reviews.values())

    def review_record(self, review_id: str) -> TrialReviewRecord:
        try:
            return self._reviews[review_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_review",
                "review ID is not present in this task",
                details={"review_id": review_id},
            ) from error

    def review(self, trial_id: str, *, view: str = "toprightiso") -> TrialReviewRecord:
        if view not in VIEW_DIRECTIONS:
            raise WorkbenchFailure(
                "unknown_view",
                "review view is not one of the Autodesk standard views",
                details={"view": view, "available": sorted(VIEW_DIRECTIONS)},
            )
        trial = self.trials.trial(trial_id)
        if (
            not trial.is_keepable
            or trial.candidate_step is None
            or trial.summary is None
            or trial.validation is None
        ):
            raise WorkbenchFailure(
                "trial_not_reviewable",
                "only a validated trial can be rendered for review",
                details={"trial_id": trial_id, "status": trial.status},
            )
        review_id = f"rv-{self._sequence:06d}"
        review_dir = self.store.root / "reviews" / review_id
        review_dir.mkdir()
        self._sequence += 1
        paths = render_step_views(
            trial.candidate_step,
            review_dir,
            views=(view,),
            size=self.render_size,
            python_executable=self.python_executable,
            timeout_seconds=self.timeout_seconds,
            failure_code="trial_review_failure",
        )
        base = self.store.snapshot(trial.base_snapshot_id)
        delta = shape_delta(base.summary, trial.summary)
        record = TrialReviewRecord(
            review_id=review_id,
            trial_id=trial.trial_id,
            base_snapshot_id=trial.base_snapshot_id,
            view_name=view,
            image_path=paths[view],
            summary=trial.summary,
            validation=trial.validation,
            delta=delta,
        )
        (review_dir / "record.json").write_text(
            json.dumps(record.to_data(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self._reviews[review_id] = record
        self.store.append_event(
            {
                "kind": "trial_reviewed",
                "review_id": review_id,
                "trial_id": trial.trial_id,
                "base_snapshot_id": trial.base_snapshot_id,
                "view": view,
            }
        )
        return record


def shape_delta(
    base_summary: ShapeSummary, candidate_summary: ShapeSummary
) -> dict[str, object]:
    base = base_summary.to_data()
    candidate = candidate_summary.to_data()
    scalar_names = (
        "body_count",
        "solid_count",
        "face_count",
        "edge_count",
        "vertex_count",
        "volume",
    )
    result = {
        name: float(candidate[name]) - float(base[name]) for name in scalar_names
    }
    for name in ("center", "bounds"):
        result[name] = [
            float(right) - float(left)
            for left, right in zip(base[name], candidate[name], strict=True)
        ]
    for name in (
        "body_count",
        "solid_count",
        "face_count",
        "edge_count",
        "vertex_count",
    ):
        result[name] = int(result[name])
    return result
