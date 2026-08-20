"""Immutable public records shared across CAD workbench boundaries."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping

EntityKind = Literal["body", "face", "edge"]
TrialStatus = Literal["running", "validated", "failed", "invalid", "discarded"]


class WorkbenchFailure(RuntimeError):
    """Structured failure with a stable machine-readable code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        if not code or not isinstance(code, str):
            raise ValueError("failure code must be a non-empty string")
        if not message or not isinstance(message, str):
            raise ValueError("failure message must be a non-empty string")
        self.code = code
        self.message = message
        self.details = dict(details or {})
        super().__init__(f"{code}: {message}")

    def to_data(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "details": dict(self.details),
        }

    def __reduce__(self):
        return (_restore_workbench_failure, (self.code, self.message, self.details))


def _restore_workbench_failure(
    code: str, message: str, details: Mapping[str, object]
) -> WorkbenchFailure:
    return WorkbenchFailure(code, message, details=details)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task_id: str
    request_text: str
    request_type: str
    source_name: str
    start_step: Path
    permitted_views: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        for name in ("task_id", "request_text", "request_type", "source_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.start_step, Path) or not self.start_step.is_absolute():
            raise ValueError("start_step must be an absolute Path")
        if type(self.permitted_views) is not tuple or not all(
            isinstance(path, Path) and path.is_absolute()
            for path in self.permitted_views
        ):
            raise ValueError("permitted_views must be a tuple of absolute Paths")

    def to_data(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "request_text": self.request_text,
            "request_type": self.request_type,
            "source_name": self.source_name,
            "start_step": str(self.start_step),
            "permitted_views": [str(path) for path in self.permitted_views],
        }


@dataclass(frozen=True, slots=True)
class ShapeSummary:
    body_count: int
    solid_count: int
    face_count: int
    edge_count: int
    vertex_count: int
    volume: float
    center: tuple[float, float, float]
    bounds: tuple[float, float, float, float, float, float]

    def __post_init__(self) -> None:
        for name in (
            "body_count",
            "solid_count",
            "face_count",
            "edge_count",
            "vertex_count",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        numeric = (self.volume, *self.center, *self.bounds)
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in numeric):
            raise ValueError("shape measurements must be finite")

    def to_data(self) -> dict[str, object]:
        return {
            "body_count": self.body_count,
            "solid_count": self.solid_count,
            "face_count": self.face_count,
            "edge_count": self.edge_count,
            "vertex_count": self.vertex_count,
            "volume": self.volume,
            "center": list(self.center),
            "bounds": list(self.bounds),
        }


@dataclass(frozen=True, slots=True)
class ValidationReport:
    is_valid: bool
    can_import: bool
    has_finite_geometry: bool
    has_solid: bool
    issues: tuple[str, ...] = ()
    brep_issue_counts: tuple[tuple[str, int], ...] = ()

    def to_data(self) -> dict[str, object]:
        return {
            "is_valid": self.is_valid,
            "can_import": self.can_import,
            "has_finite_geometry": self.has_finite_geometry,
            "has_solid": self.has_solid,
            "issues": list(self.issues),
            "brep_issue_counts": dict(self.brep_issue_counts),
        }


@dataclass(frozen=True, slots=True)
class SnapshotRecord:
    snapshot_id: str
    task_id: str
    step_path: Path
    parent_snapshot_id: str | None
    producer_trial_id: str | None
    summary: ShapeSummary
    validation: ValidationReport
    intent_revision_id: str | None = None
    intent_hypothesis_id: str | None = None
    question_revision_id: str | None = None


@dataclass(frozen=True, slots=True)
class TrialRecord:
    trial_id: str
    task_id: str
    base_snapshot_id: str
    status: TrialStatus
    candidate_step: Path | None
    label: str | None
    candidate_sha256: str | None = None
    summary: ShapeSummary | None = None
    validation: ValidationReport | None = None
    failure: WorkbenchFailure | None = None

    @property
    def is_keepable(self) -> bool:
        return self.status == "validated" and self.failure is None


@dataclass(frozen=True, slots=True)
class TrialReviewRecord:
    review_id: str
    trial_id: str
    base_snapshot_id: str
    view_name: str
    image_path: Path
    summary: ShapeSummary
    validation: ValidationReport
    delta: Mapping[str, object]

    def to_data(self) -> dict[str, object]:
        return {
            "review_id": self.review_id,
            "trial_id": self.trial_id,
            "base_snapshot_id": self.base_snapshot_id,
            "view_name": self.view_name,
            "image_path": str(self.image_path),
            "summary": self.summary.to_data(),
            "validation": self.validation.to_data(),
            "delta": dict(self.delta),
        }


@dataclass(frozen=True, slots=True)
class TrialComparisonRecord:
    evidence_id: str
    path: Path
    content_sha256: str
    artifact: Mapping[str, object]

    def to_data(self) -> dict[str, object]:
        return json.loads(json.dumps(self.artifact))


@dataclass(frozen=True, slots=True)
class AtlasRecord:
    evidence_id: str
    path: Path
    content_sha256: str
    atlas_path: Path
    atlas_sha256: str
    artifact: Mapping[str, object]

    def to_data(self) -> dict[str, object]:
        return json.loads(json.dumps(self.artifact))


@dataclass(frozen=True, slots=True)
class AtlasReference:
    evidence_id: str
    source_kind: str
    source_id: str
    atlas_path: Path
    views: tuple[str, ...]
    matched_framing: bool


@dataclass(frozen=True, slots=True)
class CameraState:
    projection: Literal["orthographic", "perspective"]
    position: tuple[float, float, float]
    direction: tuple[float, float, float]
    up: tuple[float, float, float]
    target: tuple[float, float, float]
    scale: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera image dimensions must be positive")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("camera scale must be finite and positive")


@dataclass(frozen=True, slots=True)
class RenderRecord:
    render_id: str
    snapshot_id: str
    image_path: Path
    camera: CameraState
    marks: Mapping[str, "SelectionHandle"] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SelectionHandle:
    snapshot_id: str
    entity_kind: EntityKind
    entity_index: int
    fingerprint: str

    def __post_init__(self) -> None:
        if not self.snapshot_id:
            raise ValueError("snapshot_id must be non-empty")
        if self.entity_kind not in {"body", "face", "edge"}:
            raise ValueError("entity_kind must be body, face, or edge")
        if type(self.entity_index) is not int or self.entity_index < 0:
            raise ValueError("entity_index must be a nonnegative integer")
        if not self.fingerprint:
            raise ValueError("fingerprint must be non-empty")

    def require_snapshot(self, snapshot_id: str) -> None:
        if snapshot_id != self.snapshot_id:
            raise WorkbenchFailure(
                "stale_selection",
                "selection handle belongs to another snapshot",
                details={
                    "handle_snapshot_id": self.snapshot_id,
                    "requested_snapshot_id": snapshot_id,
                },
            )
