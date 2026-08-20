"""Immutable source bindings for independent CAD review sessions."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .contracts import WorkbenchFailure

if TYPE_CHECKING:
    from .context import WorkbenchService


ReviewSourceKind = Literal["SNAPSHOT", "TRIAL"]
_ROLES = frozenset({"START", "CANDIDATE", "A", "B"})


@dataclass(frozen=True, slots=True)
class BoundReviewSource:
    """One role-bound immutable STEP source, without promotion authority."""

    role: str
    source_kind: ReviewSourceKind
    source_id: str
    step_path: Path
    candidate_sha256: str

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise ValueError(f"unsupported review role: {self.role}")
        if self.source_kind not in {"SNAPSHOT", "TRIAL"}:
            raise ValueError("review source kind must be SNAPSHOT or TRIAL")
        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError("review source ID must be non-empty text")
        path = Path(self.step_path).expanduser().absolute()
        if not path.is_file():
            raise ValueError(f"review source STEP does not exist: {path}")
        object.__setattr__(self, "step_path", path)
        _validate_sha256(self.candidate_sha256)
        self.verify()

    @property
    def bound_id(self) -> str:
        return f"{self.source_kind.lower()}:{self.source_id}"

    @property
    def snapshot_id(self) -> str:
        """Compatibility authority used by source-bound SelectionHandle."""
        return self.bound_id

    def verify(self) -> "BoundReviewSource":
        try:
            actual = hashlib.sha256(self.step_path.read_bytes()).hexdigest()
        except OSError as error:
            raise ValueError("review source STEP is missing or unreadable") from error
        if actual != self.candidate_sha256:
            raise ValueError("review source STEP changed after it was bound")
        return self

    @classmethod
    def from_snapshot(
        cls,
        service: "WorkbenchService",
        snapshot_id: str,
        *,
        role: str,
    ) -> "BoundReviewSource":
        snapshot = service.controller.store.snapshot(snapshot_id)
        digest = hashlib.sha256(snapshot.step_path.read_bytes()).hexdigest()
        return cls(role, "SNAPSHOT", snapshot.snapshot_id, snapshot.step_path, digest)

    @classmethod
    def from_trial(
        cls,
        service: "WorkbenchService",
        trial_id: str,
        *,
        role: str,
    ) -> "BoundReviewSource":
        trial = service.controller.trial_executor.trial(trial_id)
        if not trial.is_keepable or trial.candidate_step is None:
            raise WorkbenchFailure(
                "trial_not_reviewable",
                "only validated immutable trials can be bound for review",
                details={"trial_id": trial_id, "status": trial.status},
            )
        digest = hashlib.sha256(trial.candidate_step.read_bytes()).hexdigest()
        if trial.candidate_sha256 is not None and trial.candidate_sha256 != digest:
            raise WorkbenchFailure(
                "trial_integrity_error",
                "trial STEP changed after validation",
                details={"trial_id": trial_id},
            )
        return cls(role, "TRIAL", trial.trial_id, trial.candidate_step, digest)


def validate_review_sources(
    sources: tuple[BoundReviewSource, ...],
) -> dict[str, BoundReviewSource]:
    if not sources:
        raise ValueError("at least one review source is required")
    by_role: dict[str, BoundReviewSource] = {}
    bound_roles: dict[str, str] = {}
    for source in sources:
        source.verify()
        if source.role in by_role:
            raise ValueError(f"duplicate review role: {source.role}")
        previous_role = bound_roles.get(source.bound_id)
        if previous_role is not None and {previous_role, source.role} != {
            "START",
            "CANDIDATE",
        }:
            raise ValueError(f"duplicate review source: {source.bound_id}")
        by_role[source.role] = source
        bound_roles[source.bound_id] = source.role
    if "START" not in by_role:
        raise ValueError("review sources require START")
    return by_role


def _validate_sha256(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("candidate_sha256 must be a lowercase SHA-256 digest")
    return value
