"""Deterministic selection of a scoreable modified fallback candidate."""

from __future__ import annotations

from dataclasses import dataclass

from .context import WorkbenchService
from .contracts import TrialRecord, WorkbenchFailure
from .late_commitment_contracts import VerificationReview
from .late_commitment_store import LateCommitmentArtifactStore
from .reviews import shape_delta
from .shape_backend import load_step


@dataclass(frozen=True, slots=True)
class BestEffortCandidate:
    trial_id: str
    candidate_sha256: str
    source: str
    selection_id: str | None


def _geometrically_unchanged(service: WorkbenchService, trial: TrialRecord) -> bool:
    if trial.summary is None or trial.candidate_step is None:
        return True
    base = service.controller.store.snapshot(trial.base_snapshot_id)
    delta = shape_delta(base.summary, trial.summary)
    if any(
        abs(float(value)) > 1e-9
        for value in delta.values()
        if isinstance(value, (int, float))
    ) or any(
        abs(float(value)) > 1e-9
        for values in delta.values()
        if isinstance(values, list)
        for value in values
    ):
        return False
    try:
        base_shape = load_step(base.step_path).combine().val()
        candidate_shape = load_step(trial.candidate_step).combine().val()
        changed_volume = base_shape.cut(candidate_shape).Volume()
        changed_volume += candidate_shape.cut(base_shape).Volume()
        tolerance = max(1.0, base.summary.volume) * 1e-9
        return changed_volume <= tolerance
    except BaseException:
        return True


def _eligible(service: WorkbenchService, trial_id: str) -> TrialRecord | None:
    try:
        trial = service.controller.trial_executor.trial(trial_id)
        if (
            not trial.is_keepable
            or trial.candidate_step is None
            or trial.candidate_sha256 is None
            or trial.validation is None
            or not service.controller.store.is_structurally_acceptable(
                trial.validation
            )
        ):
            return None
        if _geometrically_unchanged(service, trial):
            return None
        return trial
    except (OSError, ValueError, WorkbenchFailure):
        return None


def select_best_valid_candidate(
    service: WorkbenchService,
    store: LateCommitmentArtifactStore,
) -> BestEffortCandidate | None:
    """Return the highest-authority eligible trial without a model call."""

    candidates: list[tuple[str, str, str | None]] = []
    verification_dir = store.root / "reviews/verification"
    latest_review_by_trial = {}
    for path in sorted(verification_dir.glob("vr-*.json")):
        review = store.read_verification(path.stem)
        latest_review_by_trial[review.trial_id] = review
    ranked_reviews = sorted(
        latest_review_by_trial.values(),
        key=_verification_quality,
    )
    for review in ranked_reviews:
        source = (
            "verification_accepted"
            if review.disposition == "ACCEPT"
            else "verification_best_available"
        )
        candidates.append((review.trial_id, source, review.selection_id))

    selection_dir = store.root / "selections"
    for path in reversed(sorted(selection_dir.glob("sc-*.json"))):
        selection = store.read_selection(path.stem)
        candidates.append((selection.trial_id, "reviewer_selected", selection.selection_id))

    portfolio_dir = store.root / "portfolios"
    for path in reversed(sorted(portfolio_dir.glob("pf-*.json"))):
        portfolio = store.read_portfolio(path.stem)
        candidates.append(
            (portfolio.engineer_preferred_trial_id, "engineer_preferred", None)
        )

    candidates.extend(
        (trial.trial_id, "latest_valid_modified", None)
        for trial in reversed(service.controller.trials)
    )

    seen: set[str] = set()
    for trial_id, source, selection_id in candidates:
        if trial_id in seen:
            continue
        seen.add(trial_id)
        trial = _eligible(service, trial_id)
        if trial is not None and trial.candidate_sha256 is not None:
            return BestEffortCandidate(
                trial.trial_id,
                trial.candidate_sha256,
                source,
                selection_id,
            )
    return None


def _verification_quality(
    review: VerificationReview,
) -> tuple[int, int, int, int, int]:
    """Rank exact reviews by satisfied requirements, then freshness."""

    checks = dict(review.check_results)
    unresolved = sum(value in {"FAIL", "UNKNOWN"} for value in checks.values())
    passing = sum(value == "PASS" for value in checks.values())
    try:
        recency = int(review.verification_id.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        recency = -1
    return (
        {"ACCEPT": 0, "REPAIR": 1, "REJECT": 2}[review.disposition],
        unresolved,
        len(review.blocking_issue_ids),
        -passing,
        -recency,
    )
