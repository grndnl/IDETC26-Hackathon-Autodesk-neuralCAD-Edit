#!/usr/bin/env python3
"""Records and formatting shared by the Public-48 review board and its page.

``review_board.py`` collects one run into these records and renders its
evidence; ``review_html.py`` turns the same records into the reviewer's page.
Keeping the records here lets both halves stay well under the repository's
file-size limit without either importing the other.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from experiments.public48 import changed_region as cr

RENDER_SIZE_PX = 768
MAX_MARKERS_PER_IMAGE = 3
DIFF_TESSELLATION_TOLERANCE_MM = 0.5
DIFF_RELATIVE_THRESHOLD = 0.005
MAX_DIFF_HANDLES = 14
MAX_CAMERA_ATTEMPTS = 4
VISIBLE_CHANGE_PIXEL_FRACTION = 0.002

CameraProvenance = Literal[
    "known_target", "geometry_diff", "no_change", "unavailable", "render_failed"
]

ROUTE_ORDER = ("typed_focused", "typed_direct", "script", "passthrough")


# --------------------------------------------------------------------------- #
# Collected run facts
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class TrialRow:
    """One route's attempt, merged from the case summary and the portfolio."""

    route: str
    status: str
    disposition: str
    verdict: str
    evidence: str | None
    source_similarity: float | None
    failure_stage: str | None
    error: str | None
    rank: int | None
    retained: bool | None
    drop_reason: str | None
    winner: bool
    winner_decided_by: str | None
    obligations: str
    predicates: str
    model_calls: int
    input_tokens: int
    output_tokens: int
    duration_ms: int
    candidate_step: str | None


@dataclass(frozen=True, slots=True)
class CaseRecord:
    """Everything the board knows about one request before rendering."""

    index: int
    request_id: str
    title: str
    instruction: str
    batch: str | None
    difficulty: str | None
    status: str
    case_dir: Path
    run_dir: Path | None
    source_step: Path | None
    candidate_step: Path | None
    snapshot_path: Path | None
    observation_cache_dir: Path | None
    winning_route: str | None
    disposition: str | None
    selection_rule: str | None
    deciding_rule: str | None
    causal_class: str | None
    failure_stage: str | None
    error: str | None
    verdict: str
    evidence: str | None
    source_similarity: float | None
    executed_target_handles: tuple[str, ...]
    model_calls: dict[str, int]
    trials: tuple[TrialRow, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChangeSummary:
    """Result of the source/candidate nearest-neighbour geometry diff."""

    changed: bool
    threshold_mm: float
    source_points: int
    candidate_points: int
    removed_points: int
    added_points: int
    bbox_min_mm: tuple[float, float, float] | None
    bbox_max_mm: tuple[float, float, float] | None
    centroid_mm: tuple[float, float, float] | None


@dataclass(slots=True)
class CardVisuals:
    """Rendered evidence for one card, all paths relative to the board root."""

    context_image: str | None = None
    context_policy: str = "unavailable"
    pair_source: str | None = None
    pair_candidate: str | None = None
    camera_name: str | None = None
    camera_provenance: CameraProvenance = "unavailable"
    camera_policy: str = "no camera derived"
    cameras_match: bool | None = None
    orientation_sha256: str | None = None
    projection_sha256: str | None = None
    change: ChangeSummary | None = None
    reference_source: str | None = None
    reference_image: str | None = None
    reference_camera_note: str | None = None
    markers_drawn: int = 0
    errors: tuple[str, ...] = ()
    diff_handles: tuple[str, ...] = ()
    pixel_difference: float | None = None
    cameras_tried: tuple[str, ...] = ()
    change_visible: bool | None = None
    candidate_callout: cr.ChangeCallout | None = None
    reference_callout: cr.ChangeCallout | None = None
    candidate_zoom: cr.ZoomPair | None = None
    reference_zoom: cr.ZoomPair | None = None
    zoom_source: str | None = None
    zoom_candidate: str | None = None
    reference_zoom_source: str | None = None
    reference_zoom_image: str | None = None


Renderer = Callable[[CaseRecord, Path, Path, Path | None], CardVisuals]


# --------------------------------------------------------------------------- #
# Formatting shared by the board and the page
# --------------------------------------------------------------------------- #


def bbox_extent(change: ChangeSummary) -> tuple[float, float, float]:
    if change.bbox_min_mm is None or change.bbox_max_mm is None:
        return (0.0, 0.0, 0.0)
    return (
        change.bbox_max_mm[0] - change.bbox_min_mm[0],
        change.bbox_max_mm[1] - change.bbox_min_mm[1],
        change.bbox_max_mm[2] - change.bbox_min_mm[2],
    )


def integer_value(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def number_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def millimetres(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} mm"


def thousands(value: Any) -> str:
    return f"{integer_value(value):,}"


def seconds_text(value: Any) -> str:
    return f"{integer_value(value) / 1000.0:.1f} s"


def clip_text(value: str, limit: int) -> str:
    text = " ".join(value.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
