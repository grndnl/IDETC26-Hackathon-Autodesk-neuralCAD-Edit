"""Frozen source-only protocol for relational focus and selected-lever execution."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from experiments.semantic_first_eye.protocol import CASES, Case

EXPERIMENT_ID: Final = "milestone24_relational_focus_execution_v5"
ARTIFACT_ROOT: Final = (
    Path("experiments/relational_focus_execution/artifacts") / EXPERIMENT_ID
)
REPORT_ROOT: Final = Path("reports/relational-focus-execution-v5")

_LABELS: Final = {"whistle-missing-radii"}
SELECTED_CASES: Final[tuple[Case, ...]] = tuple(
    case for case in CASES if case.label in _LABELS
)
