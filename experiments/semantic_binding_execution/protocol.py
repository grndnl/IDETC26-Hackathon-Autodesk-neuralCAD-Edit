"""Frozen protocol for semantic binding plus controlled execution."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from experiments.semantic_first_eye.protocol import CASES, Case

EXPERIMENT_ID: Final = "milestone23_semantic_binding_execution_v3"
ARTIFACT_ROOT: Final = (
    Path("experiments/semantic_binding_execution/artifacts") / EXPERIMENT_ID
)
REPORT_ROOT: Final = Path("reports/semantic-binding-execution-v3")

EXECUTION_LABELS: Final = frozenset(
    {
        "spanner-cutout",
        "blade-long-edge",
        "volcano-nozzle",
    }
)

REPLAY_LABELS: Final = frozenset(
    {
        "whistle-missing-radii",
        "bracket-hole-chamfer",
        "lever-extension",
    }
)

CASE_BY_LABEL: Final[dict[str, Case]] = {case.label: case for case in CASES}
