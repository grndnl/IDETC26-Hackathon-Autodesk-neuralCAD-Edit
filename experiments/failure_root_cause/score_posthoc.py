#!/usr/bin/env python3
"""Open the held-back Coffee edit only after both causal candidates freeze."""

from __future__ import annotations

import json
from pathlib import Path

from src.harnesses.neuralcad import EditTask
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPO_ROOT / "experiments/failure_root_cause/artifacts/"
    "milestone16_failure_root_cause_v1"
)
REFERENCE = (
    REPO_ROOT / "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174801.8832462.step"
)


def main() -> None:
    summary_path = OUTPUT / "summary.json"
    output_path = OUTPUT / "posthoc.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Freeze source-only candidates before post-hoc scoring")
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to replace frozen post-hoc evidence: {output_path}"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reference = inspect_step(
        EditTask(
            request_id=summary["request_id"],
            instruction=summary["instruction"],
            step_path=REFERENCE,
        )
    )
    source_volume = float(summary["source_summary"]["volume_mm3"])
    reference_removed = source_volume - float(reference.summary.volume_mm3)
    corrected_removed = abs(float(summary["variants"][1]["volume_delta_mm3"]))
    payload = {
        "reference_step": str(REFERENCE.relative_to(REPO_ROOT)),
        "reference_sha256": file_sha256(REFERENCE),
        "reference_summary": reference.summary.model_dump(mode="json"),
        "reference_removed_volume_mm3": round(reference_removed, 6),
        "corrected_removed_volume_mm3": round(corrected_removed, 6),
        "remaining_removed_volume_gap_mm3": round(
            reference_removed - corrected_removed,
            6,
        ),
        "corrected_fraction_of_reference_removal": round(
            corrected_removed / reference_removed,
            6,
        ),
    }
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output_path)


if __name__ == "__main__":
    main()
