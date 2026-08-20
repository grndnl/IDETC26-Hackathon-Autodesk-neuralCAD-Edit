#!/usr/bin/env python3
"""Apply post-hoc target labels after the appearance ablation is frozen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "experiments/appearance_ablation/artifacts/m29_appearance_ablation_v1"
LEVER_EXPECTED_FACE = "face:0391:92d7755a43"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    artifact = args.artifact_dir.resolve()
    summary_path = artifact / "summary.json"
    output = artifact / "posthoc_score.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace post-hoc score: {output}")
    summary = _read(summary_path)
    results = []
    for run in summary["results"]:
        record = {
            "label": run["label"],
            "condition": run["condition"],
            "request_id": run["request_id"],
            "selected_group_ids": run["selected_group_ids"],
            "selected_member_handles": [
                handle
                for group in run["selected_groups"]
                for handle in group["member_handles"]
            ],
        }
        if run["label"] == "lever":
            candidate_group = next(
                (
                    group
                    for group in run["candidate_groups"]
                    if LEVER_EXPECTED_FACE in group["member_handles"]
                ),
                None,
            )
            record.update(
                {
                    "posthoc_expected_handle": LEVER_EXPECTED_FACE,
                    "posthoc_expected_group_id": (
                        candidate_group["group_id"] if candidate_group else None
                    ),
                    "expected_candidate_available": candidate_group is not None,
                    "selected_expected_target": LEVER_EXPECTED_FACE
                    in record["selected_member_handles"],
                }
            )
        else:
            record["human_visual_audit_required"] = True
        results.append(record)
    payload: dict[str, Any] = {
        "phase": "posthoc_after_source_only_freeze",
        "source_only_summary_sha256": file_sha256(summary_path),
        "lever_target_label_basis": (
            "Post-hoc source/reference B-rep differencing isolates one changed solid: "
            "the tall black cylindrical lever grows from 140 to 190 mm while the other "
            "55 solids remain unchanged. The label was not available to either model call."
        ),
        "results": results,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
