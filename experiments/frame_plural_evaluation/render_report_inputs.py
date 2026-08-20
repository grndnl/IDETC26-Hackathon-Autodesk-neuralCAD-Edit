#!/usr/bin/env python3
"""Render matched views for frozen frame/plural recovery candidates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256
from src.utils.cadquery_rendering import VIEW_PROJECTIONS, render_to_png

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "experiments/frame_plural_evaluation/artifacts/m30_frame_plural_v1"
VIEWS = {
    "rope-ring": ("toprightiso", "front", "right"),
    "red-platform-holes": ("toprightiso", "front", "top"),
}


def main() -> None:
    manifest_path = ARTIFACT / "renders/manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to replace render manifest: {manifest_path}")
    posthoc = _read(ARTIFACT / "posthoc.json")
    cases = []
    for case in posthoc["cases"]:
        label = str(case["label"])
        rendered = {}
        for role, key in (
            ("source", "source_step"),
            ("candidate", "candidate_step"),
            ("reference", "human_reference_step"),
        ):
            step = Path(str(case[key]))
            shape = cq.importers.importStep(str(step)).val()
            if not isinstance(shape, cq.Shape):
                raise TypeError(step)
            rendered[role] = {}
            for view in VIEWS[label]:
                destination = ARTIFACT / "renders" / label / f"{role}_{view}.png"
                destination.parent.mkdir(parents=True, exist_ok=True)
                render_to_png(
                    shape,
                    destination,
                    proj=VIEW_PROJECTIONS[view],
                    width=900,
                    height=900,
                )
                rendered[role][view] = {
                    "path": str(destination),
                    "sha256": file_sha256(destination),
                }
        cases.append(
            {
                "label": label,
                "request_id": case["request_id"],
                "instruction": case["instruction"],
                "views": rendered,
            }
        )
    payload: dict[str, Any] = {
        "phase": "posthoc_matched_rendering",
        "posthoc_sha256": file_sha256(ARTIFACT / "posthoc.json"),
        "cases": cases,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(manifest_path)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
