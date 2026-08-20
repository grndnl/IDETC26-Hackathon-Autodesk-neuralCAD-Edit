#!/usr/bin/env python3
"""Render matched source/candidate/reference views for the Milestone 29 report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256
from src.utils.cadquery_rendering import VIEW_PROJECTIONS, render_to_png

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "experiments/contract_recovery/artifacts/m29_contract_recovery_v2"
APPEARANCE = (
    ROOT / "experiments/appearance_ablation/artifacts/m29_appearance_ablation_v3"
)
OUTPUT = CONTRACT / "report_inputs"


def main() -> None:
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to replace render manifest: {manifest_path}")
    contract = _read(CONTRACT / "posthoc.json")["cases"][0]
    lever = _read(APPEARANCE / "lever_execution_posthoc.json")
    cases = [
        _render_case("lever", lever, ("top", "right")),
        _render_case("covers", contract, ("toprightiso", "front")),
    ]
    payload: dict[str, Any] = {
        "phase": "posthoc_matched_report_rendering",
        "case_count": len(cases),
        "cases": cases,
    }
    payload["manifest_sha256"] = canonical_sha256(payload)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(manifest_path)


def _render_case(
    label: str,
    evidence: dict[str, Any],
    views: tuple[str, ...],
) -> dict[str, Any]:
    paths = {
        "source": Path(str(evidence["source_step"])),
        "candidate": Path(str(evidence["candidate_step"])),
        "reference": Path(str(evidence["human_reference_step"])),
    }
    rendered = {}
    for role, step_path in paths.items():
        root = cq.importers.importStep(str(step_path)).val()
        if not isinstance(root, cq.Shape):
            raise TypeError(step_path)
        rendered[role] = {}
        for view in views:
            destination = OUTPUT / label / f"{role}_{view}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            render_to_png(
                root,
                destination,
                proj=VIEW_PROJECTIONS[view],
                width=900,
                height=900,
            )
            rendered[role][view] = {
                "path": str(destination),
                "sha256": file_sha256(destination),
            }
    return {
        "label": label,
        "request_id": evidence["request_id"],
        "instruction": evidence["instruction"],
        "views": rendered,
    }


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
