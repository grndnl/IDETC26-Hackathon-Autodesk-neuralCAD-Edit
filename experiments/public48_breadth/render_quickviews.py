#!/usr/bin/env python3
"""Render one request-relevant source/candidate/reference view per candidate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256
from src.utils.cadquery_rendering import VIEW_PROJECTIONS, render_to_png

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "experiments/public48_breadth/artifacts/m28_all48_v1"
PREFERRED_VIEW = {
    "1770169445.8914912": "toprightiso",
    "1770169718.2982779": "front",
    "1770169975.851399": "back",
    "1758875163.609787": "toprightiso",
    "1770174133.012106": "front",
    "1758863141.735564": "top",
    "1759209917.917027": "toprightiso",
    "1759210049.432666": "bottom",
    "1769424096.996583": "toprightiso",
    "1770205912.1187751": "toprightiso",
    "1770171470.1448698": "front",
}


def main() -> None:
    posthoc = _read(ARTIFACT / "posthoc.json")
    records = []
    for index, case in enumerate(posthoc["cases"], start=1):
        label = str(case["label"])
        view_name = _preferred_view(str(case["request_id"]))
        output = ARTIFACT / "quickviews" / label
        source_png = output / f"source_{view_name}.png"
        candidate_png = output / f"candidate_{view_name}.png"
        reference_png = output / f"human_reference_{view_name}.png"
        output.mkdir(parents=True, exist_ok=True)
        _render(Path(str(case["source_step"])), source_png, view_name)
        _render(Path(str(case["candidate_step"])), candidate_png, view_name)
        _render(
            Path(str(case["human_reference_step"])),
            reference_png,
            view_name,
        )
        records.append(
            {
                "label": label,
                "request_id": case["request_id"],
                "view_name": view_name,
                "source_view": str(source_png),
                "source_view_sha256": file_sha256(source_png),
                "candidate_view": str(candidate_png),
                "candidate_view_sha256": file_sha256(candidate_png),
                "reference_view": str(reference_png),
                "reference_view_sha256": file_sha256(reference_png),
            }
        )
        print(
            f"[{index:02d}/{len(posthoc['cases']):02d}] {label} · {view_name}",
            flush=True,
        )
    manifest: dict[str, Any] = {
        "phase": "posthoc_request_relevant_matched_quickviews_v4",
        "posthoc_sha256": file_sha256(ARTIFACT / "posthoc.json"),
        "case_count": len(records),
        "cases": records,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    manifest_path = ARTIFACT / "quickviews_v4.json"
    if manifest_path.exists():
        existing = _read(manifest_path)
        if existing != manifest:
            raise FileExistsError(
                f"Refusing to replace quickview manifest: {manifest_path}"
            )
    else:
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(manifest_path)


def _render(step_path: Path, output: Path, view_name: str) -> None:
    if output.is_file():
        return
    root = cq.importers.importStep(str(step_path)).val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(root).__name__}")
    render_to_png(
        root,
        output,
        proj=VIEW_PROJECTIONS[view_name],
        width=900,
        height=900,
    )
    if not output.is_file():
        raise RuntimeError(f"Renderer did not create {output}")


def _preferred_view(request_id: str) -> str:
    for suffix, view_name in PREFERRED_VIEW.items():
        if request_id.endswith(suffix):
            return view_name
    return "toprightiso"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
