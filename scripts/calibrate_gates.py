"""Replay old-pipeline artifacts through the four-layer gates.

  PYTHONPATH=src python scripts/calibrate_gates.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness.pipeline.edit_harness.calibrate import GateThresholds, run_calibration  # noqa: E402


def main() -> int:
    artifacts = ROOT / "workspace" / "artifacts"
    report = run_calibration(artifacts)
    out = artifacts / "_gate_calibration.json"
    slim = dict(report)
    # Keep per-run metrics but drop bulky check dumps for the on-disk report.
    slim_results = []
    for row in report.get("results") or []:
        slim_results.append(
            {
                k: row.get(k)
                for k in (
                    "run_id",
                    "weight",
                    "status",
                    "qc_verdict",
                    "ops",
                    "edit_class",
                    "geometry_ok",
                    "preservation_ok",
                    "intent_ok",
                    "visual_ok",
                    "passed",
                    "passed_geom_layers",
                    "volume_ratio",
                    "diag_ratio",
                    "max_bbox_rel",
                    "mean_target_iou",
                    "min_target_iou",
                    "min_before_iou",
                    "view_alignment",
                    "same_renderer",
                    "images_missing",
                    "geometry_error",
                )
            }
        )
    slim["results"] = slim_results
    out.write_text(json.dumps(slim, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"summary": report.get("summary"), "suggested": report.get("suggested")}, indent=2, default=str))
    print(f"wrote {out}")
    high = (report.get("summary") or {}).get("high") or {}
    rate = ((high.get("all_gates") or {}).get("rate"))
    print(f"high-weight all-gates rate={rate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
