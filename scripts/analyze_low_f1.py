#!/usr/bin/env python3
"""Relate low diff-F1 to no-effect versus changed-but-wrong outcomes."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from harness.pipeline.edit_harness.diagnostics import classify_edit_effect
from harness.pipeline.edit_harness.inspect import inspect_step


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _artifact_effect(artifacts: Path, run_id: str) -> tuple[str, str]:
    root = artifacts / run_id
    report_path = root / "08_harness/final/report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            effect = report.get("edit_effect") or {}
            if effect.get("effect_class"):
                return str(effect["effect_class"]), "harness_report"
        except (OSError, json.JSONDecodeError):
            pass
    effects = sorted((root / "08_harness/iterations").glob("*/edit_effect.json"))
    if effects:
        try:
            effect = json.loads(effects[-1].read_text(encoding="utf-8")).get("effect") or {}
            if effect.get("effect_class"):
                return str(effect["effect_class"]), "iteration_effect"
        except (OSError, json.JSONDecodeError):
            pass

    base = root / "01_input/input.step"
    output = root / "06_output/output.step"
    if not output.is_file():
        output = root / "08_harness/final/output.step"
    if base.is_file() and output.is_file():
        before = inspect_step(base, include_features=False)
        after = inspect_step(output, include_features=False)
        if before.get("ok") and after.get("ok"):
            comparison = {
                "base": before,
                "candidate": after,
                "delta": {
                    key: float(after.get(key) or 0.0) - float(before.get(key) or 0.0)
                    for key in ("volume_mm3", "diag_mm", "face_count", "solid_count")
                },
                "intent_ok": False,
                "preservation_ok": True,
            }
            centers = (before.get("center") or []), (after.get("center") or [])
            if all(isinstance(c, list) and len(c) >= 3 for c in centers):
                comparison["delta"]["center_distance_mm"] = sum(
                    (float(centers[1][i]) - float(centers[0][i])) ** 2 for i in range(3)
                ) ** 0.5
            bbox_values = []
            for axis in ("x", "y", "z"):
                a = (before.get("bounding_box") or {}).get(axis) or []
                b = (after.get("bounding_box") or {}).get(axis) or []
                if len(a) >= 2 and len(b) >= 2:
                    bbox_values.extend(abs(float(b[i]) - float(a[i])) for i in (0, 1))
            comparison["delta"]["bbox_max_abs_mm"] = max(bbox_values) if bbox_values else None
            effect = classify_edit_effect(comparison)
            return str(effect.get("effect_class") or "unknown"), "step_geometry"
    return "no_output", "artifact_missing"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default="gt_vs_gt20260820_2_48.csv")
    parser.add_argument("--artifacts", default="workspace/artifacts")
    parser.add_argument("--stl-cache", default="stl_cache")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--output", default="low_f1_effect_analysis.json")
    parser.add_argument("--rows-output", default="low_f1_effect_analysis.csv")
    args = parser.parse_args()

    with Path(args.csv_path).open(encoding="utf-8-sig", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    rows = []
    for row in source_rows:
        f1 = _float(row.get("diff_f1"))
        if f1 is None or f1 >= args.threshold:
            continue
        run_id = str(row.get("run_id") or "")
        effect, effect_source = _artifact_effect(Path(args.artifacts), run_id)
        difficulty = str(row.get("difficulty") or "unknown")
        case_id = int(row.get("case_id") or 0)
        cache_dir = Path(args.stl_cache) / difficulty / f"task_{case_id:03d}"
        metric_method = row.get("metric_method") or "chamfer_similarity_norm+volume_f1+diff_f1"
        rows.append(
            {
                "run_id": run_id,
                "difficulty": difficulty,
                "case_id": case_id,
                "diff_f1": f1,
                "volume_f1": _float(row.get("volume_f1")),
                "metric_mean": _float(row.get("metric_mean")),
                "effect_class": effect,
                "effect_source": effect_source,
                "metric_method": metric_method,
                "stl_cache_complete": all((cache_dir / name).is_file() for name in ("start.stl", "gt_human.stl")),
            }
        )

    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["effect_class"])].append(float(row["diff_f1"]))
    groups = {
        key: {
            "count": len(values),
            "diff_f1_mean": round(statistics.fmean(values), 6),
            "diff_f1_median": round(statistics.median(values), 6),
        }
        for key, values in sorted(grouped.items())
    }
    report = {
        "source_csv": str(Path(args.csv_path).resolve()),
        "low_f1_threshold": args.threshold,
        "source_case_count": len(source_rows),
        "low_f1_case_count": len(rows),
        "groups": groups,
        "interpretation": (
            "no_effect primarily loses edit recall; wrong_effect can lose both precision and recall. "
            "Compare group means only when both groups have enough cases."
        ),
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with Path(args.rows_output).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["run_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
