#!/usr/bin/env python3
"""Benchmark OCP + optional Palmetto feature probing over STEP files."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path

from harness.pipeline.feature_probe import build_feature_probe, resolve_palmetto_engine


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return round(xs[lo], 4)
    frac = pos - lo
    return round(xs[lo] * (1 - frac) + xs[hi] * frac, 4)


def summarize(values: list[float]) -> dict[str, float | None]:
    return {
        "count": len(values),
        "mean_s": round(statistics.fmean(values), 4) if values else None,
        "p50_s": percentile(values, 50),
        "p95_s": percentile(values, 95),
        "max_s": round(max(values), 4) if values else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", nargs="?", default="input/gt_inputs")
    parser.add_argument("--engine", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default="feature_probe_benchmark.json")
    parser.add_argument("--csv", default="feature_probe_benchmark.csv")
    parser.add_argument("--no-palmetto", action="store_true")
    parser.add_argument("--require-palmetto", action="store_true")
    args = parser.parse_args()

    root = Path(args.input_root)
    steps = sorted(root.glob("**/input.step"))
    if args.limit > 0:
        steps = steps[: args.limit]
    engine = resolve_palmetto_engine(args.engine)
    if args.require_palmetto and engine is None:
        print("palmetto_engine not found", file=sys.stderr)
        return 2

    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="feature_probe_bench_") as td:
        for idx, step in enumerate(steps, 1):
            started = time.perf_counter()
            report = build_feature_probe(
                step,
                cache_dir=td,
                palmetto_engine=engine,
                palmetto_enabled=not args.no_palmetto,
                force=True,
            )
            sources = report.get("sources") or {}
            ocp = sources.get("ocp") or {}
            palmetto = sources.get("palmetto") or {}
            candidates = report.get("feature_candidates") or []
            rows.append(
                {
                    "case": step.parent.name,
                    "step": str(step.resolve()),
                    "ok": bool(report.get("ok")),
                    "solid_count": (report.get("model") or {}).get("solid_count"),
                    "face_count": (report.get("model") or {}).get("face_count"),
                    "edge_count": (report.get("model") or {}).get("edge_count"),
                    "candidate_count": len(candidates),
                    "ocp_candidate_count": sum(c.get("source") == "ocp" for c in candidates),
                    "palmetto_candidate_count": sum(c.get("source") == "palmetto" for c in candidates),
                    "ocp_ok": bool(ocp.get("ok")),
                    "ocp_s": float(ocp.get("elapsed_s") or 0.0),
                    "palmetto_available": bool(palmetto.get("available")),
                    "palmetto_ok": bool(palmetto.get("ok")),
                    "palmetto_s": float(palmetto.get("elapsed_s") or 0.0),
                    "total_s": round(time.perf_counter() - started, 4),
                    "warning_count": len(report.get("warnings") or []),
                }
            )
            print(f"[{idx:02d}/{len(steps):02d}] {step.parent.name}: ok={report.get('ok')} ocp={ocp.get('elapsed_s')}s palmetto={palmetto.get('elapsed_s')}s", flush=True)

    ocp_times = [float(r["ocp_s"]) for r in rows if r["ocp_ok"]]
    palmetto_times = [float(r["palmetto_s"]) for r in rows if r["palmetto_ok"]]
    total_times = [float(r["total_s"]) for r in rows if r["ok"]]
    summary = {
        "input_root": str(root.resolve()),
        "case_count": len(rows),
        "success_count": sum(bool(r["ok"]) for r in rows),
        "success_rate": round(sum(bool(r["ok"]) for r in rows) / max(len(rows), 1), 4),
        "palmetto_engine": str(engine) if engine else None,
        "palmetto_available": engine is not None,
        "palmetto_success_count": sum(bool(r["palmetto_ok"]) for r in rows),
        "palmetto_nonempty_count": sum(
            int(r["palmetto_candidate_count"]) > 0 for r in rows
        ),
        "palmetto_nonempty_rate": round(
            sum(int(r["palmetto_candidate_count"]) > 0 for r in rows)
            / max(len(rows), 1),
            4,
        ),
        "palmetto_candidate_count_mean": round(
            statistics.fmean(int(r["palmetto_candidate_count"]) for r in rows), 4
        )
        if rows
        else None,
        "ocp_timing": summarize(ocp_times),
        "palmetto_timing": summarize(palmetto_times),
        "total_timing": summarize(total_times),
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with Path(args.csv).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["case"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
