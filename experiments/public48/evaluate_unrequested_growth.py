#!/usr/bin/env python3
"""Evaluate the unrequested-growth postcondition over every published candidate.

Runs :func:`src.harnesses.neuralcad.unrequested_growth.assess_growth` against
each route candidate the Public-48 runs left on disk, joins the verdict to that
candidate's post-hoc scores from ``candidate_table.py``, and reports every
rejection with its cost. Zero model calls; ground truth is read only through the
pre-computed score table, never by the rule under test.

Usage::

    uv run python -m experiments.public48.evaluate_unrequested_growth
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments.public48.cases import load_cases
from experiments.public48.portfolio_replay import load_table, replay_run, aggregate
from src.harnesses.neuralcad.models import RouteStatus, RouteTrial
from src.harnesses.neuralcad.unrequested_growth import assess_growth

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "experiments/public48/artifacts"
DEFAULT_RUNS = ("final48_merged",)
DEFAULT_TABLE = ARTIFACTS / "candidate_table_v1/candidates.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def discover_runs() -> list[str]:
    """Every run directory that published route candidates."""

    names = list(DEFAULT_RUNS)
    names.extend(sorted(path.name for path in ARTIFACTS.glob("argus5_r1*")))
    return [name for name in names if (ARTIFACTS / name / "cases").is_dir()]


def assess_run(run: str, instructions: dict[int, str]) -> list[dict[str, Any]]:
    """Assess every produced candidate of one run directory."""

    rows: list[dict[str, Any]] = []
    for case_dir in sorted((ARTIFACTS / run / "cases").glob("*")):
        portfolio_path = case_dir / "run_01" / "portfolio.json"
        if not portfolio_path.is_file():
            continue
        index = int(case_dir.name.split("-")[0])
        record = json.loads(portfolio_path.read_text(encoding="utf-8"))
        for raw in record["trials"]:
            trial = RouteTrial.model_validate(raw)
            if trial.status != RouteStatus.PRODUCED:
                continue
            result = trial.result
            snapshot = result.snapshot if result is not None else None
            assessment = assess_growth(
                source_bbox=snapshot.summary.bbox if snapshot is not None else None,
                candidate_step=trial.candidate_step,
                request_text=instructions.get(index),
                result=result,
            )
            rows.append(
                {
                    "run": run,
                    "index": index,
                    "route": trial.route,
                    "has_plan": result is not None and result.plan is not None,
                    **assessment.as_record(),
                }
            )
    return rows


def join_scores(
    rows: Sequence[dict[str, Any]],
    table: dict[tuple[int, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach post-hoc Diff/Vol/Chamfer to each assessed candidate."""

    joined: list[dict[str, Any]] = []
    for row in rows:
        scored = table.get((int(row["index"]), str(row["route"])), {})
        joined.append(
            {
                **row,
                "diff_f1": scored.get("diff_f1"),
                "vol_f1": scored.get("vol_f1"),
                "chamfer": scored.get("chamfer"),
            }
        )
    return joined


def main() -> None:
    args = parse_args()
    cases = load_cases()
    instructions = {case.index: case.instruction for case in cases}
    table = load_table(args.table.resolve())
    runs = args.runs if args.runs else discover_runs()

    rows: list[dict[str, Any]] = []
    for run in runs:
        rows.extend(assess_run(run, instructions))
    rows = join_scores(rows, table)

    grown = [row for row in rows if row["grown_axes"]]
    rejected = [row for row in rows if row["unwarranted"]]

    replays = replay_run(ARTIFACTS / "final48_merged", table)
    payload = {
        "runs": runs,
        "candidate_count": len(rows),
        "measured": sum(1 for row in rows if row["measured"]),
        "grown_beyond_one_voxel": len(grown),
        "rejected": [
            {key: row[key] for key in ("run", "index", "route", "note", "diff_f1")}
            for row in rejected
        ],
        "grown": grown,
        "selection_after_rule": aggregate(replays),
        "rows": rows,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    print(
        f"{'run':16s} {'#':>3s} {'route':14s} {'axes':>26s} "
        f"{'warrant':28s} {'diff_f1':>8s}"
    )
    for row in sorted(grown, key=lambda item: (item["run"], item["index"])):
        axes = ", ".join(
            f"{axis['axis']}{max(axis['below_mm'], axis['above_mm']):.3f}mm"
            f"/{axis['voxels']:.1f}vx"
            for axis in row["grown_axes"]
        )
        warrant = row["warrant"] or "NONE -> REJECT"
        score = "n/a" if row["diff_f1"] is None else f"{row['diff_f1']:.4f}"
        print(
            f"{row['run']:16s} {row['index']:3d} {row['route']:14s} "
            f"{axes:>26s} {warrant:28s} {score:>8s}"
        )
    print()
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "candidate_count",
                    "measured",
                    "grown_beyond_one_voxel",
                    "rejected",
                    "selection_after_rule",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
