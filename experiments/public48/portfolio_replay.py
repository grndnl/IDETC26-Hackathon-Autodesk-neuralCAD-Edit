#!/usr/bin/env python3
"""Replay portfolio selection policies offline against the all-candidates table.

``candidate_table.py`` scores every published route candidate once. This module
re-runs ``portfolio.rank_portfolio`` over the *recorded* route trials of a run and
looks the winner's score up in that table, so a selection policy can be evaluated
across all 48 requests with zero model calls and zero geometry re-scoring.

Ground truth is never read here: the scores come from the pre-computed table, and
the selection itself sees only the source-derived evidence the harness saw.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.public48.cases import load_cases
from src.harnesses.neuralcad.models import RouteTrial
from src.harnesses.neuralcad.portfolio import rank_portfolio

METRICS: tuple[str, ...] = ("diff_f1", "vol_f1", "chamfer")


@dataclass(frozen=True, slots=True)
class CaseReplay:
    """One request's selection outcome under a replayed policy."""

    index: int
    request_id: str
    title: str
    instruction: str
    route: str
    deciding_rule: str
    band: str
    scores: dict[str, float]
    replayable: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("experiments/public48/artifacts/final48_merged"),
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=Path(
            "experiments/public48/artifacts/candidate_table_v1/candidates.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = load_table(args.table.resolve())
    replays = replay_run(args.run_dir.resolve(), table)
    print(json.dumps(aggregate(replays), sort_keys=True, indent=2))


def load_table(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Index the all-candidates table by ``(request index, route)``."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    return {(int(row["index"]), str(row["route"])): row for row in payload["rows"]}


def load_trials(run_dir: Path) -> dict[str, tuple[RouteTrial, ...]]:
    """Reconstruct every case's recorded route trials from ``portfolio.json``."""

    output: dict[str, tuple[RouteTrial, ...]] = {}
    for summary_path in sorted((run_dir / "cases").glob("*/case_summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        request_id = str(summary["request_id"])
        portfolio_path = summary_path.parent / "run_01" / "portfolio.json"
        if not portfolio_path.is_file():
            continue
        record = json.loads(portfolio_path.read_text(encoding="utf-8"))
        output[request_id] = tuple(
            RouteTrial.model_validate(trial) for trial in record["trials"]
        )
    return output


def replay_run(
    run_dir: Path,
    table: Mapping[tuple[int, str], Mapping[str, Any]],
    *,
    shipped_fallback: str = "__source__",
) -> list[CaseReplay]:
    """Re-select a winner for every request and attach its post-hoc scores.

    A request whose run left no ``portfolio.json`` (a timeout) has no portfolio to
    replay; it keeps the source geometry it shipped, which no selection policy can
    change, and is carried through unaltered so the mean stays over all 48.
    """

    trials_by_request = load_trials(run_dir)
    replays: list[CaseReplay] = []
    for case in load_cases():
        trials = trials_by_request.get(case.request_id)
        if trials is None:
            replays.append(
                CaseReplay(
                    index=case.index,
                    request_id=case.request_id,
                    title=case.title,
                    instruction=case.instruction,
                    route=shipped_fallback,
                    deciding_rule="not_replayable",
                    band="n/a",
                    scores=_scores(table, case.index, shipped_fallback),
                    replayable=False,
                )
            )
            continue
        selection = rank_portfolio(trials, request_text=case.instruction)
        replays.append(
            CaseReplay(
                index=case.index,
                request_id=case.request_id,
                title=case.title,
                instruction=case.instruction,
                route=selection.winner.route,
                deciding_rule=selection.deciding_rule,
                band=selection.expected_change.band,
                scores=_scores(table, case.index, selection.winner.route),
                replayable=True,
            )
        )
    return replays


def aggregate(replays: Sequence[CaseReplay]) -> dict[str, float]:
    """Mean of each metric over every replayed request."""

    if not replays:
        raise ValueError("At least one replay is required")
    return {
        metric: sum(replay.scores[metric] for replay in replays) / len(replays)
        for metric in METRICS
    }


def oracle_ceiling(
    table: Mapping[tuple[int, str], Mapping[str, Any]],
    indices: Iterable[int],
    *,
    metric: str = "diff_f1",
) -> dict[str, Any]:
    """Best-available-candidate mean.

    This is a *diagnostic ceiling*: it requires knowing the ground-truth score of
    every candidate before choosing one, which no submittable system can do. It
    bounds what selection work could ever be worth; it is never a result.
    """

    picks: list[dict[str, Any]] = []
    for index in indices:
        options = [(key[1], row) for key, row in table.items() if key[0] == index]
        if not options:
            continue
        route, row = max(options, key=lambda item: _zero(item[1].get(metric)))
        picks.append(
            {
                "index": index,
                "route": route,
                **{name: _zero(row.get(name)) for name in METRICS},
            }
        )
    if not picks:
        raise ValueError("The table contains no candidates")
    return {
        "metric": metric,
        "picks": picks,
        "means": {
            name: sum(pick[name] for pick in picks) / len(picks) for name in METRICS
        },
    }


def _scores(
    table: Mapping[tuple[int, str], Mapping[str, Any]],
    index: int,
    route: str,
) -> dict[str, float]:
    row = table.get((index, route))
    if row is None:
        raise LookupError(f"No scored candidate for request {index} route {route!r}")
    return {metric: _zero(row.get(metric)) for metric in METRICS}


def _zero(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number == number else 0.0


if __name__ == "__main__":
    main()
