#!/usr/bin/env python3
"""Summarize per-edit cost and token counts, then save two horizontal box plots.

Default comparison is GPT-5.6 baseline vs GPT-5.6 final.

    cd /path/to/repo
    PYTHONPATH=$PWD uv run python output/plot_cost_token_boxplots.py
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.db import DatabaseManager
from src.utils.process_config import load_config

DISPLAY_NAMES = {
    "claude-sonnet-4.5_cadquery-script": "Claude 4.5",
    "gemini-3-pro_cadquery-script": "Gemini 3 Pro",
    "gpt-5.2_cadquery-script": "GPT-5.2",
    "gpt-5.2-ours_cadquery-script": "GPT-5.2 ours",
    "gpt-5.6-sol_cadquery-script": "GPT-5.6 paper",
    "gpt-5.6-sol-base_cadquery-script": "GPT-5.6 baseline",
    "gpt-5.6-sol-ontology_cadquery-script": "GPT-5.6 ontology",
    "gpt-5.6-sol-ontologies_cadquery-script": "GPT-5.6 ontologies",
    "gpt-5.6-sol-final_cadquery-script": "GPT-5.6 final",
}

PREFERRED_ORDER = [
    "gpt-5.6-sol-base_cadquery-script",
    "gpt-5.6-sol-final_cadquery-script",
]

COMPARE_USERS = [
    "gpt-5.6-sol-base_cadquery-script",
    "gpt-5.6-sol-final_cadquery-script",
]


def _num(value) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if x != x:
        return None
    return x


def load_run_series(db) -> dict[str, dict[str, list[float]]]:
    """userId -> {cost, total, input, output} lists (one value per edit)."""
    series: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"cost": [], "total": [], "input": [], "output": []}
    )
    n_edits: dict[str, int] = defaultdict(int)
    for edit in db.edits.find({}):
        user = edit.get("user")
        if not user:
            continue
        n_edits[user] += 1
        tc = edit.get("token_counts") or {}
        cost = _num(tc.get("cost_estimate"))
        inp = _num(tc.get("input_tokens"))
        out = _num(tc.get("output_tokens"))
        total = _num(tc.get("total_tokens"))
        if total is None and (inp is not None or out is not None):
            total = (inp or 0.0) + (out or 0.0)
        if cost is not None:
            series[user]["cost"].append(cost)
        if total is not None:
            series[user]["total"].append(total)
        if inp is not None:
            series[user]["input"].append(inp)
        if out is not None:
            series[user]["output"].append(out)

    keep = {}
    for user, counts in n_edits.items():
        if counts < 40:
            continue
        data = series[user]
        if not data["cost"] and not data["total"]:
            continue
        keep[user] = data
    return keep


def ordered_users(users: list[str], restrict: list[str] | None) -> list[str]:
    if restrict:
        return [u for u in restrict if u in users]
    preferred = [u for u in PREFERRED_ORDER if u in users]
    extra = [u for u in sorted(users) if u not in preferred]
    return preferred + extra


def label(user: str) -> str:
    return DISPLAY_NAMES.get(user, user.replace("_cadquery-script", ""))


def summarize(name: str, values: list[float], money: bool = False) -> str:
    if not values:
        return f"{name:8s}  n=0"
    mean = statistics.mean(values)
    median = statistics.median(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    if money:
        return (
            f"{name:8s}  n={len(values):2d}  "
            f"mean=${mean:.4f}  median=${median:.4f}  "
            f"std=${stdev:.4f}  min=${min(values):.4f}  max=${max(values):.4f}"
        )
    return (
        f"{name:8s}  n={len(values):2d}  "
        f"mean={mean:,.1f}  median={median:,.1f}  "
        f"std={stdev:,.1f}  min={min(values):,.0f}  max={max(values):,.0f}"
    )


def print_summary(series: dict[str, dict[str, list[float]]], users: list[str]) -> None:
    print("Per-edit cost and tokens (48-sample runs)\n")
    for user in users:
        data = series[user]
        print(label(user))
        print("  " + summarize("cost", data["cost"], money=True))
        print("  " + summarize("tokens", data["total"]))
        print("  " + summarize("input", data["input"]))
        print("  " + summarize("output", data["output"]))
        print()


FS = 14


def _strip_horizontal(ax, values):
    for i, vals in enumerate(values, start=1):
        if not vals:
            continue
        ax.scatter(
            vals,
            np.full(len(vals), float(i)),
            s=28,
            color="black",
            alpha=0.45,
            zorder=3,
            edgecolors="none",
        )


def _boxplot_horizontal(ax, values, labels, color):
    box_kwargs = dict(
        patch_artist=True,
        showfliers=False,
        tick_labels=labels,
        medianprops=dict(color="black", linewidth=1.4),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
    )
    try:
        bp = ax.boxplot(values, orientation="horizontal", **box_kwargs)
    except TypeError:
        bp = ax.boxplot(values, vert=False, **box_kwargs)
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    _strip_horizontal(ax, values)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.tick_params(axis="both", labelsize=FS)
    return bp


def plot_boxes(series: dict[str, dict[str, list[float]]], users: list[str], dest: Path) -> None:
    labels = [label(u) for u in users]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stem = dest.with_suffix("")
    # If dest is the old combined name, write two sibling files.
    if dest.name == "cost_token_boxplots.png":
        cost_path = dest.with_name("cost_boxplot.png")
        token_path = dest.with_name("token_boxplot.png")
    else:
        cost_path = Path(f"{stem}_cost.png")
        token_path = Path(f"{stem}_tokens.png")

    fig, ax = plt.subplots(figsize=(9.5, 2.2 + 1.0 * len(users)))
    _boxplot_horizontal(ax, [series[u]["cost"] for u in users], labels, "#1f77b4")
    ax.set_title("Estimated cost per edit", fontsize=FS)
    ax.set_xlabel("USD", fontsize=FS)
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(cost_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {cost_path}")

    fig, ax = plt.subplots(figsize=(9.5, 2.2 + 1.0 * len(users)))
    _boxplot_horizontal(ax, [series[u]["total"] for u in users], labels, "#ff7f0e")
    ax.set_title("Total tokens per edit", fontsize=FS)
    ax.set_xlabel("Tokens", fontsize=FS)
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(token_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {token_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(REPO / "src" / "config" / "edit_192_external.json"),
    )
    parser.add_argument(
        "--out",
        default=str(REPO / "output" / "cost_token_boxplots.png"),
        help="PNG path for the box plots",
    )
    parser.add_argument(
        "--all-runs",
        action="store_true",
        help="Include every 48-sample run instead of only 5.6 baseline vs final",
    )
    return parser.parse_args()


def main() -> None:
    os.chdir(REPO)
    args = parse_args()
    config = load_config(args.config)
    db = DatabaseManager(config)
    try:
        series = load_run_series(db)
    finally:
        db.close_connection()

    restrict = None if args.all_runs else COMPARE_USERS
    users = ordered_users(list(series), restrict)
    if not users:
        raise SystemExit("No 48-sample runs with cost/token data were found.")

    print_summary(series, users)
    plot_boxes(series, users, Path(args.out))


if __name__ == "__main__":
    main()
