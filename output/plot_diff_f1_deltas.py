#!/usr/bin/env python3
"""Plot per-edit Diff F1 differences for GPT-5.6 ontology vs two references.

Two graphs, one each:
  * GPT5.6-ontology − human baseline
  * GPT5.6-ontology − GPT 5.6

Scores are paired by request. Missing Diff F1 values count as 0.0, matching
the leaderboard. Positive means ontology scored higher.

    cd /path/to/repo
    PYTHONPATH=$PWD uv run python output/plot_diff_f1_deltas.py
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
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

HUMAN_KEY = "human"
BASE_USER = "gpt-5.6-sol-base_cadquery-script"
ONTOLOGY_USER = "gpt-5.6-sol-final_cadquery-script"
METRIC_KEY = "diff f1 gt"
FS = 14

PLOTS = (
    {
        "a": ONTOLOGY_USER,
        "b": HUMAN_KEY,
        "title": "Diff F1: GPT5.6-ontology − human baseline",
        "filename": "diff_f1_ontology_minus_human.png",
        "color": "#1f77b4",
    },
    {
        "a": ONTOLOGY_USER,
        "b": BASE_USER,
        "title": "Diff F1: GPT5.6-ontology − GPT 5.6",
        "filename": "diff_f1_ontology_minus_baseline.png",
        "color": "#ff7f0e",
    },
)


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


def _edit_time(edit: dict) -> float:
    try:
        return float(edit.get("end_time") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _latest_edits_by_user(db) -> dict[str, dict[str, dict]]:
    """request_id -> user_key -> latest edit."""
    users = {doc["_id"]: doc for doc in db.users.find({})}
    by_request: dict[str, dict[str, dict]] = {}
    for request in db.requests.find({"request_type": "edit"}):
        req_id = request["_id"]
        gt_user = request.get("user")
        latest: dict[str, dict] = {}
        for edit in db.edits.find({"request": req_id}):
            user_id = edit.get("user")
            user = users.get(user_id) or {}
            if user_id == BASE_USER or user_id == ONTOLOGY_USER:
                key = user_id
            elif user.get("is_human") and user_id != gt_user:
                key = HUMAN_KEY
            else:
                continue
            prev = latest.get(key)
            if prev is None or _edit_time(edit) > _edit_time(prev):
                latest[key] = edit
        by_request[req_id] = latest
    return by_request


def _diff_f1_for_edit(db, edit: dict | None) -> float:
    if not edit:
        return 0.0
    rating = db.ratings.find_one({"edit": edit["_id"], "user": "similarity_eval"}) or {}
    value = _num(rating.get(METRIC_KEY))
    return 0.0 if value is None else value


def load_paired_scores(db) -> dict[str, dict[str, float]]:
    """request_id -> {human, baseline, ontology} Diff F1 vs GT."""
    paired = {}
    for req_id, edits in _latest_edits_by_user(db).items():
        paired[req_id] = {
            HUMAN_KEY: _diff_f1_for_edit(db, edits.get(HUMAN_KEY)),
            BASE_USER: _diff_f1_for_edit(db, edits.get(BASE_USER)),
            ONTOLOGY_USER: _diff_f1_for_edit(db, edits.get(ONTOLOGY_USER)),
        }
    return paired


def deltas(paired: dict[str, dict[str, float]], a: str, b: str) -> list[float]:
    return [row[a] - row[b] for row in paired.values()]


def summarize(name: str, values: list[float]) -> None:
    if not values:
        print(f"{name}: n=0")
        return
    mean = statistics.mean(values)
    median = statistics.median(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    n_pos = sum(1 for v in values if v > 0)
    n_neg = sum(1 for v in values if v < 0)
    n_zero = len(values) - n_pos - n_neg
    print(
        f"{name}\n"
        f"  n={len(values)}  mean={mean:.2f}  median={median:.2f}  std={stdev:.2f}\n"
        f"  min={min(values):.2f}  max={max(values):.2f}  "
        f"ontology higher={n_pos}  lower={n_neg}  tie={n_zero}"
    )


def plot_delta(values: list[float], title: str, color: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    box_kwargs = dict(
        patch_artist=True,
        showfliers=False,
        tick_labels=[""],
        medianprops=dict(color="black", linewidth=1.4),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
    )
    try:
        bp = ax.boxplot([values], orientation="horizontal", **box_kwargs)
    except TypeError:
        bp = ax.boxplot([values], vert=False, **box_kwargs)
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.scatter(
        values,
        np.full(len(values), 1.0),
        s=28,
        color="black",
        alpha=0.45,
        zorder=3,
        edgecolors="none",
    )
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.2)
    ax.set_title(title, fontsize=FS)
    ax.set_xlabel("Diff F1 difference", fontsize=FS)
    ax.tick_params(axis="both", labelsize=FS)
    ax.set_yticks([])
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {dest}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(REPO / "src" / "config" / "edit_192_external.json"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO / "output"),
        help="Directory for the two PNG files",
    )
    return parser.parse_args()


def main() -> None:
    os.chdir(REPO)
    args = parse_args()
    config = load_config(args.config)
    db = DatabaseManager(config)
    try:
        paired = load_paired_scores(db)
    finally:
        db.close_connection()

    if not paired:
        raise SystemExit("No paired Diff F1 scores were found.")

    print(f"Paired requests: {len(paired)}\n")
    out_dir = Path(args.out_dir)
    for spec in PLOTS:
        values = deltas(paired, spec["a"], spec["b"])
        summarize(spec["title"], values)
        print()
        plot_delta(values, spec["title"], spec["color"], out_dir / spec["filename"])


if __name__ == "__main__":
    main()
