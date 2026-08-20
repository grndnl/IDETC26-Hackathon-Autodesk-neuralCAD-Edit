#!/usr/bin/env python3
"""Render the deterministic public benchmark score figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TEAM_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = TEAM_ROOT / "results" / "metric_bar_facets.png"

MODELS = ("Expert human", "GPT-5.2 baseline", "Ours")
COLORS = ("#8C98A5", "#174A78", "#ED6A32")
METRICS = {
    "Chamfer similarity": (0.9800160315, 0.9676464683, 0.9665245153),
    "Volume F1": (0.9058166758, 0.8500433375, 0.8409207358),
    "Diff F1 (primary)": (0.5953226392, 0.1835955526, 0.1816325272),
}


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "Montserrat",
            "font.size": 10,
            "axes.titleweight": 700,
            "axes.labelcolor": "#23303B",
            "text.color": "#17232D",
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8), facecolor="#F5F0E7")
    figure.subplots_adjust(left=0.055, right=0.985, top=0.77, bottom=0.18, wspace=0.28)
    for axis, (metric, values) in zip(axes, METRICS.items(), strict=True):
        positions = np.arange(len(MODELS))
        bars = axis.bar(positions, values, color=COLORS, edgecolor="#17232D", linewidth=0.7)
        axis.set_title(metric, loc="left", fontsize=13, pad=12)
        axis.set_ylim(0, 1.0)
        axis.set_xticks(positions, MODELS, rotation=18, ha="right")
        axis.grid(axis="y", color="#D8D2C8", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#7E8A94")
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.025,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight=700,
            )

    figure.suptitle(
        "Ours reaches 98.9% of the GPT-5.2 Diff F1 baseline",
        x=0.055,
        y=0.95,
        ha="left",
        fontsize=20,
        fontweight=800,
    )
    figure.text(
        0.055,
        0.875,
        "Official 48-request neuralCAD-Edit automatic metrics; higher is better",
        fontsize=10,
        color="#53616D",
    )
    figure.text(
        0.985,
        0.04,
        "Team Parametric Husky | Exact values from official benchmark outputs",
        ha="right",
        fontsize=8,
        color="#687580",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
