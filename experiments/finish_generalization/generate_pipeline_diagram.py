#!/usr/bin/env python3
"""Generate the Milestone 13 pipeline/bottleneck SVG with svgkit."""

from __future__ import annotations

import argparse
from pathlib import Path

import drawsvg  # ty: ignore[unresolved-import]

from svgkit.arrows import arrow, elbow  # ty: ignore[unresolved-import]
from svgkit.canvas import Canvas  # ty: ignore[unresolved-import]
from svgkit.layout import row  # ty: ignore[unresolved-import]
from svgkit.nodes import PANEL_PAD, panel  # ty: ignore[unresolved-import]
from svgkit.palette import Palette  # ty: ignore[unresolved-import]
from svgkit.text import label  # ty: ignore[unresolved-import]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def tagged_panel(
    *,
    heading: str,
    lines: list[str],
    color: str,
    palette: Palette,
    width: float,
    height: float,
):
    node = panel(
        0,
        0,
        heading=heading,
        lines=lines,
        palette=palette,
        min_width=width,
        min_height=height,
    )
    node.elements.append(
        drawsvg.Rectangle(
            PANEL_PAD,
            node.height - 10,
            node.width - 2 * PANEL_PAD,
            4,
            fill=color,
            stroke="none",
        )
    )
    return node


def main() -> None:
    args = parse_args()
    colors = {
        "eye": "#2563EB",
        "interface": "#D97706",
        "hand": "#DC2626",
        "verification": "#059669",
        "benchmark": "#7C3AED",
    }
    palette = Palette.from_template("default", legend=colors)
    stage_width = 236
    stage_height = 116
    stages = [
        tagged_panel(
            heading="1  Human request",
            lines=["Natural language", "may omit CAD priors"],
            color=colors["eye"],
            palette=palette,
            width=stage_width,
            height=stage_height,
        ),
        tagged_panel(
            heading="2  Source inventory",
            lines=["Exact candidate groups", "handles stay hidden"],
            color=colors["interface"],
            palette=palette,
            width=stage_width,
            height=stage_height,
        ),
        tagged_panel(
            heading="3  VLM selection",
            lines=["Choose semantic group", "and operation"],
            color=colors["eye"],
            palette=palette,
            width=stage_width,
            height=stage_height,
        ),
        tagged_panel(
            heading="4  Contract compiler",
            lines=["Bind exact members", "validate parameters"],
            color=colors["interface"],
            palette=palette,
            width=stage_width,
            height=stage_height,
        ),
        tagged_panel(
            heading="5  Typed CAD hand",
            lines=["CadQuery / OCCT", "transactional edit"],
            color=colors["hand"],
            palette=palette,
            width=stage_width,
            height=stage_height,
        ),
        tagged_panel(
            heading="6  Candidate gates",
            lines=["Deterministic checks", "+ semantic VLM review"],
            color=colors["verification"],
            palette=palette,
            width=stage_width,
            height=stage_height,
        ),
        tagged_panel(
            heading="7  Post-hoc score",
            lines=["Chamfer / Volume", "Diff F1"],
            color=colors["benchmark"],
            palette=palette,
            width=stage_width,
            height=stage_height,
        ),
    ]
    row(stages, x0=40, y=88, gap=34)

    issue_width = 390
    issue_height = 146
    issues = [
        tagged_panel(
            heading="Eye / semantic grounding",
            lines=["Coffee: underside, not back", "Replacement: C01, not C03"],
            color=colors["eye"],
            palette=palette,
            width=issue_width,
            height=issue_height,
        ),
        tagged_panel(
            heading="Harness interface",
            lines=["Wheel: correct TG01 rejected", "because count=12 was redundant"],
            color=colors["interface"],
            palette=palette,
            width=issue_width,
            height=issue_height,
        ),
        tagged_panel(
            heading="Hand / kernel coverage",
            lines=[
                "Plane+cone removal unsupported",
                "All-edge exact fillet infeasible",
            ],
            color=colors["hand"],
            palette=palette,
            width=issue_width,
            height=issue_height,
        ),
        tagged_panel(
            heading="Benchmark visibility",
            lines=["No-edit Diff F1 = 1.0", "on two real local changes"],
            color=colors["benchmark"],
            palette=palette,
            width=issue_width,
            height=issue_height,
        ),
    ]
    row(issues, x0=145, y=385, gap=58)

    canvas = Canvas(1980, 610, palette)
    canvas.add(
        label(
            40,
            26,
            "Where the six-case generalization probe actually failed",
            role="heading",
            palette=palette,
        )
    )
    canvas.add(*stages, *issues)
    for left, right in zip(stages, stages[1:]):
        canvas.add(arrow(left.edge("right"), right.edge("left"), palette=palette))
    canvas.add(
        elbow(stages[2].edge("bottom"), issues[0].edge("top"), palette=palette),
        elbow(stages[3].edge("bottom"), issues[1].edge("top"), palette=palette),
        elbow(stages[4].edge("bottom"), issues[2].edge("top"), palette=palette),
        elbow(stages[6].edge("bottom"), issues[3].edge("top"), palette=palette),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(canvas.to_svg(), encoding="utf-8")


if __name__ == "__main__":
    main()
