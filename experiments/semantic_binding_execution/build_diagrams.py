#!/usr/bin/env python3
"""Build large SVG explanations for the Milestone 23 technical report."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

from experiments.semantic_binding_execution.protocol import REPORT_ROOT

SKILL_ROOT = Path(
    os.environ.get(
        "SVG_DIAGRAM_SKILL_ROOT",
        "/home/xarthurx/.codex/skills/svg-diagram",
    )
)
sys.path.insert(0, str(SKILL_ROOT))

drawsvg = importlib.import_module("drawsvg")
arrows = importlib.import_module("svgkit.arrows")
canvas = importlib.import_module("svgkit.canvas")
layout = importlib.import_module("svgkit.layout")
nodes = importlib.import_module("svgkit.nodes")
palette = importlib.import_module("svgkit.palette")
text = importlib.import_module("svgkit.text")

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    output = (REPO_ROOT / REPORT_ROOT / "assets").resolve()
    output.mkdir(parents=True, exist_ok=True)
    colors = palette.Palette.from_template(
        "default",
        legend={
            "good": "#16845B",
            "warn": "#B66A00",
            "bad": "#C93636",
            "blue": "#2563EB",
        },
    )
    _pipeline(colors, output / "pipeline.svg")
    _spanner_context(colors, output / "spanner-context.svg")
    _nozzle_hand(colors, output / "nozzle-hand.svg")


def _pipeline(colors: Any, output: Path) -> None:
    drawing = canvas.Canvas(1480, 320, colors)
    drawing.add(
        text.label(
            28,
            38,
            "The harness is a sequence of evidence gates, not one monolithic planner",
            role="heading",
            palette=colors,
        )
    )
    stages = [
        nodes.panel(
            0,
            0,
            heading="1  Understand",
            lines=["object + functional term", "relation + requested action"],
            palette=colors,
            min_width=210,
            min_height=128,
        ),
        nodes.panel(
            0,
            0,
            heading="2  Recall",
            lines=["high-recall target groups", "component diversity"],
            palette=colors,
            min_width=210,
            min_height=128,
        ),
        nodes.panel(
            0,
            0,
            heading="3  Focus",
            lines=["target-fit cameras", "scout evidence retained"],
            palette=colors,
            min_width=210,
            min_height=128,
        ),
        nodes.panel(
            0,
            0,
            heading="4  Semantic lock",
            lines=["bind chosen geometry", "reject target substitution"],
            palette=colors,
            min_width=210,
            min_height=128,
        ),
        nodes.panel(
            0,
            0,
            heading="5  Typed hand",
            lines=["operation matches intent", "bounded kernel recovery"],
            palette=colors,
            min_width=210,
            min_height=128,
        ),
        nodes.panel(
            0,
            0,
            heading="6  Postcondition",
            lines=["measure requested effect", "reject valid-but-wrong CAD"],
            palette=colors,
            min_width=210,
            min_height=128,
        ),
    ]
    layout.row(stages, y=82, gap=30, x0=25)
    drawing.add(*stages)
    for left, right in zip(stages, stages[1:], strict=False):
        drawing.add(
            arrows.arrow(
                left.edge("right"),
                right.edge("left"),
                palette=colors,
                inset=6,
            )
        )
    notes = [
        (130, "VLM"),
        (370, "geometry"),
        (610, "VLM + views"),
        (850, "compiler"),
        (1090, "CAD kernel"),
        (1330, "deterministic"),
    ]
    for x, value in notes:
        drawing.add(
            text.label(
                x,
                246,
                value,
                role="micro",
                anchor="middle",
                palette=colors,
                fill=colors.ink_muted,
            )
        )
    output.write_text(drawing.to_svg(), encoding="utf-8")


def _spanner_context(colors: Any, output: Path) -> None:
    drawing = canvas.Canvas(1460, 350, colors)
    drawing.add(
        text.label(
            28,
            38,
            "Spanner: the scout was right; the confirmation turn forgot why",
            role="heading",
            palette=colors,
        )
    )
    stages = [
        nodes.panel(
            0,
            0,
            heading="Scout",
            lines=["TG08 = terminal of", "the main open jaw", "ranked first"],
            palette=colors,
            min_width=300,
            min_height=160,
        ),
        nodes.panel(
            0,
            0,
            heading="V2 confirmation",
            lines=[
                "prior rationale omitted",
                "reversed to TG06",
                "jaw wall, not terminal",
            ],
            palette=colors,
            min_width=300,
            min_height=160,
        ),
        nodes.panel(
            0,
            0,
            heading="Semantic lock",
            lines=[
                "compiler compares target",
                "to open-jaw terminal",
                "wrong bind is rejected",
            ],
            palette=colors,
            min_width=300,
            min_height=160,
        ),
        nodes.panel(
            0,
            0,
            heading="V3",
            lines=[
                "scout rationale retained",
                "TG08 stays selected",
                "10 mm fill executes",
            ],
            palette=colors,
            min_width=300,
            min_height=160,
        ),
    ]
    layout.row(stages, y=82, gap=55, x0=25)
    drawing.add(*stages)
    for left, right in zip(stages, stages[1:], strict=False):
        drawing.add(
            arrows.arrow(
                left.edge("right"),
                right.edge("left"),
                palette=colors,
                inset=7,
            )
        )
    captions = [
        (175, "correct semantic evidence"),
        (530, "context failure"),
        (885, "controlled refusal"),
        (1240, "edit + geometry proof"),
    ]
    caption_colors = [
        colors.legend["good"],
        colors.legend["bad"],
        colors.legend["warn"],
        colors.legend["good"],
    ]
    for (x, value), fill in zip(captions, caption_colors, strict=True):
        drawing.add(
            text.label(
                x,
                275,
                value,
                role="body",
                anchor="middle",
                palette=colors,
                fill=fill,
            )
        )
    output.write_text(drawing.to_svg(), encoding="utf-8")


def _nozzle_hand(colors: Any, output: Path) -> None:
    drawing = canvas.Canvas(1460, 430, colors, kind="pictorial")
    drawing.add(
        text.label(
            28,
            38,
            "Nozzle: the same correct eye produces different outcomes with different hands",
            role="heading",
            palette=colors,
        )
    )
    before = nodes.frame(
        45,
        80,
        heading="V2 — offset only the selected cap face",
        width=600,
        height=280,
        palette=colors,
    )
    after = nodes.frame(
        815,
        80,
        heading="V3 — trim the whole component end",
        width=600,
        height=280,
        palette=colors,
    )
    _nozzle_shape(before, colors, shortened=False)
    _nozzle_shape(after, colors, shortened=True)
    drawing.add(before, after)
    drawing.add(
        arrows.arrow(
            before.edge("right"),
            after.edge("left"),
            palette=colors,
            inset=16,
        )
    )
    drawing.add(
        text.label(
            730,
            385,
            "operation semantics fixed",
            role="body",
            anchor="middle",
            palette=colors,
            fill=colors.legend["blue"],
        )
    )
    output.write_text(drawing.to_svg(), encoding="utf-8")


def _nozzle_shape(
    node: Any,
    colors: Any,
    *,
    shortened: bool,
) -> None:
    y = node.content_top + 52
    x = 55
    body_width = 430 if not shortened else 410
    node.elements.append(
        drawsvg.Rectangle(
            x,
            y,
            body_width,
            54,
            rx=10,
            fill=colors.surface2,
            stroke=colors.ink_strong,
            stroke_width=1.4,
        )
    )
    for offset in range(0, 118, 18):
        thread_x = x + body_width - 118 + offset
        node.elements.append(
            drawsvg.Line(
                thread_x,
                y,
                thread_x - 12,
                y + 54,
                stroke=colors.ink_muted,
                stroke_width=1.4,
            )
        )
    end_x = x + body_width
    if not shortened:
        node.elements.append(
            drawsvg.Line(
                end_x,
                y - 14,
                end_x,
                y + 68,
                stroke=colors.legend["bad"],
                stroke_width=2.2,
                stroke_dasharray="6 4",
            )
        )
        annotation = "one bounded face moved; component envelope remains 21 mm"
        value = "FAIL: 21 mm → 21 mm"
        fill = colors.legend["bad"]
    else:
        node.elements.append(
            drawsvg.Rectangle(
                end_x,
                y - 8,
                20,
                70,
                fill=colors.surface0,
                stroke=colors.legend["good"],
                stroke_width=1.6,
                stroke_dasharray="6 4",
            )
        )
        annotation = "entire terminal slab removed; unrelated components unchanged"
        value = "PASS: 21 mm → 20 mm"
        fill = colors.legend["good"]
    node.elements.extend(
        [
            text.label(
                55,
                y + 100,
                annotation,
                role="body",
                palette=colors,
            ),
            text.label(
                55,
                y + 132,
                value,
                role="node",
                palette=colors,
                fill=fill,
            ),
        ]
    )


if __name__ == "__main__":
    main()
