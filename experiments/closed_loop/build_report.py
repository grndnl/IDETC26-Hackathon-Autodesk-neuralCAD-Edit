#!/usr/bin/env python3
"""Build the wide visual report for the first closed-loop replay."""

from __future__ import annotations

import html
import json
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = Path(
    "experiments/closed_loop/artifacts/run_v1/source_only_manifest.json"
)
SCORES = Path("experiments/closed_loop/artifacts/run_v1/posthoc/scores.json")
REPORT_DIR = Path("reports/closed-loop-v1")
VIEW_INDICES = (0, 1, 3)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(
        str(Path("/usr/share/fonts/truetype/dejavu") / filename),
        size=size,
    )


def image_panel(path: Path, size: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return ImageOps.pad(
        image,
        (size, size),
        method=Image.Resampling.LANCZOS,
        color="white",
    )


def comparison_board(
    source_packet: dict[str, Any],
    candidate_packet: dict[str, Any],
    gt_packet: dict[str, Any],
    destination: Path,
    *,
    title: str,
    candidate_label: str,
) -> None:
    tile = 520
    margin = 42
    gap = 24
    header = 156
    caption = 52
    columns = 3
    rows = len(VIEW_INDICES)
    width = margin * 2 + columns * tile + (columns - 1) * gap
    height = header + rows * (tile + caption + gap) + margin
    canvas = Image.new("RGB", (width, height), "#eef3f7")
    draw = ImageDraw.Draw(canvas)
    for line_index, line in enumerate(
        textwrap.wrap(title, width=78, break_long_words=False)[:2]
    ):
        draw.text(
            (margin, 22 + line_index * 42),
            line,
            font=font(32, bold=True),
            fill="#102235",
        )
    panels = (
        ("SOURCE", source_packet, "#526170"),
        (candidate_label, candidate_packet, "#087f8c"),
        ("HUMAN REFERENCE · POST-HOC", gt_packet, "#4f772d"),
    )
    for row, view_index in enumerate(VIEW_INDICES):
        for column, (label, packet, color) in enumerate(panels):
            view = packet["views"][view_index]
            x = margin + column * (tile + gap)
            y = header + row * (tile + caption + gap)
            canvas.paste(image_panel(Path(view["plain_path"]), tile), (x, y))
            draw.rectangle((x, y, x + tile, y + tile), outline="#aab8c4", width=2)
            draw.rectangle((x, y, x + tile, y + 48), fill=color)
            draw.text((x + 14, y + 10), label, font=font(19, bold=True), fill="white")
            camera_name = view["camera"]["spec"]["name"]
            draw.text(
                (x + 10, y + tile + 12),
                f"Camera: {camera_name}",
                font=font(18, bold=True),
                fill="#33475b",
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def metric_bars(scores: dict[str, float]) -> str:
    labels = (
        ("normalized_chamfer_similarity", "Chamfer"),
        ("volumetric_f1", "Volume F1"),
        ("diff_f1", "Diff F1"),
    )
    rows = []
    for key, label in labels:
        value = float(scores[key])
        rows.append(
            '<div class="metric">'
            f'<span>{label}</span><div class="track"><i style="width:{value * 100:.3f}%"></i></div>'
            f"<strong>{value:.3f}</strong></div>"
        )
    return "".join(rows)


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite report: {REPORT_DIR}")
    REPORT_DIR.mkdir(parents=True, exist_ok=False)
    source = read_json(SOURCE_MANIFEST)
    scores = read_json(SCORES)
    score_by_id = {record["request_id"]: record for record in scores["tasks"]}

    cards: list[str] = []
    for record in source["tasks"]:
        packet = read_json(Path(record["review_packet"]))
        score_record = score_by_id[record["request_id"]]
        gt_packet = read_json(Path(score_record["human_gt_packet"]))
        board = REPORT_DIR / "assets" / f"{record['label']}-comparison.png"
        accepted = record["official_submission_eligible"]
        comparison_board(
            packet["source_views"],
            packet["candidate_views"],
            gt_packet,
            board,
            title=record["instruction"],
            candidate_label=(
                "ACCEPTED LOOP CANDIDATE" if accepted else "REJECTED PARTIAL CANDIDATE"
            ),
        )
        official = score_record["scores"]["official_loop_output"]
        diagnostic = score_record["scores"]["rejected_candidate_diagnostic"]
        diagnostic_html = ""
        if diagnostic is not None:
            diagnostic_html = f"""
              <div class="score-block warning">
                <h4>Geometry diagnostic — candidate exists but was withheld</h4>
                {metric_bars(diagnostic)}
              </div>
            """
        verdict_class = "pass" if accepted else "fail"
        verdict = "Published" if accepted else "Rejected before packaging"
        cards.append(
            f"""
            <article class="case">
              <div class="case-head">
                <div><span class="eyebrow">MEASURED · {html.escape(record["label"])}</span>
                <h2>{html.escape(record["instruction"])}</h2></div>
                <span class="verdict {verdict_class}">{verdict}</span>
              </div>
              <img class="comparison" src="assets/{board.name}" alt="Large source, candidate, and human-reference comparison across three views">
              <div class="score-grid">
                <div class="score-block">
                  <h4>Official loop output</h4>
                  {metric_bars(official)}
                </div>
                {diagnostic_html}
              </div>
              <p class="finding">{html.escape(record["review_summaries"][-1])}</p>
            </article>
            """
        )

    report = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 7A · Closed-loop replay</title>
<style>
:root{{--ink:#102235;--muted:#526170;--line:#cad5df;--paper:#f5f8fa;--panel:#fff;--blue:#087f8c;--green:#2e7d4f;--red:#a43f3f;--amber:#a86612}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif}}
main{{max-width:1660px;margin:auto;padding:52px 38px 100px}} h1{{font-size:54px;line-height:1.05;margin:8px 0 18px;letter-spacing:-1.5px}} h2{{font-size:29px;line-height:1.2;margin:5px 0}} h3{{font-size:27px;margin:0 0 18px}} h4{{font-size:18px;margin:0 0 14px}} p{{max-width:1050px}} .eyebrow{{font-size:13px;font-weight:800;letter-spacing:1.6px;color:var(--blue)}}
.lead{{font-size:22px;color:#344b60;max-width:1150px}} .hero,.case,.next{{background:var(--panel);border:1px solid var(--line);border-radius:18px;box-shadow:0 10px 32px #17324d10}}
.hero{{padding:34px;margin:34px 0}} .pipeline{{display:grid;grid-template-columns:repeat(8,1fr);gap:10px;align-items:stretch;margin:24px 0 12px}} .stage{{position:relative;min-height:112px;padding:17px 13px;border:1px solid #b9c8d4;border-radius:12px;background:#edf5f7;font-weight:750;text-align:center;display:flex;align-items:center;justify-content:center}} .stage:after{{content:'→';position:absolute;right:-13px;top:38px;color:#718496;font-size:26px;z-index:2}} .stage:last-child:after{{display:none}} .stage.open{{background:#fff4df;border-color:#d9a455}}
.facts{{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin-top:25px}} .fact{{padding:18px;border-left:5px solid var(--blue);background:#f0f6f8;border-radius:8px}} .fact strong{{display:block;font-size:29px}} .fact span{{color:var(--muted)}}
.case{{padding:30px;margin:34px 0}} .case-head{{display:flex;justify-content:space-between;gap:24px;align-items:flex-start;margin-bottom:24px}} .verdict{{padding:9px 15px;border-radius:999px;font-weight:800;white-space:nowrap}} .verdict.pass{{background:#e4f4e9;color:#246540}} .verdict.fail{{background:#fbe8e8;color:#8d3232}} .comparison{{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:12px;background:#eef3f7}} .score-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin-top:24px}} .score-block{{padding:20px;border:1px solid var(--line);border-radius:12px;background:#f9fbfc}} .score-block.warning{{background:#fff8ea;border-color:#e1bd7b}} .metric{{display:grid;grid-template-columns:100px 1fr 58px;gap:12px;align-items:center;margin:11px 0}} .track{{height:15px;background:#dbe4ea;border-radius:20px;overflow:hidden}} .track i{{display:block;height:100%;background:linear-gradient(90deg,#16a0ad,#246b9e)}} .metric strong{{font-variant-numeric:tabular-nums;text-align:right}} .finding{{font-size:18px;color:#344b60;border-left:4px solid #7b92a5;padding-left:16px;margin-top:24px}}
.next{{padding:32px;margin-top:34px}} .next-grid{{display:grid;grid-template-columns:1fr 1fr;gap:28px}} .list{{margin:0;padding-left:22px}} .list li{{margin:11px 0}} code{{background:#e9eff3;padding:2px 6px;border-radius:5px}} .callout{{padding:20px;border-radius:12px;background:#eef7f1;border:1px solid #aad0b7;font-size:19px}}
@media(max-width:1050px){{.pipeline{{grid-template-columns:repeat(2,1fr)}}.stage:after{{display:none}}.facts,.score-grid,.next-grid{{grid-template-columns:1fr 1fr}}}} @media(max-width:650px){{main{{padding:28px 14px}}h1{{font-size:38px}}.facts,.score-grid,.next-grid{{grid-template-columns:1fr}}}}
</style>
</head>
<body><main>
<span class="eyebrow">MILESTONE 7A · CLOSED-LOOP REPLAY · 2026-08-15</span>
<h1>The loop is connected.<br>The live model is still missing.</h1>
<p class="lead">The same <code>Harness.run</code> interface now carries an edit through typed execution, fresh seven-view rendering, structured candidate review, bounded repair feedback, benchmark packaging, and post-hoc official metrics.</p>
<section class="hero">
<h3>What now runs in one evidence chain</h3>
<div class="pipeline">
<div class="stage">Request + source CAD</div><div class="stage">7 views + inventory</div><div class="stage open">Planner adapter</div><div class="stage">Semantic compiler</div><div class="stage">Typed executor</div><div class="stage open">Candidate reviewer</div><div class="stage">Output package</div><div class="stage">Official metrics</div>
</div>
<p><b>Amber stages are adapter-complete but not live:</b> this replay used frozen model plans and a deterministic completeness reviewer, so it made zero paid calls.</p>
<div class="facts"><div class="fact"><strong>2</strong><span>frozen edits replayed</span></div><div class="fact"><strong>1</strong><span>candidate published</span></div><div class="fact"><strong>1</strong><span>partial candidate rejected</span></div><div class="fact"><strong>0</strong><span>new model calls</span></div></div>
</section>
{"".join(cards)}
<section class="next">
<h3>What this experiment changes</h3>
<div class="next-grid">
<div><span class="eyebrow">MEASURED BOTTLENECK</span><p class="callout">A strict semantic gate can reduce competition score. The rejected partial all-edge candidate had diagnostic Diff F1 0.590, but withholding it turns all three official metrics into zero.</p></div>
<div><span class="eyebrow">NEXT LOOP RUN</span><ul class="list"><li>Connect one live multimodal planner adapter.</li><li>Connect one live source/candidate reviewer adapter.</li><li>Run four diverse Batch B requests.</li><li>Publish valid partial geometry with an explicit warning instead of discarding it.</li><li>Count failures by planning, compilation, execution, verification, and packaging stage.</li></ul></div>
</div>
<p><b>Still unresolved:</b> semantic compilation covers only two fillet recipes, execution is single-step, and no live VLM has yet consumed the candidate-review images.</p>
</section>
</main></body></html>"""
    (REPORT_DIR / "index.html").write_text(report, encoding="utf-8")
    print(REPORT_DIR / "index.html")


if __name__ == "__main__":
    main()
