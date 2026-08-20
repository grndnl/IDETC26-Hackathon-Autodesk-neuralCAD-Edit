#!/usr/bin/env python3
"""Build the visual technical report for compact planning and bounded variants."""

from __future__ import annotations

import html
import shutil
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from experiments.compact_variants.common import REPO_ROOT, read_json

LIVE_MANIFEST = Path(
    "experiments/compact_variants/artifacts/live_terra_v1/manifest.json"
)
SCORES = Path(
    "experiments/compact_variants/artifacts/live_terra_v1/posthoc/scores.json"
)
POLICY_PROBE = Path(
    "experiments/compact_variants/artifacts/reviewer_policy_probe_v1/manifest.json"
)
REPORT_DIR = Path("reports/compact-variants-v1")
KEY_VIEW_INDICES = (0, 1)


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(
        str(Path("/usr/share/fonts/truetype/dejavu") / filename),
        size=size,
    )


def _panel(path: Path, size: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return ImageOps.pad(
        image,
        (size, size),
        method=Image.Resampling.LANCZOS,
        color="white",
    )


def _comparison_board(
    *,
    title: str,
    source: dict[str, Any],
    candidate: dict[str, Any],
    human: dict[str, Any],
    destination: Path,
) -> None:
    tile = 560
    margin = 42
    gap = 24
    header = 150
    caption = 50
    width = margin * 2 + tile * 3 + gap * 2
    height = header + len(KEY_VIEW_INDICES) * (tile + caption + gap) + margin
    canvas = Image.new("RGB", (width, height), "#eef3f8")
    draw = ImageDraw.Draw(canvas)
    for index, line in enumerate(textwrap.wrap(title, width=84)[:2]):
        draw.text(
            (margin, 22 + index * 38),
            line,
            font=_font(30, bold=True),
            fill="#102338",
        )
    columns = (
        ("SOURCE", source, "#536273"),
        ("HARNESS CANDIDATE", candidate, "#096f89"),
        ("HUMAN EDIT · POST-HOC", human, "#3f762f"),
    )
    for row, view_index in enumerate(KEY_VIEW_INDICES):
        for column, (label, packet, color) in enumerate(columns):
            view = packet["views"][view_index]
            x = margin + column * (tile + gap)
            y = header + row * (tile + caption + gap)
            canvas.paste(_panel(Path(view["plain_path"]), tile), (x, y))
            draw.rectangle((x, y, x + tile, y + tile), outline="#a8b8c7", width=2)
            draw.rectangle((x, y, x + tile, y + 48), fill=color)
            draw.text((x + 14, y + 10), label, font=_font(19, bold=True), fill="white")
            camera = view["camera"]["spec"]["name"]
            draw.text(
                (x + 10, y + tile + 12),
                f"Camera: {camera}",
                font=_font(18, bold=True),
                fill="#344a61",
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def _marker_board(
    packets: dict[str, dict[str, Any]],
    destination: Path,
) -> None:
    tile = 760
    margin = 40
    gap = 26
    header = 126
    caption = 64
    width = margin * 2 + tile * 2 + gap
    height = header + tile + caption + margin
    canvas = Image.new("RGB", (width, height), "#eef3f8")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 24),
        "Planner input: C01 is tied to a deterministic B-rep solid",
        font=_font(31, bold=True),
        fill="#102338",
    )
    for column, (label, packet) in enumerate(packets.items()):
        view = packet["views"][0]
        path = Path(view["grounded_path"])
        x = margin + column * (tile + gap)
        y = header
        canvas.paste(_panel(path, tile), (x, y))
        draw.rectangle((x, y, x + tile, y + tile), outline="#9bacbc", width=2)
        draw.rectangle((x, y, x + tile, y + 48), fill="#175b7a")
        draw.text(
            (x + 14, y + 10),
            label,
            font=_font(19, bold=True),
            fill="white",
        )
        draw.text(
            (x + 8, y + tile + 13),
            "Pixels identify the part; CAD inventory supplies dimensions.",
            font=_font(17),
            fill="#344a61",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def _variant_board(
    *,
    human: dict[str, Any],
    variants: list[dict[str, Any]],
    destination: Path,
) -> None:
    tile = 420
    margin = 38
    gap = 18
    header = 128
    caption = 84
    panels = [("Human edit", human, None, False)] + [
        (
            variant["variant_id"].replace("V", "").replace("_", " "),
            read_json(Path(variant["candidate_packet"])),
            variant["scores"]["diff_f1"],
            variant["selected_by_source_router"],
        )
        for variant in variants
    ]
    width = margin * 2 + tile * len(panels) + gap * (len(panels) - 1)
    height = header + tile + caption + margin
    canvas = Image.new("RGB", (width, height), "#eef3f8")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 22),
        "One ambiguous request → three bounded, executable spacing choices",
        font=_font(30, bold=True),
        fill="#102338",
    )
    for column, (label, packet, diff, selected) in enumerate(panels):
        view = packet["views"][1]
        x = margin + column * (tile + gap)
        y = header
        canvas.paste(_panel(Path(view["plain_path"]), tile), (x, y))
        color = "#0b7892" if selected else ("#3f762f" if diff is None else "#566575")
        border = "#0b7892" if selected else "#a8b8c7"
        draw.rectangle(
            (x, y, x + tile, y + tile), outline=border, width=5 if selected else 2
        )
        draw.rectangle((x, y, x + tile, y + 48), fill=color)
        draw.text((x + 13, y + 10), label, font=_font(18, bold=True), fill="white")
        if diff is None:
            caption_text = "Reference opened only after candidate freeze"
        else:
            selected_text = " · ROUTER PICK" if selected else ""
            caption_text = f"Diff F1 {diff:.3f}{selected_text}"
        draw.text(
            (x + 8, y + tile + 14),
            caption_text,
            font=_font(17, bold=selected),
            fill="#274058",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def _copy_view_set(
    packet: dict[str, Any],
    destination: Path,
    *,
    grounded: bool = False,
) -> list[dict[str, str]]:
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for view in packet["views"]:
        key = "grounded_path" if grounded else "plain_path"
        source = Path(view[key])
        target = destination / source.name
        shutil.copy2(source, target)
        copied.append(
            {
                "camera": view["camera"]["spec"]["name"],
                "path": str(target.relative_to(REPORT_DIR)),
            }
        )
    return copied


def _metric_rows(scores: dict[str, float], baseline: dict[str, float]) -> str:
    metrics = (
        ("diff_f1", "Diff F1"),
        ("volumetric_f1", "Volume F1"),
        ("normalized_chamfer_similarity", "Chamfer"),
    )
    rows = []
    for key, label in metrics:
        value = float(scores[key])
        control = float(baseline[key])
        rows.append(
            '<div class="metric">'
            f"<span>{label}</span>"
            f'<div class="track"><i style="width:{value * 100:.3f}%"></i></div>'
            f"<b>{value:.3f}</b><small>no edit {control:.3f}</small></div>"
        )
    return "".join(rows)


def _seven_view_html(
    *,
    label: str,
    source: list[dict[str, str]],
    candidate: list[dict[str, str]],
    human: list[dict[str, str]],
) -> str:
    rows = []
    for source_view, candidate_view, human_view in zip(
        source,
        candidate,
        human,
        strict=True,
    ):
        camera = html.escape(source_view["camera"])
        rows.append(
            f"""
            <div class="view-row">
              <div class="camera-label">{camera}</div>
              <figure><img src="{source_view["path"]}" alt="{label} source {camera}"><figcaption>Source</figcaption></figure>
              <figure><img src="{candidate_view["path"]}" alt="{label} candidate {camera}"><figcaption>Candidate</figcaption></figure>
              <figure><img src="{human_view["path"]}" alt="{label} human edit {camera}"><figcaption>Human edit · post-hoc</figcaption></figure>
            </div>
            """
        )
    return "".join(rows)


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite report: {REPORT_DIR}")
    REPORT_DIR.mkdir(parents=True, exist_ok=False)

    live = read_json(LIVE_MANIFEST)
    scores = read_json(SCORES)
    probe = read_json(POLICY_PROBE)
    live_by_label = {record["label"]: record for record in live["tasks"]}
    score_by_label = {record["label"]: record for record in scores["tasks"]}
    packets: dict[str, dict[str, dict[str, Any]]] = {}
    selected_scores: dict[str, dict[str, Any]] = {}
    all_views: dict[str, dict[str, list[dict[str, str]]]] = {}

    for label in ("lever-extension", "button-pair"):
        score_record = score_by_label[label]
        selected = next(
            variant
            for variant in score_record["candidate_variants"]
            if variant["selected_by_source_router"]
        )
        source_packet = read_json(Path(score_record["source_packet"]))
        candidate_packet = read_json(Path(selected["candidate_packet"]))
        human_packet = read_json(Path(score_record["human_gt_packet"]))
        packets[label] = {
            "source": source_packet,
            "candidate": candidate_packet,
            "human": human_packet,
        }
        selected_scores[label] = selected
        all_views[label] = {
            "source": _copy_view_set(
                source_packet,
                REPORT_DIR / "assets" / "all_views" / label / "source",
            ),
            "candidate": _copy_view_set(
                candidate_packet,
                REPORT_DIR / "assets" / "all_views" / label / "candidate",
            ),
            "human": _copy_view_set(
                human_packet,
                REPORT_DIR / "assets" / "all_views" / label / "human",
            ),
        }
        _comparison_board(
            title=score_record["instruction"],
            source=source_packet,
            candidate=candidate_packet,
            human=human_packet,
            destination=REPORT_DIR / "assets" / f"{label}-comparison.png",
        )

    planner_packets = {
        "LEVER TARGET · C01": read_json(
            Path(live_by_label["lever-extension"]["planner_packet"])
        ),
        "BUTTON TARGET · C01": read_json(
            Path(live_by_label["button-pair"]["planner_packet"])
        ),
    }
    _marker_board(
        planner_packets,
        REPORT_DIR / "assets" / "planner-markers.png",
    )
    button_scores = score_by_label["button-pair"]
    _variant_board(
        human=packets["button-pair"]["human"],
        variants=button_scores["candidate_variants"],
        destination=REPORT_DIR / "assets" / "button-variants.png",
    )

    lever = selected_scores["lever-extension"]
    button = selected_scores["button-pair"]
    lever_request = html.escape(live_by_label["lever-extension"]["instruction"])
    button_request = html.escape(live_by_label["button-pair"]["instruction"])
    lever_prompt = live_by_label["lever-extension"]["prompt_inventory"]
    button_variant_rows = "".join(
        f"<tr><td>{html.escape(variant['variant_id'])}</td>"
        f"<td>{'yes' if variant['selected_by_source_router'] else 'no'}</td>"
        f"<td>{variant['scores']['diff_f1']:.3f}</td>"
        f"<td>{variant['scores']['volumetric_f1']:.6f}</td>"
        f"<td>{variant['scores']['normalized_chamfer_similarity']:.6f}</td></tr>"
        for variant in button_scores["candidate_variants"]
    )
    report = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 9 · Compact multimodal variants</title>
<style>
:root{{--ink:#102338;--muted:#526579;--line:#c9d5df;--paper:#f2f6f9;--panel:#fff;--blue:#087b96;--green:#287349;--red:#a63d40;--amber:#a86612;--violet:#6554a4}}
*{{box-sizing:border-box}} html{{scroll-behavior:smooth}} body{{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif}}
main{{max-width:1720px;margin:auto;padding:48px 34px 110px}} h1{{font-size:58px;line-height:1.02;letter-spacing:-2px;margin:10px 0 20px}} h2{{font-size:34px;line-height:1.15;margin:0 0 18px}} h3{{font-size:25px;margin:0 0 14px}} p{{max-width:1120px}} code{{background:#e7eef3;padding:2px 6px;border-radius:5px}}
.tag{{display:inline-block;font-size:12px;font-weight:850;letter-spacing:1.2px;color:var(--blue);margin-right:8px}} .lead{{font-size:23px;color:#334b61;max-width:1180px}} .scope{{color:#65778a;font-size:15px}}
.hero,.section,.case,.conclusion{{background:var(--panel);border:1px solid var(--line);border-radius:18px;box-shadow:0 10px 30px #18334c0b}} .hero{{padding:34px;margin:32px 0}} .section{{padding:32px;margin:30px 0}} .case{{padding:30px;margin:30px 0}} .conclusion{{padding:34px;border-left:8px solid var(--blue)}}
.facts{{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin-top:24px}} .fact{{padding:18px;border:1px solid #d6e0e8;border-radius:12px;background:#f7fafc}} .fact strong{{display:block;font-size:31px;color:#173f59}} .fact span{{color:var(--muted)}}
.pipeline{{display:grid;grid-template-columns:1.1fr .95fr .9fr .95fr .95fr 1.05fr;gap:12px;align-items:stretch;margin:25px 0}} .stage{{position:relative;min-height:146px;padding:18px 13px;border:2px solid #b9c8d5;border-radius:13px;background:#eef5f8;text-align:center;display:flex;flex-direction:column;justify-content:center}} .stage b{{font-size:18px}} .stage small{{color:#526579;margin-top:6px}} .stage:after{{content:'→';position:absolute;right:-17px;top:51px;font-size:28px;color:#75899a;z-index:3}} .stage:last-child:after{{display:none}} .stage.model{{border-color:#8c7cc6;background:#f3f0fb}} .stage.det{{border-color:#6aa887;background:#eff8f2}} .stage.alert{{border-color:#ce735f;background:#fff1ee}} .authority{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}} .authority>div{{padding:20px;border-radius:12px}} .eye{{background:#f3f0fb;border:1px solid #b8abe0}} .hand{{background:#eff8f2;border:1px solid #9bc5aa}}
.wide-image{{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:13px;background:#eef3f8;margin:22px 0}} .case-head{{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}} .pill{{padding:8px 14px;border-radius:999px;font-weight:800;white-space:nowrap}} .pass{{background:#e5f4e9;color:#24633d}} .fail{{background:#fde9e6;color:#8d3234}}
.request-block{{margin:18px 0 24px;padding:20px 24px;border-left:6px solid var(--violet);border-radius:10px;background:#f3f0fb}} .request-label{{display:block;color:#5a4b91;font-size:13px;font-weight:900;letter-spacing:1.25px;text-transform:uppercase}} .request-text{{max-width:1380px;margin:7px 0 0;font-size:22px;font-weight:750;line-height:1.42;color:#172a3d}}
.metrics{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}} .metric-box{{padding:20px;border:1px solid var(--line);border-radius:12px;background:#f8fafc}} .metric{{display:grid;grid-template-columns:92px 1fr 58px 100px;gap:10px;align-items:center;margin:11px 0}} .track{{height:14px;background:#dce5eb;border-radius:20px;overflow:hidden}} .track i{{display:block;height:100%;background:linear-gradient(90deg,#12a0ad,#296da0)}} .metric b{{font-variant-numeric:tabular-nums;text-align:right}} .metric small{{color:#6b7d8e;text-align:right}}
.finding{{padding:18px 20px;border-left:5px solid var(--amber);background:#fff8e9;border-radius:9px;margin:20px 0}} .danger{{border-left-color:var(--red);background:#fff0ee}} .success{{border-left-color:var(--green);background:#eef8f1}} table{{width:100%;border-collapse:collapse;margin:18px 0;font-variant-numeric:tabular-nums}} th,td{{padding:12px 14px;border-bottom:1px solid var(--line);text-align:left}} th{{background:#edf3f7}} .selected-row{{background:#edf8fa}}
details{{border:1px solid var(--line);border-radius:12px;background:#f9fbfc;margin-top:20px}} summary{{cursor:pointer;padding:16px 20px;font-weight:800}} .view-audit{{padding:0 18px 20px}} .view-row{{display:grid;grid-template-columns:110px repeat(3,1fr);gap:14px;align-items:start;padding:18px 0;border-top:1px solid #d9e2e9}} .view-row figure{{margin:0}} .view-row img{{width:100%;height:auto;border:1px solid #b9c8d5;border-radius:8px;background:white}} .view-row figcaption{{font-size:14px;color:#526579;margin-top:5px}} .camera-label{{font-weight:850;padding-top:8px}}
.metric-note{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px}} .metric-note>div{{padding:18px;border-radius:12px;border:1px solid var(--line)}} .metric-note b{{display:block;font-size:21px;margin-bottom:5px}} .next{{display:grid;grid-template-columns:1fr 1fr;gap:24px}} .next ol{{margin:0;padding-left:24px}} .next li{{margin:10px 0}}
@media(max-width:1150px){{.pipeline{{grid-template-columns:repeat(2,1fr)}}.stage:after{{display:none}}.facts{{grid-template-columns:1fr 1fr}}.metrics,.authority,.next,.metric-note{{grid-template-columns:1fr}}.view-row{{grid-template-columns:90px repeat(3,1fr)}}}} @media(max-width:720px){{main{{padding:28px 14px}}h1{{font-size:41px}}.facts{{grid-template-columns:1fr}}.case-head{{display:block}}.view-row{{grid-template-columns:1fr}}.metric{{grid-template-columns:80px 1fr 54px}}.metric small{{display:none}}}}
</style>
</head>
<body><main>
<span class="tag">[COMPUTED]</span><span class="scope">MILESTONE 9 · BATCH B · TWO REQUESTS · 2026-08-15</span>
<h1>The hand worked.<br>The verifier blinked.</h1>
<p class="lead"><span class="tag">[COMPUTED]</span>On this two-request slice, GPT-5.6 Terra found both semantic targets, the typed executor produced four valid candidates, and all 50 deterministic checks passed. Terra then falsely rejected the strongest button candidate even though the current Diff F1 metric ranked it best.</p>
<p class="scope"><span class="tag">[KNOWN]</span>This is a targeted experiment on two edits from one 56-solid assembly, not a benchmark-wide performance claim.</p>

<section class="hero">
<h2>What changed in the harness</h2>
<div class="pipeline">
  <div class="stage"><b>Request</b><small>explicit text constraints</small></div>
  <div class="stage model"><b>7 marked views</b><small>semantic target only</small></div>
  <div class="stage model"><b>Terra planner</b><small>contract + variants</small></div>
  <div class="stage det"><b>Compiler/router</b><small>handles + numerical policy</small></div>
  <div class="stage det"><b>CAD executor</b><small>typed edit + exact checks</small></div>
  <div class="stage alert"><b>Visual reviewer</b><small>presence + regressions only</small></div>
</div>
<div class="authority">
  <div class="eye"><h3>Eye responsibility</h3><p><span class="tag">[FRAME]</span>Recognize “lever” and “horizontal button,” associate C01 across views, and detect obvious visual damage.</p></div>
  <div class="hand"><h3>Hand responsibility</h3><p><span class="tag">[FRAME]</span>Resolve B-rep handles, preserve 50 mm exactly, generate 2–3 spacing choices, execute copies, and verify count, symmetry, volume, validity, and STEP drift.</p></div>
</div>
<div class="facts">
  <div class="fact"><strong>33.6×</strong><span>smaller inventory text</span></div>
  <div class="fact"><strong>4 / 4</strong><span>valid typed candidates</span></div>
  <div class="fact"><strong>50 / 50</strong><span>deterministic checks passed</span></div>
  <div class="fact"><strong>1 / 2</strong><span>original visual reviews correct</span></div>
</div>
</section>

<section class="section">
<h2>Pixels identify the part; they do not supply dimensions</h2>
<p><span class="tag">[COMPUTED]</span>The same source assembly’s serialized inventory fell from {lever_prompt["full_inventory_characters"]:,} to {lever_prompt["compact_inventory_characters"]:,} characters—a {lever_prompt["character_reduction_percent"]:.1f}% reduction—by grouping solids and omitting per-face/per-edge records from the model prompt.</p>
<img class="wide-image" src="assets/planner-markers.png" alt="Large marked source views showing C01 on the lever and horizontal button">
<p class="finding"><span class="tag">[FRAME]</span>The attached camera images answer “which component?”; explicit request values and deterministic CAD geometry answer “how much?”</p>
</section>

<article class="case">
<div class="case-head"><div><span class="tag">[COMPUTED]</span><span class="scope">CASE 1 · EXPLICIT PARAMETER</span><h2>Extend the lever by 5 cm</h2></div><span class="pill pass">accepted first try</span></div>
<div class="request-block"><span class="request-label">Original edit request</span><p class="request-text">“{lever_request}”</p></div>
<img class="wide-image" src="assets/lever-extension-comparison.png" alt="Lever source, harness candidate, and post-hoc human edit in isometric and front views">
<div class="metrics"><div class="metric-box"><h3>Selected candidate</h3>{_metric_rows(lever["scores"], score_by_label["lever-extension"]["no_edit_baseline"])}</div><div class="metric-box"><h3>What happened</h3><p><span class="tag">[COMPUTED]</span>Terra emitted one direct recipe with <code>extension_mm=50</code>. The compiler found the axial lever and outward terminal face; execution preserved 56 solids and increased the lever’s axial extent by exactly 50 mm.</p><p><span class="tag">[COMPUTED]</span>Diff F1 reached {lever["scores"]["diff_f1"]:.6f}; the human and harness edits are nearly identical, apart from a visible STEP seam on the added segment.</p></div></div>
<details><summary>Inspect all seven matched lever views</summary><div class="view-audit">{_seven_view_html(label="lever extension", **all_views["lever-extension"])}</div></details>
</article>

<article class="case">
<div class="case-head"><div><span class="tag">[COMPUTED]</span><span class="scope">CASE 2 · DELEGATED PARAMETER</span><h2>Add two equally spaced button copies</h2></div><span class="pill fail">false visual retry</span></div>
<div class="request-block"><span class="request-label">Original edit request</span><p class="request-text">“{button_request}”</p></div>
<img class="wide-image" src="assets/button-variants.png" alt="Human edit and three button spacing variants with Diff F1 scores">
<table><thead><tr><th>Variant</th><th>Router pick</th><th>Diff F1</th><th>Volume F1</th><th>Chamfer</th></tr></thead><tbody>{button_variant_rows}</tbody></table>
<p class="finding success"><span class="tag">[COMPUTED]</span>The source-only router selected the median 20 mm option. Post-hoc scoring confirmed it was the best of the proposed set: Diff F1 {button["scores"]["diff_f1"]:.3f}, versus 0.696 at 15 mm and 0.400 at 25 mm.</p>
<img class="wide-image" src="assets/button-pair-comparison.png" alt="Button source, selected candidate, and post-hoc human edit in isometric and front views">
<p class="finding danger"><span class="tag">[COMPUTED]</span>The original reviewer said both copies were below the source button. The front view visibly shows one above and one below, and the CAD trace proves exact opposite translations <code>[0,-20,0]</code> and <code>[0,+20,0]</code>. This was an eye false negative.</p>
<p><span class="tag">[COMPUTED]</span>A diagnostic policy replay on the identical 14 images changed Terra from <b>{html.escape(probe["previous_review"]["decision"])}</b> to <b>{html.escape(probe["policy_probe_review"]["decision"])}</b> after the prompt made deterministic layout facts authoritative. It ran after post-hoc analysis and is therefore diagnostic, not an unbiased primary result.</p>
<details><summary>Inspect all seven matched button views</summary><div class="view-audit">{_seven_view_html(label="button pair", **all_views["button-pair"])}</div></details>
</article>

<section class="section">
<h2>What the three metrics are actually telling us</h2>
<div class="metric-note">
  <div><b>Diff F1 is diagnostic</b><p><span class="tag">[COMPUTED]</span>No edit scores 0.000 on both requests; the lever scores 0.995 and the selected button pair 0.720.</p></div>
  <div><b>Volume F1 is assembly-diluted</b><p><span class="tag">[COMPUTED]</span>The button no-op already scores 0.999972; the edited candidate scores 0.999980. This metric barely exposes a local control-panel edit.</p></div>
  <div><b>Chamfer can prefer no edit</b><p><span class="tag">[COMPUTED]</span>For the button request, no edit scores 0.984762 while the best Diff-F1 candidate scores 0.984672. Global surface similarity is not a reliable local-edit selector here.</p></div>
</div>
<p class="finding"><span class="tag">[INFERRED]</span>The current benchmark is not wholly broken: Diff F1 correctly rewards both edits. The two global metrics are poor bottleneck diagnostics for small edits inside a large assembly and should not be read alone.</p>
</section>

<section class="conclusion">
<h2>Decision for the next harness iteration</h2>
<div class="next"><div><h3>What this slice supports</h3><ol>
  <li><span class="tag">[COMPUTED]</span>Semantic planning localized both requested parts and preserved the explicit 50 mm value.</li>
  <li><span class="tag">[COMPUTED]</span>Typed execution was stronger than visual verification on these recipes.</li>
  <li><span class="tag">[COMPUTED]</span>Bounded variants recovered a better match for an under-specified spacing request without reference access.</li>
  <li><span class="tag">[INFERRED]</span>The highest-value near-term work is responsibility routing: deterministic geometry owns provable spatial facts; the VLM owns coarse semantic presence and obvious regression.</li>
</ol></div><div><h3>Next experiment</h3><ol>
  <li><span class="tag">[FRAME]</span>Project target/copy centers through recorded camera matrices and show the verifier deterministic “above/original/below” markers.</li>
  <li><span class="tag">[FRAME]</span>Run two more non-fillet Batch B recipes with compact evidence.</li>
  <li><span class="tag">[FRAME]</span>Freeze the responsibility policy, then confirm it once on Batch C; keep Batch D closed.</li>
  <li><span class="tag">[FRAME]</span>Report Diff F1 beside deterministic contract satisfaction and reviewer false-negative rate.</li>
</ol></div></div>
<p class="scope"><span class="tag">[KNOWN]</span>Confidence in the case-level findings is high; confidence in generalization beyond these two requests is low until a broader batch is executed.</p>
</section>
</main></body></html>"""
    (REPORT_DIR / "index.html").write_text(report, encoding="utf-8")
    print(REPORT_DIR / "index.html")


if __name__ == "__main__":
    main()
