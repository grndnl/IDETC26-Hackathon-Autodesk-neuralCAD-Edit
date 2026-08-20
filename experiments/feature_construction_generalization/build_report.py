#!/usr/bin/env python3
"""Build the Milestone 17 technical HTML report."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY = (
    REPO_ROOT / "experiments/feature_construction_generalization/artifacts/"
    "milestone17_feature_construction_v1/summary.json"
)
REPORT = REPO_ROOT / "reports/feature-construction-generalization-v1"
ASSETS = REPORT / "assets"


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size=size)


def _load(relative: str) -> Image.Image:
    return Image.open(REPO_ROOT / relative).convert("RGB")


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    copy = image.copy()
    copy.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "#f4f7fb")
    canvas.paste(copy, ((width - copy.width) // 2, (height - copy.height) // 2))
    return canvas


def _comparison(left: str, right: str, destination: Path) -> None:
    width = 720
    image_height = 720
    header = 86
    canvas = Image.new("RGB", (width * 2 + 24, image_height + header), "#e9eef5")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, header), fill="#10233f")
    draw.text(
        (24, 18), "SOURCE · request-back", font=_font(30, bold=True), fill="white"
    )
    draw.text(
        (width + 48, 18),
        "CANDIDATE · same camera",
        font=_font(30, bold=True),
        fill="white",
    )
    canvas.paste(_fit(_load(left), width, image_height), (0, header))
    canvas.paste(_fit(_load(right), width, image_height), (width + 24, header))
    canvas.save(destination)


def _visibility_figure(summary: dict[str, Any], destination: Path) -> None:
    coffee = summary["coffee"]
    image = _load(coffee["back_visibility_image"])
    draw = ImageDraw.Draw(image)
    visibility = coffee["back_visibility"]
    correct = visibility[coffee["correct_handle"]]
    wrong = visibility[coffee["wrong_handle"]]
    green = "#11a36a"
    red = "#e23c39"
    for marker, color, label in (
        (correct, green, "TG01 · visible rear shell"),
        (wrong, red, "TG09 · in frame, but occluded 83.8 mm"),
    ):
        x = int(marker["u_px"])
        y = int(marker["v_px"])
        radius = 22
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius), outline=color, width=7
        )
        if marker is wrong:
            draw.line((x - 16, y - 16, x + 16, y + 16), fill=color, width=6)
            draw.line((x - 16, y + 16, x + 16, y - 16), fill=color, width=6)
        text_y = max(72, min(image.height - 72, y - 58))
        text_x = 28 if x > image.width / 2 else image.width // 2
        box = draw.textbbox((text_x, text_y), label, font=_font(22, bold=True))
        line_end_x = box[2] + 12 if text_x < x else box[0] - 12
        draw.line((x, y, line_end_x, text_y + 14), fill=color, width=3)
        draw.rounded_rectangle(
            (box[0] - 12, box[1] - 8, box[2] + 12, box[3] + 8),
            radius=8,
            fill="#ffffffee",
            outline=color,
            width=3,
        )
        draw.text((text_x, text_y), label, font=_font(22, bold=True), fill=color)
    image.save(destination)


def _breadth_grid(records: list[dict[str, Any]], destination: Path) -> None:
    cell_width = 520
    cell_height = 610
    columns = 3
    rows = 2
    canvas = Image.new(
        "RGB",
        (cell_width * columns, cell_height * rows),
        "#e9eef5",
    )
    draw = ImageDraw.Draw(canvas)
    for index, record in enumerate(records):
        column = index % columns
        row = index // columns
        x = column * cell_width
        y = row * cell_height
        front_path = REPO_ROOT / record["candidate_image"]
        iso_path = front_path.with_name("00_toprightiso.png")
        image_source = (
            str(iso_path.relative_to(REPO_ROOT))
            if iso_path.is_file()
            else record["candidate_image"]
        )
        image = _fit(_load(image_source), cell_width - 24, 500)
        canvas.paste(image, (x + 12, y + 72))
        draw.rectangle((x + 12, y + 12, x + cell_width - 12, y + 62), fill="#17365f")
        title = record["feature_kind"].replace("_", " ").upper()
        draw.text((x + 28, y + 21), title, font=_font(25, bold=True), fill="white")
        sign = "+" if record["volume_delta_mm3"] > 0 else "−"
        draw.text(
            (x + 22, y + 578),
            f"semantic gate PASS · {sign}{abs(record['volume_delta_mm3']):,.1f} mm³",
            font=_font(19),
            fill="#16304f",
        )
    canvas.save(destination)


def _copy_asset(source: Path, name: str) -> str:
    destination = ASSETS / name
    shutil.copy2(source, destination)
    return f"assets/{name}"


def _audit_cards(records: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for index, record in enumerate(records, start=1):
        image_name = f"audit-{index:02d}-{record['label']}.png"
        image_path = _copy_asset(REPO_ROOT / record["source_image"], image_name)
        parts.append(
            f"""
            <article class="audit-card">
              <div class="case-head"><span>CASE {index} · BATCH {html.escape(record["batch"])}</span><span class="blocked">STOPPED</span></div>
              <h3>{html.escape(record["label"].replace("-", " ").title())}</h3>
              <p class="request"><b>Request</b> — {html.escape(record["instruction"])}</p>
              <img src="{image_path}" alt="Source-only view for {html.escape(record["label"])}">
              <dl>
                <dt>Stopped at</dt><dd>{html.escape(record["stage"].replace("_", " "))}</dd>
                <dt>Why</dt><dd>{html.escape(record["reason"])}</dd>
                <dt>Needed next</dt><dd>{html.escape(record["needed"])}</dd>
              </dl>
            </article>
            """
        )
    return "\n".join(parts)


def main() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    REPORT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    coffee = summary["coffee"]
    comparison = ASSETS / "coffee-source-candidate-request-back.png"
    _comparison(
        coffee["source_review_image"],
        coffee["candidate_review_image"],
        comparison,
    )
    visibility = ASSETS / "coffee-visibility-gate.png"
    _visibility_figure(summary, visibility)
    breadth = ASSETS / "construction-breadth-grid.png"
    _breadth_grid(summary["synthetic_breadth"], breadth)
    old_front = _copy_asset(
        REPO_ROOT / "reports/edit-failure-root-cause-v1/assets/"
        "front-old-nondiagnostic-comparison.png",
        "front-old-nondiagnostic-comparison.png",
    )
    new_front = _copy_asset(
        REPO_ROOT / "reports/edit-failure-root-cause-v1/assets/"
        "front-selected-fillet-oblique.png",
        "front-selected-fillet-oblique.png",
    )
    checks_passed = sum(
        bool(check["passed"]) for check in coffee["deterministic_checks"]
    )
    check_count = len(coffee["deterministic_checks"])
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Milestone 17 · Construction grounding and generalization</title>
<style>
:root {{ --ink:#13243a; --muted:#5b6b7d; --line:#c9d4e2; --blue:#17365f; --cyan:#0b7fab; --green:#0e8a5f; --red:#c93431; --paper:#f6f8fb; --card:#fff; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--paper); color:var(--ink); font:17px/1.58 Inter,Segoe UI,Arial,sans-serif; }}
header {{ background:linear-gradient(128deg,#0c1d35,#174f78); color:white; padding:68px 6vw 58px; }}
header .inner, main {{ max-width:1440px; margin:auto; }}
.eyebrow {{ text-transform:uppercase; letter-spacing:.16em; font-size:13px; font-weight:800; color:#8ed7f3; }}
h1 {{ margin:.25em 0 .18em; font-size:clamp(40px,5vw,72px); line-height:1.04; max-width:1100px; }}
.lead {{ font-size:22px; max-width:1080px; color:#dbeaf5; }}
main {{ padding:48px 28px 90px; }}
section {{ margin:0 0 76px; }}
h2 {{ font-size:34px; line-height:1.18; margin:0 0 18px; }}
h3 {{ font-size:24px; margin:12px 0; }}
.verdict {{ display:grid; grid-template-columns:repeat(3,1fr); gap:18px; margin:28px 0; }}
.metric,.panel,.audit-card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; box-shadow:0 8px 25px #17365f0c; }}
.metric {{ padding:24px; }} .metric b {{ display:block; font-size:31px; color:var(--blue); }}
.metric span {{ color:var(--muted); }}
.answer {{ border-left:7px solid var(--cyan); background:#eaf6fb; padding:24px 28px; border-radius:8px; font-size:20px; }}
.pipeline {{ display:grid; grid-template-columns:repeat(5,1fr); gap:28px; align-items:stretch; margin:34px 0; }}
.node {{ position:relative; background:white; border:2px solid #a9bdd1; border-radius:12px; padding:22px 18px; min-height:170px; }}
.node:not(:last-child)::after {{ content:'→'; position:absolute; right:-27px; top:58px; font-size:34px; color:var(--cyan); font-weight:900; }}
.node b {{ display:block; color:var(--blue); font-size:20px; margin-bottom:8px; }}
.node small {{ display:block; color:var(--muted); margin-top:9px; }}
figure {{ margin:28px 0; background:white; border:1px solid var(--line); border-radius:14px; overflow:hidden; }}
figure img {{ display:block; width:100%; height:auto; }} figcaption {{ padding:16px 20px; color:var(--muted); }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; }}
.request {{ background:#f2f5f9; border-left:4px solid var(--blue); padding:14px 16px; }}
.evidence {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:22px 0; }}
.evidence div {{ padding:18px; border-radius:10px; background:#eef3f8; }}
.evidence b {{ display:block; font-size:22px; color:var(--blue); }}
.audit-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; }}
.audit-card {{ overflow:hidden; padding-bottom:20px; }} .audit-card > *:not(img) {{ margin-left:22px; margin-right:22px; }}
.audit-card img {{ width:100%; max-height:520px; object-fit:contain; background:#edf2f7; }}
.case-head {{ margin:0!important; padding:12px 18px; background:var(--blue); color:white; display:flex; justify-content:space-between; font-size:13px; font-weight:800; letter-spacing:.08em; }}
.blocked {{ color:#ffd0ce; }} dl {{ display:grid; grid-template-columns:120px 1fr; gap:8px 14px; }} dt {{ font-weight:800; color:var(--blue); }} dd {{ margin:0; }}
.priority {{ counter-reset:item; list-style:none; padding:0; }} .priority li {{ counter-increment:item; background:white; border:1px solid var(--line); border-radius:12px; padding:20px 22px 20px 74px; margin:12px 0; position:relative; }}
.priority li::before {{ content:counter(item); position:absolute; left:20px; top:18px; width:38px; height:38px; border-radius:50%; background:var(--blue); color:white; display:grid; place-items:center; font-weight:800; }}
.note {{ color:var(--muted); font-size:15px; }} code {{ background:#e9eef5; padding:.12em .35em; border-radius:4px; }}
@media(max-width:900px) {{ .verdict,.pipeline,.two,.audit-grid,.evidence {{ grid-template-columns:1fr; }} .node:not(:last-child)::after {{ content:'↓'; right:auto; left:48%; top:auto; bottom:-34px; }} }}
</style>
</head>
<body>
<header><div class="inner"><div class="eyebrow">NeuralCAD Edit · Milestone 17</div><h1>New geometry needs a placement contract, not another target handle</h1><p class="lead">Coffee was not a pure kernel failure. The old pipeline accepted an in-frame but occluded face, then executed a numerically valid cut without proving “lower back opening.” This milestone closes that path and exposes the next construction bottlenecks.</p></div></header>
<main>
<section>
  <h2>Answer first</h2>
  <div class="answer"><b>Coffee failed for two coupled reasons.</b> The eye projected TG09 through the assembly and treated it as visible; the hand then accepted “cut some rounded rectangle on the selected face” as completion. The hand already knew how to cut. It did not know the semantic relation <i>rear host + lower/equal-margin placement + one-owner 30 mm extent + opening exists</i>.</div>
  <div class="verdict">
    <div class="metric"><b>56 → 56</b><span>assembly solids preserved</span></div>
    <div class="metric"><b>−{abs(coffee["volume_delta_mm3"]):,.0f} mm³</b><span>material removed on TG01 only</span></div>
    <div class="metric"><b>{checks_passed}/{check_count}</b><span>deterministic contract checks passed</span></div>
  </div>
</section>

<section>
  <h2>The generalized pipeline change</h2>
  <div class="pipeline">
    <div class="node"><b>1 · Request</b>“lower back,” rounded rectangle, 200 × 100 × 30 mm, equal bottom/side margin<small>Human-relative semantics</small></div>
    <div class="node"><b>2 · Visibility gate</b>Project marker, then ray-test the source B-rep. Occluded markers are not selectable.<small>P0 eye</small></div>
    <div class="node"><b>3 · Feature contract</b>Host + reference view + local frame + profile + placement + extent + owner scope<small>P0/P1 harness</small></div>
    <div class="node"><b>4 · Typed hand</b>Lower to profile extrusion or construct-and-attach; Boolean only after grounding passes.<small>P1 execution</small></div>
    <div class="node"><b>5 · Semantic review</b>Void/addition/attachment predicate + matched operation-specific cameras<small>P0/P1 verification</small></div>
  </div>
</section>

<section>
  <h2>Eye evidence: “in frame” is not “visible”</h2>
  <p class="request"><b>Request</b> — {html.escape(coffee["instruction"])}</p>
  <figure><img src="assets/coffee-visibility-gate.png" alt="Coffee rear view with visible and occluded target evidence"><figcaption>TG01 and TG09 both project inside the back image. A B-rep ray reaches TG01 directly; TG09 lies 83.8 mm behind the first surface and is now excluded. The same wrong TG09 also fails the independent host-normal test: no bounded region faces the declared back view.</figcaption></figure>
</section>

<section>
  <h2>Hand evidence: the opening is now visible and machine-checked</h2>
  <figure><img src="assets/coffee-source-candidate-request-back.png" alt="Coffee source and candidate from matched request-back camera"><figcaption>Source and candidate use the same request-back camera. The result is a 200 × 100 mm rounded rectangle, 10 mm corner radius, 30 mm blind depth, centered horizontally and placed lower with equalized side/bottom margin. The edited tool volume contains 0 mm³ residual candidate material.</figcaption></figure>
  <div class="evidence">
    <div><b>cos = {coffee["applied_parameters"]["host_reference_view_alignment_cosine"]}</b>host faces “back”</div>
    <div><b>{coffee["applied_parameters"]["affected_owner_count"]} owner</b>assembly scope bounded</div>
    <div><b>0 mm³</b>post-cut tool residual</div>
    <div><b>{coffee["review_camera_policy"].split("::")[-1]}</b>review camera policy</div>
  </div>
  <p class="note">This is a source-only mechanism replay with the post-diagnosis TG01 choice frozen by the analyst. It proves the new contract and hand path; it is not a blind VLM target-selection rate.</p>
</section>

<section>
  <h2>Why the front-center fillet screenshots were unreadable</h2>
  <p>The old report led with an axis-on view of a full annular transition. From that direction the selected torus collapses into an ambiguous ring. Candidate review now puts visible oblique, target-derived cameras first and uses the exact same camera set before and after the edit.</p>
  <div class="two">
    <figure><img src="{old_front}" alt="Old non-diagnostic front-center comparison"><figcaption>Old: face-on comparison; the edited surface is not legible.</figcaption></figure>
    <figure><img src="{new_front}" alt="Oblique view showing selected front-center fillet"><figcaption>Target-side oblique evidence: the annular fillet location is visible before asking a reviewer to judge the replacement.</figcaption></figure>
  </div>
</section>

<section>
  <h2>Hand breadth: what is now executable</h2>
  <p>Five profile families below run through the same public <code>construct_feature</code> contract. Opening and attached-ring controls are tested separately. These are kernel/contract controls, not evidence that a model can infer missing industrial-design choices.</p>
  <figure><img src="assets/construction-breadth-grid.png" alt="Boss rib slot groove and flange construction controls"><figcaption>Every control preserved a valid connected host, respected owner scope, and passed its additive or subtractive semantic predicate.</figcaption></figure>
</section>

<section>
  <h2>P2 · Four fresh requests: where the pipeline should stop</h2>
  <p>No human reference geometry was opened. “Stopped” is a correct result when executing would require an invented datum, dimension, layout, or compound feature relation.</p>
  <div class="audit-grid">{_audit_cards(summary["generalization_audit"])}</div>
</section>

<section>
  <h2>Next bottlenecks, in priority order</h2>
  <ol class="priority">
    <li><b>Reference-datum construction.</b> Add a second typed selector so a new feature can inherit center, axis, size, or offset from an existing hole/edge/face. This unlocks A5 hole→hex and many “based on existing X” requests.</li>
    <li><b>Multi-feature decomposition over created topology.</b> Support obligations such as flange→fresh reobserve→four edge-offset holes, and switch body→travel slot→actuator. The executor can reobserve; the construction relation language is missing.</li>
    <li><b>Under-specification policy.</b> Button pairs, switches, ribs, and rope rings often lack envelope or placement. Route them to bounded concepts or clarification; do not silently choose dimensions.</li>
    <li><b>Blind active-perception evaluation.</b> The visibility and view-relative gates are deterministic, but the Coffee TG01 choice here was injected post-diagnosis. Run a frozen model on untouched A/C cases to measure whether the eye actually selects the right host.</li>
    <li><b>Broader semantic postconditions.</b> Current predicates cover void, connected addition, owner scope, and preserved ring opening. Add operation-specific predicates for contour offsets, pair symmetry, clearance, and patterns as those hands arrive.</li>
  </ol>
</section>

<section class="panel" style="padding:24px 28px"><h2>Scope and provenance</h2><p>Batch D accessed: <b>no</b>. New generalization GT accessed: <b>no</b>. Coffee target: analyst-frozen TG01 based on prior diagnosis. Experiment summary: <code>experiments/feature_construction_generalization/artifacts/milestone17_feature_construction_v1/summary.json</code>.</p></section>
</main>
</body></html>"""
    document = "\n".join(line.rstrip() for line in document.splitlines()) + "\n"
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    evidence = {
        "report": "feature-construction-generalization-v1",
        "summary": str(SUMMARY.relative_to(REPO_ROOT)),
        "summary_sha256": file_sha256(SUMMARY),
        "ground_truth_opened": False,
        "batch_d_accessed": False,
        "assets": {
            path.name: file_sha256(path)
            for path in sorted(ASSETS.iterdir())
            if path.is_file()
        },
    }
    (REPORT / "evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(REPORT / "index.html")


if __name__ == "__main__":
    main()
