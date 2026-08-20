#!/usr/bin/env python3
"""Build the large-format technical report for Milestone 18."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import textwrap
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT = (
    REPO_ROOT
    / "experiments"
    / "semantic_coverage"
    / "artifacts"
    / "milestone18_semantic_coverage_v1"
    / "coverage.json"
)
DEFAULT_REPORT = REPO_ROOT / "reports" / "semantic-coverage-matrix-v1"

STATUS_META = {
    "certifiable_path": ("Catalog-certifiable", "#157f5b", "#e9f7f1"),
    "execute_then_verify_partial": ("Partial verification", "#2563a7", "#eaf2fb"),
    "execute_but_uncertifiable": ("Execution only", "#a45f08", "#fff3df"),
    "clarification_or_variants": ("Clarify / variants", "#6d42a3", "#f2ecfa"),
    "controlled_stop": ("Controlled stop", "#b63b3b", "#fbecec"),
}
LAYER_META = {
    "available": ("Available", "#157f5b", "#e9f7f1"),
    "partial": ("Partial", "#2563a7", "#eaf2fb"),
    "missing": ("Missing", "#b63b3b", "#fbecec"),
    "design_choice": ("Design choice", "#6d42a3", "#f2ecfa"),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args()


def _write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _svg_text(x: float, y: float, text: str, **attrs: object) -> str:
    attributes = " ".join(
        f'{key.replace("_", "-")}="{html.escape(str(value))}"'
        for key, value in attrs.items()
    )
    return f'<text x="{x}" y="{y}" {attributes}>{html.escape(text)}</text>'


def _wrap(text: str, width: int, max_lines: int = 2) -> list[str]:
    lines = textwrap.wrap(text, width=width)
    if len(lines) <= max_lines:
        return lines
    clipped = lines[:max_lines]
    clipped[-1] = clipped[-1].rstrip(" .") + "…"
    return clipped


def _pipeline_svg(path: Path) -> None:
    panels = (
        (
            70,
            "1  Request",
            "Natural-language clauses",
            "No CAD commands yet",
            "#eef4fb",
        ),
        (
            430,
            "2  Obligations",
            "Required changes + invariants",
            "No clause may disappear",
            "#f1eef9",
        ),
        (
            790,
            "3  Ground + execute",
            "Eye binds relations; hand edits",
            "Fresh STEP after each stage",
            "#eef8f3",
        ),
        (
            1150,
            "4  Certify",
            "General semantic predicates",
            "Dimensions · topology · relations",
            "#fff4e5",
        ),
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1700" height="720" viewBox="0 0 1700 720">',
        "<defs>",
        '<marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto"><path d="M0,0 L12,6 L0,12 z" fill="#53657a"/></marker>',
        "</defs>",
        '<rect width="1700" height="720" fill="#f7f9fc"/>',
        _svg_text(
            70,
            70,
            "Certification is a separate stage, not a side effect of execution",
            font_size=36,
            font_weight=700,
            fill="#17263a",
        ),
        _svg_text(
            70,
            108,
            "One shared predicate library serves many requests; missing evidence blocks publication.",
            font_size=21,
            fill="#52657a",
        ),
    ]
    for x, title, line1, line2, fill in panels:
        parts.extend(
            (
                f'<rect x="{x}" y="175" width="300" height="240" rx="18" fill="{fill}" stroke="#b7c4d2" stroke-width="2"/>',
                _svg_text(
                    x + 26, 225, title, font_size=25, font_weight=700, fill="#17263a"
                ),
                _svg_text(x + 26, 279, line1, font_size=19, fill="#33475b"),
                _svg_text(x + 26, 313, line2, font_size=18, fill="#66778a"),
            )
        )
    for x in (370, 730, 1090):
        parts.append(
            f'<path d="M{x + 18},295 H{x + 42}" stroke="#53657a" stroke-width="4" marker-end="url(#arrow)"/>'
        )
    parts.extend(
        (
            _svg_text(
                70,
                500,
                "Publication gate",
                font_size=25,
                font_weight=700,
                fill="#17263a",
            ),
            _svg_text(
                70, 538, "Mutually exclusive outcomes", font_size=18, fill="#66778a"
            ),
            '<path d="M1300,415 V455 H980 V492" fill="none" stroke="#157f5b" stroke-width="3" marker-end="url(#arrow)"/>',
            '<path d="M1300,455 H1430 V492" fill="none" stroke="#b63b3b" stroke-width="3" marker-end="url(#arrow)"/>',
            '<rect x="780" y="500" width="400" height="145" rx="18" fill="#e9f7f1" stroke="#157f5b" stroke-width="2"/>',
            _svg_text(
                820,
                529,
                "ALL REQUIRED PREDICATES PASS",
                font_size=14,
                font_weight=700,
                fill="#157f5b",
            ),
            _svg_text(
                820,
                567,
                "Publish candidate",
                font_size=24,
                font_weight=700,
                fill="#157f5b",
            ),
            _svg_text(
                820, 607, "request-complete evidence", font_size=19, fill="#236b53"
            ),
            '<rect x="1230" y="500" width="400" height="145" rx="18" fill="#fbecec" stroke="#b63b3b" stroke-width="2"/>',
            _svg_text(
                1270,
                529,
                "ANY REQUIRED EVIDENCE MISSING OR FAILED",
                font_size=14,
                font_weight=700,
                fill="#8f2d2d",
            ),
            _svg_text(
                1270,
                567,
                "Do not claim complete",
                font_size=24,
                font_weight=700,
                fill="#8f2d2d",
            ),
            _svg_text(
                1270,
                607,
                "retry · variants · controlled stop",
                font_size=19,
                fill="#8f2d2d",
            ),
            "</svg>",
        )
    )
    _write(path, "".join(parts))


def _coverage_svg(path: Path, records: list[dict[str, Any]]) -> None:
    width = 1700
    card_width = 495
    card_height = 124
    start_x = 125
    gap_x = 35
    section_height = 650
    height = 120 + 4 * section_height
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
        _svg_text(
            70,
            62,
            "48-request catalog readiness map",
            font_size=36,
            font_weight=700,
            fill="#17263a",
        ),
        _svg_text(
            70,
            100,
            "Status describes catalog sufficiency, not observed execution success.",
            font_size=20,
            fill="#52657a",
        ),
    ]
    for batch_index, batch in enumerate("ABCD"):
        section_y = 130 + batch_index * section_height
        batch_records = [record for record in records if record["batch"] == batch]
        parts.append(
            f'<rect x="50" y="{section_y}" width="1600" height="610" rx="22" fill="#ffffff" stroke="#cad3de" stroke-width="2"/>'
        )
        parts.append(
            _svg_text(
                82,
                section_y + 50,
                f"Batch {batch}",
                font_size=28,
                font_weight=700,
                fill="#17263a",
            )
        )
        for index, record in enumerate(batch_records):
            col = index % 3
            row = index // 3
            x = start_x + col * (card_width + gap_x)
            y = section_y + 78 + row * (card_height + 14)
            status = str(record["catalog_readiness"])
            status_label, color, fill = STATUS_META[status]
            history = str(record["history_status"])
            parts.append(
                f'<rect x="{x}" y="{y}" width="{card_width}" height="{card_height}" rx="13" fill="{fill}" stroke="{color}" stroke-width="2"/>'
            )
            parts.append(
                _svg_text(
                    x + 18,
                    y + 30,
                    f"{batch}{index + 1:02d}  {record['difficulty']}",
                    font_size=16,
                    font_weight=700,
                    fill=color,
                )
            )
            for line_index, line in enumerate(_wrap(str(record["label"]), 42, 2)):
                parts.append(
                    _svg_text(
                        x + 18,
                        y + 59 + line_index * 23,
                        line,
                        font_size=19,
                        font_weight=650,
                        fill="#17263a",
                    )
                )
            parts.append(
                _svg_text(
                    x + 18,
                    y + 109,
                    status_label,
                    font_size=15,
                    font_weight=700,
                    fill=color,
                )
            )
            history_text = (
                "prior evidence" if history != "not_executed" else "not executed"
            )
            parts.append(
                _svg_text(x + 330, y + 109, history_text, font_size=14, fill="#66778a")
            )
    parts.append("</svg>")
    _write(path, "".join(parts))


def _gaps_svg(path: Path, gaps: list[dict[str, Any]]) -> None:
    top = gaps[:12]
    width = 1700
    height = 190 + len(top) * 67
    max_count = max(int(item["affected_request_count"]) for item in top)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
        _svg_text(
            70,
            62,
            "Generalized gaps ranked by affected requests",
            font_size=36,
            font_weight=700,
            fill="#17263a",
        ),
        _svg_text(
            70,
            100,
            "One request can contribute to several gaps; bars are impact counts, not failure probabilities.",
            font_size=20,
            fill="#52657a",
        ),
    ]
    colors = {
        "grounding": "#2563a7",
        "hand": "#a45f08",
        "predicate": "#b63b3b",
        "request": "#6d42a3",
    }
    for index, item in enumerate(top):
        y = 155 + index * 67
        count = int(item["affected_request_count"])
        bar_width = 800 * count / max_count
        color = colors[str(item["layer"])]
        parts.extend(
            (
                _svg_text(
                    70,
                    y + 24,
                    f"{index + 1:02d}",
                    font_size=17,
                    font_weight=700,
                    fill=color,
                ),
                _svg_text(
                    118,
                    y + 24,
                    str(item["label"]),
                    font_size=19,
                    font_weight=650,
                    fill="#17263a",
                ),
                f'<rect x="620" y="{y}" width="800" height="32" rx="8" fill="#e6ebf1"/>',
                f'<rect x="620" y="{y}" width="{bar_width:.1f}" height="32" rx="8" fill="{color}"/>',
                _svg_text(
                    1440,
                    y + 24,
                    f"{count} / 48",
                    font_size=18,
                    font_weight=700,
                    fill=color,
                ),
                _svg_text(
                    1555, y + 24, str(item["layer"]), font_size=15, fill="#66778a"
                ),
            )
        )
    parts.append("</svg>")
    _write(path, "".join(parts))


def _badge(status: str, *, layer: bool = False) -> str:
    label, color, fill = (LAYER_META if layer else STATUS_META)[status]
    return (
        f'<span class="badge" style="--badge-color:{color};--badge-fill:{fill}">'
        f"{html.escape(label)}</span>"
    )


def _obligation_html(obligation: dict[str, Any]) -> str:
    capabilities = " · ".join(
        html.escape(str(item)) for item in obligation["capabilities"]
    )
    predicates = " · ".join(html.escape(str(item)) for item in obligation["predicates"])
    gaps = (
        " ".join(
            f'<span class="gap-token">{html.escape(str(item))}</span>'
            for item in obligation["gaps"]
        )
        or '<span class="quiet">none</span>'
    )
    return f"""
      <div class="obligation">
        <div class="obligation-head">
          <span class="oid">{html.escape(str(obligation["obligation_id"]))}</span>
          <strong>{html.escape(str(obligation["description"]))}</strong>
        </div>
        <div class="layer-grid">
          <div><span class="eyebrow">Grounding</span>{_badge(str(obligation["grounding_status"]), layer=True)}<p>{html.escape(str(obligation["grounding_method"]))}</p></div>
          <div><span class="eyebrow">Hand</span>{_badge(str(obligation["hand_status"]), layer=True)}<p>{capabilities}</p></div>
          <div><span class="eyebrow">Post-conditions</span>{_badge(str(obligation["predicate_status"]), layer=True)}<p>{predicates}</p></div>
        </div>
        <div class="gap-row"><span class="eyebrow">Gaps</span>{gaps}</div>
      </div>
    """


def _request_html(record: dict[str, Any], index: int) -> str:
    obligations = "".join(_obligation_html(item) for item in record["obligations"])
    evidence = (
        f"<code>{html.escape(str(record['evidence_path']))}</code>"
        if record["evidence_path"]
        else '<span class="quiet">No execution evidence recorded</span>'
    )
    return f"""
      <details class="request-card" data-batch="{record["batch"]}" data-status="{record["catalog_readiness"]}">
        <summary>
          <span class="request-index">{record["batch"]}{index:02d}</span>
          <span class="request-title">{html.escape(str(record["label"]))}<small>{html.escape(str(record["difficulty"]))} · {record["obligation_count"]} obligation(s)</small></span>
          {_badge(str(record["catalog_readiness"]))}
        </summary>
        <div class="request-body">
          <div class="request-text"><span class="eyebrow">Human request</span><blockquote>{html.escape(str(record["instruction"]))}</blockquote></div>
          <div class="history"><span class="eyebrow">Historical evidence</span><p><strong>{html.escape(str(record["history_status"]))}</strong> · {evidence}</p></div>
          {obligations}
        </div>
      </details>
    """


def _report_html(payload: dict[str, Any]) -> str:
    counts = payload["readiness_counts"]
    records = payload["records"]
    gaps = payload["gap_priorities"]
    request_cards = []
    batch_indices = {batch: 0 for batch in "ABCD"}
    for record in records:
        batch = str(record["batch"])
        batch_indices[batch] += 1
        request_cards.append(_request_html(record, batch_indices[batch]))
    top_gap_rows = "".join(
        f"<tr><td><strong>{item['gap_id']}</strong></td><td>{html.escape(str(item['label']))}</td><td>{item['layer']}</td><td>{item['affected_request_count']}</td><td>{html.escape(str(item['remedy']))}</td></tr>"
        for item in gaps[:12]
    )
    regression_rows = "".join(
        f"<tr><td>{record['batch']}</td><td>{html.escape(str(record['label']))}</td><td>{html.escape(str(record['history_status']))}</td><td>{html.escape(str(record['catalog_readiness']))}</td></tr>"
        for record in records
        if record["regression_guard"]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Milestone 18 · Semantic Coverage Matrix</title>
  <style>
    :root {{ --ink:#17263a; --muted:#5d7084; --line:#cad3de; --paper:#f4f7fa; --card:#fff; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--ink); font:16px/1.55 Inter,Segoe UI,Arial,sans-serif; }}
    nav {{ position:sticky; top:0; z-index:10; display:flex; gap:22px; align-items:center; padding:14px max(28px,calc((100vw - 1480px)/2)); background:rgba(247,249,252,.96); border-bottom:1px solid var(--line); backdrop-filter:blur(8px); }}
    nav strong {{ margin-right:auto; }} nav a {{ color:#38516c; text-decoration:none; font-size:14px; }}
    main {{ max-width:1480px; margin:auto; padding:52px 34px 100px; }}
    h1 {{ max-width:1050px; margin:0; font-size:clamp(40px,5vw,72px); line-height:1.02; letter-spacing:-.04em; }}
    h2 {{ margin:84px 0 22px; font-size:34px; letter-spacing:-.02em; }}
    h3 {{ margin:32px 0 12px; font-size:23px; }}
    .deck {{ max-width:980px; margin:24px 0 34px; color:var(--muted); font-size:22px; }}
    .scope {{ display:inline-flex; gap:10px; align-items:center; margin-bottom:22px; color:#38516c; font-size:14px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; }}
    .scope::before {{ content:""; width:34px; height:3px; background:#2563a7; }}
    .stats {{ display:grid; grid-template-columns:repeat(5,1fr); gap:14px; margin:36px 0; }}
    .stat {{ min-height:138px; padding:22px; background:var(--card); border:1px solid var(--line); border-radius:16px; }}
    .stat strong {{ display:block; font-size:38px; line-height:1; }} .stat span {{ display:block; margin-top:13px; color:var(--muted); }}
    .callout {{ padding:25px 28px; margin:28px 0; border-left:6px solid #2563a7; background:#edf4fb; border-radius:0 14px 14px 0; font-size:19px; }}
    .warning {{ border-color:#a45f08; background:#fff4e5; }}
    figure {{ margin:34px 0 54px; padding:18px; background:#fff; border:1px solid var(--line); border-radius:18px; overflow:auto; }}
    figure img {{ display:block; width:100%; min-width:1050px; height:auto; }}
    figcaption {{ padding:14px 8px 2px; color:var(--muted); }}
    table {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid var(--line); }}
    th,td {{ padding:14px 16px; text-align:left; vertical-align:top; border-bottom:1px solid #e4e9ef; }} th {{ background:#eef2f6; font-size:13px; text-transform:uppercase; letter-spacing:.05em; }}
    .filters {{ display:flex; flex-wrap:wrap; gap:8px; margin:18px 0; }}
    button {{ padding:9px 14px; border:1px solid var(--line); border-radius:999px; background:#fff; color:var(--ink); cursor:pointer; }} button.active {{ background:#17263a; color:#fff; border-color:#17263a; }}
    .request-card {{ margin:10px 0; background:#fff; border:1px solid var(--line); border-radius:14px; overflow:hidden; }}
    .request-card[hidden] {{ display:none; }}
    .request-card summary {{ display:grid; grid-template-columns:58px minmax(280px,1fr) auto; gap:14px; align-items:center; padding:18px 20px; cursor:pointer; list-style:none; }}
    .request-card summary::-webkit-details-marker {{ display:none; }} .request-card[open] summary {{ border-bottom:1px solid var(--line); }}
    .request-index {{ width:48px; height:38px; display:grid; place-items:center; border-radius:8px; background:#edf2f7; font-weight:800; }}
    .request-title {{ font-size:18px; font-weight:750; }} .request-title small {{ display:block; margin-top:3px; color:var(--muted); font-size:13px; font-weight:500; }}
    .request-body {{ padding:24px; }} .request-text {{ display:grid; grid-template-columns:140px 1fr; gap:18px; align-items:start; }}
    blockquote {{ margin:0 0 22px; padding:18px 20px; background:#f6f8fb; border-left:4px solid #5a7290; font-size:18px; }}
    .history {{ margin:0 0 22px 158px; color:var(--muted); }} code {{ white-space:normal; overflow-wrap:anywhere; font-size:12px; }}
    .obligation {{ margin:16px 0; padding:20px; border:1px solid #d8e0e8; border-radius:12px; }} .obligation-head {{ display:flex; gap:12px; align-items:flex-start; font-size:17px; }}
    .oid {{ flex:0 0 auto; padding:3px 8px; border-radius:6px; background:#17263a; color:#fff; font-size:12px; font-weight:800; }}
    .layer-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:18px; }} .layer-grid>div {{ padding:14px; background:#f7f9fb; border-radius:10px; }} .layer-grid p {{ margin:10px 0 0; color:#44586d; font-size:14px; }}
    .eyebrow {{ display:block; margin-bottom:7px; color:#66788b; font-size:11px; font-weight:800; text-transform:uppercase; letter-spacing:.09em; }}
    .badge {{ display:inline-block; padding:5px 9px; border:1px solid var(--badge-color); border-radius:999px; background:var(--badge-fill); color:var(--badge-color); font-size:12px; font-weight:800; white-space:nowrap; }}
    .gap-row {{ margin-top:14px; }} .gap-token {{ display:inline-block; margin:0 5px 4px 0; padding:3px 7px; border-radius:6px; background:#fbecec; color:#8f2d2d; font-size:12px; font-weight:800; }} .quiet {{ color:#7a8999; }}
    .next-grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:18px; }} .next-card {{ padding:24px; background:#fff; border:1px solid var(--line); border-radius:14px; }} .next-card strong {{ display:block; margin-bottom:8px; font-size:20px; }}
    footer {{ margin-top:90px; padding-top:24px; border-top:1px solid var(--line); color:var(--muted); }}
    @media(max-width:900px) {{ .stats,.layer-grid,.next-grid {{ grid-template-columns:1fr; }} .request-card summary {{ grid-template-columns:52px 1fr; }} .request-card summary .badge {{ grid-column:2; justify-self:start; }} .request-text {{ grid-template-columns:1fr; }} .history {{ margin-left:0; }} }}
  </style>
</head>
<body>
<nav><strong>M18 · Semantic Coverage</strong><a href="#conclusion">Conclusion</a><a href="#map">48 requests</a><a href="#gaps">Gaps</a><a href="#matrix">Detailed matrix</a><a href="#next">Next build</a></nav>
<main>
  <header id="conclusion">
    <div class="scope">Request-text audit · no ground truth</div>
    <h1>The hand is broad. Certification is not.</h1>
    <p class="deck">The current harness can express most ordinary CAD actions, but many requests still lack a reliable source relation or a deterministic proof that the requested semantic feature exists. Semantic post-conditions should remain mandatory; they must be generalized by obligation type rather than written as 48 bespoke checks.</p>
    <div class="stats">
      <div class="stat"><strong>{payload["request_count"]}</strong><span>competition requests audited</span></div>
      <div class="stat"><strong>{payload["obligation_count"]}</strong><span>independent required clauses</span></div>
      <div class="stat"><strong>{counts.get("certifiable_path", 0)}</strong><span>catalog-certifiable paths</span></div>
      <div class="stat"><strong>{counts.get("execute_but_uncertifiable", 0) + counts.get("execute_then_verify_partial", 0)}</strong><span>execution paths needing stronger proof</span></div>
      <div class="stat"><strong>{counts.get("controlled_stop", 0) + counts.get("clarification_or_variants", 0)}</strong><span>stop, clarify, or branch</span></div>
    </div>
    <div class="callout warning"><strong>Do not read “catalog-certifiable” as “successful edit.”</strong> Two of the four catalog-complete requests—the wheel-slot and all-edge fillets—already have kernel-feasibility failures. Coverage says the pipeline knows what to ground, execute, and check; it does not guarantee OpenCascade can produce the geometry.</div>
  </header>

  <section>
    <h2>What changes in the pipeline</h2>
    <figure><img src="assets/certification-pipeline.svg" alt="Obligation-driven pipeline with a separate semantic certification stage"><figcaption>Execution creates a candidate. Certification decides whether it can be published as request-complete.</figcaption></figure>
    <div class="callout"><strong>The manageable-size rule:</strong> add one predicate per recurring semantic relation—feature existence, same-as/opposite, bounded collateral change, component identity—not one predicate per benchmark request. Each request only declares which predicates its obligations require.</div>
  </section>

  <section id="map">
    <h2>All 48 requests at a glance</h2>
    <figure><img src="assets/coverage-map.svg" alt="Large coverage map of all 48 edit requests"><figcaption>Batch D request text was opened for this audit. Its source CAD and human edit remained closed. The A–D batches are our stratification, not an organizer-defined split.</figcaption></figure>
  </section>

  <section id="gaps">
    <h2>Where generalization fails</h2>
    <figure><img src="assets/gap-priorities.svg" alt="Generalized gaps ranked by number of affected requests"><figcaption>Underdetermined design intent is common, but the most actionable harness gaps are semantic feature existence, reference relations, component identity, and collateral-change certification.</figcaption></figure>
    <table><thead><tr><th>ID</th><th>General gap</th><th>Layer</th><th>Requests</th><th>General remedy</th></tr></thead><tbody>{top_gap_rows}</tbody></table>
  </section>

  <section id="matrix">
    <h2>Request → obligation → evidence</h2>
    <p>Every card begins with the full human request. Expand it to see what must change, how it would be grounded, which hand operations exist, and which post-conditions are still missing.</p>
    <div class="filters" aria-label="Matrix filters">
      <button class="active" data-filter-kind="all">All</button>
      {"".join(f'<button data-filter-kind="batch" data-filter="{batch}">Batch {batch}</button>' for batch in "ABCD")}
      {"".join(f'<button data-filter-kind="status" data-filter="{status}">{meta[0]}</button>' for status, meta in STATUS_META.items())}
    </div>
    {"".join(request_cards)}
  </section>

  <section id="next">
    <h2>Next implementation cut</h2>
    <div class="next-grid">
      <div class="next-card"><strong>P0 · Certification registry</strong>Define a deep <code>CertificationEngine</code> that consumes obligations, source snapshot, fresh candidate snapshot, and execution trace. It emits typed predicate evidence and refuses a complete status when any hard predicate is absent.</div>
      <div class="next-card"><strong>P1 · First four shared predicates</strong>Implement <code>feature_exists_in_region</code>, <code>reference_relation</code>, <code>bounded_semantic_diff</code>, and <code>component_identity</code>. They address the largest actionable cross-request gaps without encoding request IDs.</div>
      <div class="next-card"><strong>P2 · Grounding contracts</strong>Add typed same-as/opposite/tangent/flush/center relations and force focused-view target locks for visible-region construction such as the coffee opening. Rebind created topology only after fresh STEP import.</div>
      <div class="next-card"><strong>P3 · Regression replay</strong>Replay the 16 frozen guard cases after each new layer. Separate planner/grounding regression, hand/kernel failure, and certification failure so stricter checks cannot silently remove previously useful candidates.</div>
      <div class="next-card"><strong>P4 · Second hand wave</strong>Prioritize arbitrary profile reconstruction, assembly insertion/mating, collision repair, and draft execution. These are the recurring operation gaps; mechanism-design requests remain clarification/variant tasks.</div>
      <div class="next-card"><strong>P5 · Submission policy</strong>Publish certified candidates first, then valid-but-uncertified candidates with an explicit confidence state only if the competition accepts best-effort output. Never label a no-op or missing obligation as complete.</div>
    </div>
    <h3>Regression guard set</h3>
    <p>These cases carry prior execution or failure evidence and should be replayed before claiming that a new framework layer improves breadth.</p>
    <table><thead><tr><th>Batch</th><th>Request</th><th>Prior evidence</th><th>Current catalog state</th></tr></thead><tbody>{regression_rows}</tbody></table>
  </section>

  <section>
    <h2>Scope and evidence boundary</h2>
    <ul>
      <li>This is an analyst-authored request-text audit, not model output and not benchmark scoring.</li>
      <li>No human reference edit or ground-truth geometry was opened.</li>
      <li>Batch D request text was deliberately opened to obtain full 48-request coverage; Batch D can no longer be called an unseen-prompt holdout.</li>
      <li>Batch D source geometry remains unopened, so every Batch D grounding status is a catalog hypothesis, not resolved topology evidence.</li>
      <li>Historical evidence only distinguishes previously informative runs; it does not overwrite the current conservative readiness policy.</li>
    </ul>
  </section>
  <footer>Milestone 18 · Generated from <code>experiments/semantic_coverage/artifacts/milestone18_semantic_coverage_v1/coverage.json</code></footer>
</main>
<script>
  const buttons = [...document.querySelectorAll('[data-filter-kind]')];
  const cards = [...document.querySelectorAll('.request-card')];
  buttons.forEach(button => button.addEventListener('click', () => {{
    buttons.forEach(item => item.classList.remove('active'));
    button.classList.add('active');
    const kind = button.dataset.filterKind;
    const value = button.dataset.filter;
    cards.forEach(card => {{
      card.hidden = !(kind === 'all' || card.dataset[kind] === value);
    }});
  }}));
</script>
</body>
</html>
"""


def main() -> None:
    args = _parse_args()
    artifact_path = args.artifact.resolve()
    report_dir = args.report_dir.resolve()
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    if report_dir.exists():
        if not args.replace:
            raise RuntimeError(
                f"Refusing to overwrite report directory: {report_dir}. Use --replace during development."
            )
        shutil.rmtree(report_dir)
    assets = report_dir / "assets"
    assets.mkdir(parents=True)
    _pipeline_svg(assets / "certification-pipeline.svg")
    _coverage_svg(assets / "coverage-map.svg", payload["records"])
    _gaps_svg(assets / "gap-priorities.svg", payload["gap_priorities"])
    _write(report_dir / "index.html", _report_html(payload))
    asset_names = (
        "assets/certification-pipeline.svg",
        "assets/coverage-map.svg",
        "assets/gap-priorities.svg",
    )
    evidence = {
        "report": "semantic-coverage-matrix-v1",
        "source_artifact": str(artifact_path.relative_to(REPO_ROOT)),
        "coverage_sha256": _sha256(artifact_path),
        "request_count": payload["request_count"],
        "obligation_count": payload["obligation_count"],
        "ground_truth_opened": payload["ground_truth_opened"],
        "source_geometry_opened_for_batch_d": payload[
            "source_geometry_opened_for_batch_d"
        ],
        "assets": list(asset_names),
        "asset_sha256": {name: _sha256(report_dir / name) for name in asset_names},
    }
    _write(
        report_dir / "evidence.json",
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
    )
    print(report_dir / "index.html")


if __name__ == "__main__":
    main()
