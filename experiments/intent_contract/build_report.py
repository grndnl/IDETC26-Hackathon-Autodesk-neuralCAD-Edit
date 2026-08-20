#!/usr/bin/env python3
"""Build the large-format visual report for Milestone 5."""

from __future__ import annotations

import csv
import html
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
AUDIT_DIR = EXPERIMENT_DIR / "artifacts/audit_v1"
RUN_DIR = EXPERIMENT_DIR / "artifacts/batch_b_v1"
REPORT_DIR = REPO_ROOT / "reports/intent-contract-v1"
ASSET_DIR = REPORT_DIR / "assets"

ROUTE_LABELS = {
    "direct": "Direct",
    "geometry_grounded": "Read from source",
    "bounded_variants": "Bounded variants",
    "concept_branches": "Concept branches",
}
ROUTE_COLORS = {
    "direct": "#248277",
    "geometry_grounded": "#3c6eaf",
    "bounded_variants": "#d78b2d",
    "concept_branches": "#bb4d55",
}
CONDITION_LABELS = {
    "raw_single": "A · Raw → one plan",
    "contract_single": "B · Contract → one plan",
    "contract_branch": "C · Contract → routed variants",
}
EXAMPLE_LABELS = (
    "hole-chamfer",
    "front-buttons",
    "support-rib",
    "four-point-mount",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def esc(value: Any) -> str:
    return html.escape(str(value))


def condition_cards(summary: dict[str, Any]) -> str:
    cards: list[str] = []
    for condition, label in CONDITION_LABELS.items():
        row = summary[condition]
        score = row["mean_blind_review_total"]
        score_text = "—" if score is None else f"{score:.2f} / 10"
        score_width = 0 if score is None else score * 10
        clean_score = row["mean_blind_review_total_clean"]
        clean_score_text = "—" if clean_score is None else f"{clean_score:.2f} / 10"
        route_text = (
            "not applicable"
            if condition == "raw_single"
            else f"{row['route_exact']} / 12"
        )
        cards.append(
            f"""
            <article class="condition-card {condition}">
              <p class="eyebrow">{esc(label)}</p>
              <div class="big-number">{score_text}</div>
              <div class="score-track"><span style="width:{score_width:.1f}%"></span></div>
              <dl>
                <div><dt>Schema-valid</dt><dd>{row["schema_valid"]} / 12</dd></div>
                <div><dt>Exact audit route</dt><dd>{route_text}</dd></div>
                <div><dt>Branch decision</dt><dd>{row["branch_decision_correct"]} / 12</dd></div>
                <div><dt>Fatal plan errors</dt><dd>{row["fatal_errors"]}</dd></div>
                <div><dt>Mean variants</dt><dd>{row["mean_variants"]:.2f}</dd></div>
                <div><dt>Clean-provenance sensitivity</dt><dd>{clean_score_text}</dd></div>
                <div><dt>Clean-provenance outputs</dt><dd>{row["provenance_clean_outputs"]} / 12</dd></div>
              </dl>
            </article>
            """
        )
    return "".join(cards)


def audit_bars(counts: dict[str, int]) -> str:
    bars: list[str] = []
    total = sum(counts.values())
    for route in ROUTE_LABELS:
        count = counts[route]
        width = count / total * 100
        bars.append(
            f"""
            <div class="audit-bar-row">
              <div class="bar-label"><strong>{esc(ROUTE_LABELS[route])}</strong><span>{count} requests</span></div>
              <div class="audit-track"><span style="width:{width:.2f}%;background:{ROUTE_COLORS[route]}"></span></div>
            </div>
            """
        )
    return "".join(bars)


def audit_matrix(rows: list[dict[str, str]]) -> str:
    groups: list[str] = []
    for batch in ("A", "B", "C", "D"):
        cells: list[str] = []
        for row in (item for item in rows if item["batch"] == batch):
            route = row["route"]
            cells.append(
                f"""
                <div class="audit-cell" style="--route:{ROUTE_COLORS[route]}"
                     title="{esc(row["text"])}">
                  <span>{esc(row["difficulty"][0].upper())}</span>
                  <small>{esc(ROUTE_LABELS[route])}</small>
                </div>
                """
            )
        groups.append(
            f"<div class='batch-strip'><h3>Batch {batch}</h3><div class='audit-grid'>{''.join(cells)}</div></div>"
        )
    return "".join(groups)


def find_instruction(manifest: dict[str, Any], request_id: str) -> str:
    item = next(item for item in manifest["items"] if item["request_id"] == request_id)
    prompt = read_json(REPO_ROOT / item["prompt_path"])
    return str(prompt["instruction"])


def response_details(
    manifest: dict[str, Any],
    request_id: str,
    review_by_identity: dict[tuple[str, str], dict[str, str]],
) -> str:
    blocks: list[str] = []
    for condition in CONDITION_LABELS:
        item = next(
            item
            for item in manifest["items"]
            if item["request_id"] == request_id and item["condition"] == condition
        )
        response = read_json(REPO_ROOT / item["response_path"])
        review = review_by_identity[(request_id, condition)]
        if condition == "raw_single":
            uncertainties = response.get("uncertainties", [])
            route = "No route"
            variants = 1
            detail = "; ".join(uncertainties[:3]) or "No uncertainty declared"
        else:
            contract = response["contract"]
            route = ROUTE_LABELS[contract["route"]]
            variants = len(response["variants"])
            details = contract["free_parameters"] + contract["missing_decisions"]
            detail = "; ".join(details[:4]) or "No free decision declared"
        blocks.append(
            f"""
            <div class="response-row">
              <div><strong>{esc(CONDITION_LABELS[condition])}</strong><span>{esc(route)} · {variants} variant{"s" if variants != 1 else ""}</span></div>
              <p>{esc(detail)}</p>
              <div class="review-pill">Blind score {review["total"]} / 10</div>
            </div>
            """
        )
    return "".join(blocks)


def example_cards(
    manifest: dict[str, Any],
    audited: list[dict[str, str]],
    review_rows: list[dict[str, str]],
) -> str:
    task_by_label = {task["label"]: task for task in manifest["tasks"]}
    audit_by_id = {row["request_id"]: row for row in audited}
    review_by_identity = {
        (row["request_id"], row["condition"]): row for row in review_rows
    }
    cards: list[str] = []
    for label in EXAMPLE_LABELS:
        task = task_by_label[label]
        request_id = task["request_id"]
        audit = audit_by_id[request_id]
        source = REPO_ROOT / task["source_contact_sheet"]
        target = ASSET_DIR / f"{label}.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        cards.append(
            f"""
            <article class="example-card">
              <div class="example-head">
                <div>
                  <p class="eyebrow">{esc(task["difficulty"])} · {esc(task["structural_class"])}</p>
                  <h3>{esc(label.replace("-", " ").title())}</h3>
                </div>
                <span class="route-badge" style="background:{ROUTE_COLORS[audit["route"]]}">{esc(ROUTE_LABELS[audit["route"]])}</span>
              </div>
              <img src="assets/{esc(label)}.jpg" alt="Seven source views for {esc(label)}">
              <blockquote>{esc(find_instruction(manifest, request_id))}</blockquote>
              <div class="response-list">{response_details(manifest, request_id, review_by_identity)}</div>
            </article>
            """
        )
    return "".join(cards)


def conclusion(summary: dict[str, Any]) -> tuple[str, str]:
    raw = summary["raw_single"]["mean_blind_review_total"]
    single = summary["contract_single"]["mean_blind_review_total"]
    branch = summary["contract_branch"]["mean_blind_review_total"]
    if raw is None or single is None or branch is None:
        return "Review incomplete", "No comparative conclusion is available."
    delta_raw = branch - raw
    delta_single = branch - single
    clean_raw = summary["raw_single"]["mean_blind_review_total_clean"]
    clean_single = summary["contract_single"]["mean_blind_review_total_clean"]
    clean_branch = summary["contract_branch"]["mean_blind_review_total_clean"]
    if delta_raw > 0 and delta_single > 0:
        headline = "Routing helped the model expose intent before execution."
    elif delta_raw < 0 and delta_single < 0:
        headline = "Routing added structure but did not improve blind plan quality."
    else:
        headline = "The contract and the branching step have different effects."
    detail = (
        f"The routed condition changed the blind score by {delta_raw:+.2f}/10 versus raw "
        f"and {delta_single:+.2f}/10 versus a contract forced into one plan. "
        f"Excluding six provenance-ambiguous outputs, those differences are "
        f"{clean_branch - clean_raw:+.2f}/10 and {clean_branch - clean_single:+.2f}/10."
    )
    return headline, detail


def build() -> None:
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite report: {REPORT_DIR}")
    ASSET_DIR.mkdir(parents=True)
    audit_summary = read_json(AUDIT_DIR / "summary.json")
    audited = read_csv(AUDIT_DIR / "requests_audited.csv")
    manifest = read_json(RUN_DIR / "manifest.json")
    analysis = read_json(RUN_DIR / "analysis.json")
    review_rows = read_csv(RUN_DIR / "review_scores.csv")
    summary = analysis["condition_summary"]
    headline, conclusion_detail = conclusion(summary)
    report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Milestone 5 · Ambiguity-aware CAD editing</title>
  <style>
    :root {{ --ink:#142130; --muted:#607083; --line:#d8e0e9; --paper:#f3f6fa; --panel:#fff; --navy:#16395d; --cyan:#52c6c8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--ink); font:18px/1.55 "Segoe UI", Inter, Arial, sans-serif; }}
    main {{ width:min(1560px, calc(100% - 48px)); margin:0 auto; padding:36px 0 100px; }}
    h1 {{ margin:.15em 0; font-size:clamp(42px,5vw,76px); line-height:1.02; letter-spacing:-.045em; max-width:1100px; }}
    h2 {{ margin:0 0 18px; font-size:clamp(30px,3vw,48px); letter-spacing:-.03em; }}
    h3 {{ margin:0; font-size:28px; line-height:1.15; }}
    p {{ margin:.45em 0; }}
    .hero {{ padding:64px; border-radius:30px; background:linear-gradient(135deg,#102d4d,#1e5274); color:white; box-shadow:0 20px 60px #17334d24; }}
    .hero .lede {{ max-width:1040px; font-size:25px; color:#dbeaf3; }}
    .tag {{ display:inline-block; padding:7px 12px; border-radius:999px; background:#ffffff19; border:1px solid #ffffff38; font-size:14px; letter-spacing:.08em; text-transform:uppercase; }}
    section {{ margin-top:34px; padding:44px; background:var(--panel); border:1px solid var(--line); border-radius:26px; box-shadow:0 8px 30px #17334d0c; }}
    .section-intro {{ max-width:980px; color:var(--muted); font-size:20px; }}
    .pipeline {{ display:grid; grid-template-columns:1.1fr .25fr 1.1fr .25fr 1.35fr .25fr 1.1fr; align-items:stretch; gap:14px; margin-top:30px; min-height:300px; }}
    .node {{ display:flex; flex-direction:column; justify-content:center; padding:28px; border-radius:20px; background:#eff4f8; border:1px solid #cbd8e4; }}
    .node strong {{ font-size:26px; }} .node span {{ color:var(--muted); margin-top:10px; }}
    .node.contract {{ background:#e8f6f4; border-color:#9ed5cf; }} .node.router {{ background:#fff5df; border-color:#e8c477; }}
    .arrow {{ display:flex; align-items:center; justify-content:center; font-size:44px; color:#7690a8; }}
    .routes {{ display:grid; gap:8px; margin-top:18px; }} .route {{ padding:9px 12px; border-radius:10px; color:white; font-size:15px; font-weight:700; }}
    .audit-layout {{ display:grid; grid-template-columns:minmax(380px,.8fr) 1.4fr; gap:42px; align-items:start; }}
    .audit-bar-row {{ margin:20px 0; }} .bar-label {{ display:flex; justify-content:space-between; gap:20px; margin-bottom:8px; }}
    .bar-label span {{ color:var(--muted); }} .audit-track,.score-track {{ height:18px; background:#e7edf3; border-radius:999px; overflow:hidden; }}
    .audit-track span,.score-track span {{ display:block; height:100%; border-radius:inherit; }}
    .batch-strip {{ margin-bottom:20px; }} .batch-strip h3 {{ font-size:20px; margin-bottom:8px; }}
    .audit-grid {{ display:grid; grid-template-columns:repeat(12,minmax(48px,1fr)); gap:7px; }}
    .audit-cell {{ min-height:72px; padding:9px 5px; border-radius:11px; border-top:8px solid var(--route); background:#f2f5f8; text-align:center; }}
    .audit-cell span {{ display:block; font-size:22px; font-weight:800; }} .audit-cell small {{ display:block; color:var(--muted); font-size:10px; line-height:1.2; }}
    .condition-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:22px; margin-top:30px; }}
    .condition-card {{ padding:28px; border-radius:20px; background:#f6f8fb; border:1px solid var(--line); }}
    .condition-card.contract_branch {{ border:2px solid #d5a443; background:#fffaf0; }}
    .eyebrow {{ margin:0 0 10px; color:var(--muted); font-size:13px; font-weight:800; letter-spacing:.08em; text-transform:uppercase; }}
    .big-number {{ font-size:44px; font-weight:850; letter-spacing:-.04em; }} .score-track {{ margin:12px 0 22px; }} .score-track span {{ background:var(--cyan); }}
    dl {{ margin:0; }} dl div {{ display:flex; justify-content:space-between; gap:18px; padding:10px 0; border-top:1px solid var(--line); }} dt {{ color:var(--muted); }} dd {{ margin:0; font-weight:750; }}
    .example-grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:26px; }} .example-card {{ overflow:hidden; border:1px solid var(--line); border-radius:22px; background:#fbfcfd; }}
    .example-head {{ display:flex; align-items:start; justify-content:space-between; gap:16px; padding:26px; }} .route-badge {{ color:white; padding:8px 12px; border-radius:999px; font-size:13px; font-weight:800; white-space:nowrap; }}
    .example-card img {{ display:block; width:100%; aspect-ratio:16/9; object-fit:cover; background:#eef2f6; }}
    blockquote {{ margin:0; padding:24px 28px; border-left:7px solid #84a7c1; background:#eef4f8; font-size:18px; }}
    .response-list {{ padding:18px 26px 26px; }} .response-row {{ display:grid; grid-template-columns:1fr 1.25fr auto; align-items:center; gap:18px; padding:16px 0; border-bottom:1px solid var(--line); }}
    .response-row:last-child {{ border-bottom:0; }} .response-row strong,.response-row span {{ display:block; }} .response-row span,.response-row p {{ color:var(--muted); font-size:14px; }} .review-pill {{ padding:7px 10px; border-radius:9px; background:#e6eff6; white-space:nowrap; font-size:14px; font-weight:750; }}
    .decision {{ display:grid; grid-template-columns:1.3fr .7fr; gap:30px; align-items:center; background:#172f49; color:white; }} .decision p {{ color:#d5e2ec; font-size:22px; }}
    .decision-box {{ padding:24px; border-radius:18px; background:#ffffff12; border:1px solid #ffffff2d; }} .decision-box ol {{ margin:0; padding-left:24px; }} .decision-box li {{ margin:12px 0; }}
    .footnote {{ color:var(--muted); font-size:14px; }}
    @media (max-width:1100px) {{ .pipeline {{ grid-template-columns:1fr; }} .arrow {{ transform:rotate(90deg); min-height:50px; }} .audit-layout,.condition-grid,.example-grid,.decision {{ grid-template-columns:1fr; }} .audit-grid {{ grid-template-columns:repeat(6,1fr); }} }}
  </style>
</head>
<body><main>
  <header class="hero">
    <span class="tag">Milestone 5 · source-only · Batch B</span>
    <h1>{esc(headline)}</h1>
    <p class="lede">{esc(conclusion_detail)} The stronger finding is upstream: 19 of 48 requests do not identify one unique edit from text alone.</p>
  </header>

  <section>
    <p class="eyebrow">What the tool does</p><h2>Make hidden design choices visible before CAD execution</h2>
    <p class="section-intro">The model still proposes the edit. The harness now forces it to state what came from the request, what came from source geometry, and what remains a design choice.</p>
    <div class="pipeline">
      <div class="node"><strong>Request + 7 views</strong><span>Same visual and geometric evidence in all three conditions.</span></div><div class="arrow">→</div>
      <div class="node contract"><strong>Edit Contract</strong><span>Objective, constraints, invariants, provenance, free parameters, missing decisions.</span></div><div class="arrow">→</div>
      <div class="node router"><strong>Ambiguity router</strong><div class="routes">
        <div class="route" style="background:{ROUTE_COLORS["direct"]}">Direct → 1 plan</div>
        <div class="route" style="background:{ROUTE_COLORS["geometry_grounded"]}">Source-grounded → 1 plan</div>
        <div class="route" style="background:{ROUTE_COLORS["bounded_variants"]}">Free parameters → 2–3 variants</div>
        <div class="route" style="background:{ROUTE_COLORS["concept_branches"]}">Missing topology → 2–3 concepts</div>
      </div></div><div class="arrow">→</div>
      <div class="node"><strong>Preflight + typed hand</strong><span>Reject invalid handles or unresolved execution parameters; record selection evidence.</span></div>
    </div>
  </section>

  <section><div class="audit-layout"><div><p class="eyebrow">Frozen manual audit</p><h2>Ambiguity is not rare</h2><p class="section-intro">One pre-ground-truth audit of all 48 text requests. These labels are an experimental hypothesis, not benchmark truth.</p>{audit_bars(audit_summary["route_counts"])}</div><div>{audit_matrix(audited)}</div></div></section>

  <section><p class="eyebrow">Controlled model experiment</p><h2>Same model, same evidence, three planning contracts</h2><p class="section-intro">Thirty-six outputs from three fresh gpt-5.6-sol authors. Every task-condition pair has a different author. Thirty outputs have clean first-pass provenance; six author-02 files may have been rewritten after a mistaken local JSON check, so a sensitivity score excludes them. Scores are from condition-blinded model-assisted review and do not replace human review or official geometry metrics.</p><div class="condition-grid">{condition_cards(summary)}</div></section>

  <section><p class="eyebrow">Four concrete requests</p><h2>What changed in the model’s answer</h2><p class="section-intro">Each board shows all seven source views. The rows below it compare raw planning, contract-only planning, and routed branching.</p><div class="example-grid">{example_cards(manifest, audited, review_rows)}</div></section>

  <section class="decision"><div><p class="eyebrow">Decision</p><h2>Keep the contract; treat the ranker as unresolved.</h2><p>The contract is useful if it exposes choices without causing precise requests to branch. The present selector only knows source validity and provenance; it cannot judge whether one admissible design is functionally better.</p></div><div class="decision-box"><ol><li>Human-review the three ambiguity-sensitive Batch B cases.</li><li>Freeze the prompt and run Batch C once.</li><li>Add typed operations only for failure cases that survive that test.</li><li>Keep Batch D untouched as the final holdout.</li></ol></div></section>

  <section><h2>What this report does not prove</h2><p>It does not measure final CAD geometry, compare against requestor STEP files, or show an official benchmark-score gain. It does not prove the manual route labels are uniquely correct. It tests whether an intent-completion harness changes plan quality and ambiguity disclosure before the executor.</p><p class="footnote">Generated from <code>experiments/intent_contract/artifacts/audit_v1</code> and <code>experiments/intent_contract/artifacts/batch_b_v1</code>. Ground truth opened during generation: false.</p></section>
</main></body></html>"""
    clean_report = "\n".join(line.rstrip() for line in report.splitlines()) + "\n"
    (REPORT_DIR / "index.html").write_text(clean_report, encoding="utf-8")


if __name__ == "__main__":
    build()
