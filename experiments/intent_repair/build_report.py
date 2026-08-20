#!/usr/bin/env python3
"""Build the large-format visual Batch C intent-repair report."""

from __future__ import annotations

import csv
import html
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "experiments/intent_repair/artifacts/batch_c_v1"
GATE_DIR = REPO_ROOT / "experiments/intent_repair/artifacts/execution_gate_all_edges_v1"
REPORT_DIR = REPO_ROOT / "reports/intent-repair-batch-c-v1"
ASSET_DIR = REPORT_DIR / "assets"

ROUTE_LABELS = {
    "direct": "Direct",
    "geometry_grounded": "Source-grounded",
    "bounded_variants": "Bounded variants",
    "concept_branches": "Concept branches",
}
ROUTE_COLORS = {
    "direct": "#147d70",
    "geometry_grounded": "#3274b9",
    "bounded_variants": "#c67a1f",
    "concept_branches": "#b64b63",
}
CONDITION_LABELS = {
    "raw_single": "Raw single plan",
    "routed_repair": "Contract → route → one repair",
}
EXAMPLES = (
    "wheel-slot-fillet",
    "mouse-buttons",
    "sliding-switch",
    "spur-teeth",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def esc(value: Any) -> str:
    return html.escape(str(value))


def response_at(path: str) -> dict[str, Any]:
    value = read_json(REPO_ROOT / path)
    if not isinstance(value, dict):
        raise TypeError(f"Expected response object at {path}")
    return value


def list_text(values: Any, empty: str = "None") -> str:
    if not values:
        return f'<span class="muted">{empty}</span>'
    return "".join(f"<li>{esc(value)}</li>" for value in values)


def metric_card(label: str, value: Any, detail: str, tone: str = "blue") -> str:
    return f"""
    <article class="metric {tone}">
      <p>{esc(label)}</p><strong>{esc(value)}</strong><span>{esc(detail)}</span>
    </article>"""


def pipeline() -> str:
    stages = (
        ("01", "Request + seven views", "Same evidence in both conditions"),
        ("02", "Edit contract", "Separate fixed facts from missing intent"),
        ("03", "Deterministic route", "Concept > parameter > source > direct"),
        ("04", "One or 2–3 plans", "Variant count follows the route"),
        ("05", "Validate once", "Contradiction gets one repair turn"),
        ("06", "Final planning output", "Typed CAD execution is still downstream"),
    )
    nodes = []
    for index, (number, title, detail) in enumerate(stages):
        nodes.append(
            f'<div class="pipe-node"><b>{number}</b><h3>{esc(title)}</h3>'
            f"<p>{esc(detail)}</p></div>"
        )
        if index != len(stages) - 1:
            nodes.append('<div class="pipe-arrow">→</div>')
    return "".join(nodes)


def condition_comparison(summary: dict[str, Any]) -> str:
    cards = []
    for condition in ("raw_single", "routed_repair"):
        values = summary[condition]
        score = float(values["mean_blind_review_total"])
        width = max(4.0, score * 10)
        repair_line = (
            f"{values['repairs_succeeded']}/{values['repairs_issued']} repairs succeeded"
            if condition == "routed_repair"
            else "No contract or repair"
        )
        cards.append(
            f"""
            <article class="condition-card">
              <p class="eyebrow">{esc(CONDITION_LABELS[condition])}</p>
              <div class="score-line"><strong>{score:.2f}</strong><span>/10</span></div>
              <div class="bar"><i style="width:{width:.1f}%"></i></div>
              <dl>
                <div><dt>First valid</dt><dd>{values["first_schema_valid"]}/12</dd></div>
                <div><dt>Final valid</dt><dd>{values["final_schema_valid"]}/12</dd></div>
                <div><dt>Fatal plans</dt><dd>{values["fatal_errors"]}</dd></div>
              </dl>
              <p class="condition-note">{esc(repair_line)}</p>
            </article>"""
        )
    return "".join(cards)


def repair_diagram(summary: dict[str, Any]) -> str:
    routed = summary["routed_repair"]
    first = int(routed["first_schema_valid"])
    issued = int(routed["repairs_issued"])
    succeeded = int(routed["repairs_succeeded"])
    final = int(routed["final_schema_valid"])
    return f"""
    <div class="repair-flow">
      <div><strong>12</strong><span>first routed attempts</span></div>
      <b>→</b>
      <div class="good"><strong>{first}</strong><span>already valid</span></div>
      <b>+</b>
      <div class="warn"><strong>{issued}</strong><span>structured repair prompts</span></div>
      <b>→</b>
      <div class="good"><strong>{succeeded}</strong><span>repairs succeeded</span></div>
      <b>→</b>
      <div class="final"><strong>{final}</strong><span>final valid outputs</span></div>
    </div>"""


def route_matrix(
    tasks: list[dict[str, Any]],
    validation: list[dict[str, Any]],
) -> str:
    rows = {
        row["request_id"]: row
        for row in validation
        if row["condition"] == "routed_repair"
    }
    cards = []
    for task in tasks:
        row = rows[task["request_id"]]
        audit = task["audit_route"]
        declared = row["declared_route"]
        match = bool(row["route_exact"])
        cards.append(
            f"""
            <article class="route-card {"match" if match else "miss"}">
              <div class="route-card-top"><span>{esc(task["difficulty"])}</span>
              <b style="--route:{ROUTE_COLORS[audit]}">{esc(ROUTE_LABELS[audit])}</b></div>
              <h3>{esc(task["label"].replace("-", " ").title())}</h3>
              <p>Declared: <strong>{esc(ROUTE_LABELS.get(declared, declared))}</strong></p>
              <p>{row["variant_count"]} final variant(s) · {"repaired" if row["repair_issued"] else "first pass"}</p>
              <em>{"matches frozen audit" if match else "needs human review"}</em>
            </article>"""
        )
    return "".join(cards)


def steps_from_plan(plan: dict[str, Any]) -> str:
    steps = plan.get("steps", [])
    if not steps:
        return '<p class="muted">No plan steps</p>'
    return "".join(
        f"<li><b>{esc(step.get('operation', 'unknown'))}</b> — "
        f"{esc(step.get('target_description', 'target not stated'))}</li>"
        for step in steps
    )


def raw_panel(response: dict[str, Any], score: str) -> str:
    return f"""
    <div class="answer-panel raw">
      <div class="answer-head"><span>Raw single plan</span><strong>{esc(score)}/10</strong></div>
      <h4>{esc(response.get("task_summary", "No summary"))}</h4>
      <ol>{steps_from_plan(response)}</ol>
      <div class="mini-grid"><div><b>Assumptions</b><ul>{list_text(response.get("assumptions"))}</ul></div>
      <div><b>Uncertainties</b><ul>{list_text(response.get("uncertainties"))}</ul></div></div>
    </div>"""


def routed_panel(response: dict[str, Any], score: str, repaired: bool) -> str:
    contract = response.get("contract", {})
    variants = response.get("variants", [])
    route = str(contract.get("route", "unknown"))
    variant_html = []
    for variant in variants:
        plan = variant.get("plan", {})
        variant_html.append(
            f"""<article class="variant"><h5>{esc(variant.get("variant_id", "variant"))}</h5>
            <p>{esc(plan.get("task_summary", "No summary"))}</p>
            <ul>{steps_from_plan(plan)}</ul></article>"""
        )
    return f"""
    <div class="answer-panel routed">
      <div class="answer-head"><span>Contract + route{" + repaired" if repaired else ""}</span><strong>{esc(score)}/10</strong></div>
      <div class="route-title"><i style="background:{ROUTE_COLORS.get(route, "#687582")}"></i>
      <h4>{esc(ROUTE_LABELS.get(route, route))} · {len(variants)} variant(s)</h4></div>
      <p>{esc(contract.get("objective", "No objective"))}</p>
      <div class="mini-grid"><div><b>Free parameters</b><ul>{list_text(contract.get("free_parameters"))}</ul></div>
      <div><b>Missing decisions</b><ul>{list_text(contract.get("missing_decisions"))}</ul></div></div>
      <div class="variant-grid">{"".join(variant_html)}</div>
    </div>"""


def examples(
    tasks: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    scores: list[dict[str, str]],
) -> str:
    task_by_label = {task["label"]: task for task in tasks}
    rows = {(row["request_id"], row["condition"]): row for row in validation}
    score_by_key = {
        (row["request_id"], row["condition"]): row["total"] for row in scores
    }
    sections = []
    for label in EXAMPLES:
        task = task_by_label[label]
        request_id = task["request_id"]
        raw_row = rows[(request_id, "raw_single")]
        routed_row = rows[(request_id, "routed_repair")]
        raw = response_at(raw_row["selected_response_path"])
        routed = response_at(routed_row["selected_response_path"])
        sections.append(
            f"""
            <article class="example">
              <header><div><p class="eyebrow">{esc(task["difficulty"])} · {esc(task["structural_class"])}</p>
              <h3>{esc(label.replace("-", " ").title())}</h3></div>
              <span class="audit-pill" style="--route:{ROUTE_COLORS[task["audit_route"]]}">{esc(ROUTE_LABELS[task["audit_route"]])}</span></header>
              <img src="assets/{esc(label)}.jpg" alt="Seven source views for {esc(label)}">
              <div class="instruction"><b>Request</b><p>{esc(task["instruction"])}</p></div>
              <div class="answers">
                {raw_panel(raw, score_by_key[(request_id, "raw_single")])}
                {routed_panel(routed, score_by_key[(request_id, "routed_repair")], bool(routed_row["repair_issued"]))}
              </div>
            </article>"""
        )
    return "".join(sections)


def build() -> None:
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite report: {REPORT_DIR}")
    ASSET_DIR.mkdir(parents=True)
    manifest = read_json(RUN_DIR / "manifest.json")
    analysis = read_json(RUN_DIR / "analysis.json")
    replay = read_json(RUN_DIR / "batch_b_replay.json")
    gate = read_json(GATE_DIR / "manifest.json")
    diagnostics = read_json(GATE_DIR / "diagnostics.json")
    validation = analysis["validation_rows"]
    scores = read_csv(RUN_DIR / "review_scores.csv")
    tasks = manifest["tasks"]
    prompts = {
        item["request_id"]: read_json(REPO_ROOT / item["prompt_path"])
        for item in manifest["items"]
        if item["condition"] == "raw_single"
    }
    for task in tasks:
        task["instruction"] = prompts[task["request_id"]]["instruction"]
    for label in EXAMPLES:
        task = next(task for task in tasks if task["label"] == label)
        shutil.copy2(
            REPO_ROOT / task["source_contact_sheet"],
            ASSET_DIR / f"{label}.jpg",
        )
    shutil.copy2(
        REPO_ROOT / gate["source_contact_sheet"],
        ASSET_DIR / "all-edge-source.png",
    )
    shutil.copy2(
        GATE_DIR / "contact_sheets/failed-edges.png",
        ASSET_DIR / "all-edge-failures.png",
    )

    summary = analysis["condition_summary"]
    routed = summary["routed_repair"]
    raw = summary["raw_single"]
    delta = round(
        float(routed["mean_blind_review_total"])
        - float(raw["mean_blind_review_total"]),
        3,
    )
    route_matches = int(routed["route_exact"])
    branch_correct = int(routed["branch_decision_correct"])
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Batch C · Intent Repair</title>
<style>
  :root{{--ink:#14212b;--muted:#60707d;--line:#d8e0e6;--paper:#f5f8fa;--white:#fff;--blue:#246aa5;--green:#147d70;--amber:#c67a1f;--rose:#b64b63;}}
  *{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
  main{{max-width:1600px;margin:auto;padding:0 42px 100px}} section{{margin:34px 0;background:var(--white);border:1px solid var(--line);border-radius:26px;padding:46px;box-shadow:0 12px 40px rgba(25,43,58,.05)}}
  .hero{{margin-top:28px;padding:64px;background:linear-gradient(125deg,#102b3a,#194c67 58%,#247e78);color:white;overflow:hidden;position:relative}}
  .hero:after{{content:"";position:absolute;width:460px;height:460px;border:80px solid rgba(255,255,255,.07);border-radius:50%;right:-130px;top:-170px}}
  h1{{font-size:clamp(48px,6vw,92px);line-height:.98;max-width:1100px;margin:12px 0 28px;letter-spacing:-.055em}} h2{{font-size:42px;line-height:1.08;margin:5px 0 20px;letter-spacing:-.035em}} h3{{font-size:25px;line-height:1.2;margin:5px 0}} h4{{font-size:20px;margin:12px 0}} h5{{font-size:17px;margin:0 0 6px}}
  .eyebrow{{font-size:13px;letter-spacing:.15em;text-transform:uppercase;font-weight:800;color:#4f7b96;margin:0 0 12px}} .hero .eyebrow{{color:#a8e4dc}} .hero>p:not(.eyebrow){{font-size:23px;max-width:980px;color:#d9ebf0}}
  .metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin-top:44px;position:relative;z-index:1}} .metric{{padding:22px;border-radius:18px;background:rgba(255,255,255,.11);border:1px solid rgba(255,255,255,.18)}} .metric p,.metric span{{display:block;margin:0;color:#d5e6eb}} .metric strong{{display:block;font-size:42px;line-height:1.1;margin:7px 0}}
  .section-intro{{font-size:21px;color:var(--muted);max-width:1050px}}
  .pipeline{{display:grid;grid-template-columns:1fr 55px 1fr 55px 1fr 55px 1fr 55px 1fr 55px 1fr;align-items:stretch;margin-top:34px}} .pipe-node{{padding:28px 22px;border:1px solid var(--line);border-radius:18px;background:#f8fafb;min-height:190px}} .pipe-node b{{color:var(--blue);font-size:14px}} .pipe-node h3{{font-size:20px;margin-top:22px}} .pipe-node p{{font-size:15px;color:var(--muted)}} .pipe-arrow{{display:grid;place-items:center;font-size:34px;color:#8ba1af}}
  .condition-grid{{display:grid;grid-template-columns:1fr 1fr;gap:26px;margin-top:30px}} .condition-card{{border:1px solid var(--line);border-radius:22px;padding:30px}} .score-line strong{{font-size:62px;line-height:1}} .score-line span{{font-size:24px;color:var(--muted)}} .bar{{height:16px;background:#e8edf1;border-radius:99px;overflow:hidden;margin:18px 0 25px}} .bar i{{display:block;height:100%;background:linear-gradient(90deg,var(--blue),var(--green));border-radius:inherit}} dl{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}} dl div{{background:#f2f6f8;border-radius:12px;padding:13px}} dt{{font-size:13px;color:var(--muted)}} dd{{font-weight:800;font-size:21px;margin:2px 0}} .condition-note{{font-weight:700;color:#3e5767}}
  .repair-flow{{display:grid;grid-template-columns:1fr 40px 1fr 40px 1fr 40px 1fr 40px 1fr;align-items:center;margin-top:35px}} .repair-flow>div{{min-height:150px;border-radius:18px;border:2px solid var(--line);display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:16px}} .repair-flow>div strong{{font-size:48px}} .repair-flow>div span{{color:var(--muted)}} .repair-flow>b{{text-align:center;font-size:28px;color:#8aa0ad}} .repair-flow .good{{border-color:#72b9ad;background:#f0faf7}} .repair-flow .warn{{border-color:#e5bd7f;background:#fff8eb}} .repair-flow .final{{border-color:#5f9cca;background:#eef7fd}}
  .transfer{{display:grid;grid-template-columns:1fr 90px 1fr;align-items:center;gap:20px;margin-top:30px;padding:26px;border-radius:18px;background:#132c3b;color:white}} .transfer>div{{display:flex;gap:18px;align-items:center}} .transfer strong{{font-size:44px}} .transfer span{{color:#d0e2e9}} .transfer>b{{font-size:32px;text-align:center;color:#8fd7ce}}
  .route-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:30px}} .route-card{{border:1px solid var(--line);border-radius:18px;padding:22px;background:#fafcfd}} .route-card.miss{{border-color:#d997a6;background:#fff5f7}} .route-card-top{{display:flex;justify-content:space-between;align-items:center;gap:10px}} .route-card-top span{{text-transform:uppercase;font-size:12px;font-weight:800;color:var(--muted)}} .route-card-top b{{border-left:5px solid var(--route);padding-left:9px;font-size:13px}} .route-card p{{font-size:14px;margin:8px 0;color:#4f626e}} .route-card em{{font-style:normal;font-size:13px;font-weight:800;color:var(--green)}} .route-card.miss em{{color:var(--rose)}}
  .example{{border:1px solid var(--line);border-radius:24px;overflow:hidden;margin:34px 0;background:white}} .example header{{display:flex;justify-content:space-between;align-items:start;padding:30px 34px}} .example>img{{display:block;width:100%;background:#e8eef2}} .audit-pill{{border-left:7px solid var(--route);padding:10px 15px;background:#f2f6f8;border-radius:10px;font-weight:800}} .instruction{{padding:26px 34px;background:#edf4f7;display:grid;grid-template-columns:110px 1fr;gap:20px}} .instruction p{{font-size:20px;margin:0}} .answers{{display:grid;grid-template-columns:1fr 1fr;gap:0}} .answer-panel{{padding:34px;min-width:0}} .answer-panel.raw{{border-right:1px solid var(--line)}} .answer-panel.routed{{background:#f5faf9}} .answer-head{{display:flex;justify-content:space-between;text-transform:uppercase;font-size:13px;letter-spacing:.08em;font-weight:800;color:var(--muted)}} .answer-head strong{{font-size:18px;color:var(--ink)}} .answer-panel ol{{padding-left:22px}} .answer-panel li{{margin:8px 0}} .mini-grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} .mini-grid>div{{background:white;border:1px solid var(--line);border-radius:13px;padding:15px;overflow-wrap:anywhere}} .mini-grid ul{{padding-left:18px;margin:7px 0}} .muted{{color:var(--muted)}} .route-title{{display:flex;align-items:center;gap:10px}} .route-title i{{width:16px;height:32px;border-radius:5px}} .variant-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:18px}} .variant{{border:1px solid #cbded9;border-radius:14px;padding:16px;background:white}} .variant p,.variant li{{font-size:14px}} .variant ul{{padding-left:18px}}
  .execution-flow{{display:grid;grid-template-columns:1fr 60px 1fr 60px 1fr;align-items:stretch;margin:30px 0}} .execution-flow>div{{border:1px solid var(--line);border-radius:18px;padding:24px;background:#f8fafb}} .execution-flow>div.fail{{border-color:#d8919e;background:#fff4f6}} .execution-flow>b{{display:grid;place-items:center;font-size:32px;color:#8aa0ad}} .execution-flow strong{{display:block;font-size:34px;margin-bottom:8px}} .diagnostic-board{{margin:28px 0;border:1px solid var(--line);border-radius:20px;overflow:hidden}} .diagnostic-board img{{display:block;width:100%}} .diagnostic-board figcaption{{padding:18px 24px;color:var(--muted);font-size:15px}}
  .limits{{display:grid;grid-template-columns:1fr 1fr;gap:26px}} .limit-box{{padding:28px;border-radius:18px;background:#f1f6f8}} .limit-box.warn{{background:#fff4e5}} .limit-box ul{{padding-left:22px}}
  footer{{color:var(--muted);font-size:14px;padding:10px 12px}}
  @media(max-width:1200px){{.metrics,.route-grid{{grid-template-columns:repeat(2,1fr)}} .pipeline{{grid-template-columns:1fr}} .pipe-arrow{{min-height:50px;transform:rotate(90deg)}} .repair-flow{{grid-template-columns:1fr}} .repair-flow>b{{padding:8px;transform:rotate(90deg)}} .answers,.condition-grid,.limits{{grid-template-columns:1fr}} .answer-panel.raw{{border-right:0;border-bottom:1px solid var(--line)}}}}
  @media(max-width:700px){{main{{padding:0 14px 60px}} section{{padding:26px 20px}} .hero{{padding:42px 24px}} .metrics,.route-grid{{grid-template-columns:1fr}} .instruction{{grid-template-columns:1fr}} .mini-grid{{grid-template-columns:1fr}}}}
</style></head><body><main>
  <section class="hero"><p class="eyebrow">Milestone 5.1 · Frozen Batch C confirmation</p>
    <h1>The contract transferred. The hand still broke.</h1>
    <p>The routed condition tested one fixed rule: expose missing intent before selecting an executable interpretation, and allow only one repair when route and variant count contradict each other.</p>
    <div class="metrics">
      {metric_card("Blinded planning delta", f"{delta:+.2f}", "points out of 10")}
      {metric_card("Final routed validity", f"{routed['final_schema_valid']}/12", "after at most one repair")}
      {metric_card("Audit route matches", f"{route_matches}/12", "manual labels, not truth")}
      {metric_card("Branch decisions", f"{branch_correct}/12", "one plan versus alternatives")}
    </div>
  </section>

  <section><p class="eyebrow">What “contract → routed variants” does</p><h2>One visible decision chain</h2>
    <p class="section-intro">The model still interprets the edit. The harness makes the interpretation explicit, rejects internal contradictions, and preserves both attempts.</p>
    <div class="pipeline">{pipeline()}</div>
  </section>

  <section><p class="eyebrow">Confirmation result</p><h2>Same requests and views; different planning discipline</h2>
    <div class="condition-grid">{condition_comparison(summary)}</div>
  </section>

  <section><p class="eyebrow">Repair behavior</p><h2>The harness gets one chance to correct structure</h2>
    <p class="section-intro">A repair changes neither the request nor the source evidence. It returns the original response plus machine-readable route and variant-count failures.</p>
    {repair_diagram(summary)}
    <div class="transfer"><div><strong>{replay["new_checker_contradictions"]}/12</strong><span>Batch B routed responses retrospectively contain a route or count contradiction</span></div><b>→</b><div><strong>{12 - routed["first_schema_valid"]}/12</strong><span>Batch C routed first attempts contain a contradiction after the frozen prompt change</span></div></div>
  </section>

  <section><p class="eyebrow">All twelve requests</p><h2>Where the route agreed with the frozen audit</h2>
    <p class="section-intro">The audit is a pre-generation hypothesis. Red cards are review targets, not automatic model failures.</p>
    <div class="route-grid">{route_matrix(tasks, validation)}</div>
  </section>

  <section><p class="eyebrow">Four large visual examples</p><h2>Read the CAD views before judging the plan</h2>
    <p class="section-intro">Each source board contains all seven supplied views. The two planning outputs are shown beside one another below it.</p>
    {examples(tasks, validation, scores)}
  </section>

  <section><p class="eyebrow">Typed execution gate</p><h2>The plan was right; the hand still failed</h2>
    <p class="section-intro">The most explicit request—“Add rounds to all edges, R=0.2 mm”—compiled deterministically to every one of the 36 source-edge handles. No semantic target decision remained.</p>
    <div class="execution-flow"><div><strong>36 edges</strong><span>exact source-scoped target set</span></div><b>→</b><div><strong>R=0.2 mm</strong><span>explicit parameter; no policy default</span></div><b>→</b><div class="fail"><strong>Execution failed</strong><span>{esc(gate["error"])}</span></div></div>
    <figure class="diagnostic-board"><img src="assets/all-edge-source.png" alt="Seven source views of the all-edge fillet task"><figcaption>The complete source part before execution.</figcaption></figure>
    <figure class="diagnostic-board"><img src="assets/all-edge-failures.png" alt="Eight marked source edges that reject the requested radius"><figcaption>The eight short linear edges that reject 0.2 mm even when filleted individually. The other {diagnostics["individual_passed"]} edges pass individually.</figcaption></figure>
    <div class="limits"><div class="limit-box"><h3>Kernel evidence</h3><ul><li>All 36 edges fail together at 0.2 mm and 0.1 mm.</li><li>All 36 succeed together at 0.05 mm.</li><li>{diagnostics["individual_failed"]} edges fail individually at the requested 0.2 mm.</li></ul></div><div class="limit-box warn"><h3>Harness decision</h3><ul><li>Do not silently substitute 0.05 mm for an explicit 0.2 mm.</li><li>Record the failure and every kernel attempt.</li><li>Next test a topology-aware fillet strategy or surface reconstruction.</li></ul></div></div>
  </section>

  <section><p class="eyebrow">Interpretation</p><h2>Planning improved; one direct edit exposed the next bottleneck</h2>
    <div class="limits"><div class="limit-box"><h3>What this validates</h3><ul><li>Route precedence can be enforced deterministically.</li><li>First attempts and repairs remain separate artifacts.</li><li>Branching behavior transfers from Batch B to a frozen Batch C.</li><li>Condition-blinded review can compare plan usefulness.</li></ul></div>
    <div class="limit-box warn"><h3>What remains open</h3><ul><li>No candidate was compared with requestor geometry.</li><li>Handle-free plans are not yet typed CAD programs.</li><li>The source-only ranker cannot choose the mechanically best concept.</li><li>Human review of audit disagreements remains necessary.</li></ul></div></div>
    <p class="section-intro"><b>Next editing experiment:</b> compile the direct and geometry-grounded plans into typed operations, execute the subset supported by the current kernel, and report unsupported-plan rate separately from geometry quality.</p>
  </section>
  <footer>No ground truth or reference edit was opened during generation or review. This report measures planning behavior, not geometry or the official competition metric.</footer>
</main></body></html>"""
    clean_report = "\n".join(line.rstrip() for line in report.splitlines()) + "\n"
    (REPORT_DIR / "index.html").write_text(clean_report, encoding="utf-8")


if __name__ == "__main__":
    build()
