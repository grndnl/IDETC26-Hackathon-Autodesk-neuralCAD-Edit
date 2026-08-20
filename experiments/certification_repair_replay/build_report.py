"""Build the Milestone 20 technical HTML report."""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT
    / "experiments/certification_repair_replay/artifacts"
    / "milestone20_certification_repair_replay_v1"
)
REPORT = REPO_ROOT / "reports/certification-repair-regression-v1"
ASSETS = REPORT / "assets"

CATEGORY_LABELS = {
    "planner_grounding": "Planner / grounding hold",
    "predicate_hold": "Semantic predicate hold",
    "kernel_failure": "CAD kernel failure",
    "certified_completion": "Certified completion",
}
CATEGORY_CLASSES = {
    "planner_grounding": "grounding",
    "predicate_hold": "predicate",
    "kernel_failure": "kernel",
    "certified_completion": "certified",
}


def _load() -> dict[str, Any]:
    value = json.loads((ARTIFACT / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("Milestone 20 summary must be an object")
    return value


def _copy(path: str, name: str) -> str:
    source = Path(path)
    if not source.is_absolute():
        source = REPO_ROOT / source
    destination = ASSETS / name
    shutil.copy2(source, destination)
    return f"assets/{name}"


def _request_block(request: str) -> str:
    return (
        '<div class="request"><span>FULL REQUEST</span><p>'
        + html.escape(request)
        + "</p></div>"
    )


def _guard_cards(guards: list[dict[str, Any]]) -> str:
    cards: list[str] = []
    for index, guard in enumerate(guards, start=1):
        category = guard["current_terminal_category"]
        blocked = guard["blocking_obligations"]
        blocked_text = (
            "; ".join(
                f"{item['obligation_id']}: grounding={item['grounding_status']}, "
                f"hand={item['hand_status']}"
                for item in blocked
            )
            if blocked
            else "None before the reported terminal category."
        )
        missing = guard["obligations_without_semantic_path"]
        missing_text = ", ".join(missing) if missing else "None"
        cards.append(
            f"""
            <details class="guard-card {CATEGORY_CLASSES[category]}">
              <summary><b>{index:02d}. {html.escape(guard["label"])}</b><span>{html.escape(CATEGORY_LABELS[category])}</span></summary>
              <div class="guard-body">
                {_request_block(guard["instruction"])}
                <div class="facts">
                  <div><small>CURRENT TERMINAL</small><b>{html.escape(CATEGORY_LABELS[category])}</b></div>
                  <div><small>HISTORICAL STATUS</small><b>{html.escape(guard["history_status"])}</b></div>
                  <div><small>EVIDENCE MODE</small><b>{html.escape(guard["evidence_mode"])}</b></div>
                </div>
                <p><b>Why:</b> {html.escape(guard["classification_reason"])}</p>
                <p><b>Earlier blocking obligations:</b> {html.escape(blocked_text)}</p>
                <p><b>Obligations without a current semantic-predicate path:</b> {html.escape(missing_text)}</p>
                <p class="trace">Evidence: {html.escape(guard["evidence_path"])}<br>SHA-256: {html.escape(guard["evidence_sha256"])}</p>
              </div>
            </details>
            """.strip()
        )
    return "\n".join(cards)


def _matrix_rows(guards: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for guard in guards:
        category = guard["current_terminal_category"]
        rows.append(
            f"""
            <tr>
              <td>{html.escape(guard["batch"])}</td>
              <td>{html.escape(guard["label"])}</td>
              <td><span class="pill {CATEGORY_CLASSES[category]}">{html.escape(CATEGORY_LABELS[category])}</span></td>
              <td>{html.escape(guard["history_status"])}</td>
              <td>{html.escape(guard["evidence_mode"])}</td>
            </tr>
            """.strip()
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if REPORT.exists():
        if not args.replace:
            raise FileExistsError(f"Refusing to replace frozen report: {REPORT}")
        shutil.rmtree(REPORT)
    ASSETS.mkdir(parents=True)
    summary = _load()
    repair = summary["repair_control"]
    rope = summary["rope_ring_fresh_guard"]
    guards = summary["guards"]

    images = {
        "repair_source": _copy(repair["views"]["source"]["iso"], "repair-source.png"),
        "repair_first": _copy(repair["views"]["first"]["iso"], "repair-first.png"),
        "repair_second": _copy(repair["views"]["second"]["iso"], "repair-second.png"),
        "rope_source": _copy(rope["views"]["source"]["top"], "rope-source-top.png"),
        "rope_candidate": _copy(
            rope["views"]["candidate"]["top"], "rope-candidate-top.png"
        ),
    }
    shutil.copy2(ARTIFACT / "summary.json", REPORT / "evidence.json")
    counts = summary["category_counts"]
    rope_request = next(
        item["instruction"]
        for item in guards
        if item["request_id"].startswith("F332")
        and item["label"] == "Whistle rope ring"
    )
    feedback = repair["feedback"]["details"]

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 20 — Certification Repair and 16-Guard Replay</title>
<style>
:root{{--ink:#16202a;--muted:#5e6b78;--line:#cbd4dc;--panel:#f4f7f9;--blue:#2563eb;--amber:#b76d00;--red:#b42318;--green:#087a55;--purple:#7248b9}}
*{{box-sizing:border-box}} body{{margin:0;background:#e9eef2;color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif}}
main{{max-width:1480px;margin:0 auto;background:#fff;min-height:100vh;padding:56px 64px 100px}} h1{{font-size:46px;line-height:1.08;margin:0 0 14px}} h2{{font-size:30px;margin:64px 0 18px;border-top:3px solid var(--ink);padding-top:18px}} h3{{font-size:22px;margin:28px 0 12px}} p{{max-width:1050px}} .lede{{font-size:21px;color:#334252;max-width:1120px}}
.verdict{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:34px 0}} .metric{{padding:20px;border:1px solid var(--line);border-radius:12px;background:var(--panel)}} .metric strong{{display:block;font-size:38px}} .metric span{{color:var(--muted)}}
.grounding{{--accent:var(--blue)}} .predicate{{--accent:var(--purple)}} .kernel{{--accent:var(--red)}} .certified{{--accent:var(--green)}} .metric{{border-top:7px solid var(--accent)}}
.diagram{{width:100%;min-height:360px;border:1px solid var(--line);border-radius:14px;background:#fbfcfd;padding:12px}} .node{{fill:#fff;stroke:#718096;stroke-width:2}} .fail-node{{fill:#fff4e6;stroke:#b76d00;stroke-width:3}} .pass-node{{fill:#eaf8f2;stroke:#087a55;stroke-width:3}} .arrow{{stroke:#53657b;stroke-width:4;fill:none;marker-end:url(#arrow)}} .svg-title{{font:700 22px Segoe UI,Arial;fill:#16202a}} .svg-copy{{font:16px Segoe UI,Arial;fill:#435160}}
.request{{border-left:8px solid var(--blue);background:#edf4ff;padding:18px 22px;margin:22px 0}} .request span{{font-size:12px;font-weight:800;letter-spacing:.12em;color:#174ea6}} .request p{{font-size:20px;font-weight:650;margin:7px 0 0;max-width:none}}
.image-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}} .image-grid.two{{grid-template-columns:repeat(2,1fr)}} figure{{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff}} figure img{{display:block;width:100%;height:auto}} figcaption{{padding:12px 15px;background:var(--panel);font-weight:650}}
.evidence-strip{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:22px 0}} .evidence-strip div{{padding:16px;border:1px solid var(--line);border-radius:10px}} .evidence-strip small,.facts small{{display:block;color:var(--muted);font-size:11px;letter-spacing:.08em}} code,.trace{{font:13px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}}
.bar{{display:flex;height:64px;border-radius:10px;overflow:hidden;margin:20px 0 8px;color:#fff;font-weight:750}} .bar div{{display:flex;align-items:center;justify-content:center;text-align:center;padding:6px}} .bar .grounding{{background:var(--blue)}} .bar .predicate{{background:var(--purple)}} .bar .kernel{{background:var(--red)}} .bar .certified{{background:var(--green)}}
table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{padding:11px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} th{{background:#edf1f4;position:sticky;top:0}} .pill{{display:inline-block;color:#fff;background:var(--accent);padding:4px 8px;border-radius:999px;font-weight:700;white-space:nowrap}}
.guard-card{{border:1px solid var(--line);border-left:7px solid var(--accent);border-radius:9px;margin:12px 0;background:#fff}} .guard-card summary{{cursor:pointer;padding:15px 18px;display:flex;justify-content:space-between;gap:16px}} .guard-card summary span{{color:var(--accent);font-weight:750}} .guard-body{{padding:0 18px 20px}} .facts{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0}} .facts div{{background:var(--panel);padding:12px;border-radius:8px}}
.callout{{border:2px solid #8795a3;border-radius:12px;padding:20px 24px;background:#f8fafb;margin:24px 0}} .warning{{border-color:#b76d00;background:#fff8ed}} .next{{border-color:var(--green);background:#effaf6}} ul{{max-width:1100px}} li{{margin:8px 0}}
@media(max-width:900px){{main{{padding:30px 20px}} .verdict,.image-grid,.image-grid.two,.evidence-strip,.facts{{grid-template-columns:1fr}} h1{{font-size:36px}} .bar{{height:auto;flex-direction:column}} .bar div{{min-height:48px!important;width:100%!important}}}}
</style></head><body><main>
<p><b>neuralCAD-Edit harness · Milestone 20 · 2026-08-17</b></p>
<h1>One repair turn helps.<br>The dominant ceiling is still before the hand.</h1>
<p class="lede">This milestone connects semantic certification back to the planner exactly once, preserves both CAD candidates, and replays the 16 frozen regression guards as a uniform terminal-stage audit.</p>
<div class="verdict">
  <div class="metric grounding"><strong>{counts["planner_grounding"]}</strong><span>planner / grounding holds</span></div>
  <div class="metric predicate"><strong>{counts["predicate_hold"]}</strong><span>semantic predicate holds</span></div>
  <div class="metric kernel"><strong>{counts["kernel_failure"]}</strong><span>known kernel failure</span></div>
  <div class="metric certified"><strong>{counts["certified_completion"]}</strong><span>fresh certified guard</span></div>
</div>
<div class="callout warning"><b>Interpretation limit.</b> Only the two-copy control and rope-ring guard are fresh CAD executions. The other 15 rows normalize frozen traces and current catalog coverage; this is not a 16-case new model benchmark.</div>

<h2>1. What the new loop does</h2>
<svg class="diagram" viewBox="0 0 1320 360" role="img" aria-label="Bounded certification repair loop">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#53657b"/></marker></defs>
<rect x="25" y="100" width="225" height="140" rx="16" class="node"/><text x="138" y="145" text-anchor="middle" class="svg-title">ATTEMPT 1</text><text x="138" y="180" text-anchor="middle" class="svg-copy">valid STEP</text><text x="138" y="207" text-anchor="middle" class="svg-copy">one copied component</text>
<path d="M250 170 H340" class="arrow"/><rect x="340" y="75" width="285" height="190" rx="16" class="fail-node"/><text x="482" y="125" text-anchor="middle" class="svg-title">CERTIFICATION FAIL</text><text x="482" y="165" text-anchor="middle" class="svg-copy">expected count = 2</text><text x="482" y="193" text-anchor="middle" class="svg-copy">observed delta = 1</text><text x="482" y="224" text-anchor="middle" class="svg-copy">candidate hash frozen</text>
<path d="M625 170 H725" class="arrow"/><rect x="725" y="100" width="245" height="140" rx="16" class="node"/><text x="848" y="145" text-anchor="middle" class="svg-title">ONE REPAIR</text><text x="848" y="180" text-anchor="middle" class="svg-copy">same planner seam</text><text x="848" y="207" text-anchor="middle" class="svg-copy">request cannot weaken</text>
<path d="M970 170 H1060" class="arrow"/><rect x="1060" y="75" width="235" height="190" rx="16" class="pass-node"/><text x="1178" y="125" text-anchor="middle" class="svg-title">ATTEMPT 2</text><text x="1178" y="165" text-anchor="middle" class="svg-copy">two copies</text><text x="1178" y="193" text-anchor="middle" class="svg-copy">identity preserved</text><text x="1178" y="224" text-anchor="middle" class="svg-copy">CERTIFIED</text>
</svg>
{_request_block(repair["request"])}
<div class="image-grid">
  <figure><img src="{images["repair_source"]}" alt="Source component"><figcaption>Source · 1 component</figcaption></figure>
  <figure><img src="{images["repair_first"]}" alt="First candidate"><figcaption>Attempt 1 · valid CAD, only 1 copy · held</figcaption></figure>
  <figure><img src="{images["repair_second"]}" alt="Repaired candidate"><figcaption>Attempt 2 · 2 copies · certified</figcaption></figure>
</div>
<div class="evidence-strip">
  <div><small>PLANNER CALLS</small><b>{repair["planner_calls"]}</b></div>
  <div><small>FIRST PREDICATE</small><b>expected {feedback["expected"]["expected_count"]}, observed {feedback["observed"]["observed_count_delta"]}</b></div>
  <div><small>PRESERVATION</small><b>two distinct candidate hashes and STEP paths</b></div>
</div>
<p>The repair message carries the obligation ID, predicate type, expected value, observed value, and candidate hash. It does not ask the planner to reinterpret the request. A second failure becomes a controlled hold; no third certification-driven attempt is allowed.</p>

<h2>2. Sixteen guards: where the pipeline now stops</h2>
<div class="bar"><div class="grounding" style="width:68.75%">11 planner / grounding</div><div class="predicate" style="width:18.75%">3 predicate</div><div class="kernel" style="width:6.25%">1 kernel</div><div class="certified" style="width:6.25%">1 certified</div></div>
<p>The strict gate did not make eleven hands fail. Those requests still lack a stable target, a complete operation decomposition, or a bounded design choice before execution. Three more reach a plausible hand but cannot bind existing deterministic checks to every request obligation.</p>
<table><thead><tr><th>Batch</th><th>Guard</th><th>Current terminal</th><th>Historical evidence</th><th>Replay mode</th></tr></thead><tbody>{_matrix_rows(guards)}</tbody></table>

<h2>3. The one fresh certified guard</h2>
{_request_block(rope_request)}
<div class="image-grid two">
  <figure><img src="{images["rope_source"]}" alt="Whistle source top view"><figcaption>Source · no external rope ring</figcaption></figure>
  <figure><img src="{images["rope_candidate"]}" alt="Whistle candidate top view"><figcaption>Fresh candidate · attached 40/20/30 mm open ring</figcaption></figure>
</div>
<p>The current harness re-executed the previously analyst-frozen host and placement. Thirteen deterministic execution checks passed, followed by a fresh attached-feature predicate. This remains post-diagnosis mechanism evidence, not blind target-grounding evidence.</p>

<h2>4. The important regression finding</h2>
<div class="callout warning"><b>Certification cannot detect a clause the obligation ledger omitted.</b> The prior Coffee opening run certified the opening operation, but the frozen 48-request audit decomposes the human request into a second clause: approximately equal bottom/side margins. That clause is still a design-choice/reference-relation problem. A strict predicate engine downstream cannot repair an incomplete request decomposition upstream.</div>
<ul>
  <li><b>11/16:</b> improve eye, semantic target contract, reference selection, or clarification/variant routing before adding more CAD operations.</li>
  <li><b>3/16:</b> expose finish-family and topology-completeness checks as obligation-addressable predicates instead of leaving them only in global execution review.</li>
  <li><b>1/16:</b> the all-edge R0.2 request remains an OpenCascade feasibility failure after a complete exact target plan.</li>
  <li><b>1/16:</b> rope-ring certifies only with the previously diagnosed target; this does not raise blind localization accuracy.</li>
</ul>

<h2>5. All guard details</h2>
<p>Open a row to see the complete human request, the first blocking obligation, predicate-path gap, and frozen evidence hash.</p>
{_guard_cards(guards)}

<h2>6. Next build</h2>
<div class="callout next"><b>Priority: obligation completeness before broader hands.</b>
<ol>
  <li>Freeze an analyst/request-contract obligation skeleton before planning, then require the model plan to cover it rather than authoring its own completeness standard.</li>
  <li>Add guard-demanded relation predicates in order: generic reference correspondence for center/offset/spacing, then same-as/opposite/flush/tangent.</li>
  <li>Bind existing exact-finish and target-partition execution checks to obligation IDs; do not duplicate their geometry logic.</li>
  <li>Only after those gates, run a small live-model subset to measure recovery versus controlled holds.</li>
</ol></div>
<p class="trace">Ground truth opened: false · Model calls: 0 · Harness code SHA-256: {html.escape(summary["harness_code_sha256"])}</p>
</main></body></html>"""
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    print(json.dumps({"report": str(REPORT / "index.html")}, indent=2))


if __name__ == "__main__":
    main()
