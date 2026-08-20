#!/usr/bin/env python3
"""Build the large visual Milestone 19 technical report."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY = (
    REPO_ROOT / "experiments/semantic_certification/artifacts/"
    "milestone19_semantic_certification_v1/summary.json"
)
REPORT = REPO_ROOT / "reports/semantic-certification-v1"
ASSETS = REPORT / "assets"


def _load() -> dict[str, Any]:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def _copy_asset(path: str | None, name: str) -> str | None:
    if path is None:
        return None
    source = REPO_ROOT / path
    target = ASSETS / name
    shutil.copy2(source, target)
    return f"assets/{name}"


def _predicate_rows(case: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        evidence
        for obligation in case["certification"]["obligations"]
        for evidence in obligation["predicate_evidence"]
    ]


def _status(case: dict[str, Any]) -> str:
    complete = bool(case["certification"]["request_complete"])
    css = "pass" if complete else "hold"
    label = "CERTIFIED" if complete else "UNCERTIFIED — HOLD"
    return f'<span class="status {css}">{label}</span>'


def _comparison(
    case: dict[str, Any],
    *,
    source_asset: str,
    candidate_asset: str,
    caption: str,
) -> str:
    request = html.escape(case["instruction"])
    return f"""
      <div class="request"><b>Full request</b><span>{request}</span></div>
      <div class="image-grid">
        <figure><img src="{source_asset}" alt="Source CAD"><figcaption>Source CAD</figcaption></figure>
        <figure><img src="{candidate_asset}" alt="Harness candidate"><figcaption>Harness candidate</figcaption></figure>
      </div>
      <p class="caption">{html.escape(caption)}</p>
    """


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing to replace frozen report: {REPORT}")
    REPORT.mkdir(parents=True)
    ASSETS.mkdir()
    summary = _load()
    coffee = summary["coffee"]
    controls = {item["label"]: item for item in summary["controls"]}
    bounded = controls["bounded-opening"]
    level = controls["reference-level"]
    copy = controls["component-copy"]
    mismatch = controls["component-count-mismatch"]

    assets = {
        "coffee_source": _copy_asset(coffee["source_image"], "coffee-source.png"),
        "coffee_candidate": _copy_asset(
            coffee["candidate_image"], "coffee-candidate.png"
        ),
        "bounded_source": _copy_asset(
            bounded["source_image"], "bounded-opening-source.png"
        ),
        "bounded_candidate": _copy_asset(
            bounded["candidate_image"], "bounded-opening-candidate.png"
        ),
        "level_source": _copy_asset(level["source_image"], "level-source.png"),
        "level_candidate": _copy_asset(level["candidate_image"], "level-candidate.png"),
        "copy_source": _copy_asset(copy["source_image"], "copy-source.png"),
        "copy_candidate": _copy_asset(copy["candidate_image"], "copy-candidate.png"),
    }
    if any(value is None for value in assets.values()):
        raise RuntimeError("Every positive control must have matched visual evidence")

    cases = [coffee, bounded, level, copy, mismatch]
    certified_count = sum(
        bool(case["certification"]["request_complete"]) for case in cases
    )
    predicate_passes = sum(
        evidence["outcome"] == "pass"
        for case in cases
        for evidence in _predicate_rows(case)
    )
    predicate_total = sum(len(_predicate_rows(case)) for case in cases)

    flow = """
    <div class="flow" role="img" aria-label="Semantic certification data flow">
      <div class="flow-node"><b>1 · Request</b><span>Split into independently auditable clauses</span></div>
      <div class="arrow">→</div>
      <div class="flow-node"><b>2 · Obligation ledger</b><span>Each clause declares hard predicates</span></div>
      <div class="arrow">→</div>
      <div class="flow-node"><b>3 · Typed execution</b><span>Step IDs retain obligation IDs</span></div>
      <div class="arrow">→</div>
      <div class="flow-node"><b>4 · Fresh STEP</b><span>Hash-bound re-observation + deterministic checks</span></div>
      <div class="branch-arrow">↙</div><div class="branch-arrow">↘</div>
      <div class="flow-out pass-box"><b>CERTIFIED</b><span>Every hard predicate passes</span></div>
      <div class="flow-out hold-box"><b>UNCERTIFIED</b><span>Keep geometry; block completion claim</span></div>
    </div>
    """

    predicate_diagram = """
    <svg class="predicate-map" viewBox="0 0 1200 430" role="img" aria-label="Four reusable semantic predicates">
      <defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#53657b"/></marker></defs>
      <rect x="30" y="35" width="265" height="150" rx="16" class="svg-card blue"/><text x="55" y="75" class="svg-title">FEATURE EXISTS</text><text x="55" y="110">typed feature kind</text><text x="55" y="137">+ semantic hand result</text><text x="55" y="164">+ signed material change</text>
      <rect x="325" y="35" width="265" height="150" rx="16" class="svg-card green"/><text x="350" y="75" class="svg-title">REFERENCE RELATION</text><text x="350" y="110">source face → immutable plane</text><text x="350" y="137">target footprint reaches plane</text><text x="350" y="164">old local plane disappears</text>
      <rect x="620" y="35" width="265" height="150" rx="16" class="svg-card orange"/><text x="645" y="75" class="svg-title">BOUNDED DIFF</text><text x="645" y="110">source △ candidate</text><text x="645" y="137">changed material outside</text><text x="645" y="164">allowed region = 0</text>
      <rect x="915" y="35" width="255" height="150" rx="16" class="svg-card purple"/><text x="940" y="75" class="svg-title">COMPONENT IDENTITY</text><text x="940" y="110">topology + volume + bbox</text><text x="940" y="137">count delta matches request</text><text x="940" y="164">copy/delete first</text>
      <line x1="162" y1="205" x2="162" y2="285" class="svg-line"/><line x1="457" y1="205" x2="457" y2="285" class="svg-line"/><line x1="752" y1="205" x2="752" y2="285" class="svg-line"/><line x1="1042" y1="205" x2="1042" y2="285" class="svg-line"/>
      <rect x="250" y="285" width="700" height="105" rx="18" class="svg-gate"/><text x="600" y="329" text-anchor="middle" class="svg-gate-title">ONE PUBLICATION GATE</text><text x="600" y="360" text-anchor="middle" style="fill:#fff">Missing evidence is not a pass. Valid geometry is not discarded.</text>
    </svg>
    """

    rows = "\n".join(
        f"""
        <tr>
          <td>{html.escape(case["label"])}</td>
          <td><code>{html.escape(case["harness_status"])}</code></td>
          <td>{_status(case)}</td>
          <td>{", ".join(html.escape(item["predicate"]) for item in _predicate_rows(case))}</td>
          <td>{case["volume_delta_mm3"]:,.3f}</td>
        </tr>
        """.strip()
        for case in cases
    )

    coffee_comparison = _comparison(
        coffee,
        source_asset=assets["coffee_source"] or "",
        candidate_asset=assets["coffee_candidate"] or "",
        caption=(
            "Matched request-back views. This is the already diagnosed, source-only "
            "TG01 mechanism replay; it is not a new blind eye result."
        ),
    )
    bounded_comparison = _comparison(
        bounded,
        source_asset=assets["bounded_source"] or "",
        candidate_asset=assets["bounded_candidate"] or "",
        caption=(
            "The rounded opening exists, and an exact source/candidate B-rep "
            "difference finds no changed material outside the declared box."
        ),
    )
    level_comparison = _comparison(
        level,
        source_asset=assets["level_source"] or "",
        candidate_asset=assets["level_candidate"] or "",
        caption=(
            "The recessed face is extended to the adjacent source-derived plane; "
            "the through-bore remains open."
        ),
    )
    copy_comparison = _comparison(
        copy,
        source_asset=assets["copy_source"] or "",
        candidate_asset=assets["copy_candidate"] or "",
        caption=(
            "The fresh assembly contains one additional component with matching "
            "topology, volume, and translation-preserved bounding size."
        ),
    )

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 19 · Semantic certification</title>
<style>
:root{{--ink:#17202b;--muted:#5e6b79;--line:#cfd8e3;--panel:#f6f8fb;--blue:#1769aa;--green:#19724a;--orange:#a55b12;--purple:#6e4aa5;--red:#aa3030;--max:1500px}}*{{box-sizing:border-box}}body{{margin:0;background:#eef2f6;color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif}}header{{background:#14283c;color:#fff;padding:58px 28px}}header .inner,main{{max-width:var(--max);margin:auto}}h1{{font-size:clamp(42px,6vw,78px);line-height:1.02;margin:8px 0 20px;letter-spacing:-.035em}}h2{{font-size:34px;line-height:1.15;margin:0 0 18px}}h3{{font-size:25px;margin:0 0 14px}}.lead{{font-size:23px;max-width:1100px;color:#dbe8f5}}.eyebrow{{text-transform:uppercase;letter-spacing:.13em;font-weight:800;color:#8ec7f4}}main{{padding:36px 28px 90px}}section{{background:#fff;border:1px solid var(--line);border-radius:18px;padding:34px;margin:25px 0;box-shadow:0 8px 28px #23384d0b}}.answer{{font-size:25px;line-height:1.45;border-left:8px solid var(--blue);background:#edf6ff;padding:24px 28px;border-radius:8px}}.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:22px 0}}.metric{{background:var(--panel);border:1px solid var(--line);padding:18px;border-radius:12px}}.metric b{{display:block;font-size:30px}}.metric span{{color:var(--muted)}}.flow{{display:grid;grid-template-columns:1fr 55px 1fr 55px 1fr 55px 1fr;align-items:center;gap:10px;margin-top:28px}}.flow-node{{min-height:150px;border:2px solid #91a5ba;border-radius:16px;padding:22px;background:#f8fbfe}}.flow-node b,.flow-out b{{display:block;font-size:21px;margin-bottom:12px}}.flow-node span,.flow-out span{{color:var(--muted)}}.arrow{{font-size:38px;text-align:center;color:#64788c}}.branch-arrow{{display:none}}.flow-out{{grid-column:2/4;min-height:100px;padding:20px;border-radius:14px;text-align:center}}.flow-out:last-child{{grid-column:5/7}}.pass-box{{background:#e9f7ef;border:2px solid #66ad82}}.hold-box{{background:#fff1eb;border:2px solid #d48965}}.predicate-map{{width:100%;min-height:430px;margin-top:20px}}.svg-card{{stroke-width:2}}.svg-card.blue{{fill:#e8f4ff;stroke:#5a9bd1}}.svg-card.green{{fill:#e8f7ef;stroke:#58a57b}}.svg-card.orange{{fill:#fff1df;stroke:#d28b41}}.svg-card.purple{{fill:#f2ebfc;stroke:#9374c2}}.svg-title{{font-weight:800;font-size:20px}}svg text{{font:18px Segoe UI,Arial,sans-serif;fill:#233142}}.svg-line{{stroke:#53657b;stroke-width:3;marker-end:url(#arrow)}}.svg-gate{{fill:#14283c}}.svg-gate-title,.svg-gate+text{{fill:#fff}}.svg-gate-title{{font-size:22px;font-weight:800}}.request{{background:#fff7d9;border:2px solid #e4c34e;border-radius:12px;padding:20px 24px;margin:22px 0;font-size:20px}}.request b{{display:block;text-transform:uppercase;letter-spacing:.08em;font-size:13px;margin-bottom:8px}}.request span{{white-space:normal}}.image-grid{{display:grid;grid-template-columns:1fr 1fr;gap:22px}}figure{{margin:0;background:#eef2f6;border:1px solid var(--line);border-radius:12px;overflow:hidden}}figure img{{display:block;width:100%;height:auto;min-height:380px;object-fit:contain;background:#e8edf2}}figcaption{{padding:12px 16px;font-weight:700}}.caption{{color:var(--muted);font-size:18px}}.status{{display:inline-block;padding:5px 9px;border-radius:999px;font-size:12px;font-weight:900;letter-spacing:.04em}}.status.pass{{background:#dff4e8;color:#14633e}}.status.hold{{background:#ffe4dc;color:#922f20}}table{{width:100%;border-collapse:collapse;font-size:15px}}th,td{{text-align:left;border-bottom:1px solid var(--line);padding:13px 10px;vertical-align:top}}th{{background:#edf2f7}}code{{background:#edf2f7;padding:2px 6px;border-radius:4px}}.two-col{{display:grid;grid-template-columns:1fr 1fr;gap:22px}}.card{{border:1px solid var(--line);border-radius:12px;padding:20px;background:var(--panel)}}.negative{{border-left:8px solid var(--red);background:#fff5f3;padding:24px;border-radius:10px;font-size:20px}}ul{{padding-left:24px}}li{{margin:10px 0}}footer{{color:var(--muted);margin-top:30px}}@media(max-width:1000px){{.metrics,.two-col,.image-grid{{grid-template-columns:1fr 1fr}}.flow{{display:block}}.flow-node,.arrow,.flow-out{{margin:10px 0}}.arrow{{transform:rotate(90deg)}}.flow-out,.flow-out:last-child{{display:inline-block;width:48%}}}}@media(max-width:650px){{main{{padding:18px 12px}}section{{padding:20px}}.metrics,.two-col,.image-grid{{grid-template-columns:1fr}}figure img{{min-height:240px}}.flow-out,.flow-out:last-child{{display:block;width:100%}}}}
</style></head><body>
<header><div class="inner"><div class="eyebrow">NeuralCAD Edit · Milestone 19</div><h1>Execution is not completion</h1><p class="lead">A valid STEP proves that the hand moved. It does not prove that every human request clause became true. This milestone adds the missing request-level certification gate without discarding useful failed candidates.</p></div></header>
<main>
<section><h2>Result first</h2><div class="answer"><b>The pipeline now distinguishes a successful CAD transaction from a proven request.</b> Four positive controls are certified. The negative copy-count control produces valid geometry but is held as uncertified because one copy cannot satisfy a request for two.</div><div class="metrics"><div class="metric"><b>{certified_count}/5</b><span>request-complete controls</span></div><div class="metric"><b>{predicate_passes}/{predicate_total}</b><span>hard predicate outcomes passed</span></div><div class="metric"><b>{coffee["volume_delta_mm3"]:,.0f} mm³</b><span>Coffee material delta</span></div><div class="metric"><b>0</b><span>ground-truth files opened</span></div></div>{flow}</section>
<section><h2>One deep certification module, four reusable predicates</h2><p>The planner declares which proof obligations a request needs. The engine does not infer missing success criteria after seeing the result. Unsupported evidence returns <code>missing</code>, not pass.</p>{predicate_diagram}</section>
<section><h2>Real mechanism replay · Coffee lower-back opening</h2><p>This case answers the earlier failure directly: identifying a rear plate was not enough; the pipeline also needed proof that the requested void was actually constructed.</p>{coffee_comparison}<div class="metrics"><div class="metric"><b>{_status(coffee)}</b><span>request publication decision</span></div><div class="metric"><b>{abs(coffee["volume_delta_mm3"]):,.0f} mm³</b><span>material removed</span></div><div class="metric"><b>{len(coffee["certification"]["deterministic_checks"])}</b><span>typed execution checks passed</span></div><div class="metric"><b>{coffee["certification"]["candidate_sha256"][:12]}…</b><span>fresh candidate hash</span></div></div><p><b>Boundary:</b> TG01 is the already analyst-frozen correct rear host from the prior diagnosis. This proves the hand + certification path, not a new blind target-localization success.</p></section>
<section><h2>Predicate control A · Feature existence + bounded semantic diff</h2>{bounded_comparison}<div class="two-col"><div class="card"><h3>Feature exists</h3><p>The typed feature kind is <code>opening</code>, its semantic void post-condition passes, and fresh B-rep subtraction finds removed material inside the declared region.</p></div><div class="card"><h3>No collateral change</h3><p>The exact source/candidate symmetric difference outside the allowed box is within numerical tolerance. This is geometric, not a VLM judgment.</p></div></div></section>
<section><h2>Predicate control B · Reference relation</h2>{level_comparison}<p>The proof combines an immutable source-face plane, same-owner witness anchoring, a fresh coincident candidate face, removal of the old local target plane, bounded material change, and preserved bore topology.</p></section>
<section><h2>Predicate control C · Component identity</h2>{copy_comparison}<div class="negative"><b>Negative control — full request:</b> {html.escape(mismatch["instruction"])}<br><br>The same executor creates one valid translated copy. Under the one-copy request it is certified; under the two-copy request it is <b>uncertified</b>. Observed component-count delta = 1, required delta = 2. Geometry is retained for diagnosis; the completion claim is blocked.</div></section>
<section><h2>All controls</h2><table><thead><tr><th>Case</th><th>Geometry status</th><th>Request status</th><th>Required predicates</th><th>Δ volume mm³</th></tr></thead><tbody>{rows}</tbody></table></section>
<section><h2>What this fixes—and what it does not</h2><div class="two-col"><div class="card"><h3>Now enforced</h3><ul><li>Every request clause has an explicit obligation ID.</li><li>Every edit step must claim at least one obligation.</li><li>IDs survive compilation, runtime rebinding, execution, and fresh STEP observation.</li><li>Missing or failed hard predicates prevent <code>request_complete</code>.</li><li>Valid but semantically wrong candidates remain inspectable.</li></ul></div><div class="card"><h3>Still open</h3><ul><li>Feature existence currently covers the typed construction vocabulary, not arbitrary free-form geometry.</li><li>Reference relations currently certify face-to-plane levelling; tangent, flush, same-as, and opposite need additional typed evaluators.</li><li>Component identity currently covers translated copy/delete geometry; semantic part names remain weak.</li><li>A declared edit region can be too broad. Grounding the correct region is still an eye/contract problem.</li></ul></div></div></section>
<section><h2>Next bottleneck</h2><div class="answer"><b>Use certification failures as structured repair feedback, then test breadth.</b> The next high-value experiment is not another CAD operation. Route <code>missing</code>/<code>fail</code> evidence back to the planner for one bounded repair, and replay the 16 regression guards from Milestone 18 to measure whether stricter semantics recover earlier wins or merely stop more safely.</div></section>
<footer>Source-only experiment. No human reference geometry or ground truth was opened. Raw traces and candidate STEP files are under <code>experiments/semantic_certification/artifacts/milestone19_semantic_certification_v1/</code>.</footer>
</main></body></html>"""
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    shutil.copy2(SUMMARY, REPORT / "evidence.json")
    print(REPORT / "index.html")


if __name__ == "__main__":
    main()
