#!/usr/bin/env python3
"""Build the technical Public-48 status and strategy dashboard."""

from __future__ import annotations

import html
import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "experiments/public48_strategy/status_ledger.json"
REPORT = ROOT / "reports/public48-current-status-v1"
ASSETS = REPORT / "assets"

LAYER_LABELS = {
    "completed": "Credible current result",
    "eye": "Eye · target/reference grounding",
    "hand": "Hand · construction/geometry",
    "intent": "Intent · autonomous assumptions",
    "compiler": "Compiler · typed lowering",
}

ROUND_SPECS = (
    {
        "round": 1,
        "layer": "eye",
        "title": "Target and reference grounding",
        "objective": (
            "Improve functional-region recall and paired target/reference selection before planning. "
            "Use colored context, neutral topology, changed-region cameras, and two-to-three ranked groups."
        ),
        "exit": (
            "Each assigned request yields one trusted group or a bounded 2–3 group set with an explicit "
            "reference relation; no CAD execution is required to pass this round."
        ),
    },
    {
        "round": 2,
        "layer": "hand",
        "title": "Constructive geometry and attachment",
        "objective": (
            "Generalize host-local profiles, attachment/embed variants, component copying, collision-aware "
            "cuts, and operation-specific semantic postconditions."
        ),
        "exit": (
            "For the assigned cases, at least one bounded variant produces a valid STEP or a precise kernel "
            "failure after the target and intent are frozen."
        ),
    },
    {
        "round": 3,
        "layer": "intent",
        "title": "Autonomous completion of ambiguous requests",
        "objective": (
            "Generate two or three materially different, source-feasible design assumptions rather than "
            "parameter-only perturbations; retain all variants and disclose the chosen assumption."
        ),
        "exit": (
            "Every assigned request has bounded variants that differ in layout or concept, not merely decimals, "
            "and a deterministic ranking can select a best-effort candidate."
        ),
    },
    {
        "round": 4,
        "layer": "compiler",
        "title": "Remaining relation and owner lowering",
        "objective": (
            "Close only the two surviving translation seams: canonicalize the link-arm contract and project "
            "the mirror face relation onto the owning solid and plane."
        ),
        "exit": "Both requests reach typed execution without weakening target locks or adding a generic backend layer.",
    },
)

QUALITY_LABELS = {
    "strong": "Strong",
    "plausible": "Plausible small edit",
    "alternate": "Defensible alternate",
    "unresolved": "Valid STEP · unresolved meaning",
    "reject": "Valid STEP · reject",
    "none": "No acceptable candidate",
}


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing to replace report: {REPORT}")
    ledger = _read(LEDGER)
    ASSETS.mkdir(parents=True)
    image_assets = _collect_images(ledger["records"])
    document = _document(ledger, image_assets)
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    summary: dict[str, Any] = {
        "title": ledger["title"],
        "request_count": ledger["request_count"],
        "candidate_available_count": ledger["candidate_available_count"],
        "acceptable_candidate_count": ledger["acceptable_candidate_count"],
        "layer_counts": ledger["layer_counts"],
        "quality_counts": ledger["quality_counts"],
        "ledger_sha256": _file_sha256(LEDGER),
        "report_sha256": _file_sha256(REPORT / "index.html"),
        "assets": {
            path: _file_sha256(REPORT / path) for path in sorted(image_assets.values())
        },
    }
    summary["summary_sha256"] = _canonical_sha256(summary)
    (REPORT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _collect_images(records: list[dict[str, Any]]) -> dict[str, str]:
    output: dict[str, str] = {}
    for record in records:
        if not record["candidate_available"]:
            continue
        source = _candidate_image(record["request_id"])
        output[f"candidate:{record['request_id']}"] = _copy_asset(
            f"{record['index']:02d}-{record['title']}-candidate", source
        )
    for label, report_name in (("rope", "rope-ring"), ("covers", "covers")):
        source_dir = ROOT / (
            "reports/frame-plural-recovery-v1/assets"
            if label == "rope"
            else "reports/appearance-contract-recovery-v1/assets"
        )
        for role in ("source", "candidate", "reference"):
            source = _one(source_dir.glob(f"{report_name}-{role}-*.png"))
            output[f"{label}:{role}"] = _copy_asset(f"{label}-{role}", source)
    return output


def _candidate_image(request_id: str) -> Path:
    special = {
        "B7A2N74ZJBF9MZHU_1770174133.012106": (
            ROOT / "reports/appearance-contract-recovery-v1/assets",
            "lever-candidate-*.png",
        ),
        "F332D3FXML85WLR2_1770204696.542443": (
            ROOT / "reports/appearance-contract-recovery-v1/assets",
            "covers-candidate-*.png",
        ),
        "F332D3FXML85WLR2_1770208371.265217": (
            ROOT / "reports/frame-plural-recovery-v1/assets",
            "rope-ring-candidate-*.png",
        ),
        "3YH2WFSRM22W7DKT_1769773134.1453462": (
            ROOT / "reports/frame-plural-recovery-v1/assets",
            "red-platform-holes-candidate-*.png",
        ),
    }
    if request_id in special:
        folder, pattern = special[request_id]
        return _one(folder.glob(pattern))
    safe = request_id.replace("_", "-").replace(".", "-")
    return _one(
        (ROOT / "reports/public48-breadth-v1/assets").glob(f"{safe}-candidate-*.png")
    )


def _document(ledger: dict[str, Any], assets: dict[str, str]) -> str:
    records = ledger["records"]
    record_by_id = {record["request_id"]: record for record in records}
    rope_request = record_by_id["F332D3FXML85WLR2_1770208371.265217"]["instruction"]
    covers_request = record_by_id["F332D3FXML85WLR2_1770204696.542443"]["instruction"]
    layer_counts = ledger["layer_counts"]
    cards = "".join(_round_card(spec, records) for spec in ROUND_SPECS)
    accepted_cards = "".join(
        _candidate_card(record, assets[f"candidate:{record['request_id']}"])
        for record in records
        if record["candidate_available"]
    )
    rows = "".join(_case_row(record) for record in records)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Public-48 · Current Status and Repair Strategy</title>
<style>
:root{{--ink:#142231;--muted:#5d6c7a;--line:#d8e0e8;--paper:#f4f7fa;--blue:#1769e0;--green:#087b63;--amber:#a15c00;--red:#b42318;--violet:#6941c6;--navy:#20435f}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Inter,Segoe UI,Arial,sans-serif}}
main{{max-width:1780px;margin:auto;padding:38px 26px 100px}} h1{{font-size:clamp(42px,5vw,74px);line-height:1.02;margin:.15em 0 .25em}}
h2{{font-size:32px;margin:0 0 12px}} h3{{font-size:22px;margin:0 0 8px}} p{{max-width:1240px}} a{{color:var(--blue)}}
.eyebrow{{font-size:12px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--blue)}} .lead{{font-size:21px;max-width:1320px}}
.panel{{background:#fff;border:1px solid var(--line);border-radius:15px;padding:25px;margin:22px 0;box-shadow:0 5px 18px #18324f0b}}
.notice{{border-left:8px solid var(--amber);background:#fff8e8}} .good{{border-left:8px solid var(--green);background:#eaf8f4}}
.metrics{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:21px 0}} .metric{{border:1px solid var(--line);border-top:6px solid var(--blue);border-radius:10px;padding:14px;background:#f9fbfd}}
.metric b{{display:block;font-size:30px;line-height:1.1}} .metric span{{color:var(--muted)}}
.diagram{{width:100%;height:auto;border:1px solid var(--line);border-radius:12px;background:#fbfdff}}
.rounds{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}} .round{{border:1px solid var(--line);border-top:8px solid var(--blue);border-radius:12px;padding:19px;background:#fff}}
.round .count{{font-size:34px;font-weight:800;float:right;color:var(--blue)}} .round ul{{padding-left:20px;color:#34495d}} .exit{{background:#f3f7fb;border-radius:8px;padding:11px 13px}}
.gallery{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}} .casecard{{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff;display:flex;flex-direction:column}}
.casecard .request{{padding:15px 16px;background:#eaf2ff;border-left:7px solid var(--blue);font-size:14px;min-height:145px}} .casecard .request b{{display:block;color:#174ea6;font-size:11px;text-transform:uppercase;letter-spacing:.08em}}
.fullrequest{{padding:15px 17px;background:#eaf2ff;border-left:7px solid var(--blue);border-radius:8px;margin:13px 0 17px;font-size:18px}} .fullrequest b{{display:block;color:#174ea6;font-size:11px;text-transform:uppercase;letter-spacing:.08em}}
.casecard img{{width:100%;height:330px;object-fit:contain;background:#fff;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}} .casecard .body{{padding:15px}}
.chip{{display:inline-block;padding:4px 9px;border-radius:999px;font-size:12px;font-weight:800;background:#e6edf5;color:#28435c}} .q-strong{{background:#d9f4ea;color:#075f4c}} .q-plausible,.q-alternate{{background:#fff0c8;color:#744300}} .q-unresolved,.q-reject{{background:#ffe2df;color:#8f1c15}}
.triples{{display:grid;grid-template-columns:repeat(3,1fr);gap:13px}} figure{{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff}} figure img{{width:100%;height:430px;object-fit:contain;background:#fff}} figcaption{{padding:11px 13px;color:var(--muted)}}
.controls{{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0}} button,input{{font:inherit;border:1px solid #bdc9d5;border-radius:8px;background:#fff;padding:9px 12px}} button{{cursor:pointer}} button.active{{background:var(--blue);color:#fff;border-color:var(--blue)}} input{{min-width:340px}}
.tablewrap{{overflow:auto;border:1px solid var(--line);border-radius:11px}} table{{width:100%;border-collapse:collapse;background:#fff;min-width:1280px}} th,td{{padding:11px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} th{{position:sticky;top:0;background:#edf2f7;z-index:1;font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:#526475}} td.requesttext{{max-width:520px}} td.outcome{{max-width:470px}} small{{color:var(--muted)}} details{{margin-top:7px}} summary{{cursor:pointer;color:var(--blue)}}
.legend{{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted)}} .dot{{width:11px;height:11px;border-radius:50%;display:inline-block;margin-right:5px}}
@media(max-width:1100px){{.metrics{{grid-template-columns:repeat(3,1fr)}}.gallery{{grid-template-columns:repeat(2,1fr)}}.triples,.rounds{{grid-template-columns:1fr}}figure img{{height:520px}}}}
@media(max-width:700px){{main{{padding:24px 12px 70px}}.metrics,.gallery{{grid-template-columns:1fr}}input{{min-width:100%}}.casecard img{{height:390px}}}}
</style></head><body><main>
<div class="eyebrow">Public dataset · 48 requests · consolidated evidence through Milestone 30</div>
<h1>Stop counting milestones.<br>Repair failure classes.</h1>
<p class="lead">The harness lifecycle is largely present. The remaining ceiling is uneven task coverage: the eye does not consistently bind functional regions and references, while the hand does not yet generalize construction, attachment, and compound edits. Planner-schema friction is now a small residual class.</p>

<section class="panel notice"><h2>Two numbers, two meanings</h2>
<p><b>Comparable baseline:</b> Milestone 28 ran one frozen protocol over all 48 requests and produced 11 valid STEP files: seven strong, two plausible small edits, one defensible alternate, and one wrong-target reject.</p>
<p><b>Current evidence overlay:</b> Milestones 29–30 repaired selected cases only. Across those frozen traces, 14 requests now have some valid STEP, but only 12 are currently credible or defensible. This overlay is useful for strategy; it is not a latest-version 12/48 benchmark score.</p></section>

<section class="panel"><h2>Current operational split</h2>
<div class="metrics">
<div class="metric"><b>48</b><span>public requests accounted for</span></div>
<div class="metric"><b>12</b><span>credible / defensible results</span></div>
<div class="metric"><b>{layer_counts["eye"]}</b><span>Eye and reference grounding</span></div>
<div class="metric"><b>{layer_counts["hand"]}</b><span>Hand and geometry</span></div>
<div class="metric"><b>{layer_counts["intent"]}</b><span>Intent / design variants</span></div>
<div class="metric"><b>{layer_counts["compiler"]}</b><span>Compiler lowering</span></div>
</div>
<svg class="diagram" viewBox="0 0 1600 430" role="img" aria-label="48 request status flow">
<rect width="1600" height="430" fill="#fbfdff"/><text x="55" y="55" font-size="31" font-weight="800" fill="#142231">Latest complete pass + targeted repair overlay</text>
<g transform="translate(70 125)"><rect width="235" height="150" rx="14" fill="#eaf2ff" stroke="#1769e0" stroke-width="6"/><text x="35" y="65" font-size="50" font-weight="800">48</text><text x="35" y="108" font-size="24">public requests</text></g>
<path d="M330 200 H430" stroke="#1769e0" stroke-width="10"/><path d="M430 200 l-27 -18 v36 z" fill="#1769e0"/>
<g transform="translate(470 85)"><rect width="270" height="120" rx="13" fill="#d9f4ea" stroke="#087b63" stroke-width="6"/><text x="28" y="51" font-size="38" font-weight="800">12</text><text x="28" y="87" font-size="22">credible results</text></g>
<g transform="translate(470 235)"><rect width="270" height="120" rx="13" fill="#fff0df" stroke="#a15c00" stroke-width="6"/><text x="28" y="51" font-size="38" font-weight="800">36</text><text x="28" y="87" font-size="22">still unresolved</text></g>
<path d="M770 295 H855" stroke="#a15c00" stroke-width="9"/><path d="M855 295 l-25 -17 v34 z" fill="#a15c00"/>
<g transform="translate(895 80)"><rect width="285" height="88" rx="11" fill="#eaf2ff" stroke="#1769e0" stroke-width="5"/><text x="22" y="38" font-size="31" font-weight="800">12 · Eye</text><text x="22" y="67" font-size="18">target / reference</text></g>
<g transform="translate(1220 80)"><rect width="285" height="88" rx="11" fill="#f0eaff" stroke="#6941c6" stroke-width="5"/><text x="22" y="38" font-size="31" font-weight="800">14 · Hand</text><text x="22" y="67" font-size="18">construction / geometry</text></g>
<g transform="translate(895 205)"><rect width="285" height="88" rx="11" fill="#fff7e6" stroke="#a15c00" stroke-width="5"/><text x="22" y="38" font-size="31" font-weight="800">8 · Intent</text><text x="22" y="67" font-size="18">bounded assumptions</text></g>
<g transform="translate(1220 205)"><rect width="285" height="88" rx="11" fill="#eef2f5" stroke="#49627a" stroke-width="5"/><text x="22" y="38" font-size="31" font-weight="800">2 · Compiler</text><text x="22" y="67" font-size="18">typed lowering</text></g>
<text x="895" y="352" font-size="20" fill="#5d6c7a">Primary blocker only; many requests contain secondary issues.</text>
</svg>
<p>This is an operational routing decision, not a claim that each request has only one intrinsic cause. Every row below has exactly one primary next-round owner so work can proceed at useful breadth.</p></section>

<section class="panel"><h2>Four broad repair rounds</h2><div class="rounds">{cards}</div>
<div class="good" style="padding:16px 18px;margin-top:18px"><b>After Round 4:</b> run the current harness once over all 48 requests with one fixed budget and freeze that as the competition baseline. Do not continue tuning from individual reference edits before that run.</div></section>

<section class="panel"><h2>Fourteen requests with a generated STEP</h2>
<p>Twelve are currently usable as strong, plausible, or defensible alternate outputs. Rope Ring and Two Covers are retained because they prove geometry throughput, but they are not counted as successful requests.</p>
<div class="gallery">{accepted_cards}</div></section>

<section class="panel"><h2>Why valid geometry is not task completion</h2>
<h3>Whistle Rope Ring · target choice still unresolved</h3><div class="fullrequest"><b>Full request</b>{html.escape(rope_request)}</div><div class="triples">{_triple("rope", assets)}</div>
<p>The M30 executor produced a connected ring, but it used the broad side face; the human reference used the tail. M30 therefore validates host-frame execution, not target understanding.</p>
<h3 style="margin-top:28px">Two Covers · executable but visually wrong</h3><div class="fullrequest"><b>Full request</b>{html.escape(covers_request)}</div><div class="triples">{_triple("covers", assets)}</div>
<p>The two offsets create a valid STEP but do not close the requested outer contour. This case belongs to Hand/postcondition repair, not the completed set.</p></section>

<section class="panel"><h2>All 48 requests · current primary status</h2>
<p>Filter by the module that owns the next broad repair. Each row preserves the full request, latest known result, and whether the evidence came from the full run or a targeted replay.</p>
<div class="controls"><button class="active" data-filter="all">All 48</button><button data-filter="completed">Credible 12</button><button data-filter="eye">Eye 12</button><button data-filter="hand">Hand 14</button><button data-filter="intent">Intent 8</button><button data-filter="compiler">Compiler 2</button><input id="search" placeholder="Search request, case, ID, or result"></div>
<div class="tablewrap"><table><thead><tr><th># / Batch</th><th>Case and full request</th><th>Current result</th><th>Primary next owner</th><th>Evidence</th></tr></thead><tbody>{rows}</tbody></table></div></section>

<section class="panel"><h2>What Milestone 30 actually changed</h2>
<p>It did not run a better eye. It replayed frozen plans with zero new model calls and repaired two compiler/executor seams: request-view names versus selected-host normals, and one plural semantic operation versus multiple transactional host edits.</p>
<p><b>Task-level gain:</b> the red-platform request now produces holes on both platforms. <b>Diagnostic gain:</b> Button Pair, Sliding Switch, and Radiator Ports move to later geometric failures. <b>Not a semantic win:</b> Rope Ring executes on a disputed host.</p></section>

<section class="panel"><h2>Evidence boundary</h2><p>Older post-diagnosis demonstrations—such as the near-exact full whistle rebuild and the analyst-grounded coffee opening—remain valuable hand-mechanism evidence. They are intentionally excluded from the autonomous success count. Source artifact hashes and every consolidated row are frozen in <code>experiments/public48_strategy/status_ledger.json</code>.</p>
<p><a href="../public48-breadth-v1/index.html">Open the Milestone 28 complete-run report</a> · <a href="../appearance-contract-recovery-v1/index.html">Open Milestone 29</a> · <a href="../frame-plural-recovery-v1/index.html">Open Milestone 30</a></p></section>
</main><script>
const buttons=[...document.querySelectorAll('button[data-filter]')], rows=[...document.querySelectorAll('tbody tr')], search=document.getElementById('search');
let active='all'; function apply(){{const q=search.value.toLowerCase().trim();rows.forEach(r=>{{const layerOk=active==='all'||r.dataset.layer===active;const textOk=!q||r.innerText.toLowerCase().includes(q);r.hidden=!(layerOk&&textOk)}})}}
buttons.forEach(b=>b.addEventListener('click',()=>{{buttons.forEach(x=>x.classList.remove('active'));b.classList.add('active');active=b.dataset.filter;apply()}}));search.addEventListener('input',apply);
</script></body></html>"""


def _round_card(spec: dict[str, Any], records: list[dict[str, Any]]) -> str:
    assigned = [
        record for record in records if record["current_layer"] == spec["layer"]
    ]
    examples = "".join(
        f"<li>{html.escape(record['title'])}</li>" for record in assigned[:6]
    )
    if len(assigned) > 6:
        examples += f"<li>…and {len(assigned) - 6} more in the ledger</li>"
    return f"""<article class="round"><span class="count">{len(assigned)}</span><div class="eyebrow">Round {spec["round"]}</div><h3>{html.escape(spec["title"])}</h3><p>{html.escape(spec["objective"])}</p><ul>{examples}</ul><div class="exit"><b>Exit gate</b><br>{html.escape(spec["exit"])}</div></article>"""


def _candidate_card(record: dict[str, Any], image_path: str) -> str:
    scores = record.get("scores")
    score_text = ""
    if scores:
        candidate = scores["candidate"]
        score_text = (
            f"Diff F1 {candidate['diff_f1']:.3f} · Volume F1 "
            f"{candidate['volumetric_f1']:.3f}"
        )
    return f"""<article class="casecard"><div class="request"><b>Full request</b>{html.escape(record["instruction"])}</div><img src="{image_path}" alt="{html.escape(record["title"])} candidate"><div class="body"><span class="chip q-{record["quality"]}">{QUALITY_LABELS[record["quality"]]}</span><h3>{html.escape(record["title"])}</h3><p>{html.escape(record["outcome"])}</p><small>{html.escape(score_text)} · {html.escape(record["evidence_revision"])}</small></div></article>"""


def _case_row(record: dict[str, Any]) -> str:
    raw_error = record.get("current_error")
    error = ""
    if raw_error:
        error = f"<details><summary>Latest raw stop</summary><small>{html.escape(str(raw_error))}</small></details>"
    quality = QUALITY_LABELS[record["quality"]]
    return f"""<tr data-layer="{record["current_layer"]}"><td><b>{record["index"]:02d}</b><br><span class="chip">Batch {record["batch"]}</span></td><td class="requesttext"><b>{html.escape(record["title"])}</b><br><small>{html.escape(record["request_id"])}</small><details><summary>Full request</summary>{html.escape(record["instruction"])}</details></td><td class="outcome"><span class="chip q-{record["quality"]}">{quality}</span><p>{html.escape(record["outcome"])}</p>{error}</td><td><b>{html.escape(LAYER_LABELS[record["current_layer"]])}</b><br><small>Round {record["strategy_round"]} · latest stage {html.escape(str(record["current_stage"]))}</small></td><td>{html.escape(record["evidence_revision"])}<br><small>Baseline: {html.escape(record["baseline"]["causal_class"])}</small></td></tr>"""


def _triple(label: str, assets: dict[str, str]) -> str:
    captions = {
        "source": "Source",
        "candidate": "Harness candidate",
        "reference": "Human reference · post-hoc",
    }
    return "".join(
        f'<figure><a href="{assets[f"{label}:{role}"]}"><img src="{assets[f"{label}:{role}"]}" alt="{captions[role]}"></a><figcaption><b>{captions[role]}</b></figcaption></figure>'
        for role in ("source", "candidate", "reference")
    )


def _copy_asset(stem: str, source: Path) -> str:
    safe = "".join(
        character.lower() if character.isalnum() else "-" for character in stem
    )
    safe = "-".join(filter(None, safe.split("-")))
    destination = ASSETS / f"{safe}-{_file_sha256(source)[:12]}{source.suffix.lower()}"
    shutil.copy2(source, destination)
    return destination.relative_to(REPORT).as_posix()


def _one(paths: Any) -> Path:
    matches = sorted(paths)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one matching asset, received: {matches}")
    return matches[0]


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return sha256(payload.encode()).hexdigest()


if __name__ == "__main__":
    main()
