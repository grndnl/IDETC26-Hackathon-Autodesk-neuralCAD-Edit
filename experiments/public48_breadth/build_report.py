#!/usr/bin/env python3
"""Build the large-visual Milestone 28 public-48 breadth report."""

from __future__ import annotations

import html
import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "experiments/public48_breadth/artifacts/m28_all48_v1"
REPORT = ROOT / "reports/public48-breadth-v1"
ASSETS = REPORT / "assets"

AUDIT = {
    "1770169445.8914912": {
        "title": "Heatbreak · copy lower chamfer size",
        "verdict": "plausible_small",
        "label": "Plausible · small edit",
        "finding": (
            "One lower circular edge received an exact 0.2 mm chamfer, copied from "
            "the observed top finish. The edit is too small relative to the exploded "
            "assembly for the global image or metrics to distinguish it."
        ),
    },
    "1770169718.2982779": {
        "title": "Nozzle Volcano · reduce threaded end by 1 mm",
        "verdict": "plausible_small",
        "label": "Plausible · exact extent",
        "finding": (
            "The selected component terminal moved exactly 1.0 mm and removed "
            "16.84 mm³. Candidate and human reference remain visually indistinguishable "
            "at whole-assembly scale, while Diff F1 is zero for both source and candidate."
        ),
    },
    "1770169975.851399": {
        "title": "Cyclops Plus · three-point to four-point mount",
        "verdict": "strong",
        "label": "Strong",
        "finding": (
            "The in-scene Aqua pattern supplies the four-point relation. The candidate "
            "adds the missing hole profile and improves Diff F1 by 0.340."
        ),
    },
    "1758875163.609787": {
        "title": "Bracket · 0.2 mm hole chamfers",
        "verdict": "alternate",
        "label": "Valid alternate scope",
        "finding": (
            "The harness chamfers twelve circular boundary edges across six holes; the "
            "human edit uses a narrower subset. The request says “hole edges” without "
            "identifying which holes, so this is an auditable autonomous interpretation, "
            "not a kernel failure."
        ),
    },
    "1770174133.012106": {
        "title": "Coffee machine · prolong black lever",
        "verdict": "reject",
        "label": "Reject · wrong target",
        "finding": (
            "The 50 mm offset is numerically correct but applied to a thin plate near the "
            "dial, creating the long stray line visible in the candidate. The grey STEP "
            "render discarded the request's decisive appearance cue: black."
        ),
    },
    "1758863141.735564": {
        "title": "Mouse · fillet scrolling-wheel slot",
        "verdict": "strong",
        "label": "Strong",
        "finding": (
            "Twelve concave slot edges receive R2. The slot changes from a sharp rectangle "
            "to the rounded opening visible in the candidate and reference; Diff F1 reaches 0.931."
        ),
    },
    "1759209917.917027": {
        "title": "Front-center fillet → 1 mm chamfer",
        "verdict": "strong",
        "label": "Strong · metric contradiction",
        "finding": (
            "The source toroidal finish is replaced by a verified 1 mm chamfer. Diff F1 "
            "scores the no-edit source 1.0 and this candidate 0.0, so the local deterministic "
            "finish contract must outrank the benchmark signal here."
        ),
    },
    "1759210049.432666": {
        "title": "Flower drive → hex drive",
        "verdict": "strong",
        "label": "Strong relation · metric blind",
        "finding": (
            "The operation creates six flats, preserves the spline, and replaces the matching "
            "socket with positive clearance. Both source and candidate receive Diff F1 1.0, "
            "despite the clearly changed center profile."
        ),
    },
    "1769424096.996583": {
        "title": "Cradle · round all eligible edges R0.2",
        "verdict": "strong",
        "label": "Strong · metric instability",
        "finding": (
            "The candidate visually tracks the human reference: 28 direct and 8 induced "
            "edges are resolved, with four bounded retries at 0.199998 mm. Volume F1 falls "
            "from 0.988 to 0.639 despite only +7.32 mm³, exposing registration instability."
        ),
    },
    "1770205912.1187751": {
        "title": "Cradle · open flange with four holes",
        "verdict": "strong",
        "label": "Exact",
        "finding": (
            "The complete bottom footprint is expanded, its center remains open, and four "
            "mounting holes are added. Candidate reaches 1.0 Volume F1 and 1.0 Diff F1."
        ),
    },
    "1770171470.1448698": {
        "title": "Frame · increase total height by 5 mm",
        "verdict": "strong",
        "label": "Strong · metric blind",
        "finding": (
            "Two opposite terminal faces move 2.5 mm each, preserving the cross-section and "
            "adding 5.0 mm total height. Candidate and reference silhouettes match, while "
            "Diff F1 remains zero for both source and candidate."
        ),
    },
}

FAILURE_EXAMPLES = {
    "1770166308.11235": {
        "view": "00_toprightiso.png",
        "title": "Spanner cutout",
        "why": "Semantic recall returned no candidate for the functional jaw cutout.",
        "fix": "Let the VLM rank the named mechanical region before topology filters narrow it.",
    },
    "1770208282.204381": {
        "view": "06_right.png",
        "title": "Whistle missing-side rounding",
        "why": "No source candidate encoded the asymmetric side-to-side finish relation.",
        "fix": "Compare both side views and generate a target/reference finish pair.",
    },
    "1770208371.265217": {
        "view": "00_toprightiso.png",
        "title": "Whistle rope ring",
        "why": "The planner chose construction but emitted no valid FeatureContract.",
        "fix": "Lower an annulus + tangent attachment relation into the existing construction hand.",
    },
    "1770174519.556716": {
        "view": "02_back.png",
        "title": "Coffee lower-back opening",
        "why": "The intended region was found, then rejected because request-view orientation disagreed with the host normal.",
        "fix": "Rebind the reference view from the actual outward normal before abandoning the edit.",
    },
    "1770174308.67968": {
        "view": "01_front.png",
        "title": "Coffee button pair",
        "why": "Copy placement introduced 2.45 mm³ of overlap and the safety guard stopped.",
        "fix": "Try two or three bounded equal-spacing placements, then keep the collision-free one.",
    },
    "1758874422.1403751": {
        "view": "00_toprightiso.png",
        "title": "Bracket connecting hole + grooves",
        "why": "Hole location and groove type/depth meaning are not specified.",
        "fix": "Interaction-off should generate bounded assumptions and report the chosen interpretation.",
    },
    "1770204558.429523": {
        "view": "00_toprightiso.png",
        "title": "Blade long-edge fillet",
        "why": "This is the only pure kernel-feasibility stop in all 48 requests.",
        "fix": "Keep on hold; use the bounded decimal-radius retry already proven on all-edge rounding.",
    },
}


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing to replace report: {REPORT}")
    ASSETS.mkdir(parents=True)
    aggregate = _read(ARTIFACT / "aggregate.json")
    posthoc = _read(ARTIFACT / "posthoc.json")
    quickviews = _read(ARTIFACT / "quickviews_v4.json")
    records = {case["request_id"]: case for case in aggregate["records"]}
    scores = {case["request_id"]: case for case in posthoc["cases"]}
    views = {case["request_id"]: case for case in quickviews["cases"]}
    candidate_assets = {}
    for request_id, case in views.items():
        candidate_assets[request_id] = {
            role: _copy_asset(f"{_safe(request_id)}-{role}", Path(str(case[path_key])))
            for role, path_key in (
                ("source", "source_view"),
                ("candidate", "candidate_view"),
                ("reference", "reference_view"),
            )
        }
        if request_id.endswith("1770174133.012106"):
            source_step = Path(str(records[request_id]["source_step"]))
            appearance_view = source_step.with_name(
                f"{source_step.stem}_toprightiso.jpg"
            )
            candidate_assets[request_id]["appearance"] = _copy_asset(
                f"{_safe(request_id)}-appearance", appearance_view
            )
    failure_assets = {}
    for suffix, example in FAILURE_EXAMPLES.items():
        record = _record_with_suffix(aggregate["failures"], suffix)
        source = (
            Path(str(record["trace_dir"]))
            / "semantic_discovery/source_views"
            / str(example["view"])
        )
        failure_assets[suffix] = _copy_asset(f"failure-{suffix}", source)
    document = _document(
        aggregate,
        records,
        scores,
        candidate_assets,
        failure_assets,
    )
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    evidence: dict[str, Any] = {
        "title": "Milestone 28 · Public-48 breadth and causal audit",
        "source_only_aggregate_sha256": file_sha256(ARTIFACT / "aggregate.json"),
        "posthoc_sha256": file_sha256(ARTIFACT / "posthoc.json"),
        "quickviews_sha256": file_sha256(ARTIFACT / "quickviews_v4.json"),
        "request_count": aggregate["request_count"],
        "valid_step_count": aggregate["candidate_count"],
        "qualitative_audit_counts": _audit_counts(),
        "causal_counts": aggregate["causal_counts"],
        "ground_truth_opened_during_generation": False,
        "assets": {
            relative: file_sha256(REPORT / relative)
            for relative in sorted(
                {path for roles in candidate_assets.values() for path in roles.values()}
                | set(failure_assets.values())
            )
        },
    }
    evidence["summary_sha256"] = canonical_sha256(evidence)
    (REPORT / "summary.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(REPORT / "index.html")


def _document(
    aggregate: dict[str, Any],
    records: dict[str, dict[str, Any]],
    scores: dict[str, dict[str, Any]],
    candidate_assets: dict[str, dict[str, str]],
    failure_assets: dict[str, str],
) -> str:
    candidate_sections = []
    for request_id in candidate_assets:
        record = records[request_id]
        audit = _audit_for(request_id)
        score = scores[request_id]
        candidate_sections.append(
            _candidate_section(record, score, audit, candidate_assets[request_id])
        )
    failure_cards = []
    for suffix, example in FAILURE_EXAMPLES.items():
        record = _record_with_suffix(aggregate["failures"], suffix)
        failure_cards.append(_failure_card(record, example, failure_assets[suffix]))
    appendix_rows = "".join(_appendix_row(record) for record in aggregate["records"])
    total_calls = aggregate["model_calls"]["count"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 28 · Public-48 breadth audit</title><style>
:root{{--ink:#152536;--muted:#607080;--line:#c8d3de;--paper:#edf2f6;--panel:#fff;--blue:#1769e0;--green:#087b63;--amber:#a15c00;--red:#b42318;--violet:#6941c6;--slate:#49627a}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Inter,Segoe UI,Arial,sans-serif}}main{{max-width:1780px;margin:auto;padding:38px 26px 100px}}h1{{font-size:clamp(42px,5vw,72px);line-height:1.03;margin:.12em 0 .25em}}h2{{font-size:32px;margin:0 0 13px}}h3{{font-size:22px;margin:0 0 9px}}p{{max-width:1180px}}.eyebrow{{font-size:12px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--blue)}}.lead{{font-size:21px;max-width:1260px}}.panel{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:26px;margin:22px 0}}.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:13px;margin:20px 0}}.metric{{background:#f8fafc;border:1px solid var(--line);border-top:6px solid var(--blue);border-radius:10px;padding:14px}}.metric b{{display:block;font-size:30px}}.metric span{{color:var(--muted)}}.stack{{display:flex;width:100%;height:72px;border-radius:10px;overflow:hidden;margin:23px 0 12px;color:#fff;font-weight:800}}.stack>div{{display:flex;align-items:center;justify-content:center;text-align:center;padding:8px;min-width:42px}}.flow{{display:grid;grid-template-columns:repeat(5,1fr);gap:26px;margin:23px 0}}.node{{position:relative;min-height:122px;padding:16px;border:2px solid var(--line);border-radius:11px;background:#fbfdff}}.node b{{display:block;font-size:19px}}.node:after{{content:'→';position:absolute;right:-23px;top:40px;font-size:27px;color:#728294}}.node:last-child:after{{display:none}}.finding{{padding:16px 19px;border-left:7px solid var(--blue);background:#edf4ff;border-radius:8px;margin:17px 0}}.good{{border-color:var(--green);background:#eaf8f4}}.warn{{border-color:var(--amber);background:#fff7e6}}.bad{{border-color:var(--red);background:#fff0f0}}.request{{font-size:18px;background:#eaf2ff;border-left:7px solid var(--blue);padding:15px 18px;border-radius:8px;margin:14px 0 19px}}.request b{{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.1em;color:#174ea6}}.case{{border-top:8px solid var(--slate)}}.case.strong{{border-top-color:var(--green)}}.case.plausible_small{{border-top-color:var(--blue)}}.case.alternate{{border-top-color:var(--amber)}}.case.reject{{border-top-color:var(--red)}}.status{{display:inline-block;border-radius:999px;padding:5px 11px;font-size:12px;font-weight:800;margin-bottom:9px;background:#e8eef5;color:#34495d}}.strong .status{{background:#ddf5eb;color:#056149}}.alternate .status{{background:#fff0ce;color:#875100}}.reject .status{{background:#ffe0e0;color:#9f1712}}.triple{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}}figure{{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#f6f8fa}}figure a{{display:block;background:#fff}}figure img{{display:block;width:100%;height:500px;object-fit:contain;background:#fff}}figcaption{{padding:12px 14px;background:#fff;color:var(--muted)}}figcaption strong{{display:block;color:var(--ink);font-size:18px}}.appearance{{display:grid;grid-template-columns:minmax(380px,.8fr) 1.2fr;gap:18px;align-items:center;margin:18px 0;padding:18px;border:2px solid #f2b8b5;border-radius:12px;background:#fff7f7}}.appearance img{{display:block;width:100%;max-height:560px;object-fit:contain;background:#fff}}.appearance h3{{font-size:25px}}.scoregrid{{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin:16px 0}}.score{{border:1px solid var(--line);border-radius:9px;padding:12px;background:#f8fafc}}.score b{{display:block;font-size:23px}}.score small{{color:var(--muted)}}.bar{{height:8px;background:#dce4eb;border-radius:9px;overflow:hidden;margin-top:8px}}.bar i{{display:block;height:100%;background:var(--blue)}}.failure-grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}}.failure-card{{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fbfdff}}.failure-card img{{display:block;width:100%;height:390px;object-fit:contain;background:#fff}}.failure-card>div{{padding:16px}}.failure-card .request{{font-size:16px;margin:9px 0}}.module-map{{display:grid;grid-template-columns:220px 1fr 1.35fr;gap:0;border:1px solid var(--line);border-radius:11px;overflow:hidden}}.module-map>div{{padding:13px;border-bottom:1px solid var(--line)}}.module-map>div:nth-last-child(-n+3){{border-bottom:0}}.head{{font-size:12px;text-transform:uppercase;letter-spacing:.08em;font-weight:800;background:#e8eef4}}.priority{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}.priority>div{{border-top:7px solid var(--blue);background:#f8fafc;border-radius:9px;padding:17px}}.priority b{{display:block;font-size:19px;margin-bottom:6px}}table{{width:100%;border-collapse:collapse}}th,td{{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:#536474}}details summary{{cursor:pointer;font-weight:800;font-size:19px;padding:8px 0}}code{{background:#e8edf3;padding:2px 6px;border-radius:4px}}@media(max-width:1150px){{.metrics,.flow,.scoregrid{{grid-template-columns:repeat(2,1fr)}}.triple,.appearance{{grid-template-columns:1fr}}figure img{{height:650px}}.priority{{grid-template-columns:repeat(2,1fr)}}.node:after{{display:none}}}}@media(max-width:760px){{main{{padding:22px 12px 70px}}.metrics,.flow,.scoregrid,.failure-grid,.priority{{grid-template-columns:1fr}}.module-map{{grid-template-columns:1fr}}figure img{{height:390px}}.stack{{height:auto;flex-direction:column}}.stack>div{{width:100%!important;min-height:45px}}}}
</style></head><body><main>
<div class="eyebrow">Milestone 28 · all 48 public requests · one streamlined pass</div><h1>The kernel is not the ceiling.<br>Selection and contracts are.</h1><p class="lead">The current harness produced 11 valid STEP files from 48 requests. Post-hoc visual audit reduces that headline to seven strong results, two plausible but visually tiny edits, one defensible alternate interpretation, and one clear wrong-target edit. Only one of the 37 stops is a pure CAD-kernel failure.</p>
<section class="panel"><h2>One pass, no hidden test set</h2><div class="metrics"><div class="metric"><b>48</b><span>public requests</span></div><div class="metric"><b>11</b><span>valid STEP candidates</span></div><div class="metric"><b>7</b><span>strong qualitative candidates</span></div><div class="metric"><b>1</b><span>clear candidate reject</span></div><div class="metric"><b>{total_calls}</b><span>total model calls</span></div></div><div class="stack"><div style="width:22.9167%;background:#087b63">11<br>candidate</div><div style="width:18.75%;background:#6941c6">9<br>semantic</div><div style="width:25%;background:#1769e0">12<br>planner contract</div><div style="width:16.6667%;background:#a15c00">8<br>ambiguity</div><div style="width:14.5833%;background:#49627a">7<br>geometry/safety</div><div style="width:2.0833%;background:#b42318">1</div></div><p>The 48-request bar is exhaustive: candidate, semantic recall/coverage, planner/target contract, under-specified design choice, geometry/safety, and kernel feasibility sum to 48.</p><div class="flow"><div class="node"><b>Request + source</b>one semantic interpretation</div><div class="node"><b>Active eye</b>one scout, at most one confirmation</div><div class="node"><b>Planner</b>one typed plan attempt</div><div class="node"><b>Execution</b>transactional STEP re-import</div><div class="node"><b>Post-hoc audit</b>human reference only after freeze</div></div><div class="finding warn"><b>Do not report 11/48 as task success.</b> It is geometry throughput. The lever case proves that a valid, complete BREP can still be semantically wrong.</div></section>

<section class="panel"><h2>Where the 37 stops occur</h2><div class="module-map"><div class="head">Cause</div><div class="head">Count</div><div class="head">Generalized diagnosis</div><div>Planner / target / feature contracts</div><div>12</div><div>Usable intent is discarded by schema, target-lock, or FeatureContract mismatches before the hand executes.</div><div>Semantic candidate recall / coverage</div><div>9</div><div>The right named region, plural family, or reference relation never enters the candidate set.</div><div>Missing request detail / design choice</div><div>8</div><div>Interaction-off currently stops instead of generating two or three explicit bounded assumptions.</div><div>Geometry precondition / safety</div><div>7</div><div>The selected host is plausible, but orientation, footprint, or collision checks need a bounded recovery route.</div><div>Kernel feasibility</div><div>1</div><div>One blade fillet fails after one radius attempt; this is not the dominant ceiling.</div></div><div class="finding"><b>Highest-leverage conclusion.</b> A compiler-side contract normalizer can recover more cases than adding another modeling primitive. The next largest gain comes from widening semantic candidate recall while retaining the current typed hand.</div></section>

<section><div class="eyebrow">Candidate audit · every request is shown before its images</div><h2>What the 11 generated edits actually did</h2>{"".join(candidate_sections)}</section>

<section class="panel"><div class="eyebrow">Representative failures</div><h2>Seven stops that explain the 37</h2><p>These are not seven identical “planner stops.” Each card names the stage that threw away an otherwise recoverable request.</p><div class="failure-grid">{"".join(failure_cards)}</div></section>

<section class="panel"><h2>Next repair pass</h2><div class="priority"><div><b>P1 · Semantic postconditions</b>Before counting a candidate, verify the requested functional role in the changed region. For appearance words such as “black,” supply original colored screenshots beside neutral geometry renders.</div><div><b>P2 · Contract normalization</b>Repair planner schema, target locks, and FeatureContract fields deterministically. Do not send an otherwise usable plan back to the VLM for a formatting mismatch.</div><div><b>P3 · Candidate expansion</b>For named parts and plural targets, let the VLM rank candidate families before strict topology filters. Preserve reference/target pairs such as opposite whistle sides.</div><div><b>P4 · Bounded recovery</b>For outward-normal, footprint, collision, and ambiguous placement failures, try two or three deterministic variants and keep the valid result while recording assumptions.</div></div><div class="finding good"><b>Recommended next experiment.</b> Implement P1–P2 first and rerun only the 12 planner-contract failures plus the lever regression. This is a cheaper, more diagnostic pass than rerunning all 48 immediately.</div></section>

<section class="panel"><details><summary>Appendix · all 48 requests and terminal causes</summary><table><thead><tr><th>Batch</th><th>Request</th><th>Terminal result</th><th>Stage</th></tr></thead><tbody>{appendix_rows}</tbody></table></details></section>
</main></body></html>"""


def _candidate_section(
    record: dict[str, Any],
    score: dict[str, Any],
    audit: dict[str, str],
    assets: dict[str, str],
) -> str:
    candidate = score["candidate_scores"]
    source = score["source_scores"]
    appearance = ""
    if "appearance" in assets:
        appearance = f"""<div class="appearance"><a href="{assets["appearance"]}"><img src="{assets["appearance"]}" alt="Original colored source screenshot"></a><div><h3>The missing evidence was already in the dataset</h3><p>The original colored top-right view makes the black vertical lever obvious. The breadth runner supplied only neutral grey geometry renders to semantic discovery, so “black” could not constrain topology. The next run must carry appearance views alongside handle-grounded renders.</p></div></div>"""
    return f"""<article class="panel case {audit["verdict"]}"><span class="status">{html.escape(audit["label"])}</span><h2>{html.escape(audit["title"])}</h2><div class="request"><b>Full request</b>{html.escape(str(record["instruction"]))}</div><div class="triple"><figure><a href="{assets["source"]}"><img src="{assets["source"]}" alt="Source CAD"></a><figcaption><strong>Source</strong>Matched camera · click to inspect full resolution.</figcaption></figure><figure><a href="{assets["candidate"]}"><img src="{assets["candidate"]}" alt="Harness candidate"></a><figcaption><strong>Harness candidate</strong>{html.escape(" + ".join(record["plan_operations"]))} · ΔV {float(record["volume_delta_mm3"]):+.3f} mm³.</figcaption></figure><figure><a href="{assets["reference"]}"><img src="{assets["reference"]}" alt="Human reference"></a><figcaption><strong>Human reference · post-hoc</strong>One valid human interpretation, opened only after candidate freeze.</figcaption></figure></div>{appearance}<div class="scoregrid">{_score("Diff F1", source["diff_f1"], candidate["diff_f1"])}{_score("Volume F1", source["volumetric_f1"], candidate["volumetric_f1"])}{_score("Normalized Chamfer", source["normalized_chamfer_similarity"], candidate["normalized_chamfer_similarity"])}</div><div class="finding {"bad" if audit["verdict"] == "reject" else "warn" if audit["verdict"] in {"alternate", "plausible_small"} else "good"}"><b>Audit finding.</b> {html.escape(audit["finding"])}</div></article>"""


def _score(label: str, source: Any, candidate: Any) -> str:
    source_value = float(source)
    candidate_value = float(candidate)
    delta = candidate_value - source_value
    return f"""<div class="score"><small>{html.escape(label)}</small><b>{candidate_value:.3f}</b><span>no-edit {source_value:.3f} · Δ {delta:+.3f}</span><div class="bar"><i style="width:{max(0.0, min(100.0, candidate_value * 100)):.1f}%"></i></div></div>"""


def _failure_card(record: dict[str, Any], example: dict[str, str], asset: str) -> str:
    error = str(record.get("error") or "")
    if len(error) > 240:
        error = error[:237] + "…"
    return f"""<article class="failure-card"><a href="{asset}"><img src="{asset}" alt="{html.escape(example["title"])} source"></a><div><h3>{html.escape(example["title"])}</h3><div class="request"><b>Full request</b>{html.escape(str(record["instruction"]))}</div><p><b>Stopped at:</b> {html.escape(str(record["failure_stage"]))} · {html.escape(str(record["causal_class"]))}</p><p><b>Why:</b> {html.escape(example["why"])}</p><p><b>Recovery:</b> {html.escape(example["fix"])}</p><details><summary>Raw terminal evidence</summary><code>{html.escape(error)}</code></details></div></article>"""


def _appendix_row(record: dict[str, Any]) -> str:
    result = (
        "valid STEP · " + "+".join(record.get("plan_operations", []))
        if record.get("execution_valid") is True
        else str(record.get("causal_class"))
    )
    return f"""<tr><td>{html.escape(str(record["batch"]))}</td><td><b>{html.escape(str(record["request_id"]))}</b><br>{html.escape(str(record["instruction"]))}</td><td>{html.escape(result)}</td><td>{html.escape(str(record.get("failure_stage") or "execution completed"))}</td></tr>"""


def _audit_for(request_id: str) -> dict[str, str]:
    for suffix, audit in AUDIT.items():
        if request_id.endswith(suffix):
            return audit
    raise KeyError(request_id)


def _audit_counts() -> dict[str, int]:
    output: dict[str, int] = {}
    for audit in AUDIT.values():
        verdict = audit["verdict"]
        output[verdict] = output.get(verdict, 0) + 1
    return dict(sorted(output.items()))


def _record_with_suffix(records: list[dict[str, Any]], suffix: str) -> dict[str, Any]:
    matches = [
        record for record in records if str(record["request_id"]).endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one record ending {suffix}, received {len(matches)}"
        )
    return matches[0]


def _copy_asset(name: str, source: Path) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = source.read_bytes()
    digest = sha256(payload).hexdigest()[:12]
    destination = ASSETS / f"{_safe(name)}-{digest}{source.suffix.lower()}"
    shutil.copy2(source, destination)
    return f"assets/{destination.name}"


def _safe(value: object) -> str:
    return "".join(
        character if character.isalnum() else "-" for character in str(value)
    )


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
