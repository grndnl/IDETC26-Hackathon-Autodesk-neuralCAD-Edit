#!/usr/bin/env python3
"""Build the large-visual Milestone 27 technical report."""

from __future__ import annotations

import html
import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    ROOT / "experiments/public48_semantic_repair/artifacts/"
    "milestone27_public48_semantic_repair_v2"
)
V1_POSTHOC = (
    ROOT / "experiments/public48_semantic_repair/artifacts/"
    "milestone27_public48_semantic_repair_v1/posthoc.json"
)
REPORT = ROOT / "reports/public48-semantic-repair-v1"
ASSETS = REPORT / "assets"

IMAGE_SOURCES = {
    "front_target": ROOT
    / "reports/edit-failure-root-cause-v1/assets/front-selected-fillet-oblique.png",
    "front_candidate": ROOT / "experiments/focus_consensus_expansion/artifacts/"
    "m27_semantic_repair_live_c_v1/cases/"
    "01-SUJ2G2UMJQR7PMBX-1759209917-917027/run/"
    "review_attempt_01/candidate_views/04_target_oblique_uv.png",
    "flower_source": ROOT / "data/edit_192_external/breps/"
    "SUJ2G2UMJQR7PMBX_1759210102.574659_front.jpg",
    "flower_candidate": ARTIFACT / "report_renders/flower-to-hex/04_bottom.png",
    "flower_reference": ROOT / "data/edit_192_external/breps/"
    "SUJ2G2UMJQR7PMBX_1759211057.193773_front.jpg",
    "flange_source": ROOT / "data/edit_192_external/breps/"
    "F332D3FXML85WLR2_1770205919.6615195_toprightiso.jpg",
    "flange_candidate": ARTIFACT / "report_renders/perimeter-flange/00_toprightiso.png",
    "flange_reference": ROOT / "data/edit_192_external/breps/"
    "F332D3FXML85WLR2_1770206259.538721_toprightiso.jpg",
    "cyclops_source": ROOT / "data/edit_192_external/breps/"
    "B7A2N74ZJBF9MZHU_1770170092.2686632_back.jpg",
    "cyclops_candidate": ARTIFACT / "report_renders/cyclops-four-point/03_top.png",
    "cyclops_reference": ROOT / "data/edit_192_external/breps/"
    "B7A2N74ZJBF9MZHU_1770170732.361324_back.jpg",
}


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing to replace report: {REPORT}")
    ASSETS.mkdir(parents=True)
    replay = _read(ARTIFACT / "summary.json")
    posthoc = _read(ARTIFACT / "posthoc.json")
    v1_posthoc = _read(V1_POSTHOC)
    replay_by_label = {case["label"]: case for case in replay["cases"]}
    score_by_label = {case["label"]: case for case in posthoc["cases"]}
    v1_by_label = {case["label"]: case for case in v1_posthoc["cases"]}
    assets = {name: _copy_asset(name, path) for name, path in IMAGE_SOURCES.items()}
    document = _document(replay_by_label, score_by_label, v1_by_label, assets)
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    evidence: dict[str, Any] = {
        "title": "Milestone 27 · Semantic repair on four public requests",
        "source_only_summary_sha256": file_sha256(ARTIFACT / "summary.json"),
        "posthoc_sha256": file_sha256(ARTIFACT / "posthoc.json"),
        "v1_posthoc_sha256": file_sha256(V1_POSTHOC),
        "case_count": 4,
        "all_replay_cases_valid_complete": all(
            case["valid"] and case["complete"] for case in replay["cases"]
        ),
        "all_execution_contract_checks_passed": all(
            case["all_deterministic_checks_passed"] for case in replay["cases"]
        ),
        "metrics": {
            label: score_by_label[label]["candidate_scores"] for label in score_by_label
        },
        "assets": {
            relative: file_sha256(REPORT / relative)
            for relative in sorted(assets.values())
        },
    }
    evidence["summary_sha256"] = canonical_sha256(evidence)
    (REPORT / "summary.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(REPORT / "index.html")


def _document(
    replay: dict[str, dict[str, Any]],
    scores: dict[str, dict[str, Any]],
    v1: dict[str, dict[str, Any]],
    assets: dict[str, str],
) -> str:
    front = _metrics(scores["front-center-finish"])
    flower = _metrics(scores["flower-to-hex"])
    flange = _metrics(scores["perimeter-flange"])
    cyclops = _metrics(scores["cyclops-four-point"])
    flower_before = _metrics(v1["flower-to-hex"])
    flange_before = _metrics(v1["perimeter-flange"])
    cyclops_before = _metrics(v1["cyclops-four-point"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 27 · Public-48 Semantic Repair</title><style>
:root{{--ink:#12212f;--muted:#5b6875;--line:#c7d2dc;--paper:#eef3f7;--panel:#fff;--blue:#155eef;--green:#087a61;--amber:#9a6700;--red:#b42318;--violet:#6941c6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Inter,Segoe UI,Arial,sans-serif}}main{{max-width:1600px;margin:auto;padding:42px 28px 90px}}h1{{font-size:clamp(40px,5vw,70px);line-height:1.03;margin:.12em 0}}h2{{font-size:32px;margin:0 0 12px}}h3{{font-size:21px;margin:0 0 10px}}p{{max-width:1100px}}.eyebrow{{font-size:12px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--blue)}}.hero,.panel{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:26px;margin:22px 0}}.lead{{font-size:20px;max-width:1180px}}.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:22px 0}}.metric{{border:1px solid var(--line);border-top:6px solid var(--blue);border-radius:10px;padding:14px;background:#f8fafc}}.metric b{{display:block;font-size:28px}}.metric span{{color:var(--muted)}}.flow{{display:grid;grid-template-columns:repeat(5,1fr);gap:27px;margin:24px 0}}.node{{position:relative;border:2px solid var(--line);border-radius:11px;padding:16px;min-height:122px;background:#fbfdff}}.node b{{font-size:18px}}.node:after{{content:'→';position:absolute;right:-24px;top:40px;font-size:26px;color:#738394}}.node:last-child:after{{display:none}}.request{{font-size:19px;background:#e9f2ff;border-left:7px solid var(--blue);padding:16px 19px;border-radius:8px;margin:15px 0 20px}}.request b{{display:block;font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:#174ea6}}.triple{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}figure{{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#f4f7fa}}figure img{{width:100%;height:430px;display:block;object-fit:contain;background:#fff}}figcaption{{padding:13px 15px;background:#fff;color:var(--muted)}}figcaption strong{{display:block;color:var(--ink);font-size:18px}}.finding{{padding:16px 19px;border-left:7px solid var(--blue);background:#edf4ff;border-radius:8px;margin:18px 0}}.good{{border-color:var(--green);background:#eaf8f4}}.warn{{border-color:var(--amber);background:#fff7e5}}.bad{{border-color:var(--red);background:#fff0f0}}.diagram{{width:100%;height:auto;border:1px solid var(--line);border-radius:12px;background:#fbfdff;margin:18px 0}}table{{width:100%;border-collapse:collapse;margin:18px 0}}th,td{{padding:12px 13px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#51606e}}.scoregrid{{display:grid;grid-template-columns:repeat(4,1fr);gap:11px;margin:16px 0}}.score{{background:#f8fafc;border:1px solid var(--line);border-radius:9px;padding:13px}}.score b{{display:block;font-size:23px}}.score small{{color:var(--muted)}}code{{background:#e8edf3;padding:2px 6px;border-radius:4px}}.status{{display:inline-block;border-radius:999px;padding:5px 10px;font-size:12px;font-weight:800;background:#dff5eb;color:#056149}}.priority{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}.priority>div{{border-top:7px solid var(--blue);background:#f8fafc;border-radius:9px;padding:17px}}@media(max-width:1050px){{.metrics,.flow,.scoregrid{{grid-template-columns:repeat(2,1fr)}}.triple{{grid-template-columns:1fr}}figure img{{height:560px}}.node:after{{display:none}}}}@media(max-width:650px){{.metrics,.flow,.scoregrid,.priority{{grid-template-columns:1fr}}figure img{{height:360px}}main{{padding:25px 14px 70px}}}}
</style></head><body><main>
<div class="eyebrow">Milestone 27 · Four public requests · current-code replay</div><h1>The eye was not missing.<br>The relations were.</h1><p class="lead">Four failures that looked like weak vision had four different causes: an invalid candidate vocabulary, a functionally wrong face ranking, a missing high-level profile operation, and an in-scene reference that the harness had discarded. The camera set stayed unchanged.</p>
<section class="hero"><h2>Outcome</h2><div class="metrics"><div class="metric"><b>4 / 4</b><span>valid complete STEP replays</span></div><div class="metric"><b>4 / 4</b><span>live targets focused</span></div><div class="metric"><b>0</b><span>request-ID execution rules</span></div><div class="metric"><b>3</b><span>new deep CAD capabilities</span></div><div class="metric"><b>1.0</b><span>Flange Diff F1 and Volume F1</span></div></div><div class="flow"><div class="node"><b>Semantic eye</b><br>name the mechanical relation</div><div class="node"><b>Candidate relation</b><br>target + context + reference</div><div class="node"><b>Planner</b><br>choose one high-level capability</div><div class="node"><b>Typed hand</b><br>derive local geometry from STEP</div><div class="node"><b>Fresh checks</b><br>reimport, verify, then score</div></div></section>

<section class="panel"><span class="status">EYE + EXISTING HAND</span><h2>1 · Front-center fillet → chamfer</h2><div class="request"><b>Full request</b>{html.escape(replay["front-center-finish"]["instruction"])}</div><div class="triple"><figure><img src="{assets["front_target"]}" alt="Highlighted toroidal front-center fillet"><figcaption><strong>Source target</strong>The red 360° torus is the actual finish. The earlier TG05/TG08 choices were planar supports and therefore invalid candidates.</figcaption></figure><figure><img src="{assets["front_candidate"]}" alt="Candidate after fillet replacement"><figcaption><strong>Harness candidate</strong>The plane–cone finish is healed and replaced by a verified 1.0 mm chamfer. A face-on image cannot measure this cross-section.</figcaption></figure><figure><svg class="diagram" viewBox="0 0 900 760" role="img" aria-label="Fillet to chamfer cross section"><rect width="900" height="760" fill="#fff"/><text x="55" y="70" font-size="34" font-weight="700" fill="#12212f">Cross-section, not silhouette</text><path d="M95 500 H350 Q470 500 470 380 V155" fill="none" stroke="#12212f" stroke-width="25"/><path d="M350 500 Q470 500 470 380" fill="none" stroke="#e5484d" stroke-width="18"/><text x="100" y="570" font-size="25" fill="#b42318">source toroidal round</text><path d="M575 500 H700 L805 395 V155" fill="none" stroke="#12212f" stroke-width="25"/><path d="M700 500 L805 395" fill="none" stroke="#087a61" stroke-width="18"/><text x="595" y="570" font-size="25" fill="#087a61">1 mm bevel</text><path d="M485 330 H555" stroke="#155eef" stroke-width="8"/><path d="M555 330 l-24 -16 v32 z" fill="#155eef"/></svg><figcaption><strong>What changed</strong>The edit changes a narrow section around the full circular boundary; pixel inspection is supporting evidence, not the numerical judge.</figcaption></figure></div>{_score_grid(front)}<div class="finding warn"><b>Metric failure, not edit failure.</b> Diff F1 gives the no-edit source 1.0 and the near-reference candidate 0.0. Candidate and human reference have identical solid/face/edge counts and differ by only 0.078717 mm³. Keep the deterministic finish contract authoritative.</div></section>

<section class="panel"><span class="status">NEW RELATIONAL PROFILE HAND</span><h2>2 · Flower profile → hex</h2><div class="request"><b>Full request</b>{html.escape(replay["flower-to-hex"]["instruction"])}</div><div class="triple"><figure><img src="{assets["flower_source"]}" alt="Source flower profile"><figcaption><strong>Source</strong>The dark insert and matching socket both use the flower profile. The central spline is a separate invariant.</figcaption></figure><figure><img src="{assets["flower_candidate"]}" alt="Candidate matching hex profiles"><figcaption><strong>Harness candidate v2</strong>Six wrench flats are visible; the male insert and female socket are both rebuilt, with source-derived positive clearance and the spline preserved.</figcaption></figure><figure><img src="{assets["flower_reference"]}" alt="Human hex reference"><figcaption><strong>Human reference · post-hoc</strong>The clean hex interface confirms why the v1 one-sided edit was insufficient.</figcaption></figure></div><svg class="diagram" viewBox="0 0 1400 360" role="img" aria-label="Flower profile relational replacement"><rect width="1400" height="360" fill="#fbfdff"/><g transform="translate(80 45)"><text x="0" y="0" font-size="28" font-weight="700">v1 · male only</text><path d="M160 70 l75 45 v90 l-75 45 l-75-45 v-90z" fill="#dbeafe" stroke="#155eef" stroke-width="7"/><path d="M160 40 C210 40 215 75 250 75 C285 75 280 120 280 145 C280 190 245 190 245 225 C205 225 205 270 160 270 C115 270 115 225 75 225 C75 190 40 190 40 145 C40 105 75 105 75 75 C110 75 110 40 160 40" fill="none" stroke="#b42318" stroke-width="8"/><text x="320" y="150" font-size="23" fill="#b42318">flower socket remains visible</text></g><path d="M660 170 H780" stroke="#155eef" stroke-width="9"/><path d="M780 170 l-28 -18 v36 z" fill="#155eef"/><g transform="translate(860 45)"><text x="0" y="0" font-size="28" font-weight="700">v2 · relation complete</text><path d="M160 50 l95 55 v110 l-95 55 l-95-55 v-110z" fill="none" stroke="#087a61" stroke-width="15"/><path d="M160 75 l75 43 v84 l-75 43 l-75-43 v-84z" fill="#d8f3ea" stroke="#155eef" stroke-width="7"/><text x="315" y="150" font-size="23" fill="#087a61">clearance inherited from source</text></g></svg>{_score_grid(flower)}<div class="finding good"><b>Causal improvement.</b> v1 Diff F1 was {flower_before["diff"]:.3f}; v2 reaches {flower["diff"]:.3f}. More importantly, the v2 image removes the residual flower socket that remained visibly wrong.</div><div class="finding warn"><b>Metric caveat.</b> No-edit also receives Diff F1 1.0 and Volume F1 1.0. These voxel metrics do not resolve a localized interface change on this large wheel; qualitative and deterministic profile evidence remain necessary.</div></section>

<section class="panel"><span class="status">TARGET + HAND REPAIRED</span><h2>3 · Open-center flange with four holes</h2><div class="request"><b>Full request</b>{html.escape(replay["perimeter-flange"]["instruction"])}</div><div class="triple"><figure><img src="{assets["flange_source"]}" alt="Source cradle without flange"><figcaption><strong>Source</strong>The correct host is the complete 2 × 6 mm support footprint with an inner opening—not either 2 × 1.5 mm end face.</figcaption></figure><figure><img src="{assets["flange_candidate"]}" alt="Candidate perimeter flange"><figcaption><strong>Harness candidate v2</strong>The bounded face is offset by 2 mm, thickened 0.5 mm into the support depth, keeps its center open, and receives four Ø0.5 holes.</figcaption></figure><figure><img src="{assets["flange_reference"]}" alt="Human flange reference"><figcaption><strong>Human reference · post-hoc</strong>Candidate and reference have the same 6 × 10 × 1.5 mm bbox, 29.077728 mm³ volume, 24 faces, and 60 edges.</figcaption></figure></div><svg class="diagram" viewBox="0 0 1400 330" role="img" aria-label="Flange target and thickness direction"><rect width="1400" height="330" fill="#fbfdff"/><text x="60" y="50" font-size="29" font-weight="700">The phrase “bottom flange” constrains two relations</text><g transform="translate(80 90)"><rect x="0" y="40" width="250" height="110" fill="#dbeafe" stroke="#155eef" stroke-width="6"/><rect x="85" y="70" width="80" height="50" fill="#fff" stroke="#155eef" stroke-width="5"/><text x="0" y="205" font-size="22">whole footprint + inner opening</text></g><path d="M430 160 H590" stroke="#155eef" stroke-width="8"/><path d="M590 160 l-25 -16 v32 z" fill="#155eef"/><g transform="translate(640 75)"><rect x="0" y="40" width="360" height="135" fill="#d8f3ea" stroke="#087a61" stroke-width="6"/><rect x="120" y="70" width="120" height="70" fill="#fff" stroke="#087a61" stroke-width="5"/><circle cx="35" cy="75" r="10" fill="#fff" stroke="#12212f" stroke-width="4"/><circle cx="325" cy="75" r="10" fill="#fff" stroke="#12212f" stroke-width="4"/><circle cx="35" cy="145" r="10" fill="#fff" stroke="#12212f" stroke-width="4"/><circle cx="325" cy="145" r="10" fill="#fff" stroke="#12212f" stroke-width="4"/><text x="0" y="225" font-size="22">offset footprint; four edge-related holes</text></g><g transform="translate(1080 90)"><rect x="0" y="50" width="210" height="90" fill="#d8f3ea" stroke="#087a61" stroke-width="6"/><rect x="70" y="0" width="70" height="140" fill="#dbeafe" stroke="#155eef" stroke-width="6"/><text x="0" y="200" font-size="22">thickness goes into host depth</text></g></svg>{_score_grid(flange)}<div class="finding good"><b>Post-hoc confirmation.</b> v1 outward extrusion scored Diff F1 {flange_before["diff"]:.3f}. The source-derived inward support-depth relation makes v2 Diff F1 {flange["diff"]:.3f} and Volume F1 {flange["volume"]:.3f}.</div></section>

<section class="panel"><span class="status">IN-SCENE REFERENCE RECOVERED</span><h2>4 · Cyclops Plus: 3-point → 4-point mounting</h2><div class="request"><b>Full request</b>{html.escape(replay["cyclops-four-point"]["instruction"])}</div><div class="triple"><figure><img src="{assets["cyclops_source"]}" alt="Source Cyclops three and four point patterns"><figcaption><strong>Source</strong>The finned Plus target has the three-point triangle; the separate Aqua block already exposes the four-point rectangular reference in the same STEP.</figcaption></figure><figure><img src="{assets["cyclops_candidate"]}" alt="Candidate four point pattern"><figcaption><strong>Harness candidate v2</strong>The center singleton is filled, two translated copies of a preserved source hole-void profile create the missing row, and all nine solids remain.</figcaption></figure><figure><img src="{assets["cyclops_reference"]}" alt="Human Cyclops four point reference"><figcaption><strong>Human reference · post-hoc</strong>Both relevant rear faces now show 2 × 2 patterns. No external Aqua model was required.</figcaption></figure></div><svg class="diagram" viewBox="0 0 1400 310" role="img" aria-label="Three point to four point pattern transfer"><rect width="1400" height="310" fill="#fbfdff"/><g transform="translate(90 55)"><text x="0" y="0" font-size="27" font-weight="700">Plus target</text><circle cx="60" cy="65" r="19" fill="#fff" stroke="#155eef" stroke-width="7"/><circle cx="180" cy="65" r="19" fill="#fff" stroke="#155eef" stroke-width="7"/><circle cx="120" cy="175" r="19" fill="#fff" stroke="#b42318" stroke-width="7"/><text x="0" y="250" font-size="22">fill singleton</text></g><path d="M400 145 H560" stroke="#155eef" stroke-width="8"/><path d="M560 145 l-25 -16 v32 z" fill="#155eef"/><g transform="translate(610 55)"><text x="0" y="0" font-size="27" font-weight="700">Aqua relation</text><circle cx="60" cy="65" r="19" fill="#fff" stroke="#6941c6" stroke-width="7"/><circle cx="180" cy="65" r="19" fill="#fff" stroke="#6941c6" stroke-width="7"/><circle cx="60" cy="175" r="19" fill="#fff" stroke="#6941c6" stroke-width="7"/><circle cx="180" cy="175" r="19" fill="#fff" stroke="#6941c6" stroke-width="7"/><text x="0" y="250" font-size="22">reference confirms 2 × 2</text></g><path d="M920 145 H1080" stroke="#155eef" stroke-width="8"/><path d="M1080 145 l-25 -16 v32 z" fill="#155eef"/><g transform="translate(1130 55)"><text x="0" y="0" font-size="27" font-weight="700">Output</text><circle cx="45" cy="65" r="19" fill="#d8f3ea" stroke="#087a61" stroke-width="7"/><circle cx="155" cy="65" r="19" fill="#d8f3ea" stroke="#087a61" stroke-width="7"/><circle cx="45" cy="175" r="19" fill="#fff" stroke="#155eef" stroke-width="7"/><circle cx="155" cy="175" r="19" fill="#fff" stroke="#155eef" stroke-width="7"/></g></svg>{_score_grid(cyclops)}<div class="finding good"><b>Causal improvement.</b> Copying only cylindrical radii gave Diff F1 {cyclops_before["diff"]:.3f}; copying the full source hole-void profile raises it to {cyclops["diff"]:.3f} and makes all four entrances visually consistent.</div><div class="finding warn"><b>Still not a reference clone.</b> Diff F1 remains below 1.0, so the human edit includes local details our relational rule does not reproduce. The request says “similar,” so qualitative correctness matters more than forcing exact reference history.</div></section>

<section class="panel"><h2>What this says about the pipeline</h2><table><thead><tr><th>Layer</th><th>What failed before</th><th>Repair</th><th>Current evidence</th></tr></thead><tbody><tr><td>Semantic eye</td><td>Fillet request became planar recess; Aqua was called absent.</td><td>Operation-consistent queries and target/reference groups.</td><td>Four live requests focused the intended group.</td></tr><tr><td>Candidate relation</td><td>“Bottom” ranked any flat face; flower selected only one side.</td><td>Functional topology: inner opening, male/female pair, 3↔4 relation.</td><td>Wrong alternatives are removed before planning.</td></tr><tr><td>Typed hand</td><td>Point-anchored primitives could not express whole-footprint or mating-interface edits.</td><td>Three deep capabilities: profile replacement, perimeter flange, hole-pattern replacement.</td><td>Four current-code STEP replays valid and complete.</td></tr><tr><td>Certification</td><td>New operations initially omitted same-name applied evidence.</td><td>Required parameters survive into capability evidence.</td><td>All generic execution-contract checks pass.</td></tr><tr><td>Benchmark</td><td>Localized edits can score no better—or worse—than no edit.</td><td>Report scores beside deterministic and visual evidence.</td><td>Flange is captured; front and flower expose metric blindness.</td></tr></tbody></table></section>

<section class="panel"><h2>Next priority</h2><div class="priority"><div><b>P1 · Full 48 replay</b><br>Run the current eye/catalog once across all 48 and sort failures by semantic relation, missing hand, kernel, and certification—not one generic “planner stop.”</div><div><b>P2 · Operation predicates</b><br>Add compact certification adapters for <code>replace_profile</code>, <code>construct_perimeter_flange</code>, and <code>replace_hole_pattern</code>. The execution evidence already exists.</div><div><b>P3 · Qualitative case selection</b><br>Choose 4–6 strongest demonstrations for the hackathon narrative: Flange and Cyclops now show the clearest causal gains; front-center shows why official metrics are insufficient.</div></div><div class="finding"><b>Do not add another framework layer first.</b> The next useful information comes from breadth: which of the remaining public requests can reuse these relations, and which require one genuinely new high-level hand.</div></section>
</main></body></html>"""


def _score_grid(values: dict[str, float]) -> str:
    return f"""<div class="scoregrid"><div class="score"><b>{values["chamfer"]:.3f}</b><small>Normalized Chamfer</small></div><div class="score"><b>{values["volume"]:.3f}</b><small>Volume F1</small></div><div class="score"><b>{values["diff"]:.3f}</b><small>Diff F1</small></div><div class="score"><b>{values["source_diff"]:.3f}</b><small>No-edit Diff F1</small></div></div>"""


def _metrics(case: dict[str, Any]) -> dict[str, float]:
    candidate = case["candidate_scores"]
    source = case["source_scores"]
    return {
        "chamfer": float(candidate["normalized_chamfer_similarity"]),
        "volume": float(candidate["volumetric_f1"]),
        "diff": float(candidate["diff_f1"]),
        "source_diff": float(source["diff_f1"]),
    }


def _copy_asset(name: str, source: Path) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = source.read_bytes()
    digest = sha256(payload).hexdigest()[:12]
    destination = ASSETS / f"{name}-{digest}{source.suffix.lower()}"
    shutil.copy2(source, destination)
    return f"assets/{destination.name}"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
