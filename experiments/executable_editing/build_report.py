#!/usr/bin/env python3
"""Build the wide visual report for the executable-editing vertical slice."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from string import Template
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = (
    REPO_ROOT / "experiments/executable_editing/artifacts/run_v1/manifest.json"
)
REPORT_DIR = REPO_ROOT / "reports/executable-editing-v1"
ASSET_DIR = REPORT_DIR / "assets"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def copy_asset(source: str, destination: str) -> str:
    source_path = REPO_ROOT / source
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    destination_path = ASSET_DIR / destination
    shutil.copy2(source_path, destination_path)
    return f"assets/{destination}"


def architecture_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="430" viewBox="0 0 1600 430" role="img" aria-labelledby="title desc">
  <title id="title">Executable neuralCAD harness architecture</title>
  <desc id="desc">Seven source views and a CAD inventory feed a model-authored semantic recipe. A deterministic harness compiles exact handles, executes typed CAD, and publishes a validated candidate for rendering and later benchmark scoring.</desc>
  <defs>
    <marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#566476"/></marker>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="7" stdDeviation="8" flood-color="#17324d" flood-opacity=".12"/></filter>
  </defs>
  <rect width="1600" height="430" rx="30" fill="#f4f7fa"/>
  <text x="54" y="54" font-family="Inter,Segoe UI,sans-serif" font-size="23" font-weight="700" fill="#182638">MODEL INPUT</text>
  <text x="575" y="54" font-family="Inter,Segoe UI,sans-serif" font-size="23" font-weight="700" fill="#182638">HARNESS-OWNED HAND</text>
  <text x="1360" y="54" font-family="Inter,Segoe UI,sans-serif" font-size="23" font-weight="700" fill="#182638">EVIDENCE</text>

  <g filter="url(#shadow)">
    <rect x="50" y="90" width="250" height="230" rx="22" fill="#e7f0ff" stroke="#2974d3" stroke-width="3"/>
    <text x="75" y="135" font-family="Inter,Segoe UI,sans-serif" font-size="25" font-weight="750" fill="#173b69">7 rendered views</text>
    <text x="75" y="174" font-family="Inter,Segoe UI,sans-serif" font-size="20" fill="#355570">+</text>
    <text x="75" y="210" font-family="Inter,Segoe UI,sans-serif" font-size="25" font-weight="750" fill="#173b69">CAD inventory</text>
    <text x="75" y="253" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#47657e">solids · faces · edges</text>
    <text x="75" y="282" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#47657e">dimensions · stable handles</text>

    <rect x="365" y="90" width="255" height="230" rx="22" fill="#e7f0ff" stroke="#2974d3" stroke-width="3"/>
    <text x="391" y="135" font-family="Inter,Segoe UI,sans-serif" font-size="25" font-weight="750" fill="#173b69">Semantic recipe</text>
    <text x="391" y="178" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#47657e">intent contract</text>
    <text x="391" y="208" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#47657e">operation + target meaning</text>
    <text x="391" y="238" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#47657e">explicit parameters</text>
    <text x="391" y="283" font-family="Inter,Segoe UI,sans-serif" font-size="16" font-weight="700" fill="#2974d3">MODEL WRITES THIS</text>

    <rect x="685" y="90" width="255" height="230" rx="22" fill="#eee9ff" stroke="#7655d9" stroke-width="3"/>
    <text x="711" y="135" font-family="Inter,Segoe UI,sans-serif" font-size="25" font-weight="750" fill="#402f79">Recipe compiler</text>
    <text x="711" y="178" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#5b4a86">bind semantic target</text>
    <text x="711" y="208" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#5b4a86">to exact source handles</text>
    <text x="711" y="238" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#5b4a86">record compiler rule</text>
    <text x="711" y="283" font-family="Inter,Segoe UI,sans-serif" font-size="16" font-weight="700" fill="#7655d9">DETERMINISTIC</text>

    <rect x="1005" y="90" width="255" height="230" rx="22" fill="#e4f7ef" stroke="#16855c" stroke-width="3"/>
    <text x="1031" y="135" font-family="Inter,Segoe UI,sans-serif" font-size="25" font-weight="750" fill="#14563f">Typed executor</text>
    <text x="1031" y="178" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#326b58">kernel feasibility</text>
    <text x="1031" y="208" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#326b58">exact or named partial</text>
    <text x="1031" y="238" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#326b58">fresh STEP re-import</text>
    <text x="1031" y="283" font-family="Inter,Segoe UI,sans-serif" font-size="16" font-weight="700" fill="#16855c">GEOMETRY CHANGES HERE</text>

    <rect x="1325" y="90" width="225" height="230" rx="22" fill="#fff" stroke="#566476" stroke-width="3"/>
    <text x="1351" y="135" font-family="Inter,Segoe UI,sans-serif" font-size="25" font-weight="750" fill="#273444">Candidate STEP</text>
    <text x="1351" y="178" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#566476">fresh 7-view render</text>
    <text x="1351" y="208" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#566476">attempt trace</text>
    <text x="1351" y="238" font-family="Inter,Segoe UI,sans-serif" font-size="18" fill="#566476">later: GT metrics</text>
    <text x="1351" y="283" font-family="Inter,Segoe UI,sans-serif" font-size="16" font-weight="700" fill="#566476">AUDITABLE OUTPUT</text>
  </g>

  <g stroke="#566476" stroke-width="4" fill="none" marker-end="url(#arrow)">
    <path d="M305 205 H350"/><path d="M625 205 H670"/><path d="M945 205 H990"/><path d="M1265 205 H1310"/>
  </g>
  <path d="M1135 332 C1135 392 812 394 812 334" fill="none" stroke="#d0642d" stroke-width="4" stroke-dasharray="10 9" marker-end="url(#arrow)"/>
  <text x="848" y="389" font-family="Inter,Segoe UI,sans-serif" font-size="18" font-weight="700" fill="#a54820">kernel diagnostics can request a revised recipe</text>
</svg>"""


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite report: {REPORT_DIR}")

    manifest = read_json(MANIFEST_PATH)
    rows = {row["label"]: row for row in manifest["tasks"]}
    wheel = rows["wheel-slot-fillet"]
    all_edges = rows["all-edge-rounds"]

    ASSET_DIR.mkdir(parents=True)
    (ASSET_DIR / "architecture.svg").write_text(
        architecture_svg(),
        encoding="utf-8",
    )
    assets = {
        "wheel_targets": copy_asset(wheel["target_contact_sheet"], "wheel-targets.png"),
        "wheel_change": copy_asset(wheel["change_board"], "wheel-before-after.png"),
        "wheel_source": copy_asset(
            "experiments/executable_editing/artifacts/run_v1/wheel-slot-fillet/views/source/01_front.png",
            "wheel-source-front.png",
        ),
        "wheel_candidate": copy_asset(
            "experiments/executable_editing/artifacts/run_v1/wheel-slot-fillet/views/candidate/01_front.png",
            "wheel-candidate-front.png",
        ),
        "all_targets": copy_asset(
            all_edges["target_contact_sheet"], "all-edge-excluded.png"
        ),
        "all_change": copy_asset(
            all_edges["change_board"], "all-edge-before-after.png"
        ),
        "all_source": copy_asset(
            "experiments/executable_editing/artifacts/run_v1/all-edge-rounds/views/source/00_toprightiso.png",
            "all-edge-source-iso.png",
        ),
        "all_candidate": copy_asset(
            "experiments/executable_editing/artifacts/run_v1/all-edge-rounds/views/candidate/00_toprightiso.png",
            "all-edge-candidate-iso.png",
        ),
    }

    page = Template("""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Milestone 6 · Executable semantic CAD editing</title>
  <style>
    :root { --ink:#172331; --muted:#526477; --line:#cbd6df; --blue:#2974d3; --violet:#7655d9; --green:#16855c; --orange:#c65a24; --paper:#f5f7fa; --panel:#fff; }
    * { box-sizing:border-box; }
    body { margin:0; color:var(--ink); background:var(--paper); font-family:Inter,ui-sans-serif,"Segoe UI",Arial,sans-serif; line-height:1.55; }
    a { color:#175fae; }
    .wrap { width:min(1540px,calc(100% - 48px)); margin:0 auto; }
    header { padding:72px 0 46px; background:linear-gradient(135deg,#15263b 0%,#243e5f 62%,#315879 100%); color:white; }
    .eyebrow { font-size:15px; font-weight:800; letter-spacing:.12em; text-transform:uppercase; color:#a8cef8; }
    h1 { max-width:1160px; margin:14px 0 18px; font-size:clamp(44px,5.5vw,82px); line-height:1.01; letter-spacing:-.045em; }
    .title-tag { display:block; margin-bottom:12px; color:#9ec8f4; font-size:17px; letter-spacing:.08em; }
    .lead { max-width:1120px; margin:0; font-size:clamp(20px,2vw,29px); color:#deebf7; }
    .badges { display:flex; flex-wrap:wrap; gap:12px; margin-top:28px; }
    .badge { border:1px solid #7097bb; border-radius:999px; padding:8px 14px; font-size:15px; font-weight:750; background:#ffffff12; }
    main { padding:42px 0 90px; }
    section { margin:34px 0 68px; }
    h2 { margin:0 0 12px; font-size:clamp(30px,3vw,48px); line-height:1.08; letter-spacing:-.025em; }
    h3 { margin:0 0 10px; font-size:27px; line-height:1.15; }
    p { font-size:18px; }
    .intro { max-width:1050px; color:var(--muted); font-size:20px; }
    .result-grid { display:grid; grid-template-columns:1fr 1fr; gap:24px; margin-top:-72px; position:relative; }
    .result { min-height:230px; padding:30px; border-radius:24px; background:var(--panel); box-shadow:0 18px 46px #18324d1a; border:1px solid var(--line); }
    .result.exact { border-top:8px solid var(--green); }
    .result.partial { border-top:8px solid var(--orange); }
    .result .label { font-size:15px; font-weight:850; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); }
    .result .number { display:block; margin:7px 0 3px; font-size:58px; line-height:1; font-weight:850; letter-spacing:-.045em; }
    .result .summary { font-size:19px; color:var(--muted); }
    .bar { height:15px; margin:18px 0 10px; overflow:hidden; border-radius:99px; background:#e1e6eb; }
    .bar span { display:block; height:100%; background:var(--green); }
    .partial .bar span { background:var(--orange); }
    .diagram { width:100%; margin-top:24px; padding:12px; border-radius:24px; border:1px solid var(--line); background:white; box-shadow:0 14px 35px #18324d12; }
    .diagram img { display:block; width:100%; height:auto; }
    .case { padding:34px; border-radius:28px; border:1px solid var(--line); background:white; box-shadow:0 12px 34px #18324d10; }
    .case + .case { margin-top:44px; }
    .case-head { display:grid; grid-template-columns:minmax(0,1fr) 430px; gap:28px; align-items:start; }
    blockquote { margin:16px 0 0; padding:18px 20px; border-left:5px solid var(--blue); background:#edf4fb; font-size:20px; }
    .facts { display:grid; grid-template-columns:repeat(2,1fr); gap:12px; }
    .fact { min-height:105px; padding:18px; border-radius:16px; background:#f0f4f7; }
    .fact b { display:block; font-size:28px; line-height:1.1; }
    .fact span { color:var(--muted); font-size:14px; font-weight:750; text-transform:uppercase; letter-spacing:.05em; }
    figure { margin:28px 0 0; }
    figure img { display:block; width:100%; height:auto; border:1px solid var(--line); border-radius:18px; background:#f3f6f8; }
    figcaption { margin-top:10px; color:var(--muted); font-size:16px; }
    .pair { display:grid; grid-template-columns:1fr 1fr; gap:18px; }
    .pair figure { margin-top:28px; }
    .status { display:inline-flex; align-items:center; gap:8px; margin-bottom:12px; padding:7px 12px; border-radius:999px; font-weight:800; text-transform:uppercase; letter-spacing:.06em; font-size:14px; }
    .status.exact { background:#dff5eb; color:#126044; }
    .status.partial { background:#fff0e6; color:#974218; }
    .warning { margin-top:24px; padding:20px 22px; border-radius:17px; background:#fff4ed; border:1px solid #efb494; font-size:18px; }
    table { width:100%; border-collapse:collapse; background:white; border:1px solid var(--line); }
    th,td { padding:18px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; font-size:17px; }
    th { background:#e9eff5; font-size:14px; text-transform:uppercase; letter-spacing:.06em; }
    .checks { display:grid; grid-template-columns:repeat(2,1fr); gap:16px; }
    .check { padding:22px; border-radius:18px; background:white; border:1px solid var(--line); font-size:18px; }
    .check strong { display:block; margin-bottom:5px; font-size:20px; }
    .next { display:grid; grid-template-columns:1fr 1fr 1fr; gap:18px; }
    .next div { padding:23px; border-radius:18px; background:#182b42; color:#eaf2f9; font-size:17px; }
    .next b { display:block; margin-bottom:7px; color:white; font-size:21px; }
    footer { padding:30px 0 48px; color:var(--muted); border-top:1px solid var(--line); font-size:15px; }
    code { padding:.14em .35em; border-radius:5px; background:#e8edf2; font-size:.92em; }
    @media (max-width:900px) { .wrap{width:min(100% - 24px,1540px)} .result-grid{grid-template-columns:1fr;margin-top:-30px}.case-head,.pair,.checks,.next{grid-template-columns:1fr}.case{padding:20px}.facts{grid-template-columns:1fr 1fr} }
  </style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="eyebrow">neuralCAD-Edit · Milestone 6 · executable vertical slice</div>
    <h1><span class="title-tag">[COMPUTED]</span>Semantic plans now modify the CAD.</h1>
    <p class="lead"><b>[COMPUTED]</b> Two frozen Batch C model responses were compiled into exact B-rep handles and executed as real fillets. One completed exactly; one produced a visibly named partial candidate without weakening the requested radius.</p>
    <div class="badges"><span class="badge">0 new model calls</span><span class="badge">ground truth unopened</span><span class="badge">fresh STEP re-import</span><span class="badge">actual source → candidate views</span></div>
  </div>
</header>
<main class="wrap">
  <section class="result-grid">
    <article class="result exact"><div class="label">Wheel-slot edit · exact</div><span class="number">$wheel_applied / $wheel_targets</span><div class="summary">compiled host-side slot edges accepted together at the explicit <b>$wheel_radius mm</b> radius.</div><div class="bar"><span style="width:100%"></span></div><small>Valid STEP · $wheel_solids solids preserved</small></article>
    <article class="result partial"><div class="label">All-edge edit · visible partial</div><span class="number">$all_applied / $all_targets</span><div class="summary">edges accepted together at the explicit <b>$all_radius mm</b> radius; $all_excluded infeasible edges remain named.</div><div class="bar"><span style="width:$all_percent%"></span></div><small>Valid <code>candidate.partial.step</code> · no hidden radius relaxation</small></article>
  </section>

  <section>
    <h2>The architecture borrowed from aiShapeGrammar</h2>
    <p class="intro"><b>[INFERRED]</b> The useful pattern is not “let the model write more Python.” The model authors a small declarative representation; deterministic code validates, interprets, executes, renders, and reports diagnostics. CAD adds a compiler stage because semantic targets must become source-scoped B-rep handles.</p>
    <div class="diagram"><img src="assets/architecture.svg" alt="Large architecture diagram from model inputs through semantic recipe, deterministic compiler, typed executor, and evidence output"></div>
  </section>

  <section class="case">
    <div class="case-head">
      <div><span class="status exact">Exact candidate</span><h2>Case 1 · scrolling-wheel slot</h2><blockquote>$wheel_instruction</blockquote></div>
      <div class="facts"><div class="fact"><b>$wheel_targets</b><span>compiled edges</span></div><div class="fact"><b>$wheel_radius mm</b><span>requested = applied</span></div><div class="fact"><b>$wheel_solids → $wheel_output_solids</b><span>solid count</span></div><div class="fact"><b>+$wheel_volume mm³</b><span>volume delta</span></div></div>
    </div>
    <figure><img src="$wheel_targets_asset" alt="Seven large CAD views with twelve wheel-slot target-edge markers"><figcaption><b>[COMPUTED]</b> The compiler identified twelve host-body edges near the smaller wheel solid. The wheel’s own edges were excluded before execution.</figcaption></figure>
    <div class="pair"><figure><img src="$wheel_source_asset" alt="Front view of source mouse and rectangular scrolling-wheel slot"><figcaption>Source · sharp rectangular slot transition</figcaption></figure><figure><img src="$wheel_candidate_asset" alt="Front view of edited mouse with rounded scrolling-wheel slot"><figcaption>Candidate · the slot boundary is visibly rounded</figcaption></figure></div>
    <figure><img src="$wheel_change_asset" alt="Large three-row source, candidate, and pixel-change comparison"><figcaption><b>[KNOWN]</b> The left and center columns are independently rendered source and candidate geometry. <b>[INFERRED]</b> The red pixel map is a visibility aid, not a geometric metric; changed surface tessellation and shading can highlight areas beyond the local fillet.</figcaption></figure>
  </section>

  <section class="case">
    <div class="case-head">
      <div><span class="status partial">Partial candidate</span><h2>Case 2 · round every edge</h2><blockquote>$all_instruction</blockquote></div>
      <div class="facts"><div class="fact"><b>$all_targets</b><span>requested edges</span></div><div class="fact"><b>$all_applied</b><span>applied at exact radius</span></div><div class="fact"><b>$all_excluded</b><span>excluded and named</span></div><div class="fact"><b>$all_radius mm</b><span>requested = applied</span></div></div>
    </div>
    <div class="warning"><b>[COMPUTED]</b> The kernel could not fillet all 36 edges together at 0.2 mm. It accepted 28 as one compatible group. The harness did not silently use the previously observed 0.05 mm workaround; it emitted a partial status, a <code>.partial.step</code> file, and the eight excluded handles.</div>
    <figure><img src="$all_targets_asset" alt="Seven CAD views marking the eight edges excluded from the exact-radius partial fillet"><figcaption><b>[COMPUTED]</b> Purple markers show the eight exact-radius failures, concentrated on the part’s long transitions and end boundaries.</figcaption></figure>
    <div class="pair"><figure><img src="$all_source_asset" alt="Isometric view of source curved bracket with sharp edges"><figcaption>Source · sharp perimeter and transition edges</figcaption></figure><figure><img src="$all_candidate_asset" alt="Isometric view of partial candidate with visible edge rounds"><figcaption>Partial candidate · 28 compatible edges rounded at 0.2 mm</figcaption></figure></div>
    <figure><img src="$all_change_asset" alt="Large source, partial candidate, and pixel-change comparison for all-edge request"><figcaption><b>[COMPUTED]</b> The before/after renders make the applied end and perimeter rounds visible. The artifact remains deliberately labeled partial because eight requested edges were not changed.</figcaption></figure>
  </section>

  <section>
    <h2>How closely this follows aiShapeGrammar</h2>
    <table><thead><tr><th>aiShapeGrammar pattern</th><th>Current neuralCAD harness</th><th>Status in this slice</th></tr></thead><tbody>
      <tr><td><b>[KNOWN]</b> LLM authors declarative grammar JSON</td><td>VLM authors an intent contract plus handle-free semantic recipe</td><td>Retained</td></tr>
      <tr><td><b>[KNOWN]</b> Pydantic schema rejects invalid structures</td><td>Strict contract, draft, compiled plan, and result models</td><td>Retained</td></tr>
      <tr><td><b>[KNOWN]</b> Interpreter converts grammar into geometry commands</td><td>Compiler binds semantic scope to immutable source handles; typed executor calls CadQuery</td><td>Adapted for 3D topology</td></tr>
      <tr><td><b>[KNOWN]</b> Linter and retained diagnostics guide repair</td><td>Grounding/preflight issues and every kernel attempt are persisted</td><td>Retained</td></tr>
      <tr><td><b>[KNOWN]</b> Renderer consumes engine output</td><td>Fresh-imported candidate STEP is rendered from seven views</td><td>Retained</td></tr>
      <tr><td><b>[KNOWN]</b> Broad grammar vocabulary</td><td>Only two fillet target recipes are compiled in Milestone 6</td><td>Deliberately narrow</td></tr>
    </tbody></table>
  </section>

  <section>
    <h2>What this milestone validates—and what it does not</h2>
    <div class="checks"><div class="check"><strong>✓ Actual editing path</strong><b>[COMPUTED]</b> A stored model response reaches real STEP geometry through the public <code>Harness.run</code> seam.</div><div class="check"><strong>✓ Target compiler</strong><b>[COMPUTED]</b> “all edges” and “complete wheel-slot perimeter excluding the wheel” become exact auditable handle sets.</div><div class="check"><strong>✓ Honest feasibility outcome</strong><b>[COMPUTED]</b> Exact and partial are distinct statuses, filenames, handle lists, and evidence packets.</div><div class="check"><strong>✓ Transactional geometry</strong><b>[COMPUTED]</b> Both candidates fresh-import as valid B-reps with the expected solid counts and non-zero volume changes.</div><div class="check"><strong>✗ Benchmark improvement</strong><b>[KNOWN]</b> Ground-truth geometry remained unopened and the three official metrics were not computed in this source-only run.</div><div class="check"><strong>✗ General operation coverage</strong><b>[KNOWN]</b> Two fillet recipes do not establish performance on all 48 edits or on cuts, offsets, patterns, copies, and open-ended mechanisms.</div></div>
  </section>

  <section>
    <h2>Decision and next build</h2>
    <p class="intro"><b>[INFERRED]</b> For these two edits, the stored VLM output contains enough semantic intent to drive useful geometry. The remaining leverage is in the hand: deterministic target compilation, feasibility-aware execution, and explicit partial/clarification outcomes. This does not prove that vision is adequate on every request.</p>
    <div class="next"><div><b>1 · Add operation diversity</b>[FRAME] Compile one geometry-grounded cut/offset and one repeated-pattern recipe into the typed executors that already exist.</div><div><b>2 · Freeze candidates first</b>[FRAME] Generate and visually verify a small stratified Batch C set before opening any requestor edit.</div><div><b>3 · Score separately</b>[FRAME] After freezing, compute the official three metrics while retaining validity, exact/partial status, constraint satisfaction, and abstention as separate outcomes.</div></div>
  </section>

  <section>
    <h2>Reproduction trail</h2>
    <p><b>[KNOWN]</b> Run <code>rtk uv run python experiments/executable_editing/run_vertical_slice.py</code>, then <code>rtk uv run python experiments/executable_editing/build_report.py</code>. The frozen evidence manifest is <a href="../../experiments/executable_editing/artifacts/run_v1/manifest.json">here</a>; source model responses and their SHA-256 hashes are recorded per task.</p>
  </section>
</main>
<footer><div class="wrap">Milestone 6 · generated from repository evidence · 15 August 2026</div></footer>
</body>
</html>""").substitute(
        wheel_applied=wheel["applied_target_count"],
        wheel_targets=wheel["compiled_target_count"],
        wheel_radius=wheel["applied_parameters"]["radius_mm"],
        wheel_solids=wheel["source_solids"],
        wheel_output_solids=wheel["output_solids"],
        wheel_volume=f"{wheel['volume_delta_mm3']:.6f}",
        wheel_instruction=html.escape(wheel["instruction"]),
        wheel_targets_asset=assets["wheel_targets"],
        wheel_change_asset=assets["wheel_change"],
        wheel_source_asset=assets["wheel_source"],
        wheel_candidate_asset=assets["wheel_candidate"],
        all_applied=all_edges["applied_target_count"],
        all_targets=all_edges["compiled_target_count"],
        all_excluded=all_edges["excluded_target_count"],
        all_radius=all_edges["applied_parameters"]["radius_mm"],
        all_percent=f"{100 * all_edges['applied_target_count'] / all_edges['compiled_target_count']:.1f}",
        all_instruction=html.escape(all_edges["instruction"]),
        all_targets_asset=assets["all_targets"],
        all_change_asset=assets["all_change"],
        all_source_asset=assets["all_source"],
        all_candidate_asset=assets["all_candidate"],
    )
    (REPORT_DIR / "index.html").write_text(page, encoding="utf-8")
    print(REPORT_DIR / "index.html")


if __name__ == "__main__":
    main()
