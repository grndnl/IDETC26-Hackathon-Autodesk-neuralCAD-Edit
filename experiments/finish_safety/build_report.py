"""Build the Milestone 12C finish-transition visual technical report."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
ARTIFACTS = (
    Path(__file__).resolve().parent / "artifacts" / "milestone12c_finish_transition_v1"
)
REPORT = REPOSITORY / "reports" / "finish-transition-reconstruction-v1"
ASSETS = REPORT / "assets"
LEGACY_REMOVAL = (
    REPOSITORY
    / "experiments/semantic_operations/artifacts/milestone12_semantic_operations_v1"
    / "runs/whistle-remove-legacy-finishes/comparison_views"
)
LEGACY_ROUNDING = (
    REPOSITORY
    / "experiments/operation_breadth/artifacts/milestone11a_offline_replay_v1"
    / "obligation_execute/candidate_views/whistle-rounding"
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _case(summary: dict[str, Any], label: str) -> dict[str, Any]:
    return next(record for record in summary["cases"] if record["label"] == label)


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPOSITORY / candidate


def _copy(source: Path, name: str) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    ASSETS.mkdir(parents=True, exist_ok=True)
    target = ASSETS / name
    shutil.copy2(source, target)
    return f"assets/{name}"


def _view(record: dict[str, Any], family: str, index: int) -> Path:
    return _resolve(record[family]["plain_views"][index])


def _grounded(record: dict[str, Any], family: str, index: int) -> Path:
    return _resolve(record[family]["grounded_views"][index])


def _request(text: str) -> str:
    return (
        '<div class="request"><span>Verbatim edit request</span>'
        f"<p>{html.escape(text)}</p></div>"
    )


def _figure(path: str, title: str, caption: str) -> str:
    return f"""
<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{html.escape(title, quote=True)}"></a>
<figcaption><strong>{html.escape(title)}</strong> {caption}</figcaption></figure>"""


def build_report() -> Path:
    summary = _load(ARTIFACTS / "summary.json")
    posthoc = _load(ARTIFACTS / "posthoc/scores.json")
    transition = _case(summary, "whistle-transition-reconstruction")
    synthetic = _case(summary, "synthetic-copy-edge-finish")
    rounding = _case(summary, "whistle-rounding-symmetry-copy")
    scores = posthoc["scores"]
    separation = transition["support_trap"]["support_plane_separation_mm"]
    transition_counts = transition["applied_parameters"]["transition_class_counts"]

    assets = {
        "guard_focus": _copy(
            _grounded(transition, "c10_c12_focus_views", 0),
            "guard-c10-c12-focus-iso.png",
        ),
        "removal_source": _copy(
            LEGACY_REMOVAL / "source/00_toprightiso.png",
            "removal-source-iso.png",
        ),
        "removal_retired": _copy(
            LEGACY_REMOVAL / "candidate/00_toprightiso.png",
            "removal-retired-candidate-iso.png",
        ),
        "removal_candidate": _copy(
            _view(transition, "candidate_views", 0),
            "removal-transition-candidate-iso.png",
        ),
        "removal_candidate_right": _copy(
            _view(transition, "candidate_views", 6),
            "removal-transition-candidate-right.png",
        ),
        "rounding_source_right": _copy(
            _view(rounding, "source_views", 6),
            "rounding-source-right.png",
        ),
        "rounding_legacy_right": _copy(
            LEGACY_ROUNDING / "06_right.png",
            "rounding-legacy-right.png",
        ),
        "rounding_candidate_right": _copy(
            _view(rounding, "candidate_views", 6),
            "rounding-symmetry-right.png",
        ),
        "rounding_reference_right": _copy(
            _resolve(posthoc["human_reference_views"][6]),
            "rounding-human-reference-right.png",
        ),
        "rounding_source_iso": _copy(
            _view(rounding, "source_views", 0),
            "rounding-source-iso.png",
        ),
        "rounding_candidate_iso": _copy(
            _view(rounding, "candidate_views", 0),
            "rounding-symmetry-iso.png",
        ),
        "rounding_reference_iso": _copy(
            _resolve(posthoc["human_reference_views"][0]),
            "rounding-human-reference-iso.png",
        ),
        "synthetic_source": _copy(
            _view(synthetic, "source_views", 0),
            "synthetic-one-sided-source.png",
        ),
        "synthetic_candidate": _copy(
            _view(synthetic, "candidate_views", 0),
            "synthetic-mirrored-candidate.png",
        ),
    }

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Milestone 12C — Finish transition reconstruction</title>
<style>
:root {{ --ink:#142033; --muted:#58667a; --line:#d5dce8; --paper:#f4f6fa;
  --panel:#fff; --navy:#101a2c; --blue:#225bd6; --blue-soft:#eaf0ff;
  --green:#08765b; --green-soft:#e7f6f0; --amber:#a95a00; --amber-soft:#fff0dc;
  --red:#aa3442; --red-soft:#fcebed; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--paper); color:var(--ink); font:17px/1.55 Inter,Segoe UI,Arial,sans-serif; }}
header {{ background:var(--navy); color:#fff; padding:52px 28px 46px; }}
.wrap {{ width:min(1560px,calc(100% - 48px)); margin:0 auto; }}
.eyebrow {{ color:#8fb3ff; font-size:13px; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }}
h1 {{ max-width:1220px; margin:12px 0 16px; font-size:clamp(38px,5.3vw,76px); line-height:1.02; letter-spacing:-.04em; }}
header p {{ max-width:1050px; margin:0; color:#cbd6ea; font-size:21px; }}
nav {{ position:sticky; top:0; z-index:10; background:rgba(255,255,255,.96); border-bottom:1px solid var(--line); backdrop-filter:blur(9px); }}
nav .wrap {{ display:flex; gap:24px; overflow:auto; padding:12px 0; }}
nav a {{ color:var(--ink); text-decoration:none; font-weight:750; white-space:nowrap; }}
section {{ padding:58px 0; }} section + section {{ border-top:1px solid var(--line); }}
h2 {{ margin:0 0 12px; font-size:clamp(31px,3vw,48px); line-height:1.1; letter-spacing:-.025em; }}
h3 {{ margin:0 0 9px; font-size:25px; }}
.lede {{ max-width:1050px; margin:0 0 28px; color:var(--muted); font-size:19px; }}
.outcomes {{ display:grid; grid-template-columns:1fr 1fr; gap:20px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:15px; padding:23px; box-shadow:0 8px 28px rgba(15,30,55,.05); }}
.card strong {{ display:block; margin-bottom:7px; font-size:24px; }}
.card p {{ margin:0; color:var(--muted); }}
.safe {{ border-top:6px solid var(--green); }} .diag {{ border-top:6px solid var(--blue); }}
.request {{ margin:28px 0 24px; padding:22px 25px; border-radius:14px; background:var(--navy); color:#fff; font-size:19px; }}
.request span {{ display:block; margin-bottom:7px; color:#8fb3ff; font-size:12px; font-weight:850; letter-spacing:.11em; text-transform:uppercase; }}
.request p {{ margin:0; }}
.grid2 {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:22px; margin:24px 0; align-items:start; }}
.grid3 {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:20px; margin:24px 0; align-items:start; }}
figure {{ margin:0; overflow:hidden; border:1px solid var(--line); border-radius:14px; background:#fff; }}
figure img {{ display:block; width:100%; height:auto; }}
figcaption {{ min-height:86px; padding:14px 17px; border-top:1px solid var(--line); color:var(--muted); }}
figcaption strong {{ display:block; color:var(--ink); font-size:17px; }}
.diagram {{ margin:28px 0; padding:18px; border:1px solid var(--line); border-radius:16px; background:#fff; overflow:auto; }}
.diagram svg {{ display:block; width:100%; min-width:920px; height:auto; }}
.callout {{ margin:25px 0; padding:19px 22px; border-left:6px solid var(--amber); border-radius:9px; background:var(--amber-soft); }}
.callout.red {{ border-color:var(--red); background:var(--red-soft); }}
.callout.green {{ border-color:var(--green); background:var(--green-soft); }}
.callout b {{ color:var(--ink); }}
.metrics {{ display:grid; grid-template-columns:repeat(3,1fr); gap:18px; margin:25px 0; }}
.metric {{ padding:20px; border-radius:14px; border:1px solid var(--line); background:#fff; }}
.metric h3 {{ font-size:19px; }} .metric .big {{ display:block; margin:5px 0 13px; font-size:36px; font-weight:850; color:var(--blue); }}
.bar {{ height:12px; overflow:hidden; border-radius:999px; background:#e7ebf2; }} .bar i {{ display:block; height:100%; background:var(--blue); }}
.metric dl {{ display:grid; grid-template-columns:1fr auto; gap:5px 10px; margin:14px 0 0; font-size:14px; }}
.metric dt {{ color:var(--muted); }} .metric dd {{ margin:0; font-weight:750; }}
.decision {{ display:grid; grid-template-columns:repeat(3,1fr); gap:18px; }}
.decision code {{ display:inline-block; margin-bottom:7px; color:var(--blue); font-weight:800; background:var(--blue-soft); padding:4px 8px; border-radius:6px; }}
footer {{ padding:32px 0; background:var(--navy); color:#cbd6ea; }}
@media (max-width:900px) {{ .outcomes,.grid2,.grid3,.metrics,.decision {{ grid-template-columns:1fr; }} .wrap {{ width:min(100% - 26px,1560px); }} }}
</style>
</head>
<body>
<header><div class="wrap"><div class="eyebrow">Milestone 12C · source-derived reconstruction</div>
<h1>Sharpen corners. Bridge steps. Never collapse a support plane.</h1>
<p>The finish-removal hand now classifies local support topology before editing. Ordinary corner blends heal to sharp edges; offset transitions receive explicit planar replacement faces.</p></div></header>
<nav><div class="wrap"><a href="#outcome">Outcome</a><a href="#guard">Transition reconstruction</a><a href="#rounding">Whistle rounding</a><a href="#control">Control</a><a href="#decision">Policy</a></div></nav>

<section id="outcome"><div class="wrap"><h2>The former C10 blocker is now executable</h2>
<p class="lede">A valid STEP file remains insufficient. The executor now proves which side of a source-derived rail plane each support leaves, selects a reconstruction mode, and validates every surviving support plane afterward.</p>
<div class="outcomes">
<div class="card safe"><strong>19-face whistle replay executes</strong><p>{transition_counts["corner_sharpen"]} corner-sharpen anchors, {transition_counts["planar_bridge"]} planar bridges, {transition_counts["chain_member"]} inherited chain members, and no ambiguous transition produce one valid solid.</p></div>
<div class="card diag"><strong>Rounding mechanism now matches</strong><p>A bounded symmetry-copy candidate reaches Diff F1 {scores["symmetry_copy_candidate"]["diff_f1"]:.6f}; the old two-edge 5 mm candidate remains at {scores["legacy_5mm_candidate"]["diff_f1"]:.6f}.</p></div>
</div>
<div class="callout"><b>Evidence boundary:</b> the transition reconstruction uses only source B-rep topology and the frozen 19-face selection. The rounding mechanism was designed after human-reference diagnosis, so its score remains diagnostic evidence—not an unbiased competition result.</div>
</div></section>

<section id="guard"><div class="wrap"><h2>Case 1 — One local plane, two reconstruction modes</h2>
<p class="lede">The classifier does not ask whether an arbitrary separating plane exists. It derives one plane from the two tangent rails of each finish, then samples the direction in which each support face leaves its rail.</p>
{_request(transition["instruction"])}
<div class="grid2">
{_figure(assets["guard_focus"], "Focused source targets", f"<code>C01</code> in this packet is the earlier C10. Its two straight rails define a unique chord plane even though its support planes are parallel and {separation:.6f} mm apart.")}
{_figure(assets["removal_source"], "Source geometry", "The source contains both ordinary corner blends and rounded transitions between offset terraces.")}
</div>
<div class="diagram" aria-label="Same-side corner sharpening versus opposite-side planar bridging">
<svg viewBox="0 0 1600 610" role="img">
<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#225bd6"/></marker></defs>
<rect x="25" y="35" width="485" height="535" rx="18" fill="#f7f9fc" stroke="#d5dce8" stroke-width="2"/>
<text x="55" y="78" font-size="25" font-weight="800" fill="#142033">1 · Derive the rail plane P</text>
<path d="M95 390 H220 Q300 390 350 305 Q395 230 455 230" fill="none" stroke="#142033" stroke-width="15"/>
<line x1="220" y1="390" x2="455" y2="230" stroke="#225bd6" stroke-width="5" stroke-dasharray="12 9"/>
<circle cx="220" cy="390" r="9" fill="#225bd6"/><circle cx="455" cy="230" r="9" fill="#225bd6"/>
<text x="75" y="455" font-size="19" fill="#58667a">two tangent rails → one chord plane</text>
<text x="75" y="500" font-size="19" fill="#58667a">sample each support immediately outside its rail</text>
<line x1="530" y1="300" x2="585" y2="300" stroke="#225bd6" stroke-width="5" marker-end="url(#arrow)"/>

<rect x="600" y="35" width="460" height="535" rx="18" fill="#eaf0ff" stroke="#225bd6" stroke-width="2"/>
<text x="630" y="78" font-size="25" font-weight="800" fill="#142033">2A · Same side</text>
<text x="630" y="112" font-size="19" fill="#58667a">ordinary corner fillet or chamfer</text>
<path d="M665 310 H805 Q855 310 855 260 V165" fill="none" stroke="#142033" stroke-width="15"/>
<line x1="785" y1="330" x2="875" y2="240" stroke="#225bd6" stroke-width="4" stroke-dasharray="10 8"/>
<path d="M665 455 H855 V265" fill="none" stroke="#08765b" stroke-width="15"/>
<text x="650" y="510" font-size="22" font-weight="800" fill="#08765b">CORNER_SHARPEN</text>
<text x="650" y="540" font-size="18" fill="#58667a">remove finish; extend supports to their edge</text>

<rect x="1090" y="35" width="485" height="535" rx="18" fill="#e7f6f0" stroke="#08765b" stroke-width="2"/>
<text x="1120" y="78" font-size="25" font-weight="800" fill="#142033">2B · Opposite sides</text>
<text x="1120" y="112" font-size="19" fill="#58667a">rounded step between offset terraces</text>
<path d="M1140 350 H1260 Q1320 350 1370 270 Q1415 195 1530 195" fill="none" stroke="#142033" stroke-width="15"/>
<line x1="1260" y1="350" x2="1370" y2="195" stroke="#225bd6" stroke-width="4" stroke-dasharray="10 8"/>
<path d="M1140 475 H1260 L1370 320 H1530" fill="none" stroke="#08765b" stroke-width="15"/>
<text x="1120" y="510" font-size="22" font-weight="800" fill="#08765b">PLANAR_BRIDGE</text>
<text x="1120" y="540" font-size="18" fill="#58667a">replace curved transition with the chord plane</text>
</svg></div>
<div class="grid2">
{_figure(assets["removal_retired"], "Retired output — collapsed support", "The old kernel-only result elevated one terrace and erased the step despite remaining a valid one-solid B-rep.")}
{_figure(assets["removal_candidate"], "Milestone 12C output — reconstructed", "Two source-derived bridge planes replace the rounded step transitions while nine ordinary corner anchors follow the existing defeaturing path.")}
</div>
<div class="grid2">
{_figure(assets["removal_candidate_right"], "Reconstructed output — right view", "Both support levels remain visible; neither is extended through the other.")}
<div class="card"><h3>Measured execution result</h3><p><strong>Compiled:</strong> 19/19 frozen face targets.</p><p><strong>Classes:</strong> {transition_counts["corner_sharpen"]} corner, {transition_counts["planar_bridge"]} bridge, {transition_counts["chain_member"]} chain, {transition_counts["ambiguous"]} ambiguous.</p><p><strong>Topology:</strong> one valid connected solid; all adjacent support planes preserved.</p><p><strong>Bridge actions:</strong> two bounded cuts derived from the source cylinders.</p></div>
</div>
<div class="callout green"><b>Scope:</b> this completes the legacy-finish removal stage, not the entire natural-language request. Protruding-face levelling and the new R20/R5 finish groups remain later typed operations.</div>
</div></section>

<section id="rounding"><div class="wrap"><h2>Case 2 — Whistle Rounding is a correspondence problem</h2>
<p class="lede">The previous planner recognized “radius” but bound the request to two unrelated neck edges and guessed 5 mm. Human-reference diagnosis shows that the large head's finished lower side is the actual geometric template for its sharp upper side.</p>
{_request(rounding["instruction"])}
<div class="grid2">
{_figure(assets["rounding_source_right"], "Source — right view", "The large head has a finished lower boundary and a sharp upper boundary. This view exposes the asymmetry directly.")}
{_figure(assets["rounding_legacy_right"], "Old 5 mm candidate — wrong region", "Two long neck edges were rounded. The large head—the requested bigger part—was not repaired.")}
{_figure(assets["rounding_candidate_right"], "New symmetry-copy candidate", "The bounded upper half receives the source lower-side finish family, including its compound 30 mm and 5 mm transitions.")}
{_figure(assets["rounding_reference_right"], "Human reference — post-hoc", "The human edit confirms the same coarse target and correspondence. It was opened only for diagnosis and scoring, not presented to the executor.")}
</div>
<div class="diagram" aria-label="How bounded finish symmetry copy works">
<svg viewBox="0 0 1420 430" role="img">
<defs><marker id="arrow2" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#225bd6"/></marker></defs>
<rect x="30" y="75" width="340" height="280" rx="16" fill="#f7f9fc" stroke="#d5dce8" stroke-width="2"/><text x="55" y="112" font-size="23" font-weight="800" fill="#142033">1 · Read source relation</text>
<path d="M80 190 H315 V305 Q315 335 285 335 H110 Q80 335 80 305 Z" fill="#dfe4ec" stroke="#142033" stroke-width="4"/><path d="M80 305 Q80 335 110 335 H285 Q315 335 315 305" fill="none" stroke="#08765b" stroke-width="12"/><text x="90" y="165" font-size="18" fill="#58667a">sharp target side</text><text x="92" y="385" font-size="18" fill="#08765b">existing finish family = template</text>
<line x1="390" y1="215" x2="505" y2="215" stroke="#225bd6" stroke-width="5" marker-end="url(#arrow2)"/>
<rect x="520" y="75" width="365" height="280" rx="16" fill="#eaf0ff" stroke="#225bd6" stroke-width="2"/><text x="545" y="112" font-size="23" font-weight="800" fill="#142033">2 · Mirror about z = −395</text><line x1="565" y1="220" x2="835" y2="220" stroke="#225bd6" stroke-width="4" stroke-dasharray="10 8"/><path d="M585 280 Q585 315 620 315 H790 Q825 315 825 280" fill="none" stroke="#08765b" stroke-width="12"/><path d="M585 160 Q585 125 620 125 H790 Q825 125 825 160" fill="none" stroke="#225bd6" stroke-width="12"/><text x="620" y="206" font-size="18" fill="#225bd6">symmetry plane</text>
<line x1="905" y1="215" x2="1020" y2="215" stroke="#225bd6" stroke-width="5" marker-end="url(#arrow2)"/>
<rect x="1035" y="75" width="355" height="280" rx="16" fill="#e7f6f0" stroke="#08765b" stroke-width="2"/><text x="1060" y="112" font-size="23" font-weight="800" fill="#142033">3 · Subtract only in ROI</text><path d="M1085 190 H1340 V305 Q1340 335 1310 335 H1115 Q1085 335 1085 305 Z" fill="#dfe4ec" stroke="#142033" stroke-width="4"/><path d="M1085 190 Q1085 160 1115 160 H1310 Q1340 160 1340 190" fill="none" stroke="#225bd6" stroke-width="12"/><path d="M1085 305 Q1085 335 1115 335 H1310 Q1340 335 1340 305" fill="none" stroke="#08765b" stroke-width="12"/><text x="1065" y="385" font-size="18" fill="#58667a">reference half and outside geometry unchanged</text>
</svg></div>
<div class="metrics">
<div class="metric"><h3>No edit</h3><span class="big">{scores["no_edit"]["diff_f1"]:.3f}</span><div class="bar"><i style="width:{scores["no_edit"]["diff_f1"] * 100:.1f}%"></i></div><dl><dt>Diff F1</dt><dd>{scores["no_edit"]["diff_f1"]:.6f}</dd><dt>Volume F1</dt><dd>{scores["no_edit"]["volumetric_f1"]:.6f}</dd><dt>Chamfer</dt><dd>{scores["no_edit"]["normalized_chamfer_similarity"]:.6f}</dd></dl></div>
<div class="metric"><h3>Old two-edge 5 mm</h3><span class="big">{scores["legacy_5mm_candidate"]["diff_f1"]:.3f}</span><div class="bar"><i style="width:{scores["legacy_5mm_candidate"]["diff_f1"] * 100:.1f}%"></i></div><dl><dt>Diff F1</dt><dd>{scores["legacy_5mm_candidate"]["diff_f1"]:.6f}</dd><dt>Volume F1</dt><dd>{scores["legacy_5mm_candidate"]["volumetric_f1"]:.6f}</dd><dt>Chamfer</dt><dd>{scores["legacy_5mm_candidate"]["normalized_chamfer_similarity"]:.6f}</dd></dl></div>
<div class="metric"><h3>Bounded symmetry copy</h3><span class="big">{scores["symmetry_copy_candidate"]["diff_f1"]:.3f}</span><div class="bar"><i style="width:{scores["symmetry_copy_candidate"]["diff_f1"] * 100:.1f}%"></i></div><dl><dt>Diff F1</dt><dd>{scores["symmetry_copy_candidate"]["diff_f1"]:.6f}</dd><dt>Volume F1</dt><dd>{scores["symmetry_copy_candidate"]["volumetric_f1"]:.6f}</dd><dt>Chamfer</dt><dd>{scores["symmetry_copy_candidate"]["normalized_chamfer_similarity"]:.6f}</dd></dl></div>
</div>
<div class="grid3">
{_figure(assets["rounding_source_iso"], "Source — isometric", "The source geometry supplies the reference finish family; no scalar radius is estimated from pixels.")}
{_figure(assets["rounding_candidate_iso"], "Symmetry-copy candidate", "One valid solid, bounded material removal, and zero deterministic mismatch inside the declared target region.")}
{_figure(assets["rounding_reference_iso"], "Human reference — isometric", "The remaining small B-rep difference is around a local 5 mm corner junction; the coarse edit intent and dominant geometry match.")}
</div>
<div class="callout red"><b>Do not quote 0.983962 as a leaderboard estimate.</b> The score measures whether the new hand mechanism can realize the diagnosed correspondence. A fresh frozen case is still required to test whether the eye/planner can choose this operation and region without reference leakage.</div>
</div></section>

<section id="control"><div class="wrap"><h2>Synthetic control — the operation is not whistle-specific code</h2>
<p class="lede">A box has 2 mm fillets only on its lower four edges. The same public operation mirrors the B-rep finish family into the positive-z half and exactly matches the independently constructed two-sided result.</p>
{_request(synthetic["instruction"])}
<div class="grid2">
{_figure(assets["synthetic_source"], "One-sided source", "Only the negative-z edge family is rounded.")}
{_figure(assets["synthetic_candidate"], "Mirrored result", "The reference half remains unchanged and the target half matches its mirror; all 14 deterministic checks pass.")}
</div></div></section>

<section id="decision"><div class="wrap"><h2>Updated operation policy</h2>
<div class="decision">
<div class="card"><code>CORNER_SHARPEN</code><h3>Supports leave P on the same side</h3><p>Use kernel defeaturing to extend the two support surfaces to a sharp intersection, then verify every surviving support plane.</p></div>
<div class="card"><code>PLANAR_BRIDGE</code><h3>Supports leave P on opposite sides</h3><p>Replace the cylindrical transition with its arc–chord sweep; cut or fuse according to source-material occupancy.</p></div>
<div class="card"><code>AMBIGUOUS</code><h3>Local topology cannot prove either case</h3><p>Publish no candidate when rails, support sides, or selected clipping neighbors do not define a controlled reconstruction.</p></div>
<div class="card"><code>copy_edge_finish</code><h3>Use for “same as the other side”</h3><p>Reuse the source B-rep as a compound finish template through an explicit symmetry plane and bounded target region.</p></div>
</div>
<div class="callout"><b>Next implementation stage:</b> re-observe the reconstructed checkpoint, level the protruding face, resolve the horizontal transition edges for R20, and apply R5 only to the remaining eligible exterior edges.</div>
</div></section>
<footer><div class="wrap">Milestone 12C · 0 model calls · one actual 19-face reconstruction · two public-interface controls · one retained rounding diagnostic</div></footer>
</body></html>
"""
    REPORT.mkdir(parents=True, exist_ok=True)
    output = REPORT / "index.html"
    output.write_text(document, encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build_report())
