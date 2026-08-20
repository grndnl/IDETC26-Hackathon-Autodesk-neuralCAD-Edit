"""Build the visual Milestone 12 technical report."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
ARTIFACTS = EXPERIMENT / "artifacts" / "milestone12_semantic_operations_v1"
REPORT = ROOT / "reports" / "semantic-operations-v1"
ASSETS = REPORT / "assets"


def _copy(source: Path, name: str) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    ASSETS.mkdir(parents=True, exist_ok=True)
    destination = ASSETS / name
    shutil.copyfile(source, destination)
    return f"assets/{name}"


def _case(summary: dict, label: str) -> dict:
    return next(record for record in summary["cases"] if record["label"] == label)


def build_report() -> Path:
    summary = json.loads((ARTIFACTS / "summary.json").read_text(encoding="utf-8"))
    ring = _case(summary, "whistle-attached-rope-ring")
    removal = _case(summary, "whistle-remove-legacy-finishes")
    REPORT.mkdir(parents=True, exist_ok=True)

    ring_root = ARTIFACTS / "runs" / "whistle-attached-rope-ring"
    removal_root = ARTIFACTS / "runs" / "whistle-remove-legacy-finishes"
    synthetic_ring = ARTIFACTS / "runs" / "synthetic-attached-ring"
    synthetic_fillet = ARTIFACTS / "runs" / "synthetic-remove-fillet"
    synthetic_chamfer = ARTIFACTS / "runs" / "synthetic-remove-chamfer"
    assets = {
        "ring_target": _copy(
            ring_root
            / "target_audit_attempt_01/01_attach_rope_ring_01/05_left_handles.png",
            "ring-target-rear-face.png",
        ),
        "ring_source": _copy(
            ring_root / "comparison_views/source/04_bottom.png",
            "ring-source-bottom.png",
        ),
        "ring_candidate": _copy(
            ring_root / "comparison_views/candidate/04_bottom.png",
            "ring-candidate-bottom.png",
        ),
        "ring_candidate_iso": _copy(
            ring_root / "comparison_views/candidate/00_toprightiso.png",
            "ring-candidate-iso.png",
        ),
        "remove_targets_a": _copy(
            removal_root
            / "target_audit_attempt_01/01_remove_legacy_finishes_01/00_toprightiso_handles.png",
            "remove-targets-a.png",
        ),
        "remove_targets_b": _copy(
            removal_root
            / "target_audit_attempt_01/01_remove_legacy_finishes_02/00_toprightiso_handles.png",
            "remove-targets-b.png",
        ),
        "remove_source": _copy(
            removal_root / "comparison_views/source/00_toprightiso.png",
            "remove-source-iso.png",
        ),
        "remove_candidate": _copy(
            removal_root / "comparison_views/candidate/00_toprightiso.png",
            "remove-candidate-iso.png",
        ),
        "synthetic_ring": _copy(
            synthetic_ring / "comparison_views/candidate/00_toprightiso.png",
            "synthetic-ring.png",
        ),
        "synthetic_fillet_source": _copy(
            synthetic_fillet / "comparison_views/source/00_toprightiso.png",
            "synthetic-fillet-source.png",
        ),
        "synthetic_fillet_candidate": _copy(
            synthetic_fillet / "comparison_views/candidate/00_toprightiso.png",
            "synthetic-fillet-candidate.png",
        ),
        "synthetic_chamfer_source": _copy(
            synthetic_chamfer / "comparison_views/source/00_toprightiso.png",
            "synthetic-chamfer-source.png",
        ),
        "synthetic_chamfer_candidate": _copy(
            synthetic_chamfer / "comparison_views/candidate/00_toprightiso.png",
            "synthetic-chamfer-candidate.png",
        ),
    }
    ring_request = html.escape(ring["instruction"])
    removal_request = html.escape(removal["instruction"])
    overlap = ring["applied_parameters"]["attachment_overlap_volume_mm3"]
    center = ring["applied_parameters"]["resolved_feature_center_xyz_mm"]

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Milestone 12 — Semantic CAD operations</title>
<style>
:root {{ --ink:#172033; --muted:#5d687c; --line:#d9dfeb; --paper:#f5f7fb;
  --panel:#ffffff; --blue:#2856d8; --blue-soft:#edf2ff; --orange:#df7100;
  --orange-soft:#fff2df; --green:#087b5b; --green-soft:#e8f7f2; --red:#b43b45; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--paper); color:var(--ink); font-family:Inter,Segoe UI,Arial,sans-serif; line-height:1.55; }}
header {{ background:#111a2b; color:white; padding:54px 28px 46px; }}
.wrap {{ width:min(1480px, calc(100% - 48px)); margin:0 auto; }}
.kicker {{ color:#8fb2ff; font-weight:750; letter-spacing:.12em; text-transform:uppercase; font-size:13px; }}
h1 {{ font-size:clamp(36px,5vw,70px); line-height:1.02; max-width:1120px; margin:14px 0 18px; letter-spacing:-.035em; }}
header p {{ max-width:980px; color:#cad4e8; font-size:20px; margin:0; }}
nav {{ position:sticky; top:0; z-index:20; background:rgba(255,255,255,.96); border-bottom:1px solid var(--line); backdrop-filter:blur(10px); }}
nav .wrap {{ display:flex; gap:22px; padding:12px 0; overflow:auto; }}
nav a {{ color:var(--ink); text-decoration:none; font-size:14px; font-weight:700; white-space:nowrap; }}
section {{ padding:58px 0; }}
section + section {{ border-top:1px solid var(--line); }}
h2 {{ font-size:clamp(29px,3vw,44px); line-height:1.12; letter-spacing:-.025em; margin:0 0 14px; }}
h3 {{ font-size:24px; margin:0 0 10px; }}
.lede {{ max-width:950px; color:var(--muted); font-size:19px; margin:0 0 28px; }}
.verdict {{ display:grid; grid-template-columns:repeat(3,1fr); gap:18px; margin-top:28px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:22px; box-shadow:0 8px 24px rgba(20,30,50,.04); }}
.card strong {{ display:block; font-size:24px; margin-bottom:5px; }}
.card p {{ margin:0; color:var(--muted); }}
.pass {{ border-top:5px solid var(--green); }} .open {{ border-top:5px solid var(--orange); }}
.request {{ background:#111a2b; color:#f5f7fb; border-radius:14px; padding:22px 25px; margin:28px 0 24px; font-size:18px; }}
.request span {{ display:block; color:#8fb2ff; text-transform:uppercase; letter-spacing:.1em; font-size:12px; font-weight:800; margin-bottom:8px; }}
.request p {{ margin:0; }}
.figure-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:20px; margin:22px 0 30px; align-items:start; }}
figure {{ margin:0; background:white; border:1px solid var(--line); border-radius:14px; overflow:hidden; }}
figure img {{ display:block; width:100%; height:auto; background:white; }}
figcaption {{ border-top:1px solid var(--line); padding:13px 16px; color:var(--muted); font-size:14px; }}
figcaption b {{ color:var(--ink); }}
.single {{ max-width:1040px; margin:22px auto 30px; }}
.flow {{ display:grid; grid-template-columns:1fr auto 1fr auto 1fr auto 1fr; gap:12px; align-items:center; margin:30px 0; }}
.node {{ min-height:128px; background:white; border:1px solid var(--line); border-radius:14px; padding:18px; }}
.node b {{ color:var(--blue); display:block; margin-bottom:7px; }}
.arrow {{ font-size:32px; color:var(--blue); font-weight:800; }}
.facts {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:22px 0 30px; }}
.fact {{ background:var(--blue-soft); border-radius:12px; padding:16px; }}
.fact span {{ display:block; color:var(--muted); font-size:13px; }}
.fact strong {{ font-size:20px; }}
.callout {{ border-left:6px solid var(--orange); background:var(--orange-soft); padding:18px 21px; border-radius:8px; margin:24px 0; }}
.callout.green {{ border-color:var(--green); background:var(--green-soft); }}
.columns {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; }}
.columns ul, .next ol {{ margin:8px 0 0; padding-left:22px; }}
.columns li, .next li {{ margin:9px 0; }}
.controls {{ display:grid; grid-template-columns:repeat(3,1fr); gap:18px; }}
.controls .card {{ padding:14px; }}
.controls img {{ width:100%; border-radius:8px; border:1px solid var(--line); }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
.label {{ font-size:12px; font-weight:800; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; margin:7px 0; }}
footer {{ background:#111a2b; color:#cbd5e8; padding:30px 0; }}
code {{ background:#edf0f6; padding:.12em .35em; border-radius:5px; }}
@media (max-width:900px) {{ .verdict,.facts,.controls,.columns,.figure-grid {{ grid-template-columns:1fr; }} .flow {{ grid-template-columns:1fr; }} .arrow {{ transform:rotate(90deg); text-align:center; }} }}
</style>
</head>
<body>
<header><div class="wrap"><div class="kicker">Milestone 12 · executable hand study</div>
<h1>Attachment works. The actual whistle finish-removal output is retired.</h1>
<p>This corrected report preserves the original source-only evidence while separating valid controls from a later-discovered topology failure.</p></div></header>
<nav><div class="wrap"><a href="#result">Result</a><a href="#ring">Rope ring</a><a href="#remove">Finish removal</a><a href="#controls">Controls</a><a href="#next">Next</a></div></nav>

<section id="result"><div class="wrap"><h2>What is actually solved</h2>
<p class="lede">The two operations cross the same public harness seam as the earlier catalogue. The important qualification is that execution and semantic completeness are different outcomes.</p>
<div class="verdict">
<div class="card pass"><strong>Construct + attach: works</strong><p>A new ring is placed from a selected host-face frame, safely embedded, fused, re-imported, and checked.</p></div>
<div class="card pass"><strong>Synthetic remove + heal: works</strong><p>All-fillet and all-chamfer controls restore uniquely defined support-plane intersections.</p></div>
<div class="card open"><strong>Actual removal: rejected</strong><p>C10 bridges parallel offset support planes; the old valid-solid output erased an intentional step.</p></div>
</div>
<div class="flow">
<div class="node"><b>Semantic request</b>“Add a ring” or “remove old finishes”</div><div class="arrow">→</div>
<div class="node"><b>Grounded relation</b>Host face or complete finish group</div><div class="arrow">→</div>
<div class="node"><b>Deep operation</b>Placement / overlap / healing hidden inside</div><div class="arrow">→</div>
<div class="node"><b>Deterministic gate</b>Valid STEP, support preservation, solid count, topology, no-op, overlap</div>
</div>
<div class="callout"><b>Correction after human review:</b> the original run produced five kernel outputs, but only the attachment case and three synthetic controls remain valid evidence. The actual 19-face whistle output is retired. See the <a href="../finish-safety-symmetry-v1/index.html">Milestone 12B safety report</a>.</div>
</div></section>

<section id="ring"><div class="wrap"><h2>Case 1 — Whistle rope ring</h2>
<p class="lede">This is now treated as independent construction plus host-relative attachment, not as an extrusion or Boolean tool placed in raw world coordinates.</p>
<div class="request"><span>Verbatim edit request</span><p>{ring_request}</p></div>
<div class="figure-grid">
<figure><img src="{assets["ring_target"]}" alt="Selected rear whistle face highlighted"><figcaption><b>Selected host face.</b> The pale highlighted rear face is the attachment reference; the ring is not derived from an existing hole.</figcaption></figure>
<figure><img src="{assets["ring_candidate_iso"]}" alt="Whistle with attached rope ring in isometric view"><figcaption><b>Candidate, isometric.</b> The ring is external to the larger whistle body and fused at its rear.</figcaption></figure>
</div>
<div class="figure-grid">
<figure><img src="{assets["ring_source"]}" alt="Whistle source bottom view"><figcaption><b>Source — bottom view.</b> No hanging ring exists behind the larger body.</figcaption></figure>
<figure><img src="{assets["ring_candidate"]}" alt="Whistle candidate bottom view showing rope ring"><figcaption><b>Harness candidate — same camera.</b> The new 40 mm ring and its 20 mm opening are visually explicit.</figcaption></figure>
</div>
<div class="facts"><div class="fact"><span>Requested geometry</span><strong>Ø40 / Ø20 / 30 mm</strong></div>
<div class="fact"><span>Resolved ring centre</span><strong>{center[0]:.0f}, {center[1]:.0f}, {center[2]:.0f}</strong></div>
<div class="fact"><span>Host overlap</span><strong>{overlap:.3f} mm³</strong></div>
<div class="fact"><span>Connected output</span><strong>1 valid solid</strong></div></div>
<div class="callout"><b>Still an assumption:</b> the prompt asks for tangential contact, but exact tangency has zero material overlap. This run declares a 1 mm embed as the harness's robust attachment policy; it does not pretend that value came from the user.</div>
</div></section>

<section id="remove"><div class="wrap"><h2>Case 2 — Remove whistle fillets and chamfers</h2>
<p class="lede">Historical failure retained for diagnosis. The kernel returned a valid B-rep, but C10 had no unique defeatured continuation because its two support planes were parallel and 20.211192 mm apart.</p>
<div class="request"><span>Verbatim edit request</span><p>{removal_request}</p></div>
<div class="figure-grid">
<figure><img src="{assets["remove_targets_a"]}" alt="First highlighted whistle finish-face group"><figcaption><b>Target group A.</b> Orange surfaces cover large round transitions, corner blends, and narrow bevels.</figcaption></figure>
<figure><img src="{assets["remove_targets_b"]}" alt="Second highlighted whistle finish-face group"><figcaption><b>Target group B.</b> The remaining selected strips complete the mixed 19-face removal set.</figcaption></figure>
</div>
<div class="figure-grid">
<figure><img src="{assets["remove_source"]}" alt="Whistle before edge finish removal"><figcaption><b>Source.</b> Multiple old radii, corner blends, and chamfers shape the exterior.</figcaption></figure>
<figure><img src="{assets["remove_candidate"]}" alt="Retired whistle finish-removal output"><figcaption><b>Retired output — invalid edit.</b> OpenCascade extended one support plane across the step, collapsing the intended body even though the result remained one valid solid.</figcaption></figure>
</div>
<div class="facts"><div class="fact"><span>Selected mixed group</span><strong>19 faces</strong></div>
<div class="fact"><span>Kernel topology</span><strong>38 → 18 faces</strong></div>
<div class="fact"><span>Semantic status</span><strong>Rejected</strong></div>
<div class="fact"><span>New guard</span><strong>Stops on C10</strong></div></div>
<div class="callout"><b>Why validity was insufficient:</b> C10 sits between parallel offset supports. Extending either plane necessarily erases the other design level. The corrected executor publishes no candidate and requires explicit transition reconstruction.</div>
<div class="columns">
<div class="card"><h3>What safe removal now requires</h3><ul><li>Adjacent surviving supports must define a unique continuation.</li><li>Parallel offset support pairs stop before kernel execution.</li><li>Every adjacent planar support must remain coincident after healing.</li><li>Valid solid, changed volume, and fewer faces remain necessary but are not sufficient.</li></ul></div>
<div class="card"><h3>What still needs reconstruction</h3><ul><li>C10-class transitions need an explicit replacement profile or design relation.</li><li>The VLM should identify the coarse region and relation, not enumerate 19 topology handles.</li><li>The requested levelling, R20 transition, and R5 remaining-edge clauses remain separate operations.</li></ul></div>
</div>
</div></section>

<section id="controls"><div class="wrap"><h2>Synthetic controls isolate kernel capability</h2>
<p class="lede">These controls prove that failures on the whistle are not evidence that CadQuery or OpenCascade categorically cannot perform the operations.</p>
<div class="controls">
<div class="card"><div class="label">Construct + attach</div><img src="{assets["synthetic_ring"]}" alt="Synthetic ring attachment"><p>A face-relative ring fuses to one box solid while preserving its opening.</p></div>
<div class="card"><div class="label">Fillet removal</div><div class="pair"><img src="{assets["synthetic_fillet_source"]}" alt="Filleted box"><img src="{assets["synthetic_fillet_candidate"]}" alt="Restored sharp box"></div><p>One cylindrical seed expands across 20 equal-radius blend faces and restores the original six planes.</p></div>
<div class="card"><div class="label">Chamfer removal</div><div class="pair"><img src="{assets["synthetic_chamfer_source"]}" alt="Chamfered box"><img src="{assets["synthetic_chamfer_candidate"]}" alt="Restored sharp box"></div><p>An exact group of 20 planar chamfer faces restores the original six planes.</p></div>
</div></div></section>

<section id="next"><div class="wrap next"><h2>Next implementation step</h2>
<p class="lede">Do not apply new radii after an unsafe deletion. First make the transition semantics explicit, then continue the staged rebuild.</p>
<ol>
<li><b>Add explicit transition reconstruction.</b> A replacement profile or design dimension must decide how C10 bridges the two levels.</li>
<li><b>Add deferred selectors.</b> R20 and R5 target edges must resolve against the freshly re-observed reconstructed checkpoint.</li>
<li><b>Apply new radii as two explicit groups.</b> Transition-region horizontal edges receive R20; remaining eligible exterior edges receive R5.</li>
<li><b>Handle levelling separately.</b> Select and move the protruding face before claiming the complete whistle request.</li>
<li><b>Freeze and test source-only.</b> The follow-up must choose remove, copy, or reconstruct without seeing the human reference.</li>
</ol>
<div class="callout green"><b>Corrected bottleneck conclusion:</b> the hand can construct attachments and remove uniquely healable finishes. It cannot safely infer a replacement transition between offset supports. That case needs a richer operation contract, not a looser kernel call.</div>
</div></section>

<footer><div class="wrap">Milestone 12 · corrected after topology review · historical failed output retained for provenance</div></footer>
</body></html>"""
    index = REPORT / "index.html"
    index.write_text(document, encoding="utf-8")
    return index


if __name__ == "__main__":
    print(build_report())
