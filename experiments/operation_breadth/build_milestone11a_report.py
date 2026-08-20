#!/usr/bin/env python3
"""Build the visual Milestone 11A offline-replay report."""

from __future__ import annotations

import csv
import html
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "reports/milestone11a-offline-replay"
ASSETS = REPORT_DIR / "assets"
BATCH = REPO_ROOT / "experiments/bottleneck_study/batches/batch_B.csv"
SOURCE_VIEWS = REPO_ROOT / (
    "experiments/operation_breadth/artifacts/batch_b_terra_luna_v1/planner_views"
)
REPLAY_V1 = REPO_ROOT / (
    "experiments/operation_breadth/artifacts/milestone11a_offline_replay_v1"
)
BUTTON_V2 = REPO_ROOT / (
    "experiments/operation_breadth/artifacts/milestone11a_button_rebind_v2"
)

LABELS = {
    "B7A2N74ZJBF9MZHU_1770169445.8914912": "heatbreak-chamfer",
    "B7A2N74ZJBF9MZHU_1770169718.2982779": "nozzle-shorten",
    "B7A2N74ZJBF9MZHU_1770169975.851399": "mounting-redesign",
    "F332D3FXML85WLR2_1770208282.204381": "whistle-rounding",
    "F332D3FXML85WLR2_1770208371.265217": "whistle-rope-ring",
    "F332D3FXML85WLR2_1770208398.300075": "whistle-rebuild",
    "ZK22J6VYRKQ2RTFD_1758875163.609787": "bracket-hole-chamfer",
    "ZK22J6VYRKQ2RTFD_1758873912.731081": "bracket-rib",
    "ZK22J6VYRKQ2RTFD_1758874422.1403751": "bracket-hole-grooves",
    "B7A2N74ZJBF9MZHU_1770174133.012106": "lever-extension",
    "B7A2N74ZJBF9MZHU_1770174308.67968": "button-pair",
    "B7A2N74ZJBF9MZHU_1770174519.556716": "coffee-opening",
}


def _requests() -> dict[str, str]:
    with BATCH.open(newline="", encoding="utf-8") as handle:
        return {
            LABELS[row["request_id"]]: row["text"] for row in csv.DictReader(handle)
        }


def _copy(source: Path, name: str) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    target = ASSETS / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return f"assets/{name}"


def _source(label: str, index: int, view: str, name: str) -> str:
    return _copy(SOURCE_VIEWS / label / f"{index:02d}_{view}.png", name)


def _candidate(label: str, index: int, view: str, name: str) -> str:
    root = BUTTON_V2 if label == "button-pair" else REPLAY_V1
    return _copy(
        root / "obligation_execute/candidate_views" / label / f"{index:02d}_{view}.png",
        name,
    )


def _audit(relative: str, name: str, *, button: bool = False) -> str:
    root = BUTTON_V2 if button else REPLAY_V1
    return _copy(root / "obligation_execute/runs" / relative, name)


def _figure(path: str, caption: str, alt: str) -> str:
    return (
        f'<figure><a href="{path}"><img loading="lazy" src="{path}" '
        f'alt="{html.escape(alt, quote=True)}"></a><figcaption>{caption}</figcaption></figure>'
    )


def _request(text: str) -> str:
    return (
        '<div class="request"><span>Verbatim edit request</span>'
        f"<p>{html.escape(text)}</p></div>"
    )


def _table_task(title: str, request: str) -> str:
    return (
        f"<strong>{html.escape(title)}</strong>"
        f'<div class="table-request">{html.escape(request)}</div>'
    )


def _case(
    *,
    anchor: str,
    title: str,
    request: str,
    badges: str,
    verdict: str,
    boundary: str,
    evidence: str,
    figures: str = "",
) -> str:
    return f"""
<article class="case" id="{anchor}">
  <div class="case-head"><div><span class="eyebrow">Offline replay</span><h3>{title}</h3></div><div class="badges">{badges}</div></div>
  {_request(request)}
  <div class="diagnosis"><div><span>What happened</span><strong>{verdict}</strong></div><div><span>Dominant boundary</span><strong>{boundary}</strong></div></div>
  <p class="case-note">{evidence}</p>
  {figures}
</article>"""


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    ASSETS.mkdir(parents=True, exist_ok=True)
    requests = _requests()

    images = {
        "round_source": _source(
            "whistle-rounding", 6, "right", "rounding-source-right.png"
        ),
        "round_target": _audit(
            "whistle-rounding/target_audit_attempt_01/01_fillet_large_body_left_longitudinal_edges_01/05_left_handles.png",
            "rounding-target-left.png",
        ),
        "round_candidate": _candidate(
            "whistle-rounding", 6, "right", "rounding-candidate-right.png"
        ),
        "ring_source": _source(
            "whistle-rope-ring", 6, "right", "ring-source-right.png"
        ),
        "ring_candidate": _candidate(
            "whistle-rope-ring", 6, "right", "ring-candidate-right.png"
        ),
        "ring_iso_source": _source(
            "whistle-rope-ring", 0, "toprightiso", "ring-source-iso.png"
        ),
        "ring_iso_candidate": _candidate(
            "whistle-rope-ring", 0, "toprightiso", "ring-candidate-iso.png"
        ),
        "lever_source": _source("lever-extension", 3, "top", "lever-source-top.png"),
        "lever_target": _audit(
            "lever-extension/target_audit_attempt_01/01_extend_front_lever_50mm_01/03_top_handles.png",
            "lever-target-top.png",
        ),
        "lever_candidate": _candidate(
            "lever-extension", 3, "top", "lever-candidate-top.png"
        ),
        "button_source": _source("button-pair", 1, "front", "button-source-front.png"),
        "button_target": _audit(
            "button-pair/target_audit_attempt_01/01_copy_existing_button_pair_01/01_front_handles.png",
            "button-target-front.png",
            button=True,
        ),
        "button_candidate": _candidate(
            "button-pair", 1, "front", "button-candidate-front.png"
        ),
        "bracket_a": _audit(
            "bracket-hole-chamfer/target_audit_attempt_01/01_chamfer_primary_hole_rims_radius_1_3_01/00_toprightiso_handles.png",
            "bracket-target-group-a.png",
        ),
        "bracket_b": _audit(
            "bracket-hole-chamfer/target_audit_attempt_01/02_chamfer_primary_hole_rims_radius_1_4_01/00_toprightiso_handles.png",
            "bracket-target-group-b.png",
        ),
        "coffee_back": _source("coffee-opening", 2, "back", "coffee-source-back.png"),
        "coffee_iso": _source(
            "coffee-opening", 0, "toprightiso", "coffee-source-iso.png"
        ),
        "nozzle_source": _source("nozzle-shorten", 3, "top", "nozzle-source-top.png"),
        "nozzle_candidate": _candidate(
            "nozzle-shorten", 3, "top", "nozzle-candidate-top.png"
        ),
    }

    cases = "".join(
        (
            _case(
                anchor="button",
                title="Button pair — recovered",
                request=requests["button-pair"],
                badges='<span class="badge pass">CAD executed</span><span class="badge pass">visually plausible</span>',
                verdict="Two copies now appear above and below the original button.",
                boundary="Hand / topology rebinding fixed",
                evidence=(
                    "The copy step had always been semantically adequate. The generic executor rejected intended panel contact, then exact handle equality failed after a 0.000001 mm³ STEP round-trip drift. Attachment-preserving overlap, immediate step-output references, and tolerant unchanged-feature rebinding recover the stored plan without another model call."
                ),
                figures='<div class="triptych">'
                + _figure(
                    images["button_source"], "Source · front", "Original single button"
                )
                + _figure(
                    images["button_target"],
                    "Bound target · C01",
                    "Exact selected source button",
                )
                + _figure(
                    images["button_candidate"],
                    "Candidate · front",
                    "Three vertically spaced buttons",
                )
                + "</div>",
            ),
            _case(
                anchor="lever",
                title="Lever extension — recovered",
                request=requests["lever-extension"],
                badges='<span class="badge pass">CAD executed</span><span class="badge pass">visually plausible</span>',
                verdict="The highlighted free end moves outward by 50 mm while retaining the lever section.",
                boundary="Parameter dialect fixed",
                evidence=(
                    "The stored plan selected the correct terminal face but wrote ‘signed distance_mm’. Canonical normalization converts that exact value to distance_mm. Color is still absent from the STEP render, so geometric phrase + marker evidence—not ‘black’—did the target work."
                ),
                figures='<div class="triptych">'
                + _figure(
                    images["lever_source"], "Source · top", "Original lever length"
                )
                + _figure(
                    images["lever_target"],
                    "Bound face · C01",
                    "Exact terminal face selected for extension",
                )
                + _figure(
                    images["lever_candidate"],
                    "Candidate · top",
                    "Lever extended by 50 mm",
                )
                + "</div>",
            ),
            _case(
                anchor="ring",
                title="Whistle rope ring — hand fixed, meaning still wrong",
                request=requests["whistle-rope-ring"],
                badges='<span class="badge pass">CAD executed</span><span class="badge fail">visual mismatch</span>',
                verdict="The tube primitive is valid, but it is embedded around an existing side opening—not an external hanging loop.",
                boundary="Eye / spatial semantic placement",
                evidence=(
                    "The compiler now converts tool_primitive, nested dimensions, center placement, diameters, and axis into the executor dialect. That proves the hand can build and fuse the ring. It also exposes the real failure: the selected surface and tangency direction put the ring into existing geometry. More parameter adapters cannot correct that semantic placement."
                ),
                figures='<div class="quad">'
                + _figure(
                    images["ring_source"], "Source · right", "Source whistle side"
                )
                + _figure(
                    images["ring_candidate"],
                    "Candidate · right",
                    "Embedded tube around existing opening",
                )
                + _figure(
                    images["ring_iso_source"],
                    "Source · isometric",
                    "Source whistle isometric",
                )
                + _figure(
                    images["ring_iso_candidate"],
                    "Candidate · isometric",
                    "Ring candidate is not externally legible",
                )
                + "</div>",
            ),
            _case(
                anchor="rounding",
                title="Whistle rounding — executed, correspondence still to confirm",
                request=requests["whistle-rounding"],
                badges='<span class="badge pass">CAD executed</span><span class="badge warn">human review needed</span>',
                verdict="Both selected longitudinal edges accept R5 and the right-view silhouette becomes rounded.",
                boundary="Semantic target correspondence",
                evidence=(
                    "This is no longer an invisible coordinate claim: the exact two edges are highlighted before execution. The candidate now appears consistent with mirroring the rounded side, but the harness still has no deterministic one-to-one proof that these are the counterparts of the existing opposite-side radius family."
                ),
                figures='<div class="triptych">'
                + _figure(
                    images["round_source"],
                    "Source · right",
                    "Flat-side source silhouette",
                )
                + _figure(
                    images["round_target"],
                    "Two bound edges · C01/C02",
                    "Exact selected whistle edges",
                )
                + _figure(
                    images["round_candidate"],
                    "Candidate · right",
                    "Rounded candidate silhouette",
                )
                + "</div>",
            ),
            _case(
                anchor="bracket",
                title="Bracket hole chamfer — target visible, kernel fails",
                request=requests["bracket-hole-chamfer"],
                badges='<span class="badge fail">no candidate</span><span class="badge warn">16 edges audited</span>',
                verdict="The compiler binds two eight-edge circular groups; CadQuery rejects the 0.2 mm joint chamfer.",
                boundary="Hand / CAD kernel feasibility",
                evidence=(
                    "The old report could not show whether hole edges were even selected. These overlays answer that question. They also reveal that radius-only grouping may include rims the human would not group together. The next hand experiment is per-hole or per-edge chamfer execution—not another VLM rerun."
                ),
                figures='<div class="pair">'
                + _figure(
                    images["bracket_a"],
                    "Radius group A · 8 edges",
                    "First exact bracket edge group",
                )
                + _figure(
                    images["bracket_b"],
                    "Radius group B · 8 edges",
                    "Second exact bracket edge group",
                )
                + "</div>",
            ),
            _case(
                anchor="coffee",
                title="Coffee opening — dialect fixed, cutter is in empty space",
                request=requests["coffee-opening"],
                badges='<span class="badge fail">no candidate</span><span class="badge warn">compiled 6 cuts</span>',
                verdict="The first 180 × 100 × 30 mm tool has zero intersection with the selected housing.",
                boundary="Eye / camera-to-world spatial grounding",
                evidence=(
                    "All six nested tool primitives now compile. Execution then proves that the assumed ‘rear = +Z’ placement is false for the chosen local region. The selected housing spans Z≈0…320 mm, while the declared tool spans Z≈254…284 mm; at its chosen X/Y footprint that volume is empty. This is not a missing boolean operation. The back view must be bound to a physical face and tool overlap must be checked before execution."
                ),
                figures='<div class="pair">'
                + _figure(
                    images["coffee_back"],
                    "Supplied source · back",
                    "Back camera view that must drive face binding",
                )
                + _figure(
                    images["coffee_iso"],
                    "Supplied source · isometric",
                    "Coffee machine source isometric",
                )
                + '</div><div class="axis-diagram"><div><b>Chosen housing Z</b><span>0</span><i></i><span>320 mm</span></div><div class="tool-axis"><b>Declared cutter Z</b><span>254</span><i></i><span>284 mm</span></div><p>Numerically inside the global bounding box, but geometrically in empty space at the chosen X/Y footprint → intersection volume = 0.</p></div>',
            ),
            _case(
                anchor="nozzle",
                title="Nozzle shortening — deterministic success, visually subtle",
                request=requests["nozzle-shorten"],
                badges='<span class="badge pass">CAD executed</span><span class="badge pass">exact parameter retained</span>',
                verdict="The selected threaded terminal face moves inward by exactly 1 mm.",
                boundary="No new blocker found",
                evidence=(
                    "A 1 mm change is not reliably measurable in these fitted renders. The report therefore does not ask a VLM or human to estimate it from pixels: the execution trace checks the canonical −1.0 mm offset and fresh STEP validity deterministically."
                ),
                figures='<div class="pair subtle">'
                + _figure(images["nozzle_source"], "Source · top", "Nozzle source view")
                + _figure(
                    images["nozzle_candidate"],
                    "Candidate · top",
                    "One millimetre shortened nozzle candidate",
                )
                + "</div>",
            ),
        )
    )

    html_text = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 11A — offline CAD harness replay</title>
<style>
:root{{--ink:#17202a;--muted:#5d6875;--line:#d5dde5;--paper:#f3f6f8;--card:#fff;--navy:#10243f;--blue:#1d63d7;--green:#167451;--amber:#a65f08;--red:#b62f35;--violet:#7139c6}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}a{{color:var(--blue)}}img{{display:block;width:100%;height:auto;background:#fff}}.wrap{{width:min(1540px,calc(100% - 40px));margin:auto}}
header{{padding:54px 0 44px;background:linear-gradient(135deg,#0d1d32,#173d68 58%,#0d6c78);color:#fff}}h1{{font-size:clamp(2.4rem,5vw,4.8rem);line-height:1.02;margin:.15em 0;max-width:1150px}}header p{{max-width:980px;color:#dbe9f6;font-size:1.2rem}}.eyebrow,.kicker{{font-size:.76rem;letter-spacing:.12em;text-transform:uppercase;font-weight:850}}.scope{{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}}.scope span{{border:1px solid #ffffff3e;border-radius:99px;padding:7px 11px;background:#ffffff0c}}
nav{{position:sticky;top:0;z-index:5;background:#ffffffed;border-bottom:1px solid var(--line);backdrop-filter:blur(12px)}}nav .wrap{{display:flex;gap:22px;overflow:auto;padding:12px 0}}nav a{{text-decoration:none;color:var(--ink);font-size:.9rem;font-weight:750;white-space:nowrap}}
section{{padding:54px 0}}section.alt{{background:#e9eff4}}.stats{{display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin-top:-25px;position:relative}}.stat{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:21px;box-shadow:0 8px 24px #17304f12}}.stat strong{{display:block;font-size:2.25rem;line-height:1;color:var(--navy)}}.stat span{{display:block;font-weight:800;margin-top:8px}}.stat small{{display:block;color:var(--muted);margin-top:5px}}.section-head{{max-width:1000px;margin:30px 0}}.section-head h2{{font-size:clamp(1.8rem,3vw,2.9rem);line-height:1.1;margin:.18em 0}}.section-head p{{font-size:1.08rem;color:var(--muted)}}.callout{{padding:24px;border-radius:14px;background:var(--navy);color:#fff;font-size:1.14rem}}
.diagram{{background:#fff;border:1px solid var(--line);border-radius:16px;padding:20px;overflow:auto}}.diagram img{{min-width:980px}}.legend{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:18px}}.legend>div{{background:#fff;border:1px solid var(--line);border-left:5px solid var(--blue);border-radius:10px;padding:17px}}.legend>div:nth-child(2){{border-left-color:var(--amber)}}.legend>div:nth-child(3){{border-left-color:var(--red)}}.legend strong{{display:block}}.legend span{{color:var(--muted)}}
.table-wrap{{overflow:auto;background:#fff;border:1px solid var(--line);border-radius:14px}}table{{border-collapse:collapse;width:100%;min-width:1100px}}th,td{{text-align:left;padding:12px 14px;border-bottom:1px solid var(--line);vertical-align:top}}th{{background:#f6f8fa;font-size:.77rem;text-transform:uppercase;letter-spacing:.07em}}.table-request{{min-width:320px;margin-top:7px;color:var(--muted);font-size:.88rem;line-height:1.42}}.badge{{display:inline-block;border-radius:99px;padding:5px 9px;font-size:.76rem;font-weight:850;background:#eef1f4;color:#46515c}}.badge.pass{{background:#dbf2e7;color:#075b3d}}.badge.warn{{background:#fff0d7;color:#835000}}.badge.fail{{background:#fae1e3;color:#8d2027}}.badge.info{{background:#e8effd;color:#194d9c}}
.case{{margin:28px 0;background:#fff;border:1px solid var(--line);border-radius:17px;padding:26px;box-shadow:0 8px 24px #17304f0d}}.case-head{{display:flex;justify-content:space-between;gap:24px;align-items:start}}.case h3{{font-size:1.85rem;margin:.15em 0}}.badges{{display:flex;justify-content:flex-end;gap:7px;flex-wrap:wrap}}.request{{margin:18px 0 20px;border-left:5px solid var(--blue);background:#edf4ff;padding:16px 18px}}.request span{{font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;font-weight:900;color:var(--blue)}}.request p{{font-size:1.08rem;font-weight:680;margin:6px 0 0}}.diagnosis{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px}}.diagnosis>div{{border:1px solid var(--line);border-radius:10px;padding:14px;background:#f7f9fb}}.diagnosis span,.diagnosis strong{{display:block}}.diagnosis span{{font-size:.75rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:850}}.diagnosis strong{{margin-top:5px}}.case-note{{max-width:1150px;color:#384552}}
.triptych{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}.pair,.quad{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}}figure{{margin:0;border:1px solid var(--line);background:#fff;overflow:hidden}}figure img{{aspect-ratio:1/1;object-fit:contain}}figcaption{{padding:10px 12px;background:#f1f5f7;font-weight:850;font-size:.82rem;text-transform:uppercase;letter-spacing:.05em}}.subtle img{{filter:contrast(1.03)}}
.clause-demo{{display:grid;grid-template-columns:1.2fr .8fr;gap:18px}}.ledger,.gate{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:22px}}.clause{{display:grid;grid-template-columns:44px 1fr auto;gap:10px;align-items:center;padding:12px;border-bottom:1px solid var(--line)}}.clause b{{display:grid;place-items:center;width:34px;height:34px;border-radius:50%;background:var(--navy);color:#fff}}.clause.missing{{background:#fff1f1}}.clause.blocked{{background:#fff5e7}}.gate .arrow{{font-size:2rem;color:var(--blue);text-align:center}}.gate-outcome{{border-radius:12px;padding:18px;background:#fae1e3;color:#7c1e24;font-weight:800}}.axis-diagram{{margin-top:16px;padding:20px;border:1px solid var(--line);border-radius:12px;background:#f8fafb}}.axis-diagram>div{{display:grid;grid-template-columns:170px 50px 1fr 70px;align-items:center;gap:10px;margin:9px 0}}.axis-diagram i{{height:12px;border-radius:9px;background:linear-gradient(90deg,#dce6f3,#6d8fb7)}}.axis-diagram .tool-axis i{{background:var(--red)}}.axis-diagram p{{color:var(--muted);margin-bottom:0}}
.next-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}.next{{background:#fff;border:1px solid var(--line);border-radius:13px;padding:19px}}.next b{{display:grid;place-items:center;width:32px;height:32px;border-radius:50%;background:var(--navy);color:#fff}}.next h3{{margin:.8em 0 .3em}}.next p{{color:var(--muted)}}footer{{padding:36px 0;color:var(--muted)}}
@media(max-width:1050px){{.stats{{grid-template-columns:repeat(2,1fr)}}.triptych{{grid-template-columns:1fr 1fr}}.next-grid,.legend{{grid-template-columns:1fr 1fr}}}}@media(max-width:720px){{.wrap{{width:min(100% - 22px,1540px)}}.stats,.triptych,.pair,.quad,.diagnosis,.clause-demo,.next-grid,.legend{{grid-template-columns:1fr}}.case{{padding:15px}}.case-head{{display:block}}.badges{{justify-content:flex-start}}.axis-diagram>div{{grid-template-columns:1fr}}}}
</style></head><body>
<header><div class="wrap"><span class="kicker">Milestone 11A · zero-API stored-plan replay</span><h1>The hand fixes recover three CAD paths—and expose two eye failures.</h1><p>The same stored GPT-5.6 Terra JSON is replayed through an obligation gate, bounded parameter dialect, exact target overlays, attachment-aware copies, and STEP-safe target rebinding. No new model calls and no reference edit access.</p><div class="scope"><span>12 Batch B requests</span><span>0 provider calls</span><span>ground truth closed</span><span>post-grounding overlays</span><span>fresh STEP round-trip</span></div></div></header>
<nav><div class="wrap"><a href="#result">Result</a><a href="#pipeline">Pipeline</a><a href="#ledger">Obligation gate</a><a href="#matrix">12-case matrix</a><a href="#visuals">Visual evidence</a><a href="#next">Next run</a></div></nav>
<main>
<section id="result"><div class="wrap"><div class="stats"><div class="stat"><strong>10/12</strong><span>stored plans compile</span><small>after bounded dialect normalization</small></div><div class="stat"><strong>5/12</strong><span>CAD candidates execute</span><small>including repaired button replay</small></div><div class="stat"><strong>3/5</strong><span>request-plausible</span><small>deterministic + visual audit</small></div><div class="stat"><strong>1</strong><span>false success prevented</span><small>multi-clause whistle rebuild</small></div><div class="stat"><strong>0</strong><span>new model calls</span><small>stored planner JSON only</small></div></div><div class="section-head"><span class="eyebrow">Bottom line</span><h2>The hand was materially weak—but it was not the ceiling.</h2><p>Parameter aliases and primitive normalization recover the lever and rope-ring CAD paths; tolerant topology rebinding recovers the button pair. Once those hand failures are removed, the ring and coffee examples still fail semantically because the plan places geometry in the wrong 3D region. The obligation gate separately blocks incomplete or under-specified requests before they become misleading geometry.</p></div><div class="callout">Do not read “5 executed” as “5 correct.” Execution proves that a typed CAD transaction completed; deterministic checks plus visual/request review reduce that set to three plausible edits, with whistle rounding still awaiting your edge-correspondence judgment.</div></div></section>

<section id="pipeline" class="alt"><div class="wrap"><div class="section-head"><span class="eyebrow">What Milestone 11A adds</span><h2>Five boundaries, each with its own evidence.</h2><p>The external seam remains Harness.run(EditTask, output_dir). The new logic is internal and deliberately small.</p></div><div class="diagram"><img src="assets/pipeline-boundaries.svg" alt="Request obligations flow through VLM planning, typed compilation, CAD execution, and verification"></div><div class="legend"><div><strong>Eye</strong><span>Understands the object, request, side, target, and intended placement.</span></div><div><strong>Harness / hand</strong><span>Normalizes parameters, binds exact B-rep targets, executes, reimports, and rebinds.</span></div><div><strong>Benchmark / audit</strong><span>Checks request completeness, geometry facts, and later official reference metrics.</span></div></div></div></section>

<section id="ledger"><div class="wrap"><div class="section-head"><span class="eyebrow">Why the obligation gate matters</span><h2>A valid step is no longer allowed to stand in for an incomplete request.</h2><p>The stored whistle-rebuild plan performed only the face-leveling clause. Previously it executed and was visually accepted. The ledger makes the omitted clauses explicit.</p></div><div class="clause-demo"><div class="ledger"><div class="clause"><b>O1</b><span>Level the protruding side step</span><span class="badge pass">mapped</span></div><div class="clause missing"><b>O2</b><span>Remove all existing chamfers and radii</span><span class="badge fail">missing</span></div><div class="clause missing"><b>O3</b><span>Apply R20 at horizontal transition edges</span><span class="badge fail">missing</span></div><div class="clause missing"><b>O4</b><span>Apply R5 to other intended edges</span><span class="badge fail">missing</span></div></div><div class="gate"><h3>Gate result</h3><div class="arrow">↓</div><div class="gate-outcome">Stop at obligation coverage. Do not execute a partial edit and do not ask a coarse VLM to approve it.</div></div></div></div></section>

<section id="matrix" class="alt"><div class="wrap"><div class="section-head"><span class="eyebrow">All 12 requests</span><h2>Final offline boundary classification.</h2><p>The button row uses the focused v2 replay after the measured STEP-round-trip rebinding fix. Ground truth remains unopened.</p></div><div class="table-wrap"><table><thead><tr><th>Case</th><th>Old result</th><th>Milestone 11A</th><th>Actual root boundary</th><th>Interpretation</th></tr></thead><tbody>
<tr><td>{_table_task("Heatbreak chamfer", requests["heatbreak-chamfer"])}</td><td>Grounding fail</td><td><span class="badge fail">Feature binding</span></td><td>Eye / inventory</td><td>Selected owner exposes no matching edge; matching chamfer size also remains unbound.</td></tr>
<tr><td>{_table_task("Nozzle shorten", requests["nozzle-shorten"])}</td><td>Executed</td><td><span class="badge pass">Executed</span></td><td>Pass</td><td>Exact −1 mm offset remains deterministic; pixels are not used as a ruler.</td></tr>
<tr><td>{_table_task("Mounting redesign", requests["mounting-redesign"])}</td><td>Execution fail</td><td><span class="badge fail">Obligation stop</span></td><td>Missing reference/design mapping</td><td>No executable four-point correspondence; symbolic dimensions no longer reach the kernel.</td></tr>
<tr><td>{_table_task("Whistle rounding", requests["whistle-rounding"])}</td><td>Executed</td><td><span class="badge warn">Executed; review</span></td><td>Eye / correspondence proof</td><td>Two exact edges round successfully; opposite-side equivalence remains unproven.</td></tr>
<tr><td>{_table_task("Whistle rope ring", requests["whistle-rope-ring"])}</td><td>Execution fail</td><td><span class="badge fail">Executed; wrong placement</span></td><td>Eye / 3D placement</td><td>The hand builds the tube, exposing that the plan embeds it around an existing opening.</td></tr>
<tr><td>{_table_task("Whistle rebuild", requests["whistle-rebuild"])}</td><td>False accepted</td><td><span class="badge pass">Correctly blocked</span></td><td>Planner request decomposition</td><td>Three of four obligations have no steps.</td></tr>
<tr><td>{_table_task("Bracket hole chamfer", requests["bracket-hole-chamfer"])}</td><td>Execution fail</td><td><span class="badge fail">Kernel fail</span></td><td>Hand / CadQuery</td><td>Sixteen exact edges are visible; joint chamfer still fails.</td></tr>
<tr><td>{_table_task("Bracket rib", requests["bracket-rib"])}</td><td>Verification fail</td><td><span class="badge pass">Clarification</span></td><td>Missing mechanical design intent</td><td>No weak junction/load path or rib endpoints are specified.</td></tr>
<tr><td>{_table_task("Bracket hole + grooves", requests["bracket-hole-grooves"])}</td><td>Execution fail</td><td><span class="badge pass">Correctly blocked</span></td><td>Prompt ambiguity + omission</td><td>Grooves are omitted and hole placement is invented.</td></tr>
<tr><td>{_table_task("Lever extension", requests["lever-extension"])}</td><td>Grounding fail</td><td><span class="badge pass">Executed</span></td><td>Hand parameter dialect</td><td>Exact stored value is normalized; selected face is now visible.</td></tr>
<tr><td>{_table_task("Button pair", requests["button-pair"])}</td><td>Execution fail</td><td><span class="badge pass">Executed</span></td><td>Hand topology/dataflow</td><td>Attachment overlap, step outputs, and 0.000001 mm³ round-trip drift are handled.</td></tr>
<tr><td>{_table_task("Coffee opening", requests["coffee-opening"])}</td><td>Grounding fail</td><td><span class="badge fail">Zero-intersection cut</span></td><td>Eye / camera-to-world grounding</td><td>All six tools compile, but the first declared rear cut occupies empty space.</td></tr>
</tbody></table></div></div></section>

<section id="visuals"><div class="wrap"><div class="section-head"><span class="eyebrow">Request-first visual evidence</span><h2>Execution, target selection, and human meaning are shown separately.</h2><p>Every case below puts the original request before the images. Open any render for its full-resolution view.</p></div>{cases}</div></section>

<section id="next" class="alt"><div class="wrap"><div class="section-head"><span class="eyebrow">Recommended next move</span><h2>One focused hand test, then rerun the same Batch B.</h2><p>Do not expand to Batch C yet. The current evidence supports a narrow final offline improvement and then a paid same-batch comparison.</p></div><div class="next-grid"><div class="next"><b>1</b><h3>Tool-overlap preflight</h3><p>Reject or repair zero-intersection boolean tools before expensive execution. Emit a spatial diagnostic, not a generic kernel failure.</p></div><div class="next"><b>2</b><h3>Relation-aware grounding</h3><p>Represent “opposite side,” “rear face,” “external tangent,” and “connect these regions” as geometric relations that can be audited.</p></div><div class="next"><b>3</b><h3>Chamfer isolation probe</h3><p>Try the exact bracket edges per hole and per edge to separate bad grouping from a CadQuery/Fusion kernel difference.</p></div><div class="next"><b>4</b><h3>Paid Batch B rerun</h3><p>Use direct PlanDraft + obligation ledger + target overlays. Compare against these immutable stored-plan replays before touching Batch C.</p></div></div><div class="callout">The highest-value novelty is now clearer: a CAD harness should verify request coverage and geometric relations—not merely JSON validity and final-image plausibility.</div></div></section>
</main><footer><div class="wrap">Milestone 11A · stored-plan replay · no new provider calls · no ground-truth or Batch D access · generated 2026-08-16</div></footer></body></html>"""
    (REPORT_DIR / "index.html").write_text(html_text, encoding="utf-8")


if __name__ == "__main__":
    main()
