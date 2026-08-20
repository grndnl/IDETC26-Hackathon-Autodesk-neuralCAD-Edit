"""Build a large-image technical report for the complete finish pipeline."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageEnhance

REPOSITORY = Path(__file__).resolve().parents[2]
ARTIFACTS = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "milestone12d_finish_obligation_pipeline_v6"
)
REPORT = REPOSITORY / "reports" / "finish-obligation-pipeline-v6"
ASSETS = REPORT / "assets"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPOSITORY / candidate


def _copy(path: str | Path, name: str) -> str:
    source = _resolve(str(path))
    if not source.is_file():
        raise FileNotFoundError(source)
    ASSETS.mkdir(parents=True, exist_ok=True)
    target = ASSETS / name
    shutil.copy2(source, target)
    return f"assets/{name}"


def _view(summary: dict[str, Any], stage: str, index: int) -> Path:
    return _resolve(summary["views"][stage]["plain_views"][index])


def _gt_view(posthoc: dict[str, Any], index: int) -> Path:
    return _resolve(posthoc["human_reference_views"]["plain_views"][index])


def _difference_map(left: Path, right: Path, destination: Path) -> None:
    before = Image.open(left).convert("RGB")
    after = Image.open(right).convert("RGB")
    if before.size != after.size:
        after = after.resize(before.size, Image.Resampling.LANCZOS)
    difference = ImageChops.difference(before, after).convert("L")
    difference = ImageEnhance.Contrast(difference).enhance(4.0)
    mask = difference.point(lambda value: 0 if value < 18 else min(220, value * 3))
    background = Image.blend(before, after, 0.5)
    red = Image.new("RGB", before.size, (225, 29, 72))
    Image.composite(red, background, mask).save(destination)


def _request(text: str) -> str:
    return f"""
<div class="request">
  <div class="request-label">VERBATIM EDIT REQUEST</div>
  <p>{html.escape(text)}</p>
</div>"""


def _figure(path: str, title: str, caption: str) -> str:
    return f"""
<figure>
  <a href="{path}"><img loading="lazy" src="{path}" alt="{html.escape(title, quote=True)}"></a>
  <figcaption><strong>{html.escape(title)}</strong><span>{caption}</span></figcaption>
</figure>"""


def build_report() -> Path:
    summary = _load(ARTIFACTS / "summary.json")
    posthoc = _load(ARTIFACTS / "posthoc/scores.json")
    if not summary.get("source_only_request_complete"):
        raise RuntimeError("Refusing to report an obligation-incomplete candidate")
    if REPORT.exists():
        raise FileExistsError(f"Report output must be new: {REPORT}")
    ASSETS.mkdir(parents=True)

    images: dict[str, str] = {}
    for stage in ("source", "retired_m12c", "sharp", "levelled", "r20", "final"):
        for index, view_name in ((0, "iso"), (4, "bottom"), (6, "right")):
            images[f"{stage}_{view_name}"] = _copy(
                _view(summary, stage, index),
                f"{stage}-{view_name}.png",
            )
    for index, view_name in ((0, "iso"), (4, "bottom"), (6, "right")):
        images[f"gt_{view_name}"] = _copy(
            _gt_view(posthoc, index),
            f"human-reference-{view_name}.png",
        )
    final_step = _copy(summary["frozen_candidate"]["step_path"], "candidate.step")
    diff_iso = ASSETS / "final-vs-reference-difference-iso.png"
    diff_right = ASSETS / "final-vs-reference-difference-right.png"
    _difference_map(
        _view(summary, "final", 0),
        _gt_view(posthoc, 0),
        diff_iso,
    )
    _difference_map(
        _view(summary, "final", 6),
        _gt_view(posthoc, 6),
        diff_right,
    )
    images["diff_iso"] = "assets/final-vs-reference-difference-iso.png"
    images["diff_right"] = "assets/final-vs-reference-difference-right.png"

    scores = posthoc["scores"]
    final_score = scores["final"]
    final_facts = summary["facts"]["final"]
    gt_facts = posthoc["human_reference_facts"]
    naive_failure = summary["stages"]["naive_r5_control"]["execution_failure"]
    attempts = naive_failure.get("kernel_attempts", [])
    remove_applied = summary["stages"]["remove"]["executed_steps"][0][
        "applied_parameters"
    ]
    removed_finish_count = remove_applied["removed_face_count"]
    staged_steps = summary["stages"]["staged_r5"]["executed_steps"]
    bridge_edge_count = staged_steps[0]["applied_parameters"]["applied_edge_count"]
    other_edge_count = staged_steps[1]["applied_parameters"]["applied_edge_count"]
    direct_other_edge_count = staged_steps[1]["applied_parameters"][
        "direct_applied_edge_count"
    ]
    induced_other_edge_count = staged_steps[1]["applied_parameters"][
        "induced_resolved_edge_count"
    ]
    total_r5_edges = bridge_edge_count + other_edge_count
    final_surface_r5 = sum(
        item["count"]
        for item in final_facts["radius_surfaces"]
        if item["radius_mm"] == 5.0
    )
    gt_surface_r5 = sum(
        item["count"]
        for item in gt_facts["radius_surfaces"]
        if item["radius_mm"] == 5.0
    )
    metric_rows = "".join(
        f"""
        <tr><td>{label}</td><td>{values["normalized_chamfer_similarity"]:.6f}</td>
        <td>{values["volumetric_f1"]:.6f}</td><td>{values["diff_f1"]:.6f}</td></tr>"""
        for label, values in (
            ("No edit", scores["source"]),
            ("Retired M12C", scores["retired_m12c"]),
            ("Sharp checkpoint", scores["sharp"]),
            ("Levelled", scores["levelled"]),
            ("R20 checkpoint", scores["r20"]),
            ("Final harness", scores["final"]),
        )
    )
    obligations = "".join(
        f"""
        <div class="obligation pass">
          <span>{item["id"]}</span><div><strong>{html.escape(item["requirement"])}</strong>
          <small>deterministic gate: PASS</small></div>
        </div>"""
        for item in summary["obligations"]
    )
    request_block = _request(summary["instruction"])
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Milestone 12D v6 · Complete Finish Obligation Pipeline</title>
<style>
:root{{--ink:#162033;--muted:#5f6c80;--line:#d8deea;--paper:#f5f7fb;--card:#fff;
--blue:#1769e0;--cyan:#0f8fa6;--green:#14815b;--amber:#b36a08;--red:#c6374f;}}
*{{box-sizing:border-box}} html{{scroll-behavior:smooth}} body{{margin:0;background:var(--paper);
color:var(--ink);font:16px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
a{{color:var(--blue)}} .shell{{max-width:1500px;margin:auto;padding:28px 34px 80px}}
.hero{{background:linear-gradient(125deg,#101b33,#173b6d 58%,#116b7e);color:#fff;border-radius:22px;
padding:42px 46px;box-shadow:0 18px 55px #17213a25}} .eyebrow{{font:700 12px/1.2 ui-monospace,monospace;
letter-spacing:.14em;color:#8ee5ef}} h1{{font-size:clamp(34px,5vw,66px);line-height:1.02;margin:12px 0 20px;
max-width:1050px}} .lede{{font-size:21px;max-width:1020px;color:#dceafb}}
.scorebar{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:30px}} .score{{background:#ffffff12;
border:1px solid #ffffff2b;border-radius:14px;padding:17px}} .score b{{display:block;font-size:26px}}
.score span{{font-size:12px;letter-spacing:.08em;color:#bad6ed}} .warn{{margin-top:18px;padding:13px 16px;
border-left:4px solid #ffb74d;background:#ffb74d17;color:#fff3d8}}
nav{{display:flex;gap:8px;flex-wrap:wrap;margin:22px 0}} nav a{{text-decoration:none;background:#fff;border:1px solid var(--line);
border-radius:999px;padding:8px 13px;font-size:13px}} section{{margin-top:54px}} h2{{font-size:32px;line-height:1.15;margin:0 0 12px}}
.sub{{color:var(--muted);max-width:980px;font-size:18px}} .request{{background:#fff;border:2px solid #1d334f;
border-radius:16px;padding:22px 26px;margin:28px 0}} .request-label{{font:800 12px ui-monospace,monospace;
letter-spacing:.13em;color:var(--blue)}} .request p{{font-size:20px;line-height:1.48;margin:9px 0 0}}
.flow{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:25px 0}} .flow.three{{grid-template-columns:repeat(3,1fr)}} .flow .node{{position:relative;
background:#fff;border:1px solid var(--line);border-top:5px solid var(--blue);border-radius:14px;padding:18px;min-height:170px}}
.node .n{{font:800 12px ui-monospace,monospace;color:var(--blue)}} .node h3{{font-size:18px;margin:8px 0}}
.node p{{font-size:14px;color:var(--muted);margin:0}} .node:not(:last-child):after{{content:"→";position:absolute;
right:-19px;top:67px;z-index:3;color:var(--blue);font-size:24px;font-weight:900}}
.grid2{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}} .grid3{{display:grid;
grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}} figure{{margin:0;background:#fff;border:1px solid var(--line);
border-radius:16px;overflow:hidden;box-shadow:0 7px 25px #13213a0d}} figure img{{display:block;width:100%;height:auto;
background:#fff}} figcaption{{display:flex;flex-direction:column;gap:5px;padding:15px 17px}} figcaption span{{color:var(--muted);
font-size:14px}} .callout{{border-radius:16px;padding:22px 24px;margin:22px 0;background:#eaf3ff;border-left:5px solid var(--blue)}}
.callout.bad{{background:#fff0f2;border-color:var(--red)}} .callout.good{{background:#ebf8f3;border-color:var(--green)}}
.route{{display:grid;grid-template-columns:1fr 70px 1fr;gap:18px;align-items:stretch;margin:25px 0}}
.route-card{{background:#fff;border:1px solid var(--line);border-radius:16px;padding:22px}} .route-card.fail{{border-top:6px solid var(--red)}}
.route-card.pass{{border-top:6px solid var(--green)}} .arrow{{display:grid;place-items:center;font-size:36px;color:var(--blue)}}
.code{{font:14px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;background:#101827;color:#d6e7ff;border-radius:10px;padding:14px;margin-top:12px}}
.obligations{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}} .obligation{{display:flex;gap:14px;background:#fff;
border:1px solid var(--line);border-radius:13px;padding:16px}} .obligation>span{{display:grid;place-items:center;min-width:44px;height:44px;
border-radius:50%;background:#dff4ea;color:var(--green);font-weight:900}} .obligation small{{display:block;color:var(--green);margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#fff;border-radius:14px;overflow:hidden;border:1px solid var(--line)}}
th,td{{padding:13px 15px;text-align:left;border-bottom:1px solid var(--line)}} th{{background:#eaf0f8;font-size:12px;
letter-spacing:.06em}} tr:last-child td{{border-bottom:0}} .metric-good{{font-weight:800;color:var(--green)}}
.priority{{counter-reset:item;display:grid;gap:12px}} .priority>div{{background:#fff;border:1px solid var(--line);border-radius:14px;
padding:18px 20px}} .priority b{{color:var(--blue)}} footer{{margin-top:60px;color:var(--muted);font-size:13px}}
@media(max-width:1000px){{.scorebar,.flow,.grid3{{grid-template-columns:1fr 1fr}}.flow .node:after{{display:none}}}}
@media(max-width:720px){{.shell{{padding:16px}}.hero{{padding:28px 23px}}.scorebar,.flow,.grid2,.grid3,.obligations{{grid-template-columns:1fr}}
.route{{grid-template-columns:1fr}}.arrow{{transform:rotate(90deg)}}}}
</style>
</head>
<body><main class="shell">
<header class="hero">
  <div class="eyebrow">NEURALCAD-EDIT · MILESTONE 12D V6 · P1–P7</div>
  <h1>The full whistle finish request now executes.</h1>
  <p class="lede">The decisive improvement was not a better camera or a larger VLM. It was a relation-aware hand:
  preserve a selected tangent rail, re-observe topology after every feature, and schedule one compound R5 junction before the remaining edges.</p>
  <div class="scorebar">
    <div class="score"><b>{final_score["diff_f1"]:.6f}</b><span>DIFF F1</span></div>
    <div class="score"><b>{final_score["volumetric_f1"]:.6f}</b><span>VOLUME F1</span></div>
    <div class="score"><b>{final_score["normalized_chamfer_similarity"]:.6f}</b><span>NORMALIZED CHAMFER</span></div>
    <div class="score"><b>4 / 4</b><span>REQUEST OBLIGATIONS</span></div>
  </div>
  <div class="warn"><strong>Diagnostic, not holdout:</strong> the rail policy was developed after human feedback and reference diagnosis.
  The candidate was frozen before this scoring pass, but these numbers are mechanism evidence, not an unbiased benchmark estimate.</div>
</header>
<nav><a href="#request">Request</a><a href="#pipeline">Pipeline</a><a href="#visual">Visual stages</a>
<a href="#ordering">Kernel ordering</a><a href="#reference">Human reference</a><a href="#verdict">Bottleneck verdict</a><a href="#next">Next task</a></nav>

<section id="request"><h2>One request, four independent obligations</h2>
<p class="sub">The previous candidate satisfied only part of this sentence. This run keeps each clause auditable through execution.</p>
{request_block}
<div class="obligations">{obligations}</div></section>

<section id="pipeline"><h2>P1–P7 as one geometry transaction</h2>
<p class="sub">Every arrow means STEP export, fresh import, fresh inventory, and target re-resolution. No edge handle crosses a topology-changing boundary.</p>
<div class="flow">
  <div class="node"><div class="n">P1</div><h3>Inventory</h3><p>Replay 19 analyst-reviewed seeds, then source-complete exterior cylindrical finish anchors while excluding internal functional surfaces.</p></div>
  <div class="node"><div class="n">P2</div><h3>Sharp-base</h3><p>Remove {removed_finish_count} old finish faces. Opposite-support transitions use declared rails, never an automatic chord.</p></div>
  <div class="node"><div class="n">P3</div><h3>Level side</h3><p>Bind a bounded-face witness to the adjacent plane and sweep the exact target profile by 5 mm.</p></div>
  <div class="node"><div class="n">P4</div><h3>Exact R20</h3><p>Reimport, re-observe, and round the unique exterior concave shoulder pair atomically at 20 mm.</p></div>
</div>
<div class="flow three">
  <div class="node"><div class="n">P5</div><h3>Bridge R5</h3><p>Resolve the remaining compound-junction edge first and apply exact R5.</p></div>
  <div class="node"><div class="n">P6</div><h3>Other R5</h3><p>Reimport again: {direct_other_edge_count} edges receive direct exact R5; {induced_other_edge_count} adjacent target is consumed by those blends and verified absent after another STEP import.</p></div>
  <div class="node"><div class="n">P7</div><h3>Freeze + score</h3><p>Prove every obligation, freeze the candidate hash, and only then open the mapped human edit.</p></div>
</div></section>

<section id="visual"><h2>What changed — in actual CAD images</h2>
<p class="sub">Click any image for the full 1100 × 1100 render. The right-hand images are not diagrams; they are freshly imported STEP outputs.</p>
{request_block}
<div class="grid2">
{_figure(images["source_iso"], "Source", "The 5 mm side-level mismatch and several legacy finish families are still present.")}
{_figure(images["retired_m12c_iso"], "Retired M12C", "Automatic chord bridges leave the wrong transition and retain R30 surfaces. Diff F1: 0.177820.")}
</div>
<div class="callout bad"><strong>Why M12C was wrong.</strong> A valid solid was not enough. Its chord plane was chosen by the kernel,
not by the request, and the protruding underside remained at z = −450 mm.</div>
<div class="callout"><strong>Why v1–v5 are not final.</strong> V1 and V2 missed one exterior R10 source fillet; V3 exposed a 27-edge R5 kernel conflict; V4 retained a coordinate-specific O1 gate; and V5 still used coarse machine provenance plus an over-broad “bridge created” counter. V6 preserves the same successful geometry while making target origin, relation derivation, and verified-versus-created bridge evidence explicit.</div>
<div class="grid2">
{_figure(images["sharp_iso"], "P2 · Relation-restored sharp base", f"All {removed_finish_count} source legacy finish faces are gone; the two offset-support transitions preserve declared tangent rails.")}
{_figure(images["levelled_iso"], "P3 · Levelled checkpoint", "The large protruding underside is cut exactly 5 mm to the adjacent z = −445 mm plane.")}
</div>
<div class="grid2" style="margin-top:22px">
{_figure(images["r20_iso"], "P4 · R20 checkpoint", "Two exterior concave shoulder edges at the narrow/head junction receive exact R20.")}
{_figure(images["final_iso"], "P5–P6 · Final staged R5", f"{bridge_edge_count} compound-junction edge plus {other_edge_count} reobserved convex targets are resolved: {direct_other_edge_count} directly and {induced_other_edge_count} through adjacent exact-R5 topology. No target is excluded.")}
</div></section>

<section id="ordering"><h2>The important failure was scheduling, not radius</h2>
<p class="sub">The same R5 value and the same final convex target rule fail or succeed depending on whether the compound bridge is resolved first.</p>
<div class="route">
  <div class="route-card fail"><h3>Naive all-convex R5</h3><p>{other_edge_count} targets in one kernel feature immediately after R20.</p>
  <div class="code">R5({other_edge_count} convex edges) → {html.escape(naive_failure["error"])}<br>kernel attempts: {len(attempts)} · candidate: none</div></div>
  <div class="arrow">→</div>
  <div class="route-card pass"><h3>Harness-ordered R5</h3><p>Resolve the remaining concave bridge first, then freeze and audit every convex target before the second feature.</p>
  <div class="code">R5({bridge_edge_count} compound-junction edge) → STEP reimport<br>R5({direct_other_edge_count} direct edges) + {induced_other_edge_count} topology-resolved target<br>→ STEP reimport → 0 eligible sharp edges</div></div>
</div>
<div class="callout good"><strong>Result:</strong> all {total_r5_edges} R5 edge obligations are resolved. The kernel directly fillets {bridge_edge_count + direct_other_edge_count} at exactly 5 mm; {induced_other_edge_count} pre-edit edge disappears as a consequence of adjacent exact-R5 blends. There is no radius repair, excluded target, partial publication, or remaining exterior convex/concave planar-line target.</div></section>

<section id="reference"><h2>Frozen candidate versus the correct human edit</h2>
<p class="sub">The original report accidentally used a different whistle request as reference. This comparison uses request
<code>{summary["request_id"]}</code> and human edit <code>…1770211006.30196.step</code>.</p>
{request_block}
<div class="grid2">
{_figure(images["final_iso"], "Harness candidate · isometric", f"{final_facts['faces']} faces; {final_surface_r5} R5 surfaces; volume {final_facts['volume_mm3']:,.3f} mm³.")}
{_figure(images["gt_iso"], "Human reference · isometric", f"69 faces; {gt_surface_r5} R5 surfaces; volume {gt_facts['volume_mm3']:,.3f} mm³.")}
</div>
<div class="grid2" style="margin-top:22px">
{_figure(images["final_right"], "Harness candidate · right view", "The silhouette and finish layout are visually close, although the feature topology differs.")}
{_figure(images["gt_right"], "Human reference · right view", "The request-author edit uses fewer B-rep faces and a different blend decomposition.")}
</div>
<div class="grid2" style="margin-top:22px">
{_figure(images["diff_iso"], "Render difference · isometric", "Red highlights visible render disagreement, mainly in local blend decomposition.")}
{_figure(images["diff_right"], "Render difference · right view", "The central opening and several blend seams account for most remaining difference.")}
</div>
<h3 style="margin-top:30px">Competition metrics across the stages</h3>
<table><thead><tr><th>Candidate</th><th>Normalized Chamfer</th><th>Volume F1</th><th>Diff F1</th></tr></thead>
<tbody>{metric_rows}</tbody></table>
<div class="callout"><strong>Metric reading.</strong> Chamfer is already {scores["source"]["normalized_chamfer_similarity"]:.6f} for “no edit,” so it is weak for this case.
Diff F1 rises from {scores["source"]["diff_f1"]:.6f} to {final_score["diff_f1"]:.6f} and Volume F1 from {scores["source"]["volumetric_f1"]:.6f} to {final_score["volumetric_f1"]:.6f}; those two metrics do catch the actual edit.</div>
<p><a href="{final_step}">Download the frozen candidate STEP</a></p></section>

<section id="verdict"><h2>Bottleneck verdict</h2>
<div class="grid3">
  <div class="route-card"><h3>Eye / camera</h3><p><strong>Not tested in this run.</strong> No VLM call was made. Earlier camera ablations showed view choice was not the main ceiling, but this experiment cannot measure eye quality.</p></div>
  <div class="route-card"><h3>Hand / harness</h3><p><strong>Main recoverable bottleneck.</strong> Incomplete finish inventory, automatic chord reconstruction, and one-shot R5 all fail; typed coverage, relations, and topology-aware scheduling reach Diff F1 {final_score["diff_f1"]:.6f}.</p></div>
  <div class="route-card"><h3>Benchmark</h3><p><strong>No defect exposed here.</strong> Diff and Volume F1 rank the full candidate far above no-edit and M12C. Chamfer alone remains insufficiently discriminative.</p></div>
</div>
<div class="callout"><strong>What is still unproven:</strong> whether a VLM can choose the correct support rail and identify the compound bridge on fresh cases without analyst help.
That is now the highest-value uncertainty.</div></section>

<section id="next"><h2>Next big task: Relation Grounding Generalization</h2>
<p class="sub">Stop tuning this opened whistle reference. Freeze the new relation and deferred-selector mechanisms, then test whether the planner can invoke them on unseen edits.</p>
<div class="priority">
  <div><b>1 · Fresh Batch B relation test.</b> Select 4–6 unseen fillet/chamfer removal requests. Ask Terra/Luna to choose target finish, support rail, and level reference from marker-linked views plus inventory. No GT in prompt.</div>
  <div><b>2 · Harness scheduling ablation.</b> Compare planner order versus deterministic failure-driven reordering on compound junctions. Measure complete execution, controlled stop, and omitted targets.</div>
  <div><b>3 · Frozen Batch C confirmation.</b> Lock prompt, selectors, and policies; run the next 12-case batch with the repository's Chamfer, Volume F1, and Diff F1 metrics.</div>
</div></section>
<footer>Milestone 12D v6 · generated from immutable run artifacts · candidate SHA-256 {summary["frozen_candidate"]["sha256"]}</footer>
</main></body></html>"""
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    return REPORT / "index.html"


if __name__ == "__main__":
    print(build_report())
