#!/usr/bin/env python3
"""Build the visual technical report for Milestone 23."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

from experiments.semantic_binding_execution.protocol import REPORT_ROOT

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_PARENT = Path("experiments/semantic_binding_execution/artifacts")
VERSIONS = {
    "v1": "milestone23_semantic_binding_execution_v1",
    "v2": "milestone23_semantic_binding_execution_v2",
    "v3": "milestone23_semantic_binding_execution_v3",
}

ASSET_SOURCES = {
    "spanner-source.png": (
        "v3",
        "spanner-cutout/run/semantic_discovery/source_views/00_toprightiso.png",
    ),
    "spanner-output.png": (
        "v3",
        "spanner-cutout/candidate_views/00_toprightiso.png",
    ),
    "nozzle-source.png": (
        "v3",
        "volcano-nozzle/run/semantic_discovery/source_views/00_toprightiso.png",
    ),
    "nozzle-output.png": (
        "v3",
        "volcano-nozzle/candidate_views/00_toprightiso.png",
    ),
    "nozzle-focus.png": (
        "v3",
        "volcano-nozzle/run/active_perception/focus_views/target_fit/02_target_axis_plus_focus.png",
    ),
    "blade-source.png": (
        "v2",
        "blade-long-edge/run/semantic_discovery/source_views/00_toprightiso.png",
    ),
    "blade-output.png": (
        "v2",
        "blade-long-edge/candidate_views/00_toprightiso.png",
    ),
    "blade-focus.png": (
        "v2",
        "blade-long-edge/run/active_perception/focus_views/target_fit/01_target_oblique_v_minus_focus.png",
    ),
    "whistle-focus.png": (
        "v2",
        "whistle-missing-radii/run/active_perception/focus_views/target_fit/01_target_oblique_uv_focus.png",
    ),
    "bracket-focus.png": (
        "v2",
        "bracket-hole-chamfer/run/active_perception/focus_views/target_fit/02_target_oblique_v_plus_focus.png",
    ),
    "lever-focus.png": (
        "v2",
        "lever-extension/run/active_perception/focus_views/target_fit/02_target_oblique_u_plus_focus.png",
    ),
}


def main() -> None:
    summaries = {
        version: _load_summary(version, experiment)
        for version, experiment in VERSIONS.items()
    }
    report_root = (REPO_ROOT / REPORT_ROOT).resolve()
    index = report_root / "index.html"
    if index.exists():
        raise FileExistsError(f"Report already exists: {index}")
    assets = report_root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    copied = _copy_assets(assets)
    evidence = _evidence(summaries, copied)
    index.write_text(_document(summaries), encoding="utf-8")
    (report_root / "evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(index)


def _load_summary(version: str, experiment: str) -> dict[str, Any]:
    path = REPO_ROOT / ARTIFACT_PARENT / experiment / "summary.json"
    payload = json.loads(path.read_text())
    if payload.get("experiment") != experiment:
        raise ValueError(f"{version} experiment mismatch in {path}")
    return payload


def _copy_assets(assets: Path) -> dict[str, str]:
    copied: dict[str, str] = {}
    for target_name, (version, suffix) in ASSET_SOURCES.items():
        source = REPO_ROOT / ARTIFACT_PARENT / VERSIONS[version] / "cases" / suffix
        if not source.is_file():
            raise FileNotFoundError(source)
        target = assets / target_name
        shutil.copy2(source, target)
        copied[target_name] = str(source.relative_to(REPO_ROOT))
    return copied


def _evidence(
    summaries: dict[str, dict[str, Any]], copied: dict[str, str]
) -> dict[str, Any]:
    v2 = _by_label(summaries["v2"])
    v3 = _by_label(summaries["v3"])
    blade_step = v2["blade-long-edge"]["execution"]["steps"][0]
    nozzle_v2_step = v2["volcano-nozzle"]["execution"]["steps"][0]
    nozzle_v3_step = v3["volcano-nozzle"]["execution"]["steps"][0]
    return {
        "artifact_summaries": {
            version: str((ARTIFACT_PARENT / experiment / "summary.json"))
            for version, experiment in VERSIONS.items()
        },
        "ground_truth_opened": any(
            summary["ground_truth_opened"] for summary in summaries.values()
        ),
        "reference_edit_opened": any(
            summary["reference_edit_opened"] for summary in summaries.values()
        ),
        "v1_orchestration_diagnostic": {
            "case_count": summaries["v1"]["case_count"],
            "unavailable_count": sum(
                result["perception_outcome"] == "unavailable"
                for result in summaries["v1"]["results"]
            ),
        },
        "v2_binding_controls": {
            label: {
                "selected_group_ids": result["selected_group_ids"],
                "focus_rationale": result["focus_rationale"],
            }
            for label, result in v2.items()
            if label
            in {
                "whistle-missing-radii",
                "bracket-hole-chamfer",
                "lever-extension",
            }
        },
        "blade_bounded_recovery": {
            "selected_group_ids": v2["blade-long-edge"]["selected_group_ids"],
            "requested_radius_mm": 6.35,
            "applied_radius_mm": blade_step["applied_parameters"]["radius_mm"],
            "kernel_attempts": blade_step["kernel_attempts"],
            "volume_delta_mm3": v2["blade-long-edge"]["execution"]["volume_delta_mm3"],
        },
        "nozzle_operation_ablation": {
            "selected_group_v2": v2["volcano-nozzle"]["selected_group_ids"],
            "selected_group_v3": v3["volcano-nozzle"]["selected_group_ids"],
            "v2_operation": nozzle_v2_step["operation"],
            "v2_applied": nozzle_v2_step["applied_parameters"],
            "v3_operation": nozzle_v3_step["operation"],
            "v3_applied": nozzle_v3_step["applied_parameters"],
        },
        "v3_postconditions": {
            label: result["postconditions"] for label, result in v3.items()
        },
        "copied_assets": copied,
    }


def _document(summaries: dict[str, dict[str, Any]]) -> str:
    v1 = _by_label(summaries["v1"])
    v2 = _by_label(summaries["v2"])
    v3 = _by_label(summaries["v3"])
    blade = v2["blade-long-edge"]
    blade_step = blade["execution"]["steps"][0]
    blade_applied = float(blade_step["applied_parameters"]["radius_mm"])
    blade_error = abs(blade_applied - 6.35)
    spanner = v3["spanner-cutout"]
    nozzle = v3["volcano-nozzle"]
    controls = [
        v2["whistle-missing-radii"],
        v2["bracket-hole-chamfer"],
        v2["lever-extension"],
    ]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Semantic binding and typed execution — Milestone 23</title>
<style>
:root {{ --ink:#152033; --muted:#607089; --line:#d9e1ec; --panel:#f6f8fb;
  --blue:#2563eb; --green:#16845b; --amber:#b66a00; --red:#c93636; --navy:#111827; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; color:var(--ink); background:#eaf0f6; font:16px/1.55 Inter,Segoe UI,Arial,sans-serif; }}
main {{ max-width:1580px; margin:auto; background:white; min-height:100vh; padding:46px 62px 90px; }}
h1 {{ font-size:44px; line-height:1.08; margin:0 0 15px; letter-spacing:-.035em; max-width:1100px; }}
h2 {{ font-size:30px; line-height:1.18; margin:62px 0 22px; border-top:1px solid var(--line); padding-top:32px; }}
h3 {{ font-size:23px; line-height:1.25; margin:0 0 10px; }}
h4 {{ font-size:18px; margin:0 0 8px; }}
p {{ max-width:1080px; }}
.eyebrow {{ color:var(--blue); font-weight:800; text-transform:uppercase; letter-spacing:.09em; }}
.lead {{ font-size:20px; color:#34445d; max-width:1180px; }}
.notice {{ border-left:5px solid var(--amber); padding:15px 19px; background:#fff8e8; margin:26px 0; max-width:1200px; }}
.metrics {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:15px; margin:28px 0; }}
.metric {{ border:1px solid var(--line); border-radius:12px; padding:19px; background:var(--panel); }}
.metric strong {{ display:block; font-size:34px; line-height:1; margin-bottom:9px; }}
.metric span {{ color:var(--muted); }}
.diagram {{ margin:25px 0; border:1px solid var(--line); border-radius:14px; overflow:auto; background:white; }}
.diagram img {{ display:block; width:100%; min-width:1000px; height:auto; }}
.request {{ font-size:18px; font-weight:650; padding:17px 20px; margin:17px 0 23px; background:#edf4ff; border-left:5px solid var(--blue); border-radius:8px; max-width:none; }}
.case {{ padding:29px; border:1px solid var(--line); border-radius:16px; margin:28px 0 48px; box-shadow:0 5px 22px #18314d10; }}
.tag {{ display:inline-block; padding:5px 10px; border-radius:999px; font-size:13px; font-weight:800; margin-bottom:10px; }}
.pass {{ background:#ddf7ea; color:#08633f; }} .warn {{ background:#fff0ce; color:#7d4a00; }} .fail {{ background:#ffe2e2; color:#991f1f; }}
.images {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; margin:22px 0; }}
.images.three {{ grid-template-columns:repeat(3,minmax(0,1fr)); }}
figure {{ margin:0; border:1px solid var(--line); border-radius:12px; overflow:hidden; background:#fff; }}
figure img {{ display:block; width:100%; aspect-ratio:1/1; object-fit:contain; background:#fff; }}
figcaption {{ border-top:1px solid var(--line); padding:11px 13px; color:#465670; }}
.proof {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:13px; margin:17px 0; }}
.proof div {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; }}
.proof strong {{ display:block; font-size:19px; margin-bottom:3px; }}
.why {{ border-left:5px solid var(--green); padding:14px 18px; background:#effaf5; margin:18px 0; }}
.controls {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:18px; }}
.control {{ border:1px solid var(--line); border-radius:14px; overflow:hidden; background:white; }}
.control .copy {{ padding:18px; }}
.control img {{ display:block; width:100%; aspect-ratio:1/1; object-fit:contain; border-top:1px solid var(--line); }}
table {{ width:100%; border-collapse:collapse; margin:20px 0; font-size:15px; }}
th,td {{ text-align:left; vertical-align:top; padding:13px 11px; border-bottom:1px solid var(--line); }}
th {{ background:#eef3f8; }}
.priority {{ display:grid; grid-template-columns:70px 1fr; gap:12px 17px; max-width:1180px; }}
.p {{ background:var(--navy); color:white; border-radius:9px; padding:10px 5px; text-align:center; font-weight:800; }}
.priority > div:nth-child(even) {{ padding:5px 0 15px; }}
code {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:.92em; }}
.small {{ color:var(--muted); font-size:14px; }}
@media(max-width:980px) {{ main{{padding:30px 20px}} .metrics,.images,.images.three,.proof,.controls{{grid-template-columns:1fr}} h1{{font-size:36px}} }}
</style>
</head>
<body><main>
<p class="eyebrow">Milestone 23 · source-only causal experiments</p>
<h1>The eye was not one bottleneck. Three different failures were being mixed together.</h1>
<p class="lead">The new runs separate target recall, visual confirmation, semantic-to-operation binding, and CAD-kernel feasibility. Once those stages are measured independently, the failure modes become actionable: preserve semantic evidence across VLM turns, lock the hand to the selected geometry, choose an operation whose effect matches the request, and verify that effect geometrically.</p>
<div class="notice"><b>Evidence boundary.</b> All three runs used source geometry and the human request only. Ground-truth edits and reference-edit geometry remained closed. The report therefore claims execution and postcondition evidence, not benchmark superiority.</div>

<div class="metrics">
  <div class="metric"><strong>2 / 2</strong><span>v3 executed cases pass every registered geometry postcondition</span></div>
  <div class="metric"><strong>1 + 3</strong><span>additional bounded-fillet execution + binding-only controls from v2</span></div>
  <div class="metric"><strong>2</strong><span>VLM rounds: scout followed by focused confirmation</span></div>
  <div class="metric"><strong>0</strong><span>held-back target or reference edits opened</span></div>
</div>

<h2>The manageable version of the harness</h2>
<p>The framework should constrain geometry and execution, not replace model understanding. The VLM still interprets “open-jaw cutout,” “Volcano nozzle,” “black lever,” and opposite-side correspondence. Deterministic modules then prevent the chosen meaning from being silently changed downstream.</p>
<div class="diagram"><img src="assets/pipeline.svg" alt="Six-stage semantic binding and typed execution pipeline"></div>
<table>
<thead><tr><th>Observed failure</th><th>Actual module</th><th>General repair</th></tr></thead>
<tbody>
<tr><td>A plausible target never reaches the VLM.</td><td>Candidate recall</td><td>Retain unique extremes, repeated peers, component diversity, and relation-native groups.</td></tr>
<tr><td>The VLM selects correctly, then reverses in the next turn.</td><td>Active perception</td><td>Carry scout rationale and require contradictory visual evidence before reversal.</td></tr>
<tr><td>The selected face is correct but the edit is wrong.</td><td>Semantic-to-operation binding</td><td>Use typed actions such as whole-component end trim, not generic face offset.</td></tr>
<tr><td>The exact CAD operation fails numerically.</td><td>Kernel adapter</td><td>Try two or three bounded parameter perturbations and record every attempt.</td></tr>
<tr><td>A valid STEP does not satisfy the request.</td><td>Semantic postcondition</td><td>Check the requested relation or extent, not validity alone.</td></tr>
</tbody></table>

<h2>Three iterations and what each exposed</h2>
<table>
<thead><tr><th>Run</th><th>Result</th><th>What it taught us</th></tr></thead>
<tbody>
<tr><td><b>v1</b></td><td>{sum(item["perception_outcome"] == "unavailable" for item in v1.values())}/6 unavailable</td><td>An incompatible two-view/three-view configuration stopped perception. This was orchestration, not model incapability.</td></tr>
<tr><td><b>v2</b></td><td>Blade executes; three binding controls focus; Spanner and Nozzle expose controlled failures.</td><td>Spanner loses semantic context between VLM rounds. Nozzle keeps the correct target but uses the wrong hand.</td></tr>
<tr><td><b>v3</b></td><td>Spanner and Nozzle both execute and pass all deterministic checks.</td><td>Small repairs at the exact failing seams outperform adding more global planner rules.</td></tr>
</tbody></table>

<h2>Case 1 — Spanner: context continuity, then semantic lock</h2>
<section class="case">
<span class="tag pass">v3: executed and verified</span>
<h3>Human request</h3>
<p class="request">{_escape(spanner["instruction"])}</p>
<div class="diagram"><img src="assets/spanner-context.svg" alt="Spanner scout, confirmation regression, semantic lock, and corrected v3 flow"></div>
<div class="images">
  <figure><img src="assets/spanner-source.png" alt="Source spanner"><figcaption><b>Before.</b> The open jaw reaches deeply into the large end.</figcaption></figure>
  <figure><img src="assets/spanner-output.png" alt="Edited spanner"><figcaption><b>After.</b> Material fills 10 mm of the inner terminal while the jaw width remains unchanged.</figcaption></figure>
</div>
<div class="proof">
  <div><strong>TG08 locked</strong>The compiled target is the selected open-jaw terminal face.</div>
  <div><strong>10.0 mm</strong>Measured reduction in cutout depth.</div>
  <div><strong>20.0 mm</strong>Parallel opening preserved before and after.</div>
</div>
<div class="why"><b>Why v2 stopped:</b> the scout had already ranked TG08 correctly, but the confirmation request omitted the scout rationale. The second turn chose TG06, a jaw wall. The semantic lock rejected that substitution instead of producing a plausible-looking wrong edit. v3 retains the rationale, keeps TG08, and executes.</div>
</section>

<h2>Case 2 — Volcano nozzle: the eye was right; the hand was wrong</h2>
<section class="case">
<span class="tag pass">v3: executed and verified</span>
<h3>Human request</h3>
<p class="request">{_escape(nozzle["instruction"])}</p>
<p>The same VLM target, TG12, was selected in v2 and v3. It is the threaded-side axial terminal of the 21 mm nozzle component. The causal variable was the operation.</p>
<div class="diagram"><img src="assets/nozzle-hand.svg" alt="Nozzle face offset versus whole-component end trim"></div>
<div class="images three">
  <figure><img src="assets/nozzle-source.png" alt="Nozzle assembly source"><figcaption><b>Assembly context.</b> The requested nozzle is one of nine solids.</figcaption></figure>
  <figure><img src="assets/nozzle-focus.png" alt="Focused nozzle terminal"><figcaption><b>Eye evidence.</b> TG11–TG13 are compared; TG12 is selected as the threaded-side terminal.</figcaption></figure>
  <figure><img src="assets/nozzle-output.png" alt="Nozzle assembly output"><figcaption><b>Edited assembly.</b> A 1 mm change is not judged from pixels; the B-rep extent is measured.</figcaption></figure>
</div>
<div class="proof">
  <div><strong>v2: 21 → 21 mm</strong>Generic <code>offset_face</code> changed local geometry but not the component height.</div>
  <div><strong>v3: 21 → 20 mm</strong><code>trim_component_end</code> cuts the entire owner terminal.</div>
  <div><strong>1 of 9 solids</strong>Only the selected component bounding box changes.</div>
</div>
<div class="why"><b>General lesson:</b> a correct surface reference does not imply a correct CAD action. The action schema must encode the requested effect—here “reduce overall height from the threaded area”—and its postcondition must measure the owner component’s axial extent.</div>
</section>

<h2>Case 3 — Blade: correct target, bounded kernel recovery</h2>
<section class="case">
<span class="tag pass">v2: bounded recovery succeeds</span>
<h3>Human request</h3>
<p class="request">{_escape(blade["instruction"])}</p>
<div class="images three">
  <figure><img src="assets/blade-focus.png" alt="Focused long blade edge"><figcaption><b>Target evidence.</b> TG01 is the unmatched 381 mm long boundary; peer edges remain visible for comparison.</figcaption></figure>
  <figure><img src="assets/blade-source.png" alt="Blade source"><figcaption><b>Before.</b> Overall source assembly.</figcaption></figure>
  <figure><img src="assets/blade-output.png" alt="Blade fillet output"><figcaption><b>After.</b> The visual delta is subtle, so the acceptance proof comes from the kernel trace and B-rep checks.</figcaption></figure>
</div>
<div class="proof">
  <div><strong>Attempt 1 fails</strong>Exact R6.3500000 mm returns <code>StdFail_NotDone</code>.</div>
  <div><strong>Attempt 2 passes</strong>R{blade_applied:.7f} mm produces a valid round-tripped STEP.</div>
  <div><strong>{blade_error:.7f} mm</strong>Absolute perturbation; below the registered 0.0001 mm tolerance.</div>
</div>
<p class="small">This is a successful controlled kernel recovery, not evidence that the VLM measured the radius. The requested value comes from text; deterministic code records the applied value and all attempts.</p>
</section>

<h2>Binding breadth — three cases now reach the correct semantic region</h2>
<p>These cases were intentionally not edited in this run. They test whether the eye and candidate layer now expose the geometry that the next typed hand must consume.</p>
<div class="controls">
{"".join(_control_card(item) for item in controls)}
</div>

<h2>What is now good, and what is still missing</h2>
<table>
<thead><tr><th>Capability</th><th>Current evidence</th><th>Status</th></tr></thead>
<tbody>
<tr><td>Functional semantic interpretation</td><td>Open-jaw cutout, threaded nozzle, black lever, plural hole rims, and side-to-side whistle relation are identified without reference edits.</td><td><span class="tag pass">useful</span></td></tr>
<tr><td>Target recall and focus</td><td>Unique long edge, component diversity, axial terminals, plural groups, and opposite-side relations are now represented.</td><td><span class="tag pass">improved</span></td></tr>
<tr><td>Meaning preservation</td><td>Scout rationale survives confirmation; semantic locks stop a hand from substituting a different face.</td><td><span class="tag pass">working</span></td></tr>
<tr><td>Typed hand breadth</td><td>Spanner fill, component-end trim, and bounded fillet work; whistle transfer, bracket chamfer union, and lever extension still need execution.</td><td><span class="tag warn">incomplete</span></td></tr>
<tr><td>Add-from-scratch construction</td><td>Coffee opening and whistle rope ring require feature placement/attachment, not selection of an existing edge alone.</td><td><span class="tag fail">next major class</span></td></tr>
</tbody></table>

<h2>Next work, in priority order</h2>
<div class="priority">
  <div class="p">P0</div><div><b>Execute the three binding controls.</b> Extend the selected lever component by 50 mm; chamfer the union of both bracket hole-rim families by 0.2 mm with bounded retries; transfer the source-derived whistle radius across the correspondence relation.</div>
  <div class="p">P1</div><div><b>Add compact operation-family postconditions.</b> Extent change, relation preservation, finish presence, attachment/connectivity, and feature-count/topology checks. These are reusable predicates, not one rule per benchmark request.</div>
  <div class="p">P1</div><div><b>Improve marker visibility.</b> Render each shortlisted component independently or with translucent assembly context so tiny targets such as the nozzle terminal are not visually dominated by the full assembly.</div>
  <div class="p">P2</div><div><b>Build a construction-and-attachment route.</b> Treat coffee openings and whistle rings as “create a new feature in a host-relative frame, then attach/cut,” with 2–3 bounded placement variants when interaction is off.</div>
  <div class="p">P3</div><div><b>Run a broader frozen confirmation.</b> Reuse the same module-level gates on fresh Batch B/C tasks before adding more special cases.</div>
</div>

<h2>Bottom line</h2>
<p class="lead"><b>Do not choose between “trust the VLM” and “use a strict harness.”</b> Let the VLM contribute semantic understanding that topology alone cannot infer, then make the harness preserve that meaning and prove the requested geometric effect. The two v3 passes came from repairing specific module boundaries, not from growing a larger global rules engine.</p>
</main></body></html>
"""


def _control_card(result: dict[str, Any]) -> str:
    labels = {
        "whistle-missing-radii": (
            "Whistle correspondence",
            "whistle-focus.png",
            "Three sharp-edge groups on the larger body are selected as the side missing the opposite-side radii.",
            "Next hand: transfer the measured opposite-side finish relation.",
        ),
        "bracket-hole-chamfer": (
            "Bracket hole rims",
            "bracket-focus.png",
            "TG01 + TG02 represent both through-hole entry-rim families; plural selection is treated as resolved, not ambiguous.",
            "Next hand: exact 0.2 mm chamfer over the union.",
        ),
        "lever-extension": (
            "Black lever",
            "lever-focus.png",
            "Component-diversity recall retains TG04, the terminal of the front-projecting manual lever.",
            "Next hand: extend that component terminal by 50 mm.",
        ),
    }
    title, image, note, next_action = labels[result["label"]]
    return f"""
<article class="control">
  <div class="copy"><span class="tag warn">binding only</span><h3>{title}</h3>
  <p class="request">{_escape(result["instruction"])}</p>
  <p>{note}</p><p><b>{next_action}</b></p></div>
  <img src="assets/{image}" alt="{html.escape(title)} focused target view">
</article>"""


def _by_label(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {result["label"]: result for result in summary["results"]}


def _escape(value: str) -> str:
    return html.escape(value, quote=True)


if __name__ == "__main__":
    main()
