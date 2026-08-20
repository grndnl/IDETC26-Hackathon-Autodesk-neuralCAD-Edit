#!/usr/bin/env python3
"""Build the large-visual Milestone 29 appearance and recovery report."""

from __future__ import annotations

import html
import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
APPEARANCE = ROOT / "experiments/appearance_ablation/artifacts"
CONTRACT = ROOT / "experiments/contract_recovery/artifacts"
REPORT = ROOT / "reports/appearance-contract-recovery-v1"
ASSETS = REPORT / "assets"


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing to replace report: {REPORT}")
    ASSETS.mkdir(parents=True)
    appearance_v1 = _read(APPEARANCE / "m29_appearance_ablation_v1/summary.json")
    appearance_v2 = _read(APPEARANCE / "m29_appearance_ablation_v2/summary.json")
    appearance_v3 = _read(APPEARANCE / "m29_appearance_ablation_v3/summary.json")
    lever_score = _read(
        APPEARANCE / "m29_appearance_ablation_v3/lever_execution_posthoc.json"
    )
    recovery = _read(CONTRACT / "m29_contract_recovery_v3/summary.json")
    cover_score = _read(CONTRACT / "m29_contract_recovery_v2/posthoc.json")["cases"][0]
    switch_replay = _read(
        CONTRACT / "m29_contract_recovery_v2/switch_margin_replay.json"
    )
    renders = _read(CONTRACT / "m29_contract_recovery_v2/report_inputs/manifest.json")
    render_by_label = {case["label"]: case for case in renders["cases"]}
    assets = {
        "lever_dual": _copy_asset(
            "lever-dual-aligned",
            APPEARANCE
            / "m29_appearance_ablation_v3/lever/semantic_dual_views/01_front.png",
        ),
        "lever_active_dual": _copy_asset(
            "lever-active-dual",
            APPEARANCE
            / "m29_appearance_ablation_v3/lever/dual/active_dual_views/01_front.png",
        ),
        "platform_color": _copy_asset(
            "platform-color",
            ROOT / "data/edit_192_external/breps/"
            "3YH2WFSRM22W7DKT_1769773186.6917107_toprightiso.jpg",
        ),
        "platform_grey": _copy_asset(
            "platform-grey",
            APPEARANCE / "m29_appearance_ablation_v1/red-platform/neutral_views/"
            "00_toprightiso.png",
        ),
    }
    for label, view in (("lever", "top"), ("covers", "toprightiso")):
        for role in ("source", "candidate", "reference"):
            source = Path(render_by_label[label]["views"][role][view]["path"])
            assets[f"{label}_{role}"] = _copy_asset(f"{label}-{role}", source)
    document = _document(
        appearance_v1,
        appearance_v2,
        appearance_v3,
        lever_score,
        recovery,
        cover_score,
        switch_replay,
        assets,
    )
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    evidence: dict[str, Any] = {
        "title": "Milestone 29 · Appearance evidence and contract recovery",
        "appearance_v1_sha256": file_sha256(
            APPEARANCE / "m29_appearance_ablation_v1/summary.json"
        ),
        "appearance_v2_sha256": file_sha256(
            APPEARANCE / "m29_appearance_ablation_v2/summary.json"
        ),
        "appearance_v3_sha256": file_sha256(
            APPEARANCE / "m29_appearance_ablation_v3/summary.json"
        ),
        "lever_posthoc_sha256": file_sha256(
            APPEARANCE / "m29_appearance_ablation_v3/lever_execution_posthoc.json"
        ),
        "contract_summary_sha256": file_sha256(
            CONTRACT / "m29_contract_recovery_v3/summary.json"
        ),
        "contract_posthoc_sha256": file_sha256(
            CONTRACT / "m29_contract_recovery_v2/posthoc.json"
        ),
        "switch_replay_sha256": file_sha256(
            CONTRACT / "m29_contract_recovery_v2/switch_margin_replay.json"
        ),
        "lever_selected_expected_target": True,
        "lever_diff_f1": lever_score["candidate_scores"]["diff_f1"],
        "contract_request_count": recovery["request_count"],
        "contract_gate_cleared_count": recovery["original_contract_gate_cleared_count"],
        "contract_candidate_count": recovery["candidate_count"],
        "contract_visual_accept_count": 0,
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
    appearance_v1: dict[str, Any],
    appearance_v2: dict[str, Any],
    appearance_v3: dict[str, Any],
    lever: dict[str, Any],
    recovery: dict[str, Any],
    covers: dict[str, Any],
    switch: dict[str, Any],
    assets: dict[str, str],
) -> str:
    del appearance_v3
    platform = _platform_trials(appearance_v1, appearance_v2)
    recovery_rows = "".join(_recovery_row(record) for record in recovery["records"])
    cause_cards = "".join(
        f"<div><b>{count}</b><span>{html.escape(_cause_label(cause))}</span></div>"
        for cause, count in recovery["best_cause_counts"].items()
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Milestone 29 · Appearance and Contract Recovery</title><style>
:root{{--ink:#142638;--muted:#5d6d7c;--line:#c5d1dc;--paper:#edf2f6;--panel:#fff;--blue:#1769e0;--green:#087b63;--amber:#a15c00;--red:#b42318;--violet:#6941c6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Inter,Segoe UI,Arial,sans-serif}}main{{max-width:1760px;margin:auto;padding:40px 26px 100px}}h1{{font-size:clamp(43px,5vw,72px);line-height:1.02;margin:.14em 0 .26em}}h2{{font-size:32px;margin:0 0 12px}}h3{{font-size:21px;margin:0 0 8px}}p{{max-width:1180px}}.eyebrow{{font-size:12px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--blue)}}.lead{{font-size:21px;max-width:1250px}}.panel{{background:#fff;border:1px solid var(--line);border-radius:16px;padding:26px;margin:22px 0}}.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:20px 0}}.metric{{border:1px solid var(--line);border-top:6px solid var(--blue);border-radius:10px;padding:14px;background:#f8fafc}}.metric b{{display:block;font-size:29px}}.metric span{{color:var(--muted)}}.flow{{display:grid;grid-template-columns:repeat(6,1fr);gap:24px;margin:22px 0}}.node{{position:relative;border:2px solid var(--line);border-radius:10px;padding:15px;min-height:116px;background:#fbfdff}}.node b{{font-size:18px;display:block}}.node:after{{content:'→';position:absolute;right:-21px;top:39px;font-size:25px;color:#748494}}.node:last-child:after{{display:none}}.request{{font-size:19px;background:#eaf2ff;border-left:7px solid var(--blue);padding:15px 18px;border-radius:8px;margin:15px 0 19px}}.request b{{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.1em;color:#174ea6}}.triple{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}}.double{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}}figure{{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#f7f9fb}}figure img{{display:block;width:100%;height:500px;object-fit:contain;background:#fff}}figcaption{{padding:12px 14px;background:#fff;color:var(--muted)}}figcaption strong{{display:block;color:var(--ink);font-size:18px}}.finding{{padding:16px 19px;border-left:7px solid var(--blue);background:#edf4ff;border-radius:8px;margin:17px 0}}.good{{border-color:var(--green);background:#eaf8f4}}.warn{{border-color:var(--amber);background:#fff7e6}}.bad{{border-color:var(--red);background:#fff0f0}}.scoregrid{{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin:16px 0}}.score{{border:1px solid var(--line);border-radius:9px;padding:13px;background:#f8fafc}}.score b{{font-size:24px;display:block}}.score small{{color:var(--muted)}}.matrix{{width:100%;border-collapse:collapse;margin:18px 0}}.matrix th,.matrix td{{padding:11px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}.matrix th{{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:#536474}}.funnel{{display:grid;grid-template-columns:1fr .75fr .42fr .25fr;align-items:center;gap:9px;margin:22px 0}}.funnel>div{{padding:18px;color:#fff;text-align:center;font-weight:800;border-radius:8px;background:var(--blue)}}.funnel>div:nth-child(2){{background:var(--violet)}}.funnel>div:nth-child(3){{background:var(--amber)}}.funnel>div:nth-child(4){{background:var(--red)}}.causes{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}.causes>div{{border:1px solid var(--line);border-radius:9px;padding:12px;background:#f8fafc}}.causes b{{font-size:26px;display:block}}.causes span{{color:var(--muted)}}.diagram{{width:100%;height:auto;border:1px solid var(--line);border-radius:12px;background:#fbfdff}}.priority{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}.priority>div{{border-top:7px solid var(--blue);background:#f8fafc;border-radius:9px;padding:17px}}.priority b{{font-size:19px;display:block;margin-bottom:5px}}code{{background:#e8edf3;padding:2px 6px;border-radius:4px}}@media(max-width:1100px){{.metrics,.flow,.scoregrid{{grid-template-columns:repeat(2,1fr)}}.triple,.double{{grid-template-columns:1fr}}figure img{{height:630px}}.priority,.causes{{grid-template-columns:repeat(2,1fr)}}.node:after{{display:none}}}}@media(max-width:700px){{main{{padding:24px 12px 70px}}.metrics,.flow,.scoregrid,.priority,.causes{{grid-template-columns:1fr}}figure img{{height:390px}}.funnel{{grid-template-columns:1fr}}}}
</style></head><body><main>
<div class="eyebrow">Milestone 29 · two causal experiments · public requests only</div><h1>Color helps the eye.<br>Correspondence makes it usable.</h1><p class="lead">Meaningful source colors improve component and face recognition, but color alone is not a topology link. The successful pipeline keeps original appearance, neutral edge geometry, handle-grounded focus, and source context through confirmation. Painting every object a generic color would not provide the same signal.</p>

<section class="panel"><h2>Outcome</h2><div class="metrics"><div class="metric"><b>0.995</b><span>Lever Diff F1; no-edit 0</span></div><div class="metric"><b>50 mm</b><span>exact lever extension</span></div><div class="metric"><b>2 / 2</b><span>color platform trials chose broad faces</span></div><div class="metric"><b>9 / 12</b><span>original contract gates cleared</span></div><div class="metric"><b>0 / 1</b><span>contract candidates visually accepted</span></div></div><div class="flow"><div class="node"><b>Appearance</b>color, material, object role</div><div class="node"><b>Semantic eye</b>name the component</div><div class="node"><b>Candidate inventory</b>retain both terminals</div><div class="node"><b>Handle focus</b>bind meaning to B-rep</div><div class="node"><b>Confirmation</b>keep source context</div><div class="node"><b>Typed hand</b>execute exact dimension</div></div><div class="finding"><b>Direct answer.</b> Use colored shaded renders in addition to grey edge renders. Color improves semantic recognition; edge borders remain better for topology. Their views must correspond, and appearance must survive into confirmation.</div></section>

<section class="panel"><h2>What “dual evidence” means</h2><div class="double"><figure><a href="{assets["lever_dual"]}"><img src="{assets["lever_dual"]}" alt="Aligned appearance and neutral geometry"></a><figcaption><strong>Same view, two jobs</strong>Color reveals the functional machine and its black controls; neutral boundaries reveal exact CAD structure.</figcaption></figure><figure><a href="{assets["lever_active_dual"]}"><img src="{assets["lever_active_dual"]}" alt="Appearance and handle-grounded geometry"></a><figcaption><strong>Appearance + handles</strong>The second channel adds candidate IDs and B-rep grounding without discarding the colored scene.</figcaption></figure></div><table class="matrix"><thead><tr><th>View channel</th><th>Useful for</th><th>Failure if used alone</th></tr></thead><tbody><tr><td>Original colored shading</td><td>Part identity, material, “black lever,” “red platform,” plastic versus metal.</td><td>No reliable mapping from pixels to a face/solid handle.</td></tr><tr><td>Grey shading + boundaries</td><td>Profiles, holes, edges, fillets, occlusion, topology.</td><td>Appearance words disappear; dense assemblies become line clutter.</td></tr><tr><td>Handle overlay / crop</td><td>Candidate-to-B-rep correspondence and local verification.</td><td>A crop can lose the global object identity.</td></tr><tr><td>Recommended packet</td><td>Colored context + neutral topology + focused handles, with shared or explicitly mapped cameras.</td><td>Costs more image tokens, so retain only request-relevant views at confirmation.</td></tr></tbody></table></section>

<section class="panel"><h2>Lever: from wrong plate to near-exact edit</h2><div class="request"><b>Full request</b>{html.escape(lever["instruction"])}</div><div class="triple"><figure><a href="{assets["lever_source"]}"><img src="{assets["lever_source"]}" alt="Lever source"></a><figcaption><strong>Source</strong>The exposed black lever is 140 mm long.</figcaption></figure><figure><a href="{assets["lever_candidate"]}"><img src="{assets["lever_candidate"]}" alt="Lever candidate"></a><figcaption><strong>Appearance-aware candidate</strong>The correct exposed terminal receives an exact 50 mm offset.</figcaption></figure><figure><a href="{assets["lever_reference"]}"><img src="{assets["lever_reference"]}" alt="Lever human reference"></a><figcaption><strong>Human reference · post-hoc</strong>The same solid becomes 190 mm long.</figcaption></figure></div>{_scores(lever)}<div class="finding good"><b>Mechanism proof.</b> Target <code>{html.escape(lever["selected_target_handles"][0])}</code> is the same exposed end changed by the human edit. The operation volume delta is {lever["operation_volume_delta_mm3"]:.6f} mm³; Diff F1 rises from {lever["source_scores"]["diff_f1"]:.3f} to {lever["candidate_scores"]["diff_f1"]:.6f}.</div></section>

<section class="panel"><h2>Red platforms: color improves face orientation</h2><div class="request"><b>Full request</b>Add bigger amount of cylindrical holes into the red platforms to decrease their weights. Amount of patterns can be chosen by editor.</div><div class="double"><figure><a href="{assets["platform_color"]}"><img src="{assets["platform_color"]}" alt="Colored red platforms"></a><figcaption><strong>Original appearance</strong>The two red load-carrying slabs are unambiguous against blue link arms.</figcaption></figure><figure><a href="{assets["platform_grey"]}"><img src="{assets["platform_grey"]}" alt="Neutral platform geometry"></a><figcaption><strong>Neutral geometry</strong>The platforms remain recognizable, but broad and side faces are semantically interchangeable.</figcaption></figure></div><svg class="diagram" viewBox="0 0 1400 310" role="img" aria-label="Platform face selection comparison"><rect width="1400" height="310" fill="#fbfdff"/><text x="65" y="55" font-size="30" font-weight="700" fill="#142638">Target selection over two repeated trials</text><g transform="translate(100 100)"><rect width="400" height="125" fill="#dbeafe" stroke="#1769e0" stroke-width="7"/><text x="32" y="55" font-size="27" font-weight="700">Grey-only · {platform["grey_correct"]} / 2</text><text x="32" y="92" font-size="21">one trial chose 99.8 × 11.8 side faces</text></g><g transform="translate(800 100)"><rect width="400" height="125" fill="#d9f4ea" stroke="#087b63" stroke-width="7"/><text x="32" y="55" font-size="27" font-weight="700">Color · {platform["color_correct"]} / 2</text><text x="32" y="92" font-size="21">both chose 99.8 × 44.8 broad faces</text></g><path d="M525 162 H760" stroke="#1769e0" stroke-width="9"/><path d="M760 162 l-28 -18 v36 z" fill="#1769e0"/></svg><div class="finding warn"><b>Small-n result.</b> Color improves stability on this pair, not a universal accuracy percentage. Grey geometry still succeeded once; the correct conclusion is complementary evidence, not color-only rendering.</div></section>

<section class="panel"><h2>Contract recovery: progress is not completion</h2><div class="funnel"><div>12<br>original contract stops</div><div>9<br>contract gates cleared</div><div>1<br>valid STEP</div><div>0<br>visual accepts</div></div><div class="causes">{cause_cards}</div><div class="finding"><b>Interpretation.</b> Two or three structured attempts are useful: they move failures to host orientation, semantic coverage, parameter feasibility, or kernel geometry. They do not make a wrong CAD result correct.</div></section>

<section class="panel"><h2>The valid Covers STEP is still wrong</h2><div class="request"><b>Full request</b>{html.escape(covers["instruction"])}</div><div class="triple"><figure><a href="{assets["covers_source"]}"><img src="{assets["covers_source"]}" alt="Covers source"></a><figcaption><strong>Source</strong>The central front retains a recessed/rimmed contour.</figcaption></figure><figure><a href="{assets["covers_candidate"]}"><img src="{assets["covers_candidate"]}" alt="Covers candidate"></a><figcaption><strong>Harness candidate</strong>Two face offsets execute, but the visible central contour is essentially unchanged.</figcaption></figure><figure><a href="{assets["covers_reference"]}"><img src="{assets["covers_reference"]}" alt="Covers reference"></a><figcaption><strong>Human reference · post-hoc</strong>A new flat cover closes the outer central contour.</figcaption></figure></div>{_scores(covers)}<div class="finding bad"><b>Reject.</b> Candidate Volume F1 falls from {covers["source_scores"]["volumetric_f1"]:.3f} to {covers["candidate_scores"]["volumetric_f1"]:.3f}; Diff F1 remains 0. The fused-layer assumption is executable but does not satisfy the visual request.</div></section>

<section class="panel"><h2>All 12 transitions</h2><table class="matrix"><thead><tr><th>Request</th><th>Before</th><th>After recovery</th><th>Next required mechanism</th></tr></thead><tbody>{recovery_rows}</tbody></table></section>

<section class="panel"><h2>Next priority</h2><div class="priority"><div><b>P1 · Host-view rebinding · 4</b>Derive the construction frame from the selected outward face normal, then preserve the request's relative left/right/top/bottom placement inside that frame.</div><div><b>P2 · Semantic coverage · 2</b>Resolve removable cord-holder ownership and the bounded rotor overlap footprint before planning operations.</div><div><b>P3 · Compiler lowering · 1</b>Split one plural construction over two host groups into two transactional host-local steps.</div><div><b>P4 · Operation semantics · 3</b>Add spur-profile capability, face→owner mirror projection, and variant geometry feasibility rather than forcing existing operations.</div><div><b>P5 · Remaining planner schema · 1</b>The link-arm task still oscillates between route contracts; use a deterministic interaction-off contract canonicalizer.</div><div><b>Already fixed</b>Centered FeatureContract margin contradictions now canonicalize to <code>none</code>; frozen replay reaches host-view execution instead of schema failure. Current replay: {html.escape(str(switch["failure_stage"]))}.</div></div><div class="finding good"><b>Recommended next experiment.</b> Implement host-view rebinding and plural-step lowering first, then rerun the five directly affected public requests. Do not rerun all 48 yet.</div></section>
</main></body></html>"""


def _platform_trials(v1: dict[str, Any], v2: dict[str, Any]) -> dict[str, int]:
    def correct(summary: dict[str, Any], condition: str) -> bool:
        run = next(
            item
            for item in summary["results"]
            if item["label"] == "red-platform" and item["condition"] == condition
        )
        dimensions = [
            group["source_evidence"].get("bbox_size_xyz_mm")
            for group in run["selected_groups"]
        ]
        return dimensions == [[99.8, 0.0, 44.8], [99.8, 0.0, 44.8]]

    return {
        "grey_correct": sum(correct(summary, "grey") for summary in (v1, v2)),
        "color_correct": sum(correct(summary, "color") for summary in (v1, v2)),
    }


def _scores(case: dict[str, Any]) -> str:
    candidate = case["candidate_scores"]
    source = case["source_scores"]
    labels = (
        ("Diff F1", "diff_f1"),
        ("Volume F1", "volumetric_f1"),
        ("Normalized Chamfer", "normalized_chamfer_similarity"),
    )
    return (
        '<div class="scoregrid">'
        + "".join(
            f'<div class="score"><small>{label}</small><b>{float(candidate[key]):.3f}</b>'
            f"<span>no-edit {float(source[key]):.3f} · Δ "
            f"{float(candidate[key]) - float(source[key]):+.3f}</span></div>"
            for label, key in labels
        )
        + "</div>"
    )


def _recovery_row(record: dict[str, Any]) -> str:
    return f"""<tr><td><b>{html.escape(record["request_id"])}</b><br>{html.escape(record["instruction"])}</td><td>{html.escape(_cause_label(record["baseline_cause"]))}</td><td>{html.escape(_cause_label(record["best_cause"]))}<br><small>{html.escape(str(record["best_stage"] or "candidate"))}</small></td><td>{html.escape(_next_mechanism(record["best_cause"]))}</td></tr>"""


def _cause_label(cause: str) -> str:
    labels = {
        "candidate_produced_uncertified": "valid STEP, visually uncertified",
        "compiler_plural_lowering": "plural step needs compiler lowering",
        "host_view_alignment": "host normal / request view mismatch",
        "planner_schema": "planner contract still invalid",
        "semantic_target_coverage": "required semantic target absent",
        "target_lock": "focus lock / operation target conflict",
        "typed_hand_parameter_contract": "operation parameter dialect mismatch",
        "variant_geometry": "all autonomous variants geometrically invalid",
        "planner_feature_contract": "feature contract invalid",
        "planner_schema_or_parameter_contract": "planner schema/parameter contract",
        "planner_target_lock_mismatch": "planner target-lock mismatch",
        "planner_target_operation_mismatch": "target/operation mismatch",
    }
    return labels.get(cause, cause.replace("_", " "))


def _next_mechanism(cause: str) -> str:
    return {
        "candidate_produced_uncertified": "Semantic visual postcondition; reject the current Covers candidate.",
        "compiler_plural_lowering": "Clone one host-local construction step per selected platform.",
        "host_view_alignment": "Rebind request-relative frame from the selected outward normal.",
        "planner_schema": "Canonicalize the interaction-off edit contract.",
        "semantic_target_coverage": "Expand the missing component/region candidate family.",
        "target_lock": "Project the face relation to the owning solid for mirror.",
        "typed_hand_parameter_contract": "Use a dedicated spur-profile operation.",
        "variant_geometry": "Change the cutout layout family, not only dimensions.",
    }.get(cause, "Inspect the recorded terminal evidence.")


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
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
