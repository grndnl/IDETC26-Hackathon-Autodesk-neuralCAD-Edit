#!/usr/bin/env python3
"""Build the technical visual report for the operation-breadth milestone."""

from __future__ import annotations

import html
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import Operation

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTED_MANIFEST = Path(
    "experiments/operation_breadth/artifacts/batch_b_terra_luna_v1/manifest.json"
)
DIRECT_MANIFEST = Path(
    "experiments/operation_breadth/artifacts/batch_b_plan_draft_v2/manifest.json"
)
GALLERY_MANIFEST = Path(
    "experiments/operation_breadth/artifacts/catalog_gallery_v1/manifest.json"
)
COVERAGE_MATRIX = Path("experiments/operation_breadth/artifacts/coverage_matrix.json")
REPORT_DIR = Path("reports/operation-breadth-v1")
REPORT_PATH = REPORT_DIR / "index.html"
VIEW_NAMES = ("toprightiso", "front", "right")


@dataclass(frozen=True)
class CaseAnalysis:
    audit_tone: str
    audit_label: str
    plain_intent: str
    direct_root: str
    routed_root: str
    audit_note: str
    next_control: str
    views: tuple[str, ...] = VIEW_NAMES


CASE_ANALYSIS: dict[str, CaseAnalysis] = {
    "heatbreak-chamfer": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="No candidate",
            plain_intent=(
                "Copy the chamfer already present at the upper end of the largest "
                "Heatbreak cylinder onto that cylinder's lower rim."
            ),
            direct_root="Feature and reference-measurement binding",
            routed_root="Feature binding returned zero edges",
            audit_note=(
                "The two attempts alternated between solids S009 and S007, omitted "
                "or symbolically encoded the chamfer distance, and never resolved "
                "a lower circular edge."
            ),
            next_control=(
                "Render ranked circular-edge candidates, select the corresponding "
                "upper/lower pair, then measure the existing chamfer host-side."
            ),
        )
    ),
    "nozzle-shorten": (
        CaseAnalysis(
            audit_tone="pass",
            audit_label="Plausibly complete",
            plain_intent=(
                "Shorten the threaded end of the Volcano nozzle by exactly 1 mm, "
                "without changing the rest of the assembly."
            ),
            direct_root="Executed after one parameter-key repair",
            routed_root="Planner output budget exhausted",
            audit_note=(
                "The direct plan moved the selected threaded terminal face inward by "
                "1 mm. The routed attempt produced no JSON after all 4,000 completion "
                "tokens were consumed by reasoning."
            ),
            next_control="Keep the deterministic 1 mm axial-extent check; remove the contract bottleneck.",
        )
    ),
    "mounting-redesign": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="Should abstain",
            plain_intent=(
                "Replace the rear three-point mounting pattern with the four-point "
                "pattern used by a separate Cyclops Aqua Block reference model."
            ),
            direct_root="Required external reference was absent",
            routed_root="Missing reference became symbolic executable parameters",
            audit_note=(
                "The requested reference geometry was not supplied. The planner first "
                "recognized this, but the harness forced the blocker into a primitive "
                "with unresolved numeric dimensions."
            ),
            next_control="Return reference_required; never compile symbolic or null geometry parameters.",
        )
    ),
    "whistle-rounding": (
        CaseAnalysis(
            audit_tone="warn",
            audit_label="Human-disputed target",
            plain_intent=(
                "Mirror the existing rounded-edge treatment from one side of the "
                "large whistle body onto the corresponding sharp side."
            ),
            direct_root="Semantic target was never proven",
            routed_root="Contract route/provenance validation rejected both attempts",
            audit_note=(
                "The candidate is not a no-op: the formerly flat silhouette changes in "
                "the right view. However, neither the selected C02/C03 edges nor the "
                "assumed 5 mm radius were verified against their opposite-side "
                "counterparts, so the earlier 'plausibly complete' verdict was too strong."
            ),
            next_control=(
                "Show a post-grounding edge overlay and verify one-to-one symmetry with "
                "the already rounded edge family before execution."
            ),
            views=("right", "toprightiso", "front"),
        )
    ),
    "whistle-rope-ring": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="Plan understood; hand failed",
            plain_intent=(
                "Fuse an annular rope lug to the rear vertical whistle surface: 40 mm "
                "outer diameter, 20 mm inner diameter, and 30 mm thick. This is an added "
                "ring, not a hole cut into the whistle."
            ),
            direct_root="Boolean-tool parameter schema mismatch",
            routed_root="Contract route/free-parameter validation rejected both attempts",
            audit_note=(
                "The direct planner described the intended tangential tube correctly. "
                "Execution failed because it emitted tool_primitive while the executor "
                "expected the canonical primitive/tool field."
            ),
            next_control="Normalize primitive aliases at compile time and test the fused annular-lug path.",
        )
    ),
    "whistle-rebuild": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="False acceptance",
            plain_intent=(
                "Perform three edits: level the side step, remove every existing "
                "chamfer/fillet, then rebuild the junction edges at R20 and all other "
                "eligible edges at R5."
            ),
            direct_root="Planner silently omitted two of three obligations",
            routed_root="Contract completeness schema rejected both attempts",
            audit_note=(
                "Only the 5 mm face offset ran. Blend removal and both replacement-radius "
                "rules were absent, yet the visual reviewer accepted the local change."
            ),
            next_control="Require every request clause to map to an executed step or an explicit blocker.",
        )
    ),
    "bracket-hole-chamfer": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="Kernel failure; target unaudited",
            plain_intent="Apply a 0.2 mm chamfer to the exposed rims of the intended bracket holes.",
            direct_root="CAD kernel failed after circular-edge binding",
            routed_root="Contract free-parameter validation rejected both attempts",
            audit_note=(
                "The direct planner bound two circular-edge groups before the joint "
                "chamfer failed in CadQuery. The report never highlighted those bound "
                "edges, so exact target correctness cannot be audited visually."
            ),
            next_control="Render selected edges before execution, then diagnose the chamfer per edge/group.",
        )
    ),
    "bracket-rib": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="Wrong design geometry",
            plain_intent=(
                "Add a 1.5 mm thick local reinforcing rib at a mechanically weak "
                "junction; the request does not identify the junction, rib span, or orientation."
            ),
            direct_root="Missing engineering-design decision",
            routed_root="Ambiguity was recognized but encoded against the contract schema",
            audit_note=(
                "The executor produced a valid large plate across the bracket, not a "
                "local gusset/rib. A marginal STEP-drift check blocked it; semantic "
                "verification did not identify the wrong reinforcement concept."
            ),
            next_control="Generate a few annotated gusset locations or request clarification; reject broad plates by rib-shape policy.",
        )
    ),
    "bracket-hole-grooves": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="Underspecified; should branch",
            plain_intent=(
                "Add a 1.7 mm connecting hole and 0.1 mm grip grooves, but the request "
                "does not state the hole location/axis or whether 0.1 mm is groove depth, "
                "width, radius, or pitch."
            ),
            direct_root="Prompt ambiguity plus primitive-schema mismatch",
            routed_root="Ambiguity was recognized but failed contract validation",
            audit_note=(
                "The first direct attempt correctly recorded the blockers. The repair "
                "then invented a central hole, omitted the grooves, and still failed on "
                "the nested cylinder-radius schema."
            ),
            next_control="Preserve the blocker or emit explicit design-policy variants; do not hallucinate one central placement.",
        )
    ),
    "lever-extension": (
        CaseAnalysis(
            audit_tone="warn",
            audit_label="Generic-path regression",
            plain_intent="Extend the front-projecting lever along its own axis by exactly 50 mm.",
            direct_root="Non-canonical distance parameter key",
            routed_root="Executed after repair",
            audit_note=(
                "STEP/render evidence contains no black color, so that cue is lost. The "
                "geometry phrase and C01 marker were nevertheless enough for the routed "
                "run; the direct run failed only because it wrote 'signed distance_mm' "
                "instead of distance_mm."
            ),
            next_control="Normalize distance aliases and preserve color metadata when the source format provides it.",
        )
    ),
    "button-pair": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="Generic executor regression",
            plain_intent=(
                "Copy the existing front-panel button twice, placing one above and one "
                "below it with approximately equal spacing."
            ),
            direct_root="Generic copy overlap/dataflow policy",
            routed_root="Generic copy overlap/dataflow policy",
            audit_note=(
                "The earlier specialized executor produced all spacing candidates. The "
                "new generic copy path rejects intended contact/overlap with the panel "
                "before a later union can consume the copied solids."
            ),
            next_control="Allow declared attachment overlap and add typed references to solids produced by prior steps.",
        )
    ),
    "coffee-opening": (
        CaseAnalysis(
            audit_tone="fail",
            audit_label="Rear-face binding failed",
            plain_intent=(
                "Cut a centered 200 × 100 mm rounded rectangle, 30 mm deep with 10 mm "
                "corner radii, into the lower rear housing."
            ),
            direct_root="View-to-face binding plus cutter-schema mismatch",
            routed_root="Planner output budget exhausted after a binding retry",
            audit_note=(
                "The planner received all seven views, including a clear back view, but "
                "selected max_z as the rear face and later used a non-canonical cutter "
                "field. The old report hid the back view, which made diagnosis harder."
            ),
            next_control="Bind named camera direction to visible face handles and show the task-relevant back view in review.",
            views=("back", "toprightiso", "right"),
        )
    ),
}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        return REPO_ROOT / path
    for anchor in ("experiments", "reports", "data"):
        indices = [index for index, part in enumerate(path.parts) if part == anchor]
        if not indices:
            continue
        relocated = REPO_ROOT.joinpath(*path.parts[indices[-1] :])
        if relocated.exists():
            return relocated
    return path


def _url(raw: str) -> str:
    path = _resolve(raw)
    return os.path.relpath(path, REPO_ROOT / REPORT_DIR).replace(os.sep, "/")


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _task_by_label(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {task["label"]: task for task in manifest["tasks"]}


def _outcome(task: dict[str, Any]) -> tuple[str, str]:
    if task["status"] == "executed":
        return "pass", "Executed + accepted"
    if task["status"] == "partial":
        return "warn", "Partial candidate"
    if task.get("execution") is not None:
        return "warn", "Candidate produced; gate failed"
    stage = task.get("failure_stage") or "unknown"
    return "fail", f"Stopped at {stage}"


def _stage(task: dict[str, Any]) -> str:
    if task["status"] in {"executed", "partial"}:
        return "success"
    return task.get("failure_stage") or "unknown"


def _friendly_diagnosis(task: dict[str, Any]) -> str:
    stage = _stage(task)
    if stage == "success":
        return (
            "The candidate crossed schema, binding, typed execution, fresh STEP "
            "validation, deterministic checks, and visual review. This does not by "
            "itself prove that the edit satisfied the human request."
        )
    if stage == "planner":
        return (
            "No schema-valid plan left the model boundary. The case-specific root "
            "below distinguishes output-budget exhaustion from contract validation."
        )
    if stage == "grounding":
        return (
            "The raw trace calls this grounding, but that stage combines feature "
            "selection with required-parameter binding. See the case-specific root."
        )
    if stage == "execution":
        return (
            "The plan and target compiled, but a parameter or CAD-kernel operation "
            "failed before a publishable candidate was completed."
        )
    if stage == "verification":
        return (
            "A valid candidate exists, but a deterministic or coarse visual gate did "
            "not accept it."
        )
    return "The run stopped before producing a confirmed candidate."


def _pipeline_trace(task: dict[str, Any]) -> str:
    terminal = _stage(task)
    order = ("planner", "grounding", "execution", "verification")
    labels = ("Plan JSON", "Bind target + parameters", "Execute CAD", "Machine checks")
    if terminal == "success":
        states = ["pass"] * len(order)
    else:
        stop = order.index(terminal) if terminal in order else 0
        states = [
            "pass" if index < stop else "fail" if index == stop else "skip"
            for index in range(len(order))
        ]
    human_tone = CASE_ANALYSIS[task["label"]].audit_tone
    human_state = (
        "pass" if human_tone == "pass" else "warn" if human_tone == "warn" else "fail"
    )
    nodes = [
        f'<span class="pipe-node {state}"><i>{index + 1}</i>{_esc(label)}</span>'
        for index, (label, state) in enumerate(zip(labels, states, strict=True))
    ]
    nodes.append(f'<span class="pipe-node {human_state}"><i>5</i>Human meaning</span>')
    return (
        '<div class="mini-pipeline">'
        + '<b class="pipe-arrow">→</b>'.join(nodes)
        + "</div>"
    )


def _packet_views(packet: dict[str, Any], key: str) -> dict[str, str]:
    views = packet["views"] if key == "views" else packet[key]["views"]
    result: dict[str, str] = {}
    for view in views:
        name = view["camera"]["spec"]["name"]
        raw = view.get("grounded_path") or view["plain_path"]
        result[name] = raw
    return result


def _case_visuals(task: dict[str, Any]) -> str:
    view_names = CASE_ANALYSIS[task["label"]].views
    review_path = task.get("review_packet")
    if review_path:
        packet = _json(_resolve(review_path))
        source = _packet_views(packet, "source_views")
        candidate = _packet_views(packet, "candidate_views")
        rows = []
        for name in view_names:
            if name not in source or name not in candidate:
                continue
            rows.append(
                f"""
                <div class="view-pair">
                  <figure><figcaption>Source · {_esc(name)}</figcaption>
                    <a href="{_url(source[name])}"><img loading="lazy" src="{_url(source[name])}" alt="Source {_esc(name)} view"></a>
                  </figure>
                  <figure><figcaption>Candidate · {_esc(name)}</figcaption>
                    <a href="{_url(candidate[name])}"><img loading="lazy" src="{_url(candidate[name])}" alt="Candidate {_esc(name)} view"></a>
                  </figure>
                </div>"""
            )
        return "".join(rows)

    packet = _json(_resolve(task["planner_packet"]))
    source = _packet_views(packet, "views")
    figures = []
    for name in view_names:
        if name not in source:
            continue
        figures.append(
            f"""
            <figure><figcaption>Source evidence · {_esc(name)}</figcaption>
              <a href="{_url(source[name])}"><img loading="lazy" src="{_url(source[name])}" alt="Grounded source {_esc(name)} view"></a>
            </figure>"""
        )
    return '<div class="source-only">' + "".join(figures) + "</div>"


def _ops(task: dict[str, Any]) -> str:
    operations = task.get("planned_operations") or task.get("executed_operations") or []
    if not operations:
        return "No compiled operation"
    return " → ".join(_esc(operation) for operation in operations)


def _case_card(
    index: int,
    direct: dict[str, Any],
    routed: dict[str, Any],
) -> str:
    tone, outcome = _outcome(direct)
    routed_tone, routed_outcome = _outcome(routed)
    analysis = CASE_ANALYSIS[direct["label"]]
    error = direct.get("error") or "No recorded error."
    review = direct.get("review_summaries") or []
    review_text = review[-1] if review else "No visual-review decision was reached."
    return f"""
    <article class="case" id="case-{_esc(direct["label"])}">
      <div class="case-head">
        <div><span class="eyebrow">Batch B · case {index:02d} · {_esc(direct["difficulty"])}</span>
          <h3>{_esc(direct["label"].replace("-", " ").title())}</h3></div>
        <div class="badges"><span class="badge {tone}">{_esc(outcome)}</span>
          <span class="badge {analysis.audit_tone}">Human audit: {_esc(analysis.audit_label)}</span>
          <span class="badge {routed_tone}">Routed: {_esc(routed_outcome)}</span></div>
      </div>
      <div class="request"><span>Verbatim edit request</span><p>{_esc(direct["instruction"])}</p></div>
      {_pipeline_trace(direct)}
      <div class="case-summary">
        <div><strong>Plain-language intent</strong><span>{_esc(analysis.plain_intent)}</span></div>
        <div><strong>Direct-plan root cause</strong><span>{_esc(analysis.direct_root)}</span></div>
        <div><strong>Routed root cause</strong><span>{_esc(analysis.routed_root)}</span></div>
        <div><strong>Human audit</strong><span>{_esc(analysis.audit_note)}</span></div>
      </div>
      <div class="next-control"><strong>Required harness control</strong><span>{_esc(analysis.next_control)}</span></div>
      <div class="evidence">{_case_visuals(direct)}</div>
      <details><summary>Technical trace summary</summary>
        <p><strong>Raw direct-plan stage:</strong> {_esc(_friendly_diagnosis(direct))}</p>
        <p><strong>Direct-plan operation:</strong> {_ops(direct)}</p>
        <p><strong>Direct-plan error:</strong> {_esc(error)}</p>
        <p><strong>Visual gate:</strong> {_esc(review_text)}</p>
        <p><strong>Static expected path:</strong> {_esc(" → ".join(direct["expected_operations"]))}</p>
        <p><strong>Coverage classification:</strong> {_esc(direct["expected_coverage_mode"])} — {_esc(direct["coverage_reason"])}</p>
      </details>
    </article>"""


def _gallery_case(case: dict[str, Any]) -> str:
    source_packet = _json(_resolve(case["source_packet"]))
    candidate_packet = _json(_resolve(case["candidate_packet"]))
    source = _packet_views(source_packet, "views")
    candidate = _packet_views(candidate_packet, "views")
    name = "toprightiso"
    return f"""
    <article class="gallery-case">
      <div class="gallery-title"><h3>{_esc(case["label"].replace("-", " ").title())}</h3>
        <span>{_esc(" → ".join(case["operations"]))}</span></div>
      <div class="request small"><span>Full synthetic request</span><p>{_esc(case["request"])}</p></div>
      <div class="view-pair compact">
        <figure><figcaption>Source</figcaption><a href="{_url(source[name])}">
          <img loading="lazy" src="{_url(source[name])}" alt="Source for {_esc(case["label"])}"></a></figure>
        <figure><figcaption>Executed candidate</figcaption><a href="{_url(candidate[name])}">
          <img loading="lazy" src="{_url(candidate[name])}" alt="Candidate for {_esc(case["label"])}"></a></figure>
      </div>
    </article>"""


def _bar_rows(manifest: dict[str, Any], condition: str) -> str:
    counts = Counter(_stage(task) for task in manifest["tasks"])
    order = ("success", "planner", "grounding", "execution", "verification")
    rows = []
    for stage in order:
        count = counts.get(stage, 0)
        width = 100.0 * count / max(1, manifest["task_count"])
        rows.append(
            f"""<div class="bar-row"><span>{_esc(stage)}</span>
            <div class="bar-track"><i class="bar {stage}" style="width:{width:.2f}%"></i></div>
            <strong>{count}</strong></div>"""
        )
    return f'<div class="stage-chart"><h3>{_esc(condition)}</h3>{"".join(rows)}</div>'


def _comparison_rows(direct: dict[str, Any], routed: dict[str, Any]) -> str:
    direct_by = _task_by_label(direct)
    routed_by = _task_by_label(routed)
    rows = []
    for task in direct["tasks"]:
        label = task["label"]
        analysis = CASE_ANALYSIS[label]
        direct_tone, direct_text = _outcome(direct_by[label])
        routed_tone, routed_text = _outcome(routed_by[label])
        rows.append(
            f"""<tr><td><a href="#case-{_esc(label)}">{_esc(label)}</a></td>
            <td><span class="badge {routed_tone}">{_esc(routed_text)}</span></td>
            <td>{_esc(analysis.routed_root)}</td>
            <td><span class="badge {direct_tone}">{_esc(direct_text)}</span></td>
            <td>{_esc(analysis.direct_root)}</td>
            <td>{_esc(_ops(direct_by[label]))}</td></tr>"""
        )
    return "".join(rows)


def _stat(value: object, label: str, note: str) -> str:
    return f"""<div class="stat"><strong>{_esc(value)}</strong><span>{_esc(label)}</span><small>{_esc(note)}</small></div>"""


def _build_html(
    routed: dict[str, Any],
    direct: dict[str, Any],
    gallery: dict[str, Any],
    coverage: dict[str, Any],
) -> str:
    routed_candidates = sum(
        task.get("execution") is not None for task in routed["tasks"]
    )
    direct_candidates = sum(
        task.get("execution") is not None for task in direct["tasks"]
    )
    direct_accepted = sum(task["status"] == "executed" for task in direct["tasks"])
    plausible_complete = sum(
        CASE_ANALYSIS[task["label"]].audit_label == "Plausibly complete"
        for task in direct["tasks"]
    )
    direct_checks = sum(
        len(task.get("deterministic_checks", [])) for task in direct["tasks"]
    )
    operations = "".join(
        f'<span class="op">{_esc(operation.value)}</span>' for operation in Operation
    )
    routed_by = _task_by_label(routed)
    cases = "".join(
        _case_card(index, task, routed_by[task["label"]])
        for index, task in enumerate(direct["tasks"], start=1)
    )
    gallery_cases = "".join(_gallery_case(case) for case in gallery["cases"])
    total_calls = routed["model_calls_made"] + direct["model_calls_made"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Operation breadth — neuralCAD editing harness</title>
<style>
:root{{--ink:#17202a;--muted:#647081;--line:#dce2e8;--paper:#f4f6f8;--card:#fff;--blue:#1e63d7;--cyan:#0a8aa0;--green:#147a55;--amber:#a96208;--red:#b73333;--navy:#10243f}}
*{{box-sizing:border-box}} html{{scroll-behavior:smooth}} body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
a{{color:var(--blue)}} img{{display:block;width:100%;height:auto;background:#fff}} .wrap{{width:min(1480px,calc(100% - 40px));margin:auto}}
header{{background:linear-gradient(135deg,#0d1c31,#183a63 58%,#0b6f7b);color:#fff;padding:62px 0 54px}}
.kicker,.eyebrow{{font-size:.77rem;letter-spacing:.12em;text-transform:uppercase;font-weight:800}} h1{{font-size:clamp(2.3rem,5vw,5rem);line-height:1.02;margin:.18em 0;max-width:1050px}} header p{{max-width:900px;font-size:1.22rem;color:#dbe9f6}}
.scope{{display:inline-flex;gap:8px;flex-wrap:wrap;margin-top:14px}} .scope span{{border:1px solid #ffffff42;border-radius:999px;padding:7px 12px;background:#ffffff0d}}
nav{{position:sticky;top:0;z-index:5;background:#ffffffee;backdrop-filter:blur(12px);border-bottom:1px solid var(--line)}} nav .wrap{{display:flex;gap:22px;overflow:auto;padding:12px 0}} nav a{{color:var(--ink);text-decoration:none;white-space:nowrap;font-weight:700;font-size:.9rem}}
main section{{padding:58px 0}} section.alt{{background:#eaf0f5}} .section-head{{max-width:920px;margin-bottom:28px}} .section-head h2{{font-size:clamp(1.75rem,3vw,2.8rem);line-height:1.1;margin:.2em 0}} .section-head p{{color:var(--muted);font-size:1.08rem}}
.stats{{display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin-top:-26px;position:relative}} .stat{{background:var(--card);border:1px solid var(--line);box-shadow:0 8px 24px #17304f14;border-radius:14px;padding:22px;display:flex;flex-direction:column}} .stat strong{{font-size:2.25rem;line-height:1;color:var(--navy)}} .stat span{{font-weight:800;margin-top:8px}} .stat small{{color:var(--muted);margin-top:5px}}
.architecture{{display:grid;grid-template-columns:repeat(6,1fr);gap:24px;align-items:stretch}} .node{{background:#fff;border:1px solid var(--line);border-top:4px solid var(--blue);border-radius:12px;padding:20px;position:relative}} .node:not(:last-child)::after{{content:"→";position:absolute;right:-21px;top:43%;font-weight:900;color:var(--blue);font-size:1.35rem}} .node strong{{display:block;margin-bottom:6px}} .node span{{font-size:.9rem;color:var(--muted)}}
.coverage-grid{{display:grid;grid-template-columns:330px 1fr;gap:28px;align-items:center}} .donut{{width:280px;aspect-ratio:1;border-radius:50%;background:conic-gradient(var(--green) 0 80.56%,var(--amber) 80.56% 100%);display:grid;place-items:center;margin:auto}} .donut::after{{content:"29 / 36\\A typed path";white-space:pre;text-align:center;display:grid;place-items:center;width:68%;aspect-ratio:1;background:var(--paper);border-radius:50%;font-size:1.5rem;font-weight:900;line-height:1.15}} .ops{{display:flex;flex-wrap:wrap;gap:9px}} .op{{font:700 .82rem ui-monospace,SFMono-Regular,Consolas,monospace;background:#fff;border:1px solid #cbd5df;border-radius:8px;padding:8px 10px}}
.condition-flow{{display:grid;grid-template-columns:1fr 1fr;gap:18px}} .condition{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:22px}} .flow{{display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin:16px 0}} .flow span{{background:#edf4ff;border:1px solid #bdd2f2;border-radius:8px;padding:8px 10px;font-size:.86rem;font-weight:750}} .flow b{{color:var(--blue)}}
.decode-grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:24px}} .decode{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:22px}} .decode h3{{margin-top:0}} .decode strong{{color:var(--navy)}} .taxonomy{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:20px}} .taxonomy>div{{background:#fff;border:1px solid var(--line);border-left:5px solid var(--blue);border-radius:10px;padding:16px}} .taxonomy h3{{font-size:1rem;margin:0 0 6px}} .taxonomy p{{font-size:.9rem;color:var(--muted);margin:0}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:24px 0}} .stage-chart{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:20px}} .stage-chart h3{{margin-top:0}} .bar-row{{display:grid;grid-template-columns:92px 1fr 28px;gap:10px;align-items:center;margin:10px 0}} .bar-track{{height:13px;background:#edf0f3;border-radius:20px;overflow:hidden}} .bar{{display:block;height:100%;background:var(--red)}} .bar.success{{background:var(--green)}} .bar.grounding{{background:#7257b6}} .bar.execution{{background:var(--amber)}} .bar.verification{{background:var(--cyan)}}
.table-wrap{{overflow:auto;background:#fff;border:1px solid var(--line);border-radius:14px}} table{{border-collapse:collapse;width:100%;min-width:850px}} th,td{{text-align:left;padding:13px 15px;border-bottom:1px solid var(--line);vertical-align:top}} th{{background:#f5f8fb;font-size:.8rem;text-transform:uppercase;letter-spacing:.08em}} .badge{{display:inline-block;border-radius:999px;padding:5px 9px;font-size:.76rem;font-weight:850;background:#eef1f4;color:#46515c}} .badge.pass{{background:#daf2e7;color:#075c3d}} .badge.warn{{background:#fff0d8;color:#835000}} .badge.fail{{background:#fae3e3;color:#8e2424}}
.gallery{{display:grid;grid-template-columns:1fr 1fr;gap:22px}} .gallery-case,.case{{background:#fff;border:1px solid var(--line);border-radius:16px;box-shadow:0 8px 24px #17304f10;overflow:hidden}} .gallery-title{{padding:20px 22px 8px;display:flex;justify-content:space-between;gap:12px;align-items:baseline}} .gallery-title h3{{margin:0}} .gallery-title span{{font:700 .8rem ui-monospace,monospace;color:var(--blue)}}
.request{{margin:18px 22px 22px;border-left:5px solid var(--blue);background:#edf4ff;padding:16px 18px}} .request span{{display:block;font-size:.72rem;font-weight:900;letter-spacing:.1em;text-transform:uppercase;color:var(--blue)}} .request p{{font-size:1.08rem;font-weight:680;margin:6px 0 0}} .request.small p{{font-size:.94rem}}
.view-pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px}} .view-pair.compact{{padding:0 16px 16px}} figure{{margin:0;border:1px solid var(--line);background:#fff;overflow:hidden}} figcaption{{padding:9px 12px;background:#f3f6f8;font-size:.8rem;font-weight:850;text-transform:uppercase;letter-spacing:.05em}} .view-pair img{{min-height:360px;object-fit:contain}} .view-pair.compact img{{min-height:260px}} .source-only{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}} .source-only img{{min-height:300px;object-fit:contain}}
.case{{margin:28px 0;padding:26px}} .case-head{{display:flex;justify-content:space-between;gap:22px;align-items:flex-start}} .case-head h3{{font-size:1.85rem;margin:.15em 0}} .badges{{display:flex;gap:7px;flex-wrap:wrap;justify-content:flex-end}} .mini-pipeline{{display:flex;align-items:stretch;gap:7px;margin:0 0 18px;overflow:auto}} .pipe-node{{min-width:145px;border:1px solid var(--line);border-radius:9px;padding:10px;background:#f0f3f6;font-size:.8rem;font-weight:800}} .pipe-node i{{display:inline-grid;place-items:center;width:22px;height:22px;border-radius:50%;margin-right:7px;background:#8b949e;color:#fff;font-style:normal}} .pipe-node.pass{{background:#e2f5ec;border-color:#9fd4bd}} .pipe-node.pass i{{background:var(--green)}} .pipe-node.warn{{background:#fff2dc;border-color:#edc98e}} .pipe-node.warn i{{background:var(--amber)}} .pipe-node.fail{{background:#fbe7e7;border-color:#e8aaaa}} .pipe-node.fail i{{background:var(--red)}} .pipe-node.skip{{opacity:.55}} .pipe-arrow{{align-self:center;color:var(--blue)}} .case-summary{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin:0 0 12px}} .case-summary>div{{border:1px solid var(--line);background:#f7f9fb;border-radius:10px;padding:14px}} .case-summary strong,.case-summary span,.next-control strong,.next-control span{{display:block}} .case-summary span{{color:var(--muted);margin-top:5px}} .next-control{{border-left:5px solid var(--cyan);background:#eaf8fa;padding:14px 16px;margin:0 0 22px}} .next-control span{{margin-top:4px;color:#35515a}} .evidence{{background:#e7ecef;padding:14px;border-radius:12px}} details{{margin-top:16px;border-top:1px solid var(--line);padding-top:12px}} summary{{cursor:pointer;font-weight:800}}
.priority-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}} .priority{{background:#fff;border:1px solid var(--line);border-radius:13px;padding:20px}} .priority b{{display:grid;place-items:center;width:34px;height:34px;border-radius:50%;background:var(--navy);color:#fff}} .priority h3{{margin:.8em 0 .35em}} .priority p{{color:var(--muted)}} .callout{{background:#0f263f;color:#fff;border-radius:16px;padding:26px;font-size:1.14rem;margin-top:24px}} footer{{padding:36px 0;color:var(--muted)}}
@media(max-width:1050px){{.stats{{grid-template-columns:repeat(2,1fr)}}.architecture{{grid-template-columns:repeat(3,1fr)}}.node::after{{display:none}}.coverage-grid{{grid-template-columns:1fr}}.gallery{{grid-template-columns:1fr}}.case-summary,.priority-grid,.taxonomy{{grid-template-columns:1fr 1fr}}}}
@media(max-width:700px){{.wrap{{width:min(100% - 22px,1480px)}}.stats,.charts,.condition-flow,.decode-grid,.case-summary,.priority-grid,.taxonomy,.view-pair,.source-only{{grid-template-columns:1fr}}.architecture{{grid-template-columns:1fr 1fr}}.case{{padding:14px}}.case-head{{display:block}}.badges{{justify-content:flex-start}}.view-pair img,.source-only img{{min-height:0}}}}
</style></head><body>
<header><div class="wrap"><span class="kicker">Milestone 10 · operation breadth · source-only Batch B</span>
<h1>The executor is broad enough to expose the real front-end bottleneck.</h1>
<p>Six representative typed edits execute end-to-end on synthetic B-reps. The real Batch B comparison then separates failures caused by the routed intent schema from failures in selectors, parameter binding, CAD execution, and review.</p>
<div class="scope"><span>No ground truth during inference</span><span>Batch D closed</span><span>Human feedback re-audit</span><span>Terra planner</span><span>Luna visual gate</span><span>Fresh STEP validation</span></div></div></header>
<nav><div class="wrap"><a href="#result">Result</a><a href="#architecture">Architecture</a><a href="#decode">Failure labels</a><a href="#coverage">Coverage</a><a href="#ablation">Schema ablation</a><a href="#gallery">Executor gallery</a><a href="#cases">12 real requests</a><a href="#next">Next harness layer</a></div></nav>
<main>
<section id="result"><div class="wrap"><div class="stats">
{_stat(len(Operation), "registered operations", "one planner/executor catalog")}
{_stat(f"{gallery['case_count']}/{gallery['case_count']}", "visual executor gallery", "valid typed candidates")}
{_stat(f"{coverage['typed_path_count']}/{coverage['request_count']}", "static A-C typed reach", "request decomposition, not success")}
{_stat(f"{routed_candidates} → {direct_candidates}", "real candidates", "routed schema → direct plan")}
{_stat(f"{plausible_complete}/12", "plausibly complete", f"{direct_accepted} pipeline-accepted; {direct_checks} checks; {total_calls} calls")}
</div><div class="section-head"><span class="eyebrow">Bottom line</span><h2>Operation breadth and usable autonomy are different.</h2>
<p>The typed hand can create, cut, add, offset, finish, transform, repeat, delete, checkpoint, and rebind targets. After human feedback, only the nozzle edit remains plausibly complete; the whistle-rounding candidate is now marked target-unverified, and the whistle rebuild completed only one of three clauses. The remaining ceiling is dominated by request decomposition, semantic target confirmation, parameter binding, and completion verification—not by the absence of another generic CAD primitive.</p></div>
<div class="callout">The report's old stage labels were too coarse. “Planner” described where data stopped, not why; “grounding” combined feature selection with parameter binding; and pipeline acceptance did not guarantee semantic correctness.</div></div></section>

<section id="architecture" class="alt"><div class="wrap"><div class="section-head"><span class="eyebrow">What was built</span><h2>One deep execution seam, with re-observation between every edit.</h2><p>The model chooses from one capability registry. The harness resolves current topology, executes one typed step, exports and reimports STEP, then resolves the next selector against the new B-rep.</p></div>
<div class="architecture"><div class="node"><strong>1 · Observe</strong><span>7 views + compressed inventory; full B-rep stays host-side</span></div><div class="node"><strong>2 · Plan</strong><span>Catalog operations, selectors, constraints, parameters</span></div><div class="node"><strong>3 · Compile</strong><span>Validate capability and bind current handles</span></div><div class="node"><strong>4 · Execute</strong><span>CadQuery operation + per-step checkpoint</span></div><div class="node"><strong>5 · Re-observe</strong><span>Fresh import, fresh handles, selector rebind</span></div><div class="node"><strong>6 · Verify</strong><span>Deterministic facts before coarse visual review</span></div></div></div></section>

<section id="decode"><div class="wrap"><div class="section-head"><span class="eyebrow">How to read the report</span><h2>“Stopped at” names a boundary, not a root cause.</h2><p>The raw manifest records the first pipeline boundary that rejected the attempt. The re-audit below separates protocol, semantic, geometric, execution, and verification causes.</p></div>
<div class="decode-grid"><div class="decode"><h3>Stopped at Planner</h3><p><strong>No target was grounded and the CAD kernel was never called.</strong> In the routed condition, six of eight final planner stops were cross-field EditContract validation failures. The other two exhausted the 4,000-token completion budget entirely in reasoning and returned no JSON content.</p></div><div class="decode"><h3>Target Grounding</h3><p><strong>An operation idea existed, but it could not become an executable target.</strong> The current label conflates two different boundaries: resolving a selector to exact solid/face/edge handles, and binding every required numeric/tool parameter. Heatbreak failed the former; the direct lever run failed the latter.</p></div></div>
<div class="taxonomy"><div><h3>Input missing or ambiguous</h3><p>Mounting reference, rib location, groove definition, and lever color.</p></div><div><h3>Planner semantics</h3><p>Wrong or unproven target, omitted request clauses, arbitrary design decisions.</p></div><div><h3>Feature/parameter binding</h3><p>Zero matching edges/faces, wrong world axis, missing canonical parameter keys.</p></div><div><h3>Executor behavior</h3><p>Chamfer kernel failure, primitive schema mismatch, copy overlap/dataflow policy.</p></div><div><h3>Verification failure</h3><p>Whistle rebuild falsely accepted; rib semantics missed; rounded target unproven.</p></div><div><h3>Report observability</h3><p>No post-grounding target overlay and fixed views hid the Coffee back evidence.</p></div></div></div></section>

<section id="coverage"><div class="wrap"><div class="section-head"><span class="eyebrow">Static breadth audit</span><h2>Most development requests decompose into the catalog, but seven do not.</h2><p>All 36 requests in Batches A-C were classified without opening their reference edits. Twenty have direct typed paths, nine require typed operations plus an editor policy, three require a missing design concept, and four require topology reconstruction.</p></div><div class="coverage-grid"><div class="donut"></div><div><h3>Executable vocabulary</h3><div class="ops">{operations}</div><p><strong>Typed path</strong> means the requested geometry can be expressed as a composition. It does not mean the planner can infer every missing parameter or identify every feature.</p></div></div></div></section>

<section id="ablation" class="alt"><div class="wrap"><div class="section-head"><span class="eyebrow">Controlled live comparison</span><h2>Does the intent-contract wrapper help or block the typed catalog?</h2><p>Both conditions use the same 12 Batch B requests, source models, seven marker-linked images, compact inventory, Terra model, operation catalog, compiler, executor, deterministic checks, and Luna review. Only the model response schema changes.</p></div>
<div class="condition-flow"><div class="condition"><h3>Condition A · routed contract</h3><div class="flow"><span>request</span><b>→</b><span>EditContract</span><b>→</b><span>2–3 variants when needed</span><b>→</b><span>PlanDraft</span></div><p>Useful for exposing ambiguity, but strict route, free-parameter, missing-decision, and variant-count consistency can stop a geometrically plausible plan.</p></div><div class="condition"><h3>Condition B · direct PlanDraft</h3><div class="flow"><span>request</span><b>→</b><span>one PlanDraft</span><b>→</b><span>typed compile</span><b>→</b><span>execute</span></div><p>Removes the contract schema as a confound. It can still omit request clauses or make an arbitrary design choice, so execution success is not semantic completeness.</p></div></div>
<div class="callout">This is a one-run model ablation, not a seeded deterministic replay. The configured input evidence and downstream harness are controlled, but provider sampling remains stochastic; the condition difference is diagnostic evidence, not a precise causal effect size.</div>
<div class="charts">{_bar_rows(routed, "A · routed contract")}{_bar_rows(direct, "B · direct PlanDraft")}</div>
<div class="table-wrap"><table><thead><tr><th>Request</th><th>Routed boundary</th><th>Routed root cause</th><th>Direct boundary</th><th>Direct root cause</th><th>Direct-plan operations</th></tr></thead><tbody>{_comparison_rows(direct, routed)}</tbody></table></div></div></section>

<section id="gallery"><div class="wrap"><div class="section-head"><span class="eyebrow">Hand-only control</span><h2>The same public harness executes visible catalog edits when the plan is known.</h2><p>These six controls use deterministic planners, then pass through the public Harness interface, selector resolution, typed execution, checkpointing, export/reimport, and fresh rendering. They isolate the executor from VLM planning.</p></div><div class="gallery">{gallery_cases}</div></div></section>

<section id="cases" class="alt"><div class="wrap"><div class="section-head"><span class="eyebrow">All 12 Batch B requests</span><h2>Request first, then intent, pipeline, geometry, and root cause.</h2><p>Every comparison places the full request immediately before a plain-language interpretation and a five-stage trace. A source-only panel means no candidate reached review; it is not a hidden no-op. The Coffee case now starts with the back view, and Whistle Rounding starts with the diagnostic right view.</p></div>{cases}</div></section>

<section id="next"><div class="wrap"><div class="section-head"><span class="eyebrow">Revised Milestone 11</span><h2>Replace the brittle front end before adding another CAD primitive.</h2><p>The next experiment should attack the failure boundaries exposed by these exact 12 requests.</p></div><div class="priority-grid">
<div class="priority"><b>1</b><h3>Simple obligations first</h3><p>Replace the monolithic routed contract with a small request ledger: required edits, preserved invariants, explicit dimensions, relations, and unresolved references. Avoid cross-field route validators in the model output.</p></div>
<div class="priority"><b>2</b><h3>Confirm targets visually</h3><p>After deterministic grounding, render the exact selected faces/edges in bright overlays. Require target confirmation before execution and use opposite/symmetric/reference relationships for “same as” requests.</p></div>
<div class="priority"><b>3</b><h3>Canonical compiler adapters</h3><p>Normalize parameter aliases and primitive schemas, support step-output references, allow declared attachment overlap, and retain per-edge chamfer diagnostics.</p></div>
<div class="priority"><b>4</b><h3>Verify meaning, not activity</h3><p>Check every ledger obligation after execution, show task-relevant views, and reserve the VLM for coarse semantic judgments. Ambiguous design requests should branch or abstain instead of fabricating geometry.</p></div>
</div><div class="callout">Rerun the same Batch B set and report five outcomes separately: schema survival, target confirmation, obligation coverage, executable-candidate production, and human semantic acceptance. Freeze for Batch C only after the failure traces—not just the aggregate success count—improve. Keep Batch D closed.</div></div></section>
</main><footer><div class="wrap">Generated from immutable operation-breadth manifests. Reference edits and Batch D were not opened. Click any image for the full-size render.</div></footer>
</body></html>"""


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    routed = _json(ROUTED_MANIFEST)
    direct = _json(DIRECT_MANIFEST)
    gallery = _json(GALLERY_MANIFEST)
    coverage = _json(COVERAGE_MATRIX)
    routed_labels = {task["label"] for task in routed["tasks"]}
    direct_labels = {task["label"] for task in direct["tasks"]}
    if routed_labels != direct_labels or len(direct_labels) != 12:
        raise RuntimeError("The two live conditions do not contain the same 12 tasks")
    if any(
        manifest[key] is not False
        for manifest in (routed, direct)
        for key in ("ground_truth_opened", "reference_edit_opened", "batch_d_opened")
    ):
        raise RuntimeError("Report inputs are not source-only")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        _build_html(routed, direct, gallery, coverage),
        encoding="utf-8",
    )
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
