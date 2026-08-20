#!/usr/bin/env python3
"""Build the source-only Batch B development / frozen Batch C report."""

from __future__ import annotations

import html
import json
import shutil
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.grounded_views import (
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import EditTask
from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

from experiments.focus_consensus_expansion.run_batch import (
    _batch_cases,
    _model_calls,
)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "experiments" / "focus_consensus_expansion" / "artifacts"
REPORT = ROOT / "reports" / "focus-consensus-expansion-v1"
RESULTS = ROOT / "experiments" / "focus_consensus_expansion" / "results_v1.json"
FROZEN_COMMIT = "8eff89a41582b633e6ecf9ae2362eaf88d2845aa"


def main() -> None:
    c_cases = _combined_batch_c_cases()
    b_cases = _read_json(ARTIFACTS / "m25_batch_b_v4_targeted" / "summary.json")[
        "results"
    ]
    stage_counts = Counter(str(case["failure_stage"]) for case in c_cases)
    report_assets: dict[str, str] = {}
    REPORT.mkdir(parents=True, exist_ok=True)
    assets_dir = REPORT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    for case in c_cases:
        case["report_image"] = _asset(_case_image(case), assets_dir, report_assets)

    b_by_id = {str(case["request_id"]): case for case in b_cases}
    b_visuals = {
        "rope": _review_pair(
            b_by_id["F332D3FXML85WLR2_1770208371.265217"],
            assets_dir,
            report_assets,
            view_index=1,
        ),
        "lever": _review_pair(
            b_by_id["B7A2N74ZJBF9MZHU_1770174133.012106"],
            assets_dir,
            report_assets,
        ),
        "button": _asset(
            _case_image(b_by_id["B7A2N74ZJBF9MZHU_1770174308.67968"]),
            assets_dir,
            report_assets,
        ),
        "coffee": _asset(
            _case_image(b_by_id["B7A2N74ZJBF9MZHU_1770174519.556716"]),
            assets_dir,
            report_assets,
        ),
    }
    flange_checkpoint = _render_flange_checkpoint()
    b_visuals["flange_checkpoint"] = _asset(
        flange_checkpoint, assets_dir, report_assets
    )

    portable_cases = [_portable_case(case) for case in c_cases]
    payload: dict[str, Any] = {
        "experiment": "focus_consensus_expansion_v1",
        "frozen_commit": FROZEN_COMMIT,
        "source_only": True,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "model": "gpt-5.6-terra",
        "policy": {
            "scout_samples": 2,
            "confirmation_samples": 2,
            "interaction_enabled": False,
            "planner_attempts": 2,
            "visual_review_reasoning": "low",
        },
        "batch_c": {
            "case_count": 12,
            "executed_count": sum(case["status"] == "executed" for case in c_cases),
            "reached_execution_count": sum(
                case["failure_stage"] == "execution" for case in c_cases
            ),
            "pre_execution_stop_count": sum(
                case["failure_stage"] != "execution" for case in c_cases
            ),
            "failure_stage_counts": dict(sorted(stage_counts.items())),
            "interrupted_case": {
                "request_id": c_cases[6]["request_id"],
                "reason": "confirmed_non_terminating_marker_collision_loop",
                "resume_case_count": 5,
            },
        },
        "batch_b_development": {
            "targeted_case_count": len(b_cases),
            "valid_candidate_count": sum(
                case.get("execution_valid") is True for case in b_cases
            ),
            "human_reference_opened": False,
            "note": (
                "Targeted development evidence is diagnostic and is not a held-out "
                "success-rate estimate."
            ),
        },
        "cases": portable_cases,
        "assets": [
            {"path": path, "sha256": digest}
            for path, digest in sorted(report_assets.items())
        ],
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    RESULTS.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (REPORT / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (REPORT / "index.html").write_text(
        _html(c_cases, stage_counts, b_by_id, b_visuals), encoding="utf-8"
    )


def _combined_batch_c_cases() -> list[dict[str, Any]]:
    expected = _batch_cases("C")
    first = [
        _read_json(path)
        for path in sorted(
            (ARTIFACTS / "m25_batch_c_v1" / "cases").glob("0[1-6]-*/case_summary.json")
        )
    ]
    if len(first) != 6:
        raise ValueError("Frozen Batch C prefix must contain six completed cases")
    resume_summary = _read_json(ARTIFACTS / "m25_batch_c_v1_resume" / "summary.json")
    if resume_summary.get("git") != {"commit": FROZEN_COMMIT, "dirty": False}:
        raise ValueError("Batch C resume was not run from the frozen clean commit")
    resume = resume_summary.get("results")
    if not isinstance(resume, list) or len(resume) != 5:
        raise ValueError("Frozen Batch C resume must contain five cases")
    combined = [*first, _hung_case(expected[6]), *resume]
    actual_ids = [str(case["request_id"]) for case in combined]
    expected_ids = [case["request_id"] for case in expected]
    if actual_ids != expected_ids:
        raise ValueError(
            "Combined Batch C request order does not match the frozen batch"
        )
    return combined


def _hung_case(source: dict[str, str]) -> dict[str, Any]:
    case_dir = next(
        (ARTIFACTS / "m25_batch_c_v1" / "cases").glob("07-3YH2WFSRM22W7DKT-*")
    )
    run_dir = case_dir / "run"
    interpretation = _read_json(
        run_dir / "semantic_discovery" / "02_interpretation.json"
    )
    hypothesis = interpretation["hypotheses"][0]
    decision = _read_json(run_dir / "active_perception" / "02_focus_decision.json")
    source_views = sorted(
        (run_dir / "semantic_discovery" / "candidate_views").glob("*_targets.png")
    )[:3]
    focus_views = sorted(
        (run_dir / "active_perception" / "focus_views" / "target_fit").glob(
            "*_focus.png"
        )
    )
    return {
        **source,
        "status": "failed",
        "failure_stage": "perception_renderer_hang",
        "error": (
            "Confirmed non-terminating marker-label collision loop in "
            "focused_views._draw_compact_group_markers; KeyboardInterrupt stack "
            "ended at focused_views.py:796."
        ),
        "decision_class": interpretation.get("decision_class"),
        "semantic_query": hypothesis.get("geometry_query"),
        "semantic_role": hypothesis.get("target_role"),
        "perception_outcome": decision.get("outcome"),
        "selected_group_ids": decision.get("group_ids", []),
        "plan_operations": [],
        "execution_valid": None,
        "execution_complete": None,
        "request_complete": False,
        "review_decisions": [],
        "model_calls": _model_calls(run_dir),
        "source_views": [str(path.resolve()) for path in source_views],
        "focus_views": [str(path.resolve()) for path in focus_views],
        "candidate_views": [],
        "trace_dir": str(run_dir.resolve()),
    }


def _portable_case(case: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "batch",
        "request_id",
        "difficulty",
        "operation_tags",
        "instruction",
        "status",
        "failure_stage",
        "error",
        "decision_class",
        "semantic_query",
        "semantic_role",
        "perception_outcome",
        "selected_group_ids",
        "plan_operations",
        "execution_valid",
        "execution_complete",
        "request_complete",
        "review_decisions",
        "model_calls",
        "report_image",
    )
    return {key: case.get(key) for key in keys}


def _case_image(case: dict[str, Any]) -> Path:
    for key in ("focus_views", "candidate_views", "source_views"):
        raw = case.get(key)
        if isinstance(raw, list):
            for value in raw:
                path = Path(str(value))
                if path.is_file():
                    return path
    trace = Path(str(case.get("trace_dir", "")))
    fallback = sorted((trace / "semantic_discovery" / "source_views").glob("*.png"))
    if fallback:
        return fallback[0]
    raise FileNotFoundError(f"No report image for {case.get('request_id')}")


def _review_pair(
    case: dict[str, Any],
    assets_dir: Path,
    report_assets: dict[str, str],
    *,
    view_index: int = 0,
) -> dict[str, str]:
    trace = Path(str(case["trace_dir"]))
    packets = sorted(trace.glob("review_attempt_*/packet.json"))
    if not packets:
        raise FileNotFoundError(f"No review packet for {case['request_id']}")
    packet = _read_json(packets[-1])
    source_views = packet["source_views"]["views"]
    candidate_views = packet["candidate_views"]["views"]
    return {
        "source": _asset(
            Path(source_views[view_index]["plain_path"]), assets_dir, report_assets
        ),
        "candidate": _asset(
            Path(candidate_views[view_index]["plain_path"]), assets_dir, report_assets
        ),
    }


def _render_flange_checkpoint() -> Path:
    checkpoint = next(
        (
            ARTIFACTS / "m25_batch_c_v1_resume" / "cases" / "04-F332D3FXML85WLR2-*"
        ).parent.glob(
            "04-F332D3FXML85WLR2-*/run/execution_attempt_02/checkpoints/step_01.step"
        )
    )
    temporary = Path(tempfile.mkdtemp(prefix="neuralcad-report-flange-"))
    task = EditTask(
        request_id="flange-step-one",
        instruction="Render the first successful flange construction checkpoint.",
        step_path=checkpoint,
    )
    packet = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        temporary,
        marker_mode="none",
        width=900,
        height=900,
    )
    return Path(packet.views[0].plain_path)


def _asset(source: Path, assets_dir: Path, report_assets: dict[str, str]) -> str:
    payload = source.read_bytes()
    digest = sha256(payload).hexdigest()
    suffix = source.suffix.lower() or ".bin"
    destination = assets_dir / f"{digest[:16]}{suffix}"
    if not destination.exists():
        shutil.copy2(source, destination)
    relative = f"assets/{destination.name}"
    report_assets[relative] = file_sha256(destination)
    return relative


def _html(
    c_cases: list[dict[str, Any]],
    stage_counts: Counter[str],
    b_by_id: dict[str, dict[str, Any]],
    visuals: dict[str, Any],
) -> str:
    case_rows = "".join(_case_row(index, case) for index, case in enumerate(c_cases, 1))
    visual_cases = {index: c_cases[index - 1] for index in (1, 4, 6, 7, 10, 11)}
    deep_dives = "".join(
        _deep_dive(index, case, visuals) for index, case in visual_cases.items()
    )
    rope = b_by_id["F332D3FXML85WLR2_1770208371.265217"]
    lever = b_by_id["B7A2N74ZJBF9MZHU_1770174133.012106"]
    button = b_by_id["B7A2N74ZJBF9MZHU_1770174308.67968"]
    coffee = b_by_id["B7A2N74ZJBF9MZHU_1770174519.556716"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Focus Consensus Expansion — neuralCAD-Edit</title>
<style>
:root{{--ink:#12212e;--muted:#5c6974;--line:#cbd5df;--blue:#1457d9;--cyan:#087e8b;--green:#147a5b;--amber:#9a6100;--red:#b42318;--panel:#fff;--bg:#eef2f6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Inter,Segoe UI,Arial,sans-serif}}main{{max-width:1520px;margin:auto;padding:42px 28px 84px}}h1{{font-size:46px;line-height:1.08;margin:5px 0 12px}}h2{{font-size:30px;margin:0 0 16px}}h3{{font-size:21px;margin:0 0 10px}}code{{background:#e9eef4;padding:2px 5px;border-radius:4px}}.eyebrow{{font-size:12px;font-weight:800;letter-spacing:.15em;text-transform:uppercase;color:var(--blue)}}.lead{{font-size:20px;max-width:1050px}}.muted{{color:var(--muted)}}.hero,.panel,.case-card,.priority{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:26px;margin:22px 0}}.metrics{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:22px 0}}.metric{{border:1px solid var(--line);border-radius:10px;padding:15px;background:#f8fafc}}.metric b{{display:block;font-size:30px}}.metric span{{font-size:13px;color:var(--muted)}}.pipeline{{display:grid;grid-template-columns:repeat(6,minmax(140px,1fr));gap:28px;margin:26px 0}}.stage{{position:relative;min-height:118px;padding:16px;border:2px solid var(--line);border-top:7px solid var(--blue);border-radius:12px;background:white}}.stage:after{{content:'→';position:absolute;right:-25px;top:36px;font-size:28px;color:#7b8792}}.stage:last-child:after{{display:none}}.stage.fail{{border-top-color:var(--red)}}.stage.warn{{border-top-color:var(--amber)}}.stage b{{font-size:18px;display:block}}.stage strong{{display:block;font-size:27px;margin-top:4px}}.request{{font-size:18px;background:#eaf2ff;border-left:6px solid var(--blue);padding:16px 18px;border-radius:8px;margin:14px 0 18px}}.compare{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.visual{{width:100%;height:440px;object-fit:contain;background:#e4e9ee;border-radius:10px;border:1px solid var(--line)}}.caption{{font-size:13px;color:var(--muted);margin-top:7px}}.badge{{display:inline-block;padding:4px 9px;border-radius:99px;font-size:12px;font-weight:750;background:#e9eef3}}.bad{{background:#fee4e2;color:#8e1b14}}.good{{background:#dcf7eb;color:#096147}}.warn{{background:#fff0cc;color:#805300}}.matrix{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}.row{{border:1px solid var(--line);border-left:6px solid var(--red);border-radius:10px;padding:14px;background:#fff}}.row p{{margin:8px 0}}.row small{{color:var(--muted)}}.thumb{{width:100%;height:210px;object-fit:contain;background:#e4e9ee;border:1px solid var(--line);border-radius:7px;margin:8px 0}}.facts{{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}}.fact{{background:#edf1f5;border-radius:6px;padding:6px 9px;font-size:13px}}.error{{font-size:13px;color:var(--red);background:#fff2f1;padding:10px;border-radius:7px;overflow-wrap:anywhere}}.priority-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:13px}}.priority-item{{border:1px solid var(--line);border-top:6px solid var(--blue);padding:17px;border-radius:10px;background:#f8fafc}}.priority-item b{{display:block;font-size:18px;margin-bottom:6px}}.callout{{border-left:7px solid var(--red);background:#fff2f1;padding:18px;border-radius:9px;font-size:18px}}table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:10px;border-bottom:1px solid var(--line);vertical-align:top}}th{{background:#edf2f7}}@media(max-width:1100px){{.metrics{{grid-template-columns:repeat(3,1fr)}}.pipeline{{grid-template-columns:repeat(3,1fr)}}.stage:after{{display:none}}.matrix,.priority-grid{{grid-template-columns:1fr 1fr}}}}@media(max-width:700px){{main{{padding:25px 14px 60px}}h1{{font-size:35px}}.metrics,.pipeline,.matrix,.priority-grid,.compare{{grid-template-columns:1fr}}.visual{{height:340px}}}}
</style></head><body><main>
<div class="eyebrow">Milestone 25 · frozen source-only generalization</div>
<h1>Focus consensus helped Batch B.<br>It did not generalize to Batch C.</h1>
<p class="lead">The honest held-out result is <strong>0 / 12 complete executions</strong>. Ten requests stop before the CAD hand; two reach execution and fail there. This is not evidence that semantic postconditions are too strict—the dominant failures occur earlier, at query selection, focused perception, and planner contracts.</p>
<section class="hero"><h2>Outcome first</h2><div class="metrics">
<div class="metric"><b>0 / 12</b><span>complete Batch C executions</span></div><div class="metric"><b>10 / 12</b><span>stopped before CAD execution</span></div><div class="metric"><b>5 / 12</b><span>semantic/perception failures</span></div><div class="metric"><b>5 / 12</b><span>planner-contract failures</span></div><div class="metric"><b>2 / 12</b><span>reached execution</span></div><div class="metric"><b>0</b><span>reference edits / GT opened</span></div></div>
<div class="pipeline"><div class="stage fail"><b>Semantic query</b><strong>{stage_counts.get("semantic_discovery", 0)}</strong>wrong/no candidates</div><div class="stage fail"><b>Focus</b><strong>{stage_counts.get("perception", 0) + stage_counts.get("perception_renderer_hang", 0)}</strong>judge/render stops</div><div class="stage fail"><b>Planner</b><strong>{stage_counts.get("planner", 0)}</strong>invalid/no plan</div><div class="stage warn"><b>Compiler</b><strong>0</strong>terminal stops</div><div class="stage warn"><b>CAD execution</b><strong>{stage_counts.get("execution", 0)}</strong>kernel/state failures</div><div class="stage"><b>Certification</b><strong>0</strong>cases reached</div></div>
<p class="callout"><strong>Main conclusion:</strong> the current ceiling is a cross-module control-loop problem, not one bad camera and not only a weak CAD kernel. The eye can be wrong; the planner sometimes notices, but the strict target lock provides no route to challenge and re-focus.</p></section>

<section class="panel"><div class="eyebrow">Batch B development evidence</div><h2>What actually improved before the frozen test</h2><p class="muted">These are targeted development cases, not a held-out success rate. “Valid” means deterministic CAD checks passed; it does not mean a human confirmed that the semantic target was correct.</p>
{_before_after("Whistle rope ring", rope["instruction"], visuals["rope"], "The hand can now construct and fuse an annular feature while preserving its opening.", "The placement is still semantically doubtful: it sits on the broad side rather than an obviously intentional hanging point at the whistle tail. Binary reviewer acceptance is not human confirmation.")}
{_before_after("Coffee-machine lever", lever["instruction"], visuals["lever"], "A valid 50 mm face-offset candidate was produced; reviewer calls no longer exhausted their output budget.", "Target identity remains questionable: pixels and deterministic checks cannot prove that this is the human-named black lever.")}
<div class="compare"><div><h3>Button Pair: framework regression</h3><div class="request">{html.escape(str(button["instruction"]))}</div><img class="visual" src="{visuals["button"]}" alt="Button focus"><p>The focus layer locked TG11, which the later planner identified as the wrong rotary control. The planner then correctly selected source component S043, but the strict lock rejected the correction.</p></div><div><h3>Coffee Opening: better intent, wrong host frame</h3><div class="request">{html.escape(str(coffee["instruction"]))}</div><img class="visual" src="{visuals["coffee"]}" alt="Coffee opening focus"><p>The planner produced a valid rounded-rectangle contract after schema feedback, but the selected host did not face the declared back view. This is target/frame grounding, not missing opening geometry.</p></div></div></section>

<section class="panel"><div class="eyebrow">Frozen Batch C</div><h2>All 12 requests, with the actual stopping point</h2><div class="matrix">{case_rows}</div></section>

<section class="panel"><div class="eyebrow">Visual diagnosis</div><h2>Six failures that explain the system</h2>{deep_dives}</section>

<section class="priority"><div class="eyebrow">Next work</div><h2>Do these before Batch D</h2><div class="priority-grid">
<div class="priority-item"><b>P0 · Terminating focus renderer</b>Replace the unbounded marker-collision loop with a bounded placement pass and a guaranteed canonical fallback. Add per-case render timeout evidence.</div>
<div class="priority-item"><b>P1 · Planner ↔ eye challenge loop</b>Allow a planner to submit a source-grounded disagreement with the focus lock; re-render and re-confirm. Never silently override the lock.</div>
<div class="priority-item"><b>P2 · Query coverage and decomposition</b>Add explicit queries for all-edge scopes, profile replacement, component duplication, and multi-feature construction. One request may emit several independent clauses.</div>
<div class="priority-item"><b>P3 · Typed planner outputs</b>Generate operation-specific parameter schemas, not prose contracts. Treat no JSON, empty steps, and provenance misuse as provider retries with bounded fallback.</div>
<div class="priority-item"><b>P4 · Multi-step target lifecycle</b>After topology changes, rebind by a durable semantic relation or freeze all source targets before step 1. Do not reuse a stale source-hash group at step 2.</div>
<div class="priority-item"><b>P5 · Kernel repair policy</b>Keep exact requested values first. For fillets, add organizer-approved bounded numeric variants and record the selected radius; do not silently claim exactness.</div></div>
<p><strong>Decision:</strong> do not expand straight to Batch D. Fix P0–P4, replay only the diagnostic controls that exercise those mechanisms, then freeze once and run Batch D.</p></section>

<section class="panel"><h2>Method and integrity</h2><table><tr><th>Frozen code</th><td><code>{FROZEN_COMMIT[:12]}</code>; 193 tests plus Ruff, format, Ty, and diff check passed before Batch C.</td></tr><tr><th>Model policy</th><td>GPT-5.6 Terra; 2 scout samples; 2 confirmation samples; interaction off; 2 planner attempts.</td></tr><tr><th>Reference access</th><td>No requestor edit and no ground-truth B-rep opened or scored.</td></tr><tr><th>Case 7 interruption</th><td>The original process was interrupted only after a high-CPU non-terminating loop was confirmed by the Python stack at <code>focused_views.py:796</code>. Cases 8–12 were resumed from the same clean commit.</td></tr><tr><th>Interpretation</th><td>Batch B is development evidence. Batch C is the frozen generalization result.</td></tr></table></section>
</main></body></html>"""


def _before_after(
    title: str,
    request: str,
    pair: dict[str, str],
    success: str,
    limit: str,
) -> str:
    return f"""<div class="case-card"><h3>{html.escape(title)}</h3><div class="request">{html.escape(request)}</div><div class="compare"><div><span class="badge">SOURCE</span><img class="visual" src="{pair["source"]}" alt="{html.escape(title)} source"><p class="caption">Matched canonical source view.</p></div><div><span class="badge good">VALID CANDIDATE</span><img class="visual" src="{pair["candidate"]}" alt="{html.escape(title)} candidate"><p>{html.escape(success)}</p><p class="muted">{html.escape(limit)}</p></div></div></div>"""


def _case_row(index: int, case: dict[str, Any]) -> str:
    stage = str(case["failure_stage"]).replace("_", " ")
    query = str(case.get("semantic_query") or "none")
    return f"""<article class="row"><span class="badge bad">C{index:02d} · {html.escape(stage)}</span><p><strong>{html.escape(str(case["instruction"]))}</strong></p><img class="thumb" src="{case["report_image"]}" alt="Batch C case {index} source evidence"><small>Query: {html.escape(query)} · Selected: {html.escape(", ".join(case.get("selected_group_ids") or []) or "none")}</small><p class="error">{html.escape(_short_error(str(case.get("error") or "")))}</p></article>"""


def _deep_dive(index: int, case: dict[str, Any], visuals: dict[str, Any]) -> str:
    explanations = {
        1: (
            "Wheel slot: the request is understandable, but candidate rendering could not produce a usable target board. The CAD hand never ran.",
            "Eye renderer",
        ),
        4: (
            "Front-center finish replacement: focus retained three plausible edge groups. The planner then violated the intent-contract provenance rules; this was not a fillet-kernel failure.",
            "Planner contract",
        ),
        6: (
            "Flower-to-hex profile: the semantic interpreter called it an existing through-hole. Deterministic discovery correctly found no such target and stopped.",
            "Semantic query",
        ),
        7: (
            "Mirror-and-merge: relation views were useful, but overlapping bottom labels triggered the confirmed infinite loop before confirmation finished.",
            "Renderer termination",
        ),
        10: (
            "All-edge R0.2: the eye converted an all-edge scope into three long-edge candidates. The selected edges also rejected exact R0.2 individually.",
            "Scope + kernel",
        ),
        11: (
            "Flange plus four holes: step 1 produced the partial geometry shown here. Step 2 reused TG03 after the STEP snapshot changed, so the source hash was stale.",
            "Multi-step state",
        ),
    }
    explanation, label = explanations[index]
    image = visuals["flange_checkpoint"] if index == 11 else str(case["report_image"])
    return f"""<div class="case-card"><span class="badge warn">C{index:02d} · {html.escape(label)}</span><div class="request">{html.escape(str(case["instruction"]))}</div><div class="compare"><div><img class="visual" src="{image}" alt="Batch C case {index}"><p class="caption">{html.escape("First successful checkpoint" if index == 11 else "Source-only target/focus evidence")}</p></div><div><h3>What failed</h3><p>{html.escape(explanation)}</p><div class="facts"><span class="fact">query: {html.escape(str(case.get("semantic_query") or "none"))}</span><span class="fact">stage: {html.escape(str(case["failure_stage"]))}</span><span class="fact">operations: {html.escape(", ".join(case.get("plan_operations") or []) or "none")}</span></div><p class="error">{html.escape(str(case.get("error") or ""))}</p></div></div></div>"""


def _short_error(value: str, limit: int = 220) -> str:
    compact = " ".join(value.split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
