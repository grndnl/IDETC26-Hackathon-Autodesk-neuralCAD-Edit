#!/usr/bin/env python3
"""Build the visual technical report for Milestone 22."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any, TypedDict

from experiments.semantic_first_eye.protocol import ARTIFACT_ROOT, REPORT_ROOT

REPO_ROOT = Path(__file__).resolve().parents[2]


class AuditEntry(TypedDict):
    verdict: str
    label: str
    note: str
    focus: str | None


AUDIT: dict[str, AuditEntry] = {
    "spanner-cutout": {
        "verdict": "likely-correct",
        "label": "Likely correct binding",
        "note": (
            "The VLM recognizes the open jaw as the main cutout and selects the "
            "large planar end face that controls its depth. Execution still must "
            "prove the 10 mm change and preserved 20 mm opening."
        ),
        "focus": "01_target_axis_plus_focus.png",
    },
    "blade-long-edge": {
        "verdict": "likely-correct",
        "label": "Likely correct binding",
        "note": (
            "The semantic pass explicitly compares the peer family and the focus "
            "pass selects one visibly sharp long boundary. Exact execution and the "
            "R6.35 mm check remain pending."
        ),
        "focus": "01_target_oblique_v_plus_focus.png",
    },
    "volcano-nozzle": {
        "verdict": "likely-correct",
        "label": "Likely correct component + face",
        "note": (
            "The model identifies the nozzle from its cone, wrench flats, and long "
            "threaded shank, then selects its terminal planar face. The 1 mm edit "
            "was deliberately not executed in this eye-only experiment."
        ),
        "focus": "02_target_axis_plus_focus.png",
    },
    "whistle-missing-radii": {
        "verdict": "uncertain",
        "label": "Semantic success; binding not trusted",
        "note": (
            "The semantic description of the side-to-side asymmetry is good, but "
            "the confirmation rationale calls the chosen family both rounded and "
            "the side lacking radii. Axis-halfspace groups are too coarse for a "
            "finish-correspondence contract."
        ),
        "focus": "01_target_axis_plus_focus.png",
    },
    "bracket-hole-chamfer": {
        "verdict": "schema",
        "label": "Correct multi-family reading; schema says ambiguous",
        "note": (
            "Both groups are valid through-hole rim families and the plural request "
            "can reasonably target their union. The outcome schema incorrectly "
            "equates multiple selected groups with uncertainty."
        ),
        "focus": "01_target_axis_minus_focus.png",
    },
    "lever-extension": {
        "verdict": "failed",
        "label": "Candidate recall failure after correct recognition",
        "note": (
            "The VLM clearly recognizes the front-projecting manual lever. The "
            "geometry ranker lets a repeated family of slender internal components "
            "consume the 14-candidate budget, so the lever terminal face receives no "
            "visible marker and focus cannot bind it."
        ),
        "focus": None,
    },
}


def main() -> None:
    artifact_root = (REPO_ROOT / ARTIFACT_ROOT).resolve()
    report_root = (REPO_ROOT / REPORT_ROOT).resolve()
    if report_root.exists():
        raise FileExistsError(f"Report already exists: {report_root}")
    summary = json.loads((artifact_root / "summary.json").read_text())
    assets = report_root / "assets"
    assets.mkdir(parents=True)
    copied: dict[tuple[str, str], str] = {}
    for result in summary["results"]:
        label = result["label"]
        case_root = artifact_root / "cases" / label
        paths = {
            "source": case_root
            / "semantic"
            / "semantic_discovery"
            / "source_views"
            / "00_toprightiso.png",
            "candidates": case_root
            / "semantic"
            / "semantic_discovery"
            / "candidate_views"
            / "00_toprightiso_handles.png",
        }
        focus_name = AUDIT[label]["focus"]
        if isinstance(focus_name, str):
            paths["focus"] = (
                case_root
                / "focus"
                / "active_perception"
                / "focus_views"
                / "target_fit"
                / focus_name
            )
        for kind, source in paths.items():
            if not source.is_file():
                continue
            target = assets / f"{label}-{kind}.png"
            shutil.copy2(source, target)
            copied[(label, kind)] = f"assets/{target.name}"

    report_root.joinpath("index.html").write_text(
        _document(summary, copied),
        encoding="utf-8",
    )
    report_root.joinpath("evidence.json").write_text(
        json.dumps(
            {
                "artifact_summary": str(
                    (artifact_root / "summary.json").relative_to(REPO_ROOT)
                ),
                "ground_truth_opened": False,
                "manual_source_only_audit": AUDIT,
                "copied_assets": {
                    f"{label}:{kind}": path
                    for (label, kind), path in sorted(copied.items())
                },
            },
            indent=2,
            ensure_ascii=True,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(report_root / "index.html")


def _document(summary: dict[str, Any], copied: dict[tuple[str, str], str]) -> str:
    results = summary["results"]
    deterministic_success = sum(
        item["deterministic_first"]["candidate_generation"] == "succeeded"
        for item in results
    )
    semantic_matches = sum(
        item["semantic_first"]["query_matches_preregistered_rubric"] for item in results
    )
    outcomes = {
        name: sum(item["semantic_first_focus"]["outcome"] == name for item in results)
        for name in ("focused", "ambiguous", "unavailable")
    }
    case_sections = "".join(_case_section(item, copied) for item in results)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Semantic-first eye — Milestone 22</title>
<style>
:root {{ --ink:#152033; --muted:#607089; --line:#d9e1ec; --panel:#f7f9fc;
  --blue:#2563eb; --green:#16845b; --amber:#b66a00; --red:#c93636; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; color:var(--ink); background:#eef2f7; font:16px/1.55 Inter,Segoe UI,Arial,sans-serif; }}
main {{ max-width:1500px; margin:auto; background:white; min-height:100vh; padding:42px 56px 80px; }}
h1 {{ font-size:42px; line-height:1.08; margin:0 0 12px; letter-spacing:-.03em; }}
h2 {{ font-size:29px; margin:54px 0 18px; border-top:1px solid var(--line); padding-top:30px; }}
h3 {{ font-size:23px; margin:0 0 8px; }}
p {{ max-width:1000px; }}
.lead {{ font-size:20px; color:#34445d; max-width:1100px; }}
.notice {{ border-left:5px solid var(--amber); padding:14px 18px; background:#fff8ea; margin:24px 0; }}
.metrics {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin:28px 0; }}
.metric {{ border:1px solid var(--line); border-radius:12px; padding:18px; background:var(--panel); }}
.metric strong {{ display:block; font-size:34px; line-height:1; margin-bottom:8px; }}
.metric span {{ color:var(--muted); }}
.flow {{ display:grid; grid-template-columns:1fr 54px 1fr 54px 1fr 54px 1fr; align-items:stretch; gap:8px; margin:26px 0; }}
.node {{ border:2px solid #cbd7e7; border-radius:12px; padding:18px; background:#fff; }}
.node b {{ color:var(--blue); display:block; margin-bottom:5px; }}
.arrow {{ display:flex; align-items:center; justify-content:center; font-size:34px; color:#789; }}
.compare {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
.path {{ padding:20px; border-radius:12px; border:1px solid var(--line); background:var(--panel); }}
.path.bad {{ border-top:5px solid var(--red); }} .path.good {{ border-top:5px solid var(--green); }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th,td {{ border-bottom:1px solid var(--line); padding:12px 10px; text-align:left; vertical-align:top; }}
th {{ background:#f1f5fa; position:sticky; top:0; }}
.case {{ margin:34px 0 62px; padding:28px; border:1px solid var(--line); border-radius:16px; background:white; box-shadow:0 5px 20px #18314d12; }}
.request {{ padding:16px 18px; border-radius:10px; background:#eef5ff; border-left:5px solid var(--blue); font-size:18px; margin:16px 0; }}
.pipeline {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:18px 0; }}
.step {{ padding:13px; border-radius:9px; background:var(--panel); border:1px solid var(--line); min-height:94px; }}
.step small {{ display:block; color:var(--muted); text-transform:uppercase; letter-spacing:.06em; }}
.images {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; margin-top:22px; }}
figure {{ margin:0; border:1px solid var(--line); border-radius:12px; overflow:hidden; background:#fafafa; }}
figure img {{ width:100%; aspect-ratio:1/1; object-fit:contain; display:block; background:white; }}
figcaption {{ padding:10px 12px; color:#465670; font-size:14px; border-top:1px solid var(--line); }}
.missing {{ aspect-ratio:1/1; display:flex; align-items:center; justify-content:center; padding:30px; text-align:center; color:var(--red); background:#fff2f2; font-weight:650; }}
.verdict {{ display:inline-block; padding:5px 10px; border-radius:999px; font-size:13px; font-weight:700; }}
.likely-correct {{ background:#dcf7ea; color:#08633f; }} .uncertain {{ background:#fff0ce; color:#7d4a00; }}
.schema {{ background:#e6edff; color:#2747a1; }} .failed {{ background:#ffe2e2; color:#991f1f; }}
.audit {{ border-left:5px solid #8796aa; padding:12px 16px; background:#f5f7fa; margin-top:17px; }}
.next {{ display:grid; grid-template-columns:60px 1fr; gap:10px 14px; max-width:1050px; }}
.priority {{ color:white; background:var(--ink); border-radius:9px; text-align:center; padding:10px 4px; font-weight:800; }}
code {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:.92em; }}
@media(max-width:950px) {{ main{{padding:28px 20px}} .metrics,.images,.pipeline,.compare{{grid-template-columns:1fr}} .flow{{grid-template-columns:1fr}} .arrow{{transform:rotate(90deg)}} }}
</style>
</head>
<body><main>
<p style="color:var(--blue);font-weight:750;letter-spacing:.08em;text-transform:uppercase">Milestone 22 · source-only ablation</p>
<h1>Put semantic understanding before topology reduction</h1>
<p class="lead">The previous harness asked keyword-driven geometry to generate target candidates before the VLM could interpret the object. On these six real requests, that ordering fails five times. A semantic-first pass selects the preregistered generic query class in all six cases, but the later binding stage still exposes three distinct problems.</p>
<div class="notice"><b>No edit is claimed here.</b> This experiment measures recognition and target binding only. It opens no held-back target geometry, executes no CAD modification, and reports no benchmark score.</div>
<div class="metrics">
  <div class="metric"><strong>{deterministic_success}/6</strong><span>deterministic-first candidate generators available</span></div>
  <div class="metric"><strong>{semantic_matches}/6</strong><span>semantic query classes match the frozen rubric</span></div>
  <div class="metric"><strong>{outcomes["focused"]} + {outcomes["ambiguous"]} + {outcomes["unavailable"]}</strong><span>focused · ambiguous · unavailable outcomes</span></div>
  <div class="metric"><strong>17</strong><span>recorded live calls: 6 interpretation, 6 scout, 5 confirmation</span></div>
</div>

<h2>What changed in the pipeline</h2>
<div class="compare">
  <div class="path bad"><h3>Old: geometry speaks first</h3><p>Request → keyword generator → bounded TG groups → VLM chooses. If the generator does not know “lever,” “spanner cutout,” or “Volcano nozzle,” the VLM never receives a plausible target.</p><p><b>Observed:</b> 5/6 stop before useful semantic grounding.</p></div>
  <div class="path good"><h3>New: semantics speaks first</h3><p>Request + seven views → VLM object/role hypothesis → generic geometry query → high-recall TG candidates → focused confirmation → strict hand and post-conditions.</p><p><b>Observed:</b> 6/6 query-class matches; downstream binding remains the active bottleneck.</p></div>
</div>
<div class="flow">
  <div class="node"><b>1 · Understand</b>Object identity, functional term, side relation, target role</div><div class="arrow">→</div>
  <div class="node"><b>2 · Expand</b>Generic query produces source-frozen, high-recall candidates</div><div class="arrow">→</div>
  <div class="node"><b>3 · Focus</b>Markers and target-fit views rank or union candidates</div><div class="arrow">→</div>
  <div class="node"><b>4 · Execute</b>Typed operation plus deterministic semantic post-conditions</div>
</div>

<h2>Result matrix</h2>
{_matrix(results)}

<h2>Six request-first visual audits</h2>
{case_sections}

<h2>What this teaches us</h2>
<div class="next">
  <div class="priority">P0</div><div><b>Keep semantic-first ordering.</b> Five cases were false holds caused by candidate-generation order, not by missing requester information.</div>
  <div class="priority">P0</div><div><b>Separate confidence from cardinality.</b> “Resolved target = TG01 + TG02” must be legal; multiple groups do not imply ambiguity.</div>
  <div class="priority">P0</div><div><b>Add component diversity and hierarchy.</b> Deduplicate repeated component families, select the semantic component first, then expand only its terminal faces. This directly addresses the lever failure.</div>
  <div class="priority">P1</div><div><b>Use relation-native candidates.</b> Whistle rounding needs paired sharp/rounded support correspondence, not global ±X/±Y/±Z edge buckets.</div>
  <div class="priority">P1</div><div><b>Execute the high-confidence bindings.</b> Spanner, blade, nozzle, and bracket should next enter typed execution with request-specific deterministic post-conditions.</div>
  <div class="priority">P2</div><div><b>Maintain a regression lane.</b> Every new eye/contract layer must rerun known earlier successes, so framework strictness cannot silently reduce task breadth.</div>
</div>

<h2>Bottom line</h2>
<p class="lead">The VLM eye is materially better than the old hold table implied. The dominant failure moved downstream: semantic hypotheses are strong, but topology expansion and the focus schema sometimes erase or misrepresent them. The harness should remain strict after binding; it should not be strict about a candidate universe generated before understanding the scene.</p>
<p style="color:var(--muted)">Evidence: <code>experiments/semantic_first_eye/artifacts/milestone22_semantic_first_eye_v1/summary.json</code>. Model: {html.escape(summary["model"])}. Ground truth opened: false.</p>
</main></body></html>"""


def _matrix(results: list[dict[str, Any]]) -> str:
    rows = []
    for item in results:
        deterministic = item["deterministic_first"]["candidate_generation"]
        semantic = item["semantic_first"]
        focus = item["semantic_first_focus"]
        audit = AUDIT[item["label"]]
        rows.append(
            "<tr>"
            f"<td><b>{html.escape(item['title'])}</b></td>"
            f"<td>{html.escape(deterministic)}</td>"
            f"<td>{html.escape(str(semantic['selected_query']))}</td>"
            f"<td>{semantic['candidate_group_count']}</td>"
            f"<td>{html.escape(str(focus['outcome']))}</td>"
            f"<td>{html.escape(', '.join(focus['selected_group_ids']) or '—')}</td>"
            f'<td><span class="verdict {audit["verdict"]}">{html.escape(audit["label"])}</span></td>'
            "</tr>"
        )
    return (
        '<div style="overflow:auto"><table><thead><tr>'
        "<th>Request</th><th>Old generator</th><th>Semantic query</th>"
        "<th>TG count</th><th>Focus outcome</th><th>Selected</th><th>Source-only audit</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _case_section(
    item: dict[str, Any],
    copied: dict[tuple[str, str], str],
) -> str:
    label = item["label"]
    semantic = item["semantic_first"]
    focus = item["semantic_first_focus"]
    hypothesis = semantic["hypotheses"][0]
    audit = AUDIT[label]
    figures = [
        _figure(
            copied.get((label, "source")), "1 · Plain seven-view source (iso shown)"
        ),
        _figure(
            copied.get((label, "candidates")),
            f"2 · Geometry expansion: {semantic['candidate_group_count']} candidates",
        ),
        _figure(
            copied.get((label, "focus")),
            "3 · Target-fit focus"
            if copied.get((label, "focus"))
            else "3 · No focus view: no candidate marker could be bound",
        ),
    ]
    checks = "".join(
        f"<li>{html.escape(text)}</li>" for text in item["human_semantic_check"]
    )
    selected_groups = ", ".join(focus["selected_group_ids"]) or "none"
    rationale = focus.get("rationale") or focus.get("error") or "No focus rationale."
    return f"""<section class="case" id="{html.escape(label)}">
<h3>{html.escape(item["title"])}</h3>
<span class="verdict {audit["verdict"]}">{html.escape(audit["label"])}</span>
<div class="request"><b>Human request</b><br>{html.escape(item["instruction"])}</div>
<div class="pipeline">
  <div class="step"><small>Deterministic-first</small><b>{html.escape(item["deterministic_first"]["candidate_generation"])}</b><br>{item["deterministic_first"]["candidate_group_count"]} groups</div>
  <div class="step"><small>Semantic interpretation</small><b>{html.escape(hypothesis["geometry_query"])}</b><br>{html.escape(hypothesis["target_role"])}</div>
  <div class="step"><small>Focused binding</small><b>{html.escape(str(focus["outcome"]))}</b><br>{html.escape(selected_groups)}</div>
  <div class="step"><small>Execution</small><b>Not attempted</b><br>Eye-only protocol</div>
</div>
<p><b>Frozen human semantic check</b></p><ul>{checks}</ul>
<p><b>Focus rationale:</b> {html.escape(str(rationale))}</p>
<div class="images">{"".join(figures)}</div>
<div class="audit"><b>Source-only audit:</b> {html.escape(audit["note"])}</div>
</section>"""


def _figure(path: str | None, caption: str) -> str:
    if path is None:
        return f'<figure><div class="missing">{html.escape(caption)}</div><figcaption>{html.escape(caption)}</figcaption></figure>'
    escaped = html.escape(path)
    return f'<figure><a href="{escaped}"><img src="{escaped}" alt="{html.escape(caption)}"></a><figcaption>{html.escape(caption)}</figcaption></figure>'


if __name__ == "__main__":
    main()
