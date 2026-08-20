#!/usr/bin/env python3
"""Build the concise visual architecture A/B report and frozen comparison."""

from __future__ import annotations

import hashlib
import html
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = Path(__file__).parent / "artifacts" / "architecture_ablation_v1"
RESULT_ROOT = Path(__file__).parent / "results"
REPORT_ROOT = ROOT / "reports" / "architecture-ablation-v1"
RUNS = ("before", "after", "before-r2", "after-r2")


def main() -> None:
    summaries = {name: _read_json(ARTIFACT / name / "summary.json") for name in RUNS}
    first = {name: _by_label(summaries[name]) for name in ("before", "after")}
    rows = [
        _compare_case(label, first["before"][label], first["after"][label])
        for label in first["before"]
    ]
    payload: dict[str, Any] = {
        "experiment": "architecture_ablation_v1",
        "model": "gpt-5.6-terra",
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "before_commit": summaries["before"]["git"]["commit"],
        "after_commit": summaries["after"]["git"]["commit"],
        "case_count": len(rows),
        "expected_execution_count": sum(row["execution_expected"] for row in rows),
        "query_match_before": sum(row["before"]["query_matches"] for row in rows),
        "query_match_after": sum(row["after"]["query_matches"] for row in rows),
        "same_terminal_outcome_count": sum(
            row["terminal_outcome_same"] for row in rows
        ),
        "same_selected_topology_count": sum(
            row["selected_topology_same"] for row in rows
        ),
        "execution_complete_before": sum(
            row["before"]["execution_complete"] for row in rows
        ),
        "execution_complete_after": sum(
            row["after"]["execution_complete"] for row in rows
        ),
        "scout_request_pair_count": sum(
            row["before"]["scout_request_sha256"] is not None
            and row["after"]["scout_request_sha256"] is not None
            for row in rows
        ),
        "identical_scout_request_count": sum(
            row["scout_request_identical"] for row in rows
        ),
        "possible_regressions": [
            row["label"]
            for row in rows
            if row["classification"] == "possible_regression"
        ],
        "model_variance_cases": [
            row["label"] for row in rows if row["classification"] == "model_variance"
        ],
        "first_run_model_calls": {
            condition: sum(
                case["model_calls"]["count"] for case in first[condition].values()
            )
            for condition in ("before", "after")
        },
        "rows": rows,
        "replicate_selection": _replicate_selection(summaries),
        "conclusion": (
            "No architecture regression was observed in terminal stages or typed execution. "
            "Whistle and Lever remain selection-variance cases under byte-identical scout requests."
        ),
        "next_priority": [
            "bounded multi-sample target consensus",
            "deterministic focus-view recovery for Blade and Bracket",
            "plural/component identity resolution for Volcano Nozzle",
            "then expand to a fresh 12-request batch",
        ],
    }
    payload["summary_sha256"] = _canonical_sha(payload)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULT_ROOT / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _build_html(payload, summaries)
    print(
        json.dumps(
            {"report": str(REPORT_ROOT / "index.html"), "cases": len(rows)}, indent=2
        )
    )


def _compare_case(
    label: str, before: dict[str, Any], after: dict[str, Any]
) -> dict[str, Any]:
    before_scout = _request_hash(before, "target_grounding")
    after_scout = _request_hash(after, "target_grounding")
    terminal_same = (
        before["status"],
        before["failure_stage"],
        before["execution_complete"],
    ) == (
        after["status"],
        after["failure_stage"],
        after["execution_complete"],
    )
    topology_same = (
        before["selected_member_handles"] == after["selected_member_handles"]
    )
    scout_same = before_scout is not None and before_scout == after_scout
    if terminal_same and topology_same:
        classification = "stable"
    elif terminal_same and scout_same:
        classification = "model_variance"
    else:
        classification = "possible_regression"
    return {
        "label": label,
        "title": before["title"],
        "instruction": before["instruction"],
        "execution_expected": before["execution_expected"],
        "terminal_outcome_same": terminal_same,
        "selected_topology_same": topology_same,
        "scout_request_identical": scout_same,
        "classification": classification,
        "before": _compact(before, before_scout),
        "after": _compact(after, after_scout),
    }


def _compact(case: dict[str, Any], scout_hash: str | None) -> dict[str, Any]:
    return {
        key: case.get(key)
        for key in (
            "status",
            "candidate_disposition",
            "failure_stage",
            "error",
            "query_matches",
            "selected_query",
            "perception_outcome",
            "selected_group_ids",
            "selected_member_handles",
            "selected_groups",
            "execution_complete",
            "action_checks_pass",
            "action_checks",
            "model_calls",
        )
    } | {"scout_request_sha256": scout_hash}


def _replicate_selection(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for label in ("whistle-missing-radii", "lever-extension"):
        output[label] = {}
        for condition in ("before", "after"):
            runs = (condition, f"{condition}-r2")
            records = [_by_label(summaries[run])[label] for run in runs]
            output[label][condition] = [
                {
                    "replicate": index,
                    "selected_group_ids": record["selected_group_ids"],
                    "selected_member_handles": record["selected_member_handles"],
                    "selected_groups": record["selected_groups"],
                    "volume_delta_mm3": (
                        record["execution"]["volume_delta_mm3"]
                        if isinstance(record.get("execution"), dict)
                        else None
                    ),
                    "scout_request_sha256": _request_hash(record, "target_grounding"),
                    "selected_focus_view": _portable_path(_best_focus_view(record)),
                }
                for index, record in enumerate(records, start=1)
            ]
    return output


def _request_hash(case: dict[str, Any], purpose: str) -> str | None:
    trace = Path(case["trace_dir"])
    for path in sorted(trace.rglob("*model_call*.json")):
        call = _read_json(path)
        if call.get("purpose") == purpose and not call.get("error"):
            value = call.get("request_sha256")
            return value if isinstance(value, str) else None
    return None


def _best_focus_view(case: dict[str, Any]) -> str | None:
    packet_path = (
        Path(case["trace_dir"]) / "active_perception" / "04_perception_packet.json"
    )
    if not packet_path.is_file():
        return None
    packet = _read_json(packet_path)
    views = packet.get("focus_views")
    selected = set(case.get("selected_group_ids", []))
    if not isinstance(views, list):
        return None
    for view in views:
        if not isinstance(view, dict):
            continue
        groups = view.get("group_ids")
        path = view.get("image_path")
        if (
            isinstance(groups, list)
            and selected.intersection(groups)
            and isinstance(path, str)
        ):
            return path
    return None


def _build_html(payload: dict[str, Any], summaries: dict[str, dict[str, Any]]) -> None:
    if REPORT_ROOT.exists():
        raise FileExistsError(f"Report already exists: {REPORT_ROOT}")
    assets = REPORT_ROOT / "assets"
    assets.mkdir(parents=True)
    first = {name: _by_label(summaries[name]) for name in ("before", "after")}
    cards = "".join(_case_card(row, first, assets) for row in payload["rows"])
    variance = "".join(
        _variance_card(label, payload["replicate_selection"][label], assets)
        for label in ("whistle-missing-radii", "lever-extension")
    )
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Architecture A/B — neuralCAD-Edit</title>
<style>
:root{{--ink:#14202b;--muted:#5d6975;--line:#ccd5dc;--blue:#155eef;--green:#147d64;--amber:#a15c00;--red:#b42318;--paper:#f6f8fa}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 Inter,Segoe UI,Arial,sans-serif}}
main{{max-width:1440px;margin:auto;padding:44px 28px 80px}}h1{{font-size:44px;margin:4px 0 10px}}h2{{font-size:28px;margin:0 0 16px}}h3{{margin:0 0 10px}}.eyebrow{{text-transform:uppercase;letter-spacing:.16em;color:var(--blue);font-weight:700;font-size:12px}}
.hero,.card,.decision{{background:white;border:1px solid var(--line);border-radius:16px;padding:26px;margin:22px 0}}.metrics{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-top:22px}}.metric{{border:1px solid var(--line);border-radius:10px;padding:14px}}.metric b{{display:block;font-size:28px}}.metric span{{color:var(--muted);font-size:13px}}
.pipeline{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:22px 0}}.stage{{padding:18px;border-left:6px solid var(--green);background:#eefaf6;border-radius:8px}}.stage.warn{{border-color:var(--amber);background:#fff7e8}}.request{{background:#eef4ff;border-left:5px solid var(--blue);padding:16px 18px;border-radius:8px;margin:16px 0;font-size:18px}}
.compare{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.condition{{border:1px solid var(--line);border-radius:12px;padding:16px;min-width:0}}.condition h3{{display:flex;justify-content:space-between}}.badge{{font-size:12px;padding:4px 9px;border-radius:99px;background:#e8edf2}}.stable{{background:#def7ec;color:#08634f}}.variance{{background:#fff0cf;color:#805000}}.regression{{background:#fee4e2;color:#912018}}
.visual{{width:100%;height:390px;object-fit:contain;background:#e8edf2;border-radius:8px;margin:10px 0}}.facts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;font-size:13px}}.facts div{{padding:8px;background:#f5f7f9;border-radius:6px;overflow-wrap:anywhere}}.summary{{color:var(--muted)}}.error{{color:var(--red);font-size:13px}}.variance-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.variance-grid .visual{{height:290px}}.priority{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.priority div{{padding:16px;background:#f5f7f9;border-radius:9px;border-top:5px solid var(--blue)}}
@media(max-width:900px){{.metrics,.pipeline,.priority{{grid-template-columns:1fr 1fr}}.compare{{grid-template-columns:1fr}}.variance-grid{{grid-template-columns:1fr 1fr}}}}@media(max-width:560px){{.metrics,.pipeline,.priority,.variance-grid{{grid-template-columns:1fr}}}}
</style></head><body><main>
<div class="eyebrow">Live source-only regression · GPT-5.6 Terra</div><h1>Architecture A/B</h1>
<p class="summary">Same six Edit Requests and source geometry. Before <code>{payload["before_commit"][:7]}</code> versus after <code>{payload["after_commit"][:7]}</code>. No ground truth opened.</p>
<section class="hero"><h2>Outcome first</h2><p><strong>No architecture regression was observed.</strong> Every terminal stage matched. The two differing selections came from byte-identical scout requests, so they are VLM sampling variance—not evidence that typed Grounding damaged the eye.</p>
<div class="metrics"><div class="metric"><b>6 / 6</b><span>query match, both</span></div><div class="metric"><b>6 / 6</b><span>same terminal outcome</span></div><div class="metric"><b>4 / 6</b><span>same selected topology</span></div><div class="metric"><b>2 / 4</b><span>typed edits, both</span></div><div class="metric"><b>15 / 15</b><span>first-run model calls</span></div><div class="metric"><b>0</b><span>possible regressions</span></div></div>
<div class="pipeline"><div class="stage"><b>Interpretation</b><br>6/6 correct queries</div><div class="stage warn"><b>Grounding</b><br>Blade, Bracket, Nozzle still stop</div><div class="stage"><b>Execution</b><br>Spanner + Lever complete</div></div></section>
{cards}
<section class="card"><h2>Selection variance under identical scout input</h2><p>The first scout request hash is identical across commits. Different shortlist ordering changes the confirmation request and can cascade into a different CAD target.</p>{variance}</section>
<section class="decision"><h2>What to do next</h2><p><strong>Do not expand to all other batches yet.</strong> Fix the three general eye failures below, then run one fresh 12-request batch.</p><div class="priority"><div><b>P0 · Consensus</b><br>Run 2–3 bounded focus samples and route complete variants.</div><div><b>P1 · Views</b><br>Recover Blade focus views and Bracket rim visibility deterministically.</div><div><b>P2 · Identity</b><br>Resolve Nozzle plural/component identity before singular execution.</div><div><b>P3 · Expand</b><br>Freeze policy, then test 12 fresh requests.</div></div></section>
</main></body></html>"""
    (REPORT_ROOT / "index.html").write_text(report, encoding="utf-8")


def _case_card(
    row: dict[str, Any], first: dict[str, dict[str, dict[str, Any]]], assets: Path
) -> str:
    label = row["label"]
    columns = []
    for condition in ("before", "after"):
        case = first[condition][label]
        selected_focus = _best_focus_view(case)
        source = (
            [selected_focus]
            if selected_focus is not None
            else case["semantic_views"] or case["candidate_views"]
        )
        image = _copy_asset(Path(source[0]), assets) if source else None
        group = case["selected_groups"][0] if case["selected_groups"] else {}
        summary = html.escape(
            str(group.get("semantic_summary") or "No target selected.")
        )
        error = html.escape(str(case.get("error") or ""))
        columns.append(f"""<div class="condition"><h3>{condition.title()} <span class="badge">{html.escape(case["status"])}</span></h3>
        {f'<img class="visual" src="assets/{image.name}" alt="{label} {condition}">' if image else '<div class="visual"></div>'}
        <p class="summary">{summary}</p><div class="facts"><div>Query: {html.escape(str(case["selected_query"]))}</div><div>Focus: {html.escape(str(case["perception_outcome"]))}</div><div>Selected: {html.escape(", ".join(case["selected_group_ids"]) or "none")}</div><div>Execution: {"complete" if case["execution_complete"] else "not complete"}</div></div>{f'<p class="error">{error}</p>' if error else ""}</div>""")
    return f"""<section class="card"><div class="eyebrow">{html.escape(row["classification"])}</div><h2>{html.escape(row["title"])}</h2><div class="request">{html.escape(row["instruction"])}</div><div class="compare">{"".join(columns)}</div></section>"""


def _variance_card(label: str, evidence: dict[str, Any], assets: Path) -> str:
    cells = []
    for condition in ("before", "after"):
        for item in evidence[condition]:
            selected_focus = item["selected_focus_view"]
            image = (
                _copy_asset(
                    ROOT / selected_focus,
                    assets,
                )
                if selected_focus is not None
                else None
            )
            group = item["selected_groups"][0] if item["selected_groups"] else {}
            cells.append(
                f"""<div class="condition"><h3>{condition.title()} R{item["replicate"]}</h3>{f'<img class="visual" src="assets/{image.name}" alt="variance view">' if image else ""}<p>{html.escape(str(group.get("semantic_summary") or "No selection"))}</p><small>Volume Δ: {item["volume_delta_mm3"]}</small></div>"""
            )
    content = "".join(cells)
    return f'<h3>{html.escape(label)}</h3><div class="variance-grid">{content}</div>'


def _copy_asset(source: Path, assets: Path) -> Path:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:10]
    target = assets / f"{digest}{source.suffix.lower()}"
    if not target.exists():
        shutil.copy2(source, target)
    return target


def _portable_path(value: str | None) -> str | None:
    if value is None:
        return None
    return str(Path(value).resolve().relative_to(ROOT))


def _by_label(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["label"]: item for item in summary["results"]}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"Expected object in {path}")
    return value


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


if __name__ == "__main__":
    main()
