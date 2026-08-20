#!/usr/bin/env python3
"""Package one Public-48 harness run as an organizer-ingestible submission.

The output tree reproduces exactly what ``src/scripts_benchmark_inference/run_harness.py``
writes, so ``src/scripts/build_instructions_db.py`` can ingest it and
``src/scripts/run_all_benchmarks.py`` can score and plot it with the organizers'
own code::

    <out>/model_outputs/<user_id>/<NN>-<request-slug>/brep_end/<end_time>/
        tmp.step
        tmp.stl
        tmp_toprightiso.png
        tmp_front.png  tmp_back.png  tmp_left.png
        tmp_right.png  tmp_top.png   tmp_bottom.png
        settings.json

Views are rendered with the organizers' own ``cadquery_convert`` helpers.

**Ground truth is never opened here.** This module reads run artifacts only; it
does not import ``experiments.public48.cases`` (which resolves ground-truth
paths) and it does not touch the benchmark database. Scoring stays in
``experiments/public48/score.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

VIEW_NAMES = (
    "toprightiso",
    "front",
    "back",
    "left",
    "right",
    "top",
    "bottom",
)

CASE_COUNT = 48


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submissions/M4X")
    parser.add_argument("--user-id", default="M4X_ARGUS")
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--render-jobs", type=int, default=4)
    parser.add_argument("--skip-views", action="store_true")
    parser.add_argument(
        "--scores",
        type=Path,
        default=None,
        help="scores.json from experiments/public48/score.py "
        "(default: <run-dir>/scores/scores.json when present)",
    )
    parser.add_argument(
        "--expect-cases",
        type=int,
        default=CASE_COUNT,
        help="Fail unless the run holds exactly this many case summaries",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = package_run(
        run_dir=args.run_dir.resolve(),
        out_dir=args.out_dir.resolve(),
        user_id=args.user_id,
        image_size=args.image_size,
        render_jobs=args.render_jobs,
        render_views=not args.skip_views,
        expect_cases=args.expect_cases,
        scores_path=args.scores,
    )
    print(
        json.dumps(
            {
                "cases": manifest["case_count"],
                "produced": manifest["produced"],
                "views_rendered": manifest["views_rendered"],
                "bytes_step": manifest["bytes"]["step"],
                "bytes_stl": manifest["bytes"]["stl"],
                "bytes_views": manifest["bytes"]["views"],
                "means": manifest.get("means"),
                "geometry_verified": manifest.get("geometry_verified"),
            },
            sort_keys=True,
        )
    )


def package_run(
    *,
    run_dir: Path,
    out_dir: Path,
    user_id: str,
    image_size: int = 1024,
    render_jobs: int = 4,
    render_views: bool = True,
    expect_cases: int = CASE_COUNT,
    scores_path: Path | None = None,
) -> dict[str, Any]:
    """Build the ingestible tree, the flat model copies, and the manifest."""

    run_summary = _read_json(run_dir / "summary.json")
    summaries = _case_summaries(run_dir, expect_cases)

    outputs_root = out_dir / "model_outputs" / user_id
    flat_root = out_dir / "models"
    _reset_dir(outputs_root)
    _reset_dir(flat_root)

    records: list[dict[str, Any]] = []
    leaf_dirs: list[Path] = []
    for case_dir, summary in summaries:
        record, leaf = _package_case(
            summary=summary,
            case_dir=case_dir,
            outputs_root=outputs_root,
            flat_root=flat_root,
            out_dir=out_dir,
            user_id=user_id,
        )
        records.append(record)
        if leaf is not None:
            leaf_dirs.append(leaf)

    _require_unique(records, "edit_id")
    _require_unique(records, "brep_end_time")
    _require_unique(records, "start_time")

    views_rendered = 0
    if render_views and leaf_dirs:
        views_rendered = _render_views(leaf_dirs, image_size, render_jobs)

    for record in records:
        leaf = out_dir / record["brep_dir"] if record["brep_dir"] else None
        record["views"] = _view_paths(leaf, out_dir) if leaf else {}

    manifest = _manifest(
        run_dir=run_dir,
        run_summary=run_summary,
        records=records,
        user_id=user_id,
        out_dir=out_dir,
        views_rendered=views_rendered,
        image_size=image_size,
    )

    resolved_scores = _resolve_scores_path(run_dir, scores_path)
    if resolved_scores is not None:
        _attach_scores(manifest, resolved_scores, out_dir)

    _write_json(out_dir / "manifest.json", manifest)
    _write_models_table(out_dir / "MODELS.md", manifest)
    _write_models_csv(out_dir / "models.csv", manifest)
    if resolved_scores is not None:
        _write_scores_csv(out_dir / "scores" / "scores.csv", manifest)
        _write_scores_table(out_dir / "SCORES.md", manifest)
    return manifest


def _package_case(
    *,
    summary: dict[str, Any],
    case_dir: Path,
    outputs_root: Path,
    flat_root: Path,
    out_dir: Path,
    user_id: str,
) -> tuple[dict[str, Any], Path | None]:
    index = int(summary["index"])
    request_id = str(summary["request_id"])
    slug = f"{index:02d}-{_slug(request_id)}"

    step_source = _existing(summary.get("candidate_step"))
    stl_source = _existing(summary.get("candidate_stl"))
    calls = summary.get("model_calls") or {}
    token_counts = _token_counts(calls, _case_cost(case_dir))

    record: dict[str, Any] = {
        "index": index,
        "request_id": request_id,
        "slug": slug,
        "batch": summary.get("batch"),
        "difficulty": summary.get("difficulty"),
        "title": summary.get("title"),
        "instruction": summary.get("instruction"),
        "selected_route": summary.get("selected_route"),
        "selection_rule": summary.get("selection_rule"),
        "candidate_disposition": summary.get("candidate_disposition"),
        "condition": summary.get("condition"),
        "status": summary.get("status"),
        "source_sha256": summary.get("source_sha256"),
        "token_counts": token_counts,
        "produced": step_source is not None,
        "failed_run": step_source is None,
        "edit_id": None,
        "start_time": None,
        "brep_end_time": None,
        "brep_dir": None,
        "step": None,
        "stl": None,
        "views": {},
        "sha256": {},
    }

    if step_source is None:
        return record, None

    end_time = float(step_source.stat().st_mtime)
    duration_s = float(calls.get("duration_ms") or 0.0) / 1000.0
    start_time = end_time - duration_s
    edit_id = f"{user_id}_{start_time!r}"

    leaf = outputs_root / slug / "brep_end" / repr(end_time)
    leaf.mkdir(parents=True, exist_ok=True)

    step_target = leaf / "tmp.step"
    shutil.copyfile(step_source, step_target)
    record["sha256"]["step"] = _sha256(step_target)

    stl_target: Path | None = None
    if stl_source is not None:
        stl_target = leaf / "tmp.stl"
        shutil.copyfile(stl_source, stl_target)
        record["sha256"]["stl"] = _sha256(stl_target)

    settings = {
        "edit_request_id": request_id,
        "edit_id": edit_id,
        "start_time": start_time,
        "end_time": end_time,
        "isHuman": False,
        "userId": user_id,
        "filename": (
            str(step_target.relative_to(ROOT))
            if _is_relative(step_target, ROOT)
            else str(step_target)
        ),
        "token_counts": token_counts,
        "argus": {
            "index": index,
            "batch": summary.get("batch"),
            "difficulty": summary.get("difficulty"),
            "title": summary.get("title"),
            "instruction": summary.get("instruction"),
            "selected_route": summary.get("selected_route"),
            "selection_rule": summary.get("selection_rule"),
            "candidate_disposition": summary.get("candidate_disposition"),
            "condition": summary.get("condition"),
            "source_sha256": summary.get("source_sha256"),
            "time_basis": (
                "end_time is the mtime of the published candidate STEP; "
                "start_time subtracts the measured model-call duration"
            ),
        },
    }
    if stl_target is None:
        settings["failed_run"] = True
    _write_json(leaf / "settings.json", settings)

    flat_step = flat_root / f"{slug}.step"
    _link_or_copy(step_target, flat_step)
    if stl_target is not None:
        _link_or_copy(stl_target, flat_root / f"{slug}.stl")

    record.update(
        {
            "edit_id": edit_id,
            "start_time": start_time,
            "brep_end_time": end_time,
            "brep_dir": str(leaf.relative_to(out_dir)),
            "step": str(step_target.relative_to(out_dir)),
            "stl": str(stl_target.relative_to(out_dir)) if stl_target else None,
            "flat_step": str(flat_step.relative_to(out_dir)),
            "flat_stl": (
                str((flat_root / f"{slug}.stl").relative_to(out_dir))
                if stl_target
                else None
            ),
        }
    )
    return record, leaf


def _render_views(leaf_dirs: list[Path], image_size: int, jobs: int) -> int:
    """Render the seven organizer views per case with their own helpers."""

    tasks = [(str(leaf), image_size) for leaf in leaf_dirs]
    if jobs <= 1:
        return sum(_render_one(task) for task in tasks)
    context = mp.get_context("spawn")
    with context.Pool(processes=jobs) as pool:
        return sum(pool.map(_render_one, tasks, chunksize=1))


def _render_one(task: tuple[str, int]) -> int:
    leaf_str, image_size = task
    os.environ.setdefault("DISPLAY", ":0")
    from src.scripts_preprocess.cadquery_convert import (  # noqa: PLC0415
        export_all_png_views,
        load_step_file,
    )

    leaf = Path(leaf_str)
    workplane = load_step_file(leaf / "tmp.step")
    if workplane is None:
        print(f"Could not load {leaf / 'tmp.step'} for rendering")
        return 0
    return int(export_all_png_views(str(leaf / "tmp"), workplane, image_size))


def _view_paths(leaf: Path, out_dir: Path) -> dict[str, str]:
    output: dict[str, str] = {}
    for view in VIEW_NAMES:
        path = leaf / f"tmp_{view}.png"
        if path.is_file():
            output[view] = str(path.relative_to(out_dir))
    return output


def _manifest(
    *,
    run_dir: Path,
    run_summary: dict[str, Any],
    records: list[dict[str, Any]],
    user_id: str,
    out_dir: Path,
    views_rendered: int,
    image_size: int,
) -> dict[str, Any]:
    step_bytes = sum(_size(out_dir / r["step"]) for r in records if r["step"])
    stl_bytes = sum(_size(out_dir / r["stl"]) for r in records if r["stl"])
    view_bytes = sum(
        _size(out_dir / rel) for r in records for rel in r["views"].values()
    )
    routes: dict[str, int] = {}
    for record in records:
        key = str(record.get("selected_route") or "none")
        routes[key] = routes.get(key, 0) + 1
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "team": "M4X",
        "system": "ARGUS",
        "user_id": user_id,
        "condition": _run_condition(records, run_summary),
        "run_dir": str(run_dir),
        "run_git": run_summary.get("git"),
        "run_model_calls": _run_model_calls(records),
        "run_summary_model_calls": run_summary.get("model_calls"),
        "observed_models": _observed_models(run_dir),
        "ground_truth_opened": False,
        "case_count": len(records),
        "produced": sum(1 for r in records if r["produced"]),
        "views_per_case": list(VIEW_NAMES),
        "view_image_size_px": image_size,
        "views_rendered": views_rendered,
        "selected_route_counts": dict(sorted(routes.items())),
        "bytes": {"step": step_bytes, "stl": stl_bytes, "views": view_bytes},
        "cases": records,
    }


def _run_condition(records: list[dict[str, Any]], run_summary: dict[str, Any]) -> str:
    """The condition every case agrees on; the run summary is only a fallback.

    A merged multi-shard run keeps one shard's ``summary.json``, so its
    aggregate fields describe that shard alone. The case summaries are the
    authority.
    """

    conditions = {
        str(record["condition"]) for record in records if record.get("condition")
    }
    if len(conditions) == 1:
        return conditions.pop()
    if conditions:
        raise ValueError(f"Run mixes conditions: {sorted(conditions)}")
    return str(run_summary.get("condition") or "unknown")


def _run_model_calls(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Whole-run model usage, summed over the cases rather than read from
    ``summary.json`` (which covers one shard in a merged run)."""

    keys = (
        "model_calls",
        "model_call_errors",
        "input_tokens",
        "output_tokens",
        "duration_ms",
    )
    totals = {key: 0 for key in keys}
    for record in records:
        counts = record.get("token_counts") or {}
        for key in keys:
            totals[key] += int(counts.get(key) or 0)
    costs = [
        (record.get("token_counts") or {}).get("cost_estimate") for record in records
    ]
    measured = [float(value) for value in costs if isinstance(value, (int, float))]
    return {
        "count": totals["model_calls"],
        "errors": totals["model_call_errors"],
        "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"],
        "duration_ms": totals["duration_ms"],
        "cost_usd": round(sum(measured), 6) if measured else None,
        "cost_usd_cases": len(measured),
        "cost_source": "provider_usage_cost" if measured else None,
    }


def _observed_models(run_dir: Path) -> list[dict[str, Any]]:
    """Every (route, stage, provider, model) actually recorded in the run's traces."""

    counts: dict[tuple[str, str, str, str], int] = {}
    for path in sorted((run_dir / "cases").rglob("*model_call*.json")):
        try:
            call = _read_json(path)
        except (OSError, ValueError, TypeError):
            continue
        model = call.get("model")
        if not isinstance(model, str) or not model:
            continue
        route = _route_of(path, run_dir)
        stage = str(call.get("stage") or call.get("purpose") or "unknown")
        provider = str(call.get("provider") or "unknown")
        key = (route, stage, provider, model)
        counts[key] = counts.get(key, 0) + 1
    return [
        {
            "route": route,
            "stage": stage,
            "provider": provider,
            "model": model,
            "calls": count,
        }
        for (route, stage, provider, model), count in sorted(counts.items())
    ]


def _route_of(path: Path, run_dir: Path) -> str:
    """Route name from the trace path; stages outside ``routes/`` keep their own name."""

    parts = path.relative_to(run_dir).parts
    if "routes" in parts:
        index = parts.index("routes")
        if index + 1 < len(parts):
            return parts[index + 1]
    for part in parts:
        if part in ("cross_route_review", "request_decomposition", "interaction"):
            return part
    return "orchestration"


def _write_models_table(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# M4X / ARGUS — 48 edited models",
        "",
        f"Condition `{manifest['condition']}`; "
        f"{manifest['produced']}/{manifest['case_count']} requests produced geometry.",
        "",
        "Every row's `.step` and `.stl` under `models/` are the exact files "
        "ingested from `model_outputs/` (same inode, same bytes).",
        "",
        "| # | request_id | difficulty | title | route | step | stl | views |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for record in manifest["cases"]:
        lines.append(
            "| {index} | `{request_id}` | {difficulty} | {title} | {route} "
            "| `{step}` | `{stl}` | {views} |".format(
                index=record["index"],
                request_id=record["request_id"],
                difficulty=record.get("difficulty") or "",
                title=record.get("title") or "",
                route=record.get("selected_route") or "none",
                step=record.get("flat_step") or "—",
                stl=record.get("flat_stl") or "—",
                views=len(record.get("views") or {}),
            )
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_models_csv(path: Path, manifest: dict[str, Any]) -> None:
    columns = (
        "index",
        "request_id",
        "batch",
        "difficulty",
        "title",
        "selected_route",
        "produced",
        "edit_id",
        "step",
        "stl",
        "view_count",
        "input_tokens",
        "output_tokens",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for record in manifest["cases"]:
            tokens = record.get("token_counts") or {}
            writer.writerow(
                [
                    record["index"],
                    record["request_id"],
                    record.get("batch"),
                    record.get("difficulty"),
                    record.get("title"),
                    record.get("selected_route"),
                    record["produced"],
                    record.get("edit_id"),
                    record.get("flat_step"),
                    record.get("flat_stl"),
                    len(record.get("views") or {}),
                    tokens.get("input_tokens"),
                    tokens.get("output_tokens"),
                ]
            )


def _resolve_scores_path(run_dir: Path, scores_path: Path | None) -> Path | None:
    if scores_path is not None:
        return scores_path.resolve()
    default = run_dir / "scores" / "scores.json"
    return default if default.is_file() else None


def _attach_scores(manifest: dict[str, Any], scores_path: Path, out_dir: Path) -> None:
    """Join score.py's post-hoc scores onto the packaged cases.

    ``score.py`` is the only place ground truth is opened. This function reads
    its output, checks that the geometry it scored is byte-identical to the
    geometry being shipped, and re-derives the published means with score.py's
    own missing-is-zero rule.
    """

    payload = _read_json(scores_path)
    shutil.copyfile(scores_path, _ensure_parent(out_dir / "scores" / "scores.json"))

    rows = {str(row["request_id"]): row for row in payload["rows"]}
    verified = True
    for record in manifest["cases"]:
        row = rows.get(record["request_id"])
        if row is None:
            raise LookupError(f"scores.json has no row for {record['request_id']}")
        record["scores"] = {
            "diff_f1": row.get("diff_f1"),
            "vol_f1": row.get("vol_f1"),
            "chamfer": row.get("chamfer"),
            "produced": bool(row.get("produced")),
            "errors": row.get("errors") or {},
        }
        checks: dict[str, bool] = {}
        for key, packaged_key in (("candidate_step", "step"), ("candidate_stl", "stl")):
            scored = _existing(row.get(key))
            expected = (record.get("sha256") or {}).get(packaged_key)
            if scored is None or expected is None:
                continue
            checks[packaged_key] = _sha256(scored) == expected
        record["scored_geometry_identical"] = checks
        verified = verified and all(checks.values()) and bool(checks)

    manifest["geometry_verified"] = verified
    manifest["scores_source"] = str(scores_path)
    manifest["scores_condition"] = payload.get("condition")
    manifest["means"] = _means(manifest["cases"], manifest["case_count"])
    published = payload.get("means") or {}
    for metric, value in manifest["means"].items():
        other = published.get(metric)
        if other is None or abs(float(other) - value) > 1e-9:
            raise ValueError(
                f"Recomputed {metric} {value} disagrees with scores.json {other}"
            )
    manifest["reference_means"] = _reference_means()
    manifest["route_attribution"] = _route_attribution(
        manifest["cases"], manifest["means"]["diff_f1"], manifest["case_count"]
    )
    manifest["difficulty_means"] = _difficulty_means(manifest["cases"])
    _write_json(
        out_dir / "scores" / "scores_summary.json",
        {
            "created_utc": manifest["created_utc"],
            "team": manifest["team"],
            "system": manifest["system"],
            "user_id": manifest["user_id"],
            "condition": manifest["scores_condition"],
            "run_dir": manifest["run_dir"],
            "scores_source": manifest["scores_source"],
            "case_count": manifest["case_count"],
            "produced": manifest["produced"],
            "geometry_verified": verified,
            "means": manifest["means"],
            "reference_means": manifest["reference_means"],
            "route_attribution": manifest["route_attribution"],
            "difficulty_means": manifest["difficulty_means"],
            "selected_route_counts": manifest["selected_route_counts"],
        },
    )


def _means(records: list[dict[str, Any]], expected: int) -> dict[str, float]:
    """score.py's aggregation rule: every expected request counts, missing = 0."""

    if len(records) != expected:
        raise ValueError(f"Expected {expected} records, got {len(records)}")
    return {
        metric: sum(_zero((r.get("scores") or {}).get(metric)) for r in records)
        / expected
        for metric in ("diff_f1", "vol_f1", "chamfer")
    }


def _reference_means() -> dict[str, dict[str, Any]]:
    """Means of the frozen reference baselines under ``experiments/public48/_seed``."""

    seed = Path(__file__).resolve().parent / "_seed"
    output: dict[str, dict[str, Any]] = {}
    noop = json.loads((seed / "noop_baseline.json").read_text(encoding="utf-8"))
    output["no_edit_source"] = _reference_row(noop)
    models = json.loads((seed / "baseline_models.json").read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in models:
        for condition, entry in (row.get("models") or {}).items():
            grouped.setdefault(condition, []).append(entry)
    for condition, entries in sorted(grouped.items()):
        output[condition] = _reference_row(entries)
    return output


def _reference_row(entries: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(entries)
    if count == 0:
        raise ValueError("Reference baseline has no rows")
    return {
        "case_count": count,
        "produced": sum(
            1
            for entry in entries
            if (entry.get("pred_rel") or entry.get("start_rel"))
            and not entry.get("failed_run")
        ),
        **{
            metric: sum(_zero(entry.get(metric)) for entry in entries) / count
            for metric in ("diff_f1", "vol_f1", "chamfer")
        },
    }


def _route_attribution(
    records: list[dict[str, Any]], total_mean: float, expected: int
) -> list[dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for record in records:
        route = str(record.get("selected_route") or "none")
        grouped.setdefault(route, []).append(
            _zero((record.get("scores") or {}).get("diff_f1"))
        )
    total = total_mean * expected
    output: list[dict[str, Any]] = []
    for route, values in grouped.items():
        summed = sum(values)
        output.append(
            {
                "route": route,
                "cases": len(values),
                "diff_f1_mean": summed / len(values),
                "diff_f1_sum": summed,
                "share_of_total_diff_f1": (summed / total) if total > 0 else None,
            }
        )
    output.sort(key=lambda row: float(row["diff_f1_sum"]), reverse=True)
    return output


def _difficulty_means(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record.get("difficulty") or "unknown"), []).append(
            record
        )
    return {
        difficulty: {
            "case_count": len(rows),
            **{
                metric: sum(_zero((r.get("scores") or {}).get(metric)) for r in rows)
                / len(rows)
                for metric in ("diff_f1", "vol_f1", "chamfer")
            },
        }
        for difficulty, rows in sorted(grouped.items())
    }


def _write_scores_csv(path: Path, manifest: dict[str, Any]) -> None:
    columns = (
        "index",
        "request_id",
        "batch",
        "difficulty",
        "title",
        "selected_route",
        "produced",
        "diff_f1",
        "vol_f1",
        "chamfer",
    )
    _ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for record in manifest["cases"]:
            scores = record.get("scores") or {}
            writer.writerow(
                [
                    record["index"],
                    record["request_id"],
                    record.get("batch"),
                    record.get("difficulty"),
                    record.get("title"),
                    record.get("selected_route"),
                    record["produced"],
                    scores.get("diff_f1"),
                    scores.get("vol_f1"),
                    scores.get("chamfer"),
                ]
            )


def _write_scores_table(path: Path, manifest: dict[str, Any]) -> None:
    means = manifest["means"]
    lines = [
        "# M4X / ARGUS — Public-48 scores",
        "",
        f"Condition `{manifest['scores_condition']}`, "
        f"{manifest['produced']}/{manifest['case_count']} requests produced geometry.",
        "Computed by `experiments/public48/score.py`, which calls the organizers'",
        "`src/utils/evals_diff` and `src/utils/evals_feature_geometric` metric code.",
        "Every one of the 48 requests is averaged; a missing or unscorable edit counts 0.0.",
        "",
        "## Means over all 48 requests",
        "",
        "| system | Diff F1 | Volume F1 | Chamfer similarity | produced |",
        "|---|---|---|---|---|",
        "| **M4X / ARGUS** | **{d:.4f}** | **{v:.4f}** | **{c:.4f}** | {p}/{n} |".format(
            d=means["diff_f1"],
            v=means["vol_f1"],
            c=means["chamfer"],
            p=manifest["produced"],
            n=manifest["case_count"],
        ),
    ]
    for name, row in (manifest.get("reference_means") or {}).items():
        lines.append(
            "| {name} | {d:.4f} | {v:.4f} | {c:.4f} | {p}/{n} |".format(
                name=name,
                d=row["diff_f1"],
                v=row["vol_f1"],
                c=row["chamfer"],
                p=row["produced"],
                n=row["case_count"],
            )
        )
    lines += [
        "",
        "Reference rows are the frozen measurements in `experiments/public48/_seed/`,",
        "computed with the same metric code over the same 48 requests.",
        "",
        "## Per-difficulty means",
        "",
        "| difficulty | n | Diff F1 | Volume F1 | Chamfer |",
        "|---|---|---|---|---|",
    ]
    for difficulty, row in (manifest.get("difficulty_means") or {}).items():
        lines.append(
            "| {d} | {n} | {a:.4f} | {b:.4f} | {c:.4f} |".format(
                d=difficulty,
                n=row["case_count"],
                a=row["diff_f1"],
                b=row["vol_f1"],
                c=row["chamfer"],
            )
        )
    lines += [
        "",
        "## Which route produced the published candidate",
        "",
        "| route | cases | mean Diff F1 | share of total Diff F1 |",
        "|---|---|---|---|",
    ]
    for row in manifest.get("route_attribution") or []:
        share = row["share_of_total_diff_f1"]
        lines.append(
            "| {r} | {n} | {m:.4f} | {s} |".format(
                r=row["route"],
                n=row["cases"],
                m=row["diff_f1_mean"],
                s=f"{share:.1%}" if share is not None else "—",
            )
        )
    lines += [
        "",
        "## Per-request scores",
        "",
        "| # | request_id | difficulty | title | route | Diff F1 | Volume F1 | Chamfer |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for record in manifest["cases"]:
        scores = record.get("scores") or {}
        lines.append(
            "| {i} | `{r}` | {d} | {t} | {route} | {a} | {b} | {c} |".format(
                i=record["index"],
                r=record["request_id"],
                d=record.get("difficulty") or "",
                t=record.get("title") or "",
                route=record.get("selected_route") or "none",
                a=_fmt(scores.get("diff_f1")),
                b=_fmt(scores.get("vol_f1")),
                c=_fmt(scores.get("chamfer")),
            )
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt(value: Any) -> str:
    number = _zero(value) if value is not None else None
    return "—" if number is None else f"{number:.4f}"


def _zero(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number == number else 0.0


def _ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _case_summaries(
    run_dir: Path, expect_cases: int
) -> list[tuple[Path, dict[str, Any]]]:
    paths = sorted((run_dir / "cases").glob("*/case_summary.json"))
    pairs = [(path.parent, _read_json(path)) for path in paths]
    summaries = [summary for _, summary in pairs]
    if len(summaries) != expect_cases:
        raise ValueError(
            f"{run_dir} holds {len(summaries)} case summaries, expected {expect_cases}"
        )
    indices = sorted(int(summary["index"]) for summary in summaries)
    if indices != list(range(1, expect_cases + 1)):
        raise ValueError(f"{run_dir} case indices are not 1..{expect_cases}")
    request_ids = {str(summary["request_id"]) for summary in summaries}
    if len(request_ids) != expect_cases:
        raise ValueError(f"{run_dir} holds duplicate request ids")
    pairs.sort(key=lambda pair: int(pair[1]["index"]))
    return pairs


def _token_counts(calls: dict[str, Any], cost: float | None) -> dict[str, Any]:
    """Measured token counts, plus the provider's own billed cost when recorded.

    ``cost_estimate`` is the key the benchmark's ``cost_barplot`` reads. It is
    filled only from ``usage.cost`` values the provider returned on real calls;
    it is never derived from a list price.
    """

    input_tokens = _int_or_none(calls.get("input_tokens"))
    output_tokens = _int_or_none(calls.get("output_tokens"))
    total = None
    if input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total,
        "model_calls": _int_or_none(calls.get("count")),
        "model_call_errors": _int_or_none(calls.get("errors")),
        "duration_ms": _int_or_none(calls.get("duration_ms")),
        "cost_estimate": cost,
        "cost_source": None if cost is None else "provider_usage_cost",
    }


def _case_cost(case_dir: Path) -> float | None:
    """Sum the provider-reported cost over every model call this case made."""

    total = 0.0
    seen = False
    for path in sorted(case_dir.rglob("*model_call*.json")):
        try:
            call = _read_json(path)
        except (OSError, ValueError, TypeError):
            continue
        usage = call.get("usage")
        value = usage.get("cost") if isinstance(usage, dict) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            total += float(value)
            seen = True
    return round(total, 6) if seen else None


def _require_unique(records: Iterable[dict[str, Any]], key: str) -> None:
    values = [record[key] for record in records if record.get(key) is not None]
    if len(values) != len(set(values)):
        raise ValueError(f"Packaged records collide on {key}")


def _existing(raw: Any) -> Path | None:
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw).expanduser()
    return path.resolve() if path.is_file() else None


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _is_relative(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
    except ValueError:
        return False
    return True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _slug(value: str) -> str:
    return "".join(char if char.isalnum() else "-" for char in value)[:72]


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
