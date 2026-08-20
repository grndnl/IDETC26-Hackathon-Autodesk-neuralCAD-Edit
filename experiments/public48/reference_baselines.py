#!/usr/bin/env python3
"""Post-hoc scoring boundary for Public-48 reference conditions.

Ground-truth geometry is opened only in this module and ``score.py``. It is never
part of candidate generation, routing, planning, or review.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.public48.cases import CONFIG, ROOT, Case, load_cases
from src.utils.db import DatabaseManager
from src.utils.evals_diff import brep_geom_rel_path, diff_f1, volumetric_f1
from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.process_config import load_config

SEED = ROOT / "experiments/public48/_seed"
CONDITIONS = (
    "no_edit_source",
    "gpt-5.2_cadquery-script",
    "gemini-3-pro_cadquery-script",
    "claude-sonnet-4.5_cadquery-script",
)
MODEL_CONDITIONS = CONDITIONS[1:]
GPT_CONDITION = "gpt-5.2_cadquery-script"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", action="append", choices=CONDITIONS)
    parser.add_argument("--from-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = _selected_conditions(args.only)
    payload = (
        reference_from_cache(selected)
        if args.from_cache
        else compute_reference(selected)
    )
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "reference.json"
    _write_json(path, payload)
    print(path)


def reference_from_cache(selected: tuple[str, ...] = CONDITIONS) -> dict[str, Any]:
    """Merge the three immutable seed JSON fixtures without scoring geometry."""

    cases = load_cases()
    no_edit_rows = _read_list(SEED / "noop_baseline.json")
    model_rows = _read_list(SEED / "baseline_models.json")
    route_probe = _read_object(SEED / "route_selector_probe.json")
    no_edit_by_request = _unique_by_request(no_edit_rows, "noop_baseline.json")
    models_by_request = _unique_by_request(model_rows, "baseline_models.json")
    _require_request_coverage(cases, no_edit_by_request, "noop_baseline.json")
    _require_request_coverage(cases, models_by_request, "baseline_models.json")
    _require_request_coverage(cases, route_probe, "route_selector_probe.json")

    rows: list[dict[str, Any]] = []
    for case in cases:
        no_edit = no_edit_by_request[case.request_id]
        models = models_by_request[case.request_id].get("models")
        if not isinstance(models, dict):
            raise TypeError(f"Missing models object for {case.request_id}")
        if "no_edit_source" in selected:
            rows.append(
                _reference_row(
                    case,
                    condition="no_edit_source",
                    candidate_rel=no_edit.get("start_rel"),
                    failed_run=False,
                    chamfer=no_edit.get("chamfer"),
                    vol_f1=no_edit.get("vol_f1"),
                    diff_score=no_edit.get("diff_f1"),
                    source_similarity=None,
                    errors=_metric_errors(no_edit),
                )
            )
        for condition in MODEL_CONDITIONS:
            if condition not in selected:
                continue
            entry = models.get(condition)
            if not isinstance(entry, dict):
                raise TypeError(f"Missing {condition} entry for {case.request_id}")
            rows.append(
                _reference_row(
                    case,
                    condition=condition,
                    candidate_rel=entry.get("pred_rel"),
                    failed_run=entry.get("failed_run"),
                    chamfer=entry.get("chamfer"),
                    vol_f1=entry.get("vol_f1"),
                    diff_score=entry.get("diff_f1"),
                    source_similarity=(
                        route_probe.get(case.request_id)
                        if condition == GPT_CONDITION
                        else None
                    ),
                    errors=_metric_errors(entry),
                )
            )
    return _payload(rows, selected, from_cache=True)


def compute_reference(selected: tuple[str, ...] = CONDITIONS) -> dict[str, Any]:
    """Run the seed algorithms against the local Mongita database."""

    cases = load_cases()
    case_by_request = {case.request_id: case for case in cases}
    database = DatabaseManager(load_config(str(CONFIG)))
    rows: list[dict[str, Any]] = []
    try:
        requests = sorted(
            database.requests.find({"request_type": "edit"}),
            key=lambda request: request["_id"],
        )
        for number, request in enumerate(requests, start=1):
            request_id = str(request["_id"])
            case = case_by_request.get(request_id)
            if case is None:
                raise LookupError(f"Unexpected edit request in database: {request_id}")
            start_brep = database.breps.find_one({"_id": request.get("brep_start")})
            start_rel = brep_geom_rel_path(start_brep)
            gt_rel = _requestor_gt_rel(request, database)
            if "no_edit_source" in selected:
                rows.append(
                    _score_geometry(
                        case=case,
                        condition="no_edit_source",
                        candidate_rel=start_rel,
                        start_rel=start_rel,
                        gt_rel=gt_rel,
                        failed_run=False,
                        database=database,
                        source_similarity=None,
                    )
                )
            edits = list(database.edits.find({"request": request_id}))
            for condition in MODEL_CONDITIONS:
                if condition not in selected:
                    continue
                edit = next(
                    (item for item in edits if item.get("user") == condition), None
                )
                prediction_rel = None
                if edit is not None:
                    prediction_rel = brep_geom_rel_path(
                        database.breps.find_one({"_id": edit.get("brep_end")})
                    )
                source_similarity = _source_similarity(
                    start_rel, prediction_rel, database
                )
                rows.append(
                    _score_geometry(
                        case=case,
                        condition=condition,
                        candidate_rel=prediction_rel,
                        start_rel=start_rel,
                        gt_rel=gt_rel,
                        failed_run=(edit or {}).get("failed_run"),
                        database=database,
                        source_similarity=source_similarity,
                    )
                )
            print(
                json.dumps(
                    {
                        "completed": number,
                        "total": len(requests),
                        "request_id": request_id,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    finally:
        database.close_connection()
    if len(requests) != 48:
        raise ValueError(f"Expected 48 edit requests, got {len(requests)}")
    rows.sort(key=lambda row: (int(row["index"]), CONDITIONS.index(row["condition"])))
    return _payload(rows, selected, from_cache=False)


def _score_geometry(
    *,
    case: Case,
    condition: str,
    candidate_rel: Any,
    start_rel: Any,
    gt_rel: Any,
    failed_run: Any,
    database: DatabaseManager,
    source_similarity: Any,
) -> dict[str, Any]:
    scores: dict[str, float | None] = {
        "chamfer": None,
        "vol_f1": None,
        "diff_f1": None,
    }
    errors: dict[str, str] = {}
    if candidate_rel and gt_rel and start_rel:
        computations = (
            (
                "chamfer",
                lambda: chamfer_similarity_norm(gt_rel, candidate_rel, database),
            ),
            ("vol_f1", lambda: volumetric_f1(gt_rel, candidate_rel, database)),
            (
                "diff_f1",
                lambda: diff_f1(
                    gt_rel,
                    candidate_rel,
                    database,
                    start_rel=start_rel,
                ),
            ),
        )
        for name, computation in computations:
            try:
                scores[name] = float(computation())
            except Exception as exc:  # noqa: BLE001 - scoring failures are evidence
                errors[name] = f"{type(exc).__name__}: {exc}"[:120]
    return _reference_row(
        case,
        condition=condition,
        candidate_rel=candidate_rel,
        failed_run=failed_run,
        chamfer=scores["chamfer"],
        vol_f1=scores["vol_f1"],
        diff_score=scores["diff_f1"],
        source_similarity=source_similarity,
        errors=errors,
    )


def _source_similarity(
    source_rel: Any, candidate_rel: Any, database: DatabaseManager
) -> float | None:
    if not source_rel or not candidate_rel:
        return None
    try:
        return float(volumetric_f1(source_rel, candidate_rel, database))
    except Exception:  # noqa: BLE001 - the seed probe records a missing value
        return None


def _requestor_gt_rel(request: dict[str, Any], database: DatabaseManager) -> str | None:
    for edit in database.edits.find({"request": request["_id"]}):
        if edit.get("user") == request.get("user"):
            brep = database.breps.find_one({"_id": edit.get("brep_end")})
            value = brep_geom_rel_path(brep)
            return str(value) if value else None
    return None


def _reference_row(
    case: Case,
    *,
    condition: str,
    candidate_rel: Any,
    failed_run: Any,
    chamfer: Any,
    vol_f1: Any,
    diff_score: Any,
    source_similarity: Any,
    errors: dict[str, str],
) -> dict[str, Any]:
    candidate = str(candidate_rel) if candidate_rel else None
    return {
        "index": case.index,
        "request_id": case.request_id,
        "batch": case.batch,
        "difficulty": case.difficulty,
        "title": case.title,
        "instruction": case.instruction,
        "condition": condition,
        "present": candidate is not None,
        "failed_run": failed_run,
        "candidate_rel": candidate,
        "chamfer": _finite_or_none(chamfer),
        "vol_f1": _finite_or_none(vol_f1),
        "diff_f1": _finite_or_none(diff_score),
        "source_similarity": _finite_or_none(source_similarity),
        "errors": errors,
    }


def _payload(
    rows: list[dict[str, Any]], selected: tuple[str, ...], *, from_cache: bool
) -> dict[str, Any]:
    means = {condition: _condition_means(rows, condition) for condition in selected}
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "ground_truth_opened": True,
        "purpose": "post_hoc_scoring_only",
        "from_cache": from_cache,
        "case_count": 48,
        "condition_order": list(selected),
        "source_similarity": {
            "metric": "volumetric_f1(source, candidate)",
            "ground_truth_used": False,
            "cached_conditions": [GPT_CONDITION],
        },
        "means": means,
        "rows": rows,
    }


def _condition_means(
    rows: list[dict[str, Any]], condition: str
) -> dict[str, float | int]:
    selected = [row for row in rows if row["condition"] == condition]
    if len(selected) != 48:
        raise ValueError(f"Condition {condition} must contain exactly 48 rows")
    return {
        "diff_f1": sum(_zero(row.get("diff_f1")) for row in selected) / 48,
        "vol_f1": sum(_zero(row.get("vol_f1")) for row in selected) / 48,
        "chamfer": sum(_zero(row.get("chamfer")) for row in selected) / 48,
        "n_produced": sum(bool(row.get("candidate_rel")) for row in selected),
    }


def _zero(value: Any) -> float:
    number = _finite_or_none(value)
    return 0.0 if number is None else number


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _metric_errors(value: dict[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for metric, prefix in (
        ("chamfer", "chamfer"),
        ("vol_f1", "vol"),
        ("diff_f1", "diff"),
    ):
        error = value.get(f"{prefix}_err")
        if error:
            output[metric] = str(error)
    return output


def _selected_conditions(raw: list[str] | None) -> tuple[str, ...]:
    if not raw:
        return CONDITIONS
    requested = set(raw)
    return tuple(condition for condition in CONDITIONS if condition in requested)


def _unique_by_request(
    rows: list[dict[str, Any]], source: str
) -> dict[str, dict[str, Any]]:
    output = {str(row["request_id"]): row for row in rows}
    if len(output) != len(rows):
        raise ValueError(f"Duplicate request IDs in {source}")
    return output


def _require_request_coverage(
    cases: list[Case], values: dict[str, Any], source: str
) -> None:
    expected = {case.request_id for case in cases}
    if set(values) != expected:
        raise ValueError(f"Request coverage mismatch in {source}")


def _read_list(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise TypeError(f"Expected a list of objects in {path}")
    return value


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected an object in {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
