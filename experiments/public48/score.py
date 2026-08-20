#!/usr/bin/env python3
"""Post-hoc scoring boundary for Public-48 harness candidates.

Ground-truth geometry is opened only in this module and
``reference_baselines.py``. It is never part of candidate generation, routing,
planning, or review.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from experiments.public48.cases import CONFIG, ROOT, Case, load_cases
from src.scripts_preprocess.cadquery_convert import export_stl, load_step_file
from src.utils.db import DatabaseManager
from src.utils.evals_diff import diff_f1, volumetric_f1
from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.process_config import load_config

ScoreRow = dict[str, Any]
InjectedScorer = Callable[[Case, dict[str, Any], Path], ScoreRow]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = score_run(args.run_dir.resolve(), args.out.resolve())
    print(args.out.resolve() / "scores.json")
    print(
        json.dumps(
            {
                "condition": payload["condition"],
                "n_produced": payload["n_produced"],
                "means": payload["means"],
            },
            sort_keys=True,
        )
    )


def score_run(
    run_dir: Path,
    out_dir: Path,
    *,
    cases: Sequence[Case] | None = None,
    scorer: InjectedScorer | None = None,
) -> dict[str, Any]:
    """Score one run, with an injectable scorer for aggregation verification."""

    selected_cases = list(cases) if cases is not None else load_cases()
    if not selected_cases:
        raise ValueError("At least one scoring case is required")
    run_summary = _read_optional(run_dir / "summary.json")
    condition = str(run_summary.get("condition") or "unknown")
    summaries = _case_summaries(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    database: DatabaseManager | None = None
    if scorer is None:
        database = DatabaseManager(load_config(str(CONFIG)))

    rows: list[ScoreRow] = []
    try:
        for case in selected_cases:
            summary_path = summaries.get(case.request_id)
            if summary_path is None:
                scored = _missing_candidate("case_summary.json not found")
            else:
                summary = _read_object(summary_path)
                if scorer is not None:
                    scored = scorer(case, summary, summary_path)
                else:
                    if database is None:
                        raise RuntimeError("Scoring database was not initialized")
                    scored = _score_summary(
                        case,
                        summary,
                        summary_path,
                        out_dir,
                        database,
                    )
            rows.append(
                {
                    "index": case.index,
                    "request_id": case.request_id,
                    "batch": case.batch,
                    "difficulty": case.difficulty,
                    "title": case.title,
                    "instruction": case.instruction,
                    **_normalize_scored_row(scored),
                }
            )
    finally:
        if database is not None:
            database.close_connection()

    rows.sort(key=lambda row: int(row["index"]))
    means = aggregate_rows(rows, len(selected_cases))
    payload: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "ground_truth_opened": True,
        "purpose": "post_hoc_scoring_only",
        "condition": condition,
        "run_dir": str(run_dir),
        "case_count": len(selected_cases),
        "n_produced": sum(bool(row["produced"]) for row in rows),
        "means": means,
        "rows": rows,
    }
    _write_json(out_dir / "scores.json", payload)
    return payload


def aggregate_rows(rows: Sequence[ScoreRow], expected_count: int) -> dict[str, float]:
    """Average all expected requests, mapping missing and NaN scores to zero."""

    if expected_count < 1:
        raise ValueError("expected_count must be positive")
    if len(rows) != expected_count:
        raise ValueError(
            f"Expected {expected_count} score rows for aggregation, got {len(rows)}"
        )
    return {
        "diff_f1": sum(_zero(row.get("diff_f1")) for row in rows) / expected_count,
        "vol_f1": sum(_zero(row.get("vol_f1")) for row in rows) / expected_count,
        "chamfer": sum(_zero(row.get("chamfer")) for row in rows) / expected_count,
    }


def _score_summary(
    case: Case,
    summary: dict[str, Any],
    summary_path: Path,
    out_dir: Path,
    database: DatabaseManager,
) -> ScoreRow:
    candidate_step = _resolve_artifact(summary.get("candidate_step"), summary_path)
    candidate_stl = _resolve_artifact(summary.get("candidate_stl"), summary_path)
    produced = candidate_step is not None or candidate_stl is not None
    errors: dict[str, str] = {}
    if candidate_stl is None and candidate_step is not None:
        candidate_stl = (
            out_dir
            / "meshes"
            / f"{case.index:02d}-{_safe(case.request_id)}"
            / "candidate.stl"
        )
        try:
            _convert_step_to_stl(candidate_step, candidate_stl)
        except Exception as exc:  # noqa: BLE001 - conversion failure is score evidence
            errors["conversion"] = f"{type(exc).__name__}: {exc}"[:240]
            candidate_stl = None

    scores: dict[str, float | None] = {
        "chamfer": None,
        "vol_f1": None,
        "diff_f1": None,
    }
    if candidate_stl is not None:
        if case.gt_stl_rel is None:
            errors["ground_truth"] = "Ground-truth STL is unavailable"
        else:
            np.random.seed(42)
            o3d.utility.random.seed(42)
            computations = (
                (
                    "chamfer",
                    lambda: chamfer_similarity_norm(
                        case.gt_stl_rel, str(candidate_stl), database
                    ),
                ),
                (
                    "vol_f1",
                    lambda: volumetric_f1(
                        case.gt_stl_rel, str(candidate_stl), database
                    ),
                ),
                (
                    "diff_f1",
                    lambda: diff_f1(
                        case.gt_stl_rel,
                        str(candidate_stl),
                        database,
                        start_rel=case.source_stl_rel,
                    ),
                ),
            )
            for name, computation in computations:
                try:
                    scores[name] = float(computation())
                except Exception as exc:  # noqa: BLE001 - score failures are evidence
                    errors[name] = f"{type(exc).__name__}: {exc}"[:240]
    elif produced and "conversion" not in errors:
        errors["candidate"] = "Published candidate geometry is missing"

    return {
        "produced": produced,
        "candidate_step": str(candidate_step) if candidate_step else None,
        "candidate_stl": str(candidate_stl) if candidate_stl else None,
        "chamfer": scores["chamfer"],
        "vol_f1": scores["vol_f1"],
        "diff_f1": scores["diff_f1"],
        "errors": errors,
    }


def _convert_step_to_stl(step_path: Path, stl_path: Path) -> None:
    if stl_path.is_file():
        return
    workplane = load_step_file(step_path)
    if workplane is None:
        raise ValueError(f"Could not import candidate STEP: {step_path}")
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    if not export_stl(stl_path, workplane):
        raise RuntimeError(f"Could not export candidate STL: {stl_path}")


def _case_summaries(run_dir: Path) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for path in sorted((run_dir / "cases").glob("*/case_summary.json")):
        value = _read_object(path)
        request_id = value.get("request_id")
        if not isinstance(request_id, str):
            raise TypeError(f"Missing request_id in {path}")
        if request_id in output:
            raise ValueError(f"Duplicate case summaries for {request_id}")
        output[request_id] = path
    return output


def _resolve_artifact(raw: Any, summary_path: Path) -> Path | None:
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw).expanduser()
    candidates = (
        (path,)
        if path.is_absolute()
        else (
            summary_path.parent / path,
            summary_path.parents[2] / path,
            ROOT / path,
        )
    )
    return next(
        (candidate.resolve() for candidate in candidates if candidate.is_file()), None
    )


def _missing_candidate(reason: str) -> ScoreRow:
    return {
        "produced": False,
        "candidate_step": None,
        "candidate_stl": None,
        "chamfer": None,
        "vol_f1": None,
        "diff_f1": None,
        "errors": {"candidate": reason},
    }


def _normalize_scored_row(row: ScoreRow) -> ScoreRow:
    errors = row.get("errors")
    return {
        "produced": bool(row.get("produced")),
        "candidate_step": row.get("candidate_step"),
        "candidate_stl": row.get("candidate_stl"),
        "chamfer": _finite_or_none(row.get("chamfer")),
        "vol_f1": _finite_or_none(row.get("vol_f1")),
        "diff_f1": _finite_or_none(row.get("diff_f1")),
        "errors": errors if isinstance(errors, dict) else {},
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


def _read_optional(path: Path) -> dict[str, Any]:
    return _read_object(path) if path.is_file() else {}


def _read_object(path: Path) -> dict[str, Any]:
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


def _safe(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value)[
        :72
    ]


if __name__ == "__main__":
    main()
