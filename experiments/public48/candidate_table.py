#!/usr/bin/env python3
"""Post-hoc score table for *every* route candidate of a Public-48 run.

The harness publishes each produced route's geometry under
``cases/*/run_01/candidates/<route>.{step,stl}`` and records the selection in the
sibling ``portfolio.json``. This module scores every one of those candidates with
the organizers' own metric code, once, and writes a durable table. Any selection
policy can then be replayed against the table offline with zero model calls.

Ground-truth geometry is opened only here and in ``score.py`` /
``reference_baselines.py``. It is never part of candidate generation, routing,
planning, review, or of any selection rule evaluated against this table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from experiments.public48.cases import CONFIG, DATA, Case, load_cases
from src.utils import evals_diff
from src.utils.db import DatabaseManager
from src.utils.evals_diff import diff_f1, volumetric_f1
from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.process_config import load_config

ROUTES: tuple[str, ...] = ("typed_focused", "typed_direct", "script", "passthrough")

CSV_COLUMNS: tuple[str, ...] = (
    "index",
    "request_id",
    "batch",
    "difficulty",
    "title",
    "route",
    "shipped",
    "retained",
    "rank",
    "status",
    "disposition",
    "verdict",
    "drop_reason",
    "source_similarity_recorded",
    "source_similarity_measured",
    "growth_ratio",
    "added_fraction",
    "removed_fraction",
    "diff_f1",
    "vol_f1",
    "chamfer",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("experiments/public48/artifacts/final48_merged"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/public48/artifacts/candidate_table_v1"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_table(args.run_dir.resolve(), args.out.resolve())
    print(args.out.resolve() / "candidates.json")
    print(
        json.dumps(
            {
                "run_dir": payload["run_dir"],
                "candidate_count": payload["candidate_count"],
                "case_count": payload["case_count"],
            },
            sort_keys=True,
        )
    )


def build_table(run_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Score every published route candidate of ``run_dir`` against ground truth."""

    cases = load_cases()
    summaries = _case_dirs(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    database = DatabaseManager(load_config(str(CONFIG)))
    rows: list[dict[str, Any]] = []
    try:
        for case in cases:
            case_dir = summaries.get(case.request_id)
            rows.extend(_case_rows(case, case_dir, database))
    finally:
        database.close_connection()

    payload: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "ground_truth_opened": True,
        "purpose": "post_hoc_scoring_only",
        "run_dir": str(run_dir),
        "case_count": len(cases),
        "candidate_count": len(rows),
        "stl_export_state": (
            "candidate STLs are read verbatim from the run's published "
            "candidates/ directory; no geometry is re-exported by this module"
        ),
        "rows": rows,
    }
    _write_json(out_dir / "candidates.json", payload)
    _write_csv(out_dir / "candidates.csv", rows)
    return payload


def _case_rows(
    case: Case,
    case_dir: Path | None,
    database: DatabaseManager,
) -> list[dict[str, Any]]:
    source_stl = (DATA / case.source_stl_rel).resolve()
    ranking = _ranking_by_route(case_dir)
    shipped_route = _shipped_route(case_dir)
    candidates: list[tuple[str, Path]] = [("__source__", source_stl)]
    if case_dir is not None:
        candidate_dir = case_dir / "run_01" / "candidates"
        candidates.extend(
            (route, candidate_dir / f"{route}.stl")
            for route in ROUTES
            if (candidate_dir / f"{route}.stl").is_file()
        )

    rows: list[dict[str, Any]] = []
    for route, stl_path in candidates:
        record = ranking.get(route, {})
        magnitude = _magnitude_features(source_stl, stl_path)
        scores = _score_candidate(case, stl_path, database)
        rows.append(
            {
                "index": case.index,
                "request_id": case.request_id,
                "batch": case.batch,
                "difficulty": case.difficulty,
                "title": case.title,
                "instruction": case.instruction,
                "route": route,
                "candidate_stl": str(stl_path),
                "shipped": route == shipped_route,
                "retained": bool(record.get("retained")) if record else None,
                "rank": record.get("rank"),
                "status": record.get("status"),
                "disposition": record.get("disposition"),
                "verdict": record.get("verdict"),
                "drop_reason": record.get("drop_reason"),
                "source_similarity_recorded": _finite_or_none(
                    record.get("source_similarity")
                ),
                **magnitude,
                **scores,
            }
        )
    return rows


def _score_candidate(
    case: Case,
    candidate_stl: Path,
    database: DatabaseManager,
) -> dict[str, Any]:
    scores: dict[str, float | None] = {"chamfer": None, "vol_f1": None, "diff_f1": None}
    errors: dict[str, str] = {}
    if not candidate_stl.is_file():
        errors["candidate"] = "Candidate STL is missing"
        return {**scores, "errors": errors}
    if case.gt_stl_rel is None:
        errors["ground_truth"] = "Ground-truth STL is unavailable"
        return {**scores, "errors": errors}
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
            lambda: volumetric_f1(case.gt_stl_rel, str(candidate_stl), database),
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
            scores[name] = _finite_or_none(computation())
        except Exception as exc:  # noqa: BLE001 - score failures are evidence
            errors[name] = f"{type(exc).__name__}: {exc}"[:240]
    return {**scores, "errors": errors}


def _magnitude_features(source_stl: Path, candidate_stl: Path) -> dict[str, Any]:
    """Directional source-to-candidate magnitude on the harness's own voxel frame.

    The frame matches ``portfolio.mesh_volumetric_f1``: one shared grid whose
    resolution is fixed by the *source* mesh, so the numbers are exactly the ones
    a selection rule could read at run time.
    """

    empty = {
        "source_similarity_measured": None,
        "source_voxels": None,
        "candidate_voxels": None,
        "growth_ratio": None,
        "added_fraction": None,
        "removed_fraction": None,
    }
    if not candidate_stl.is_file() or not source_stl.is_file():
        return empty
    meshes = [
        o3d.io.read_triangle_mesh(str(path)) for path in (source_stl, candidate_stl)
    ]
    if any(len(mesh.vertices) == 0 for mesh in meshes):
        return empty
    voxel_size, min_bound, max_bound = evals_diff._shared_voxel_frame(
        meshes,
        size_meshes=[meshes[0]],
    )
    if voxel_size <= 0:
        return empty
    dimensions = evals_diff._grid_dims(voxel_size, min_bound, max_bound)
    if np.prod(dimensions, dtype=float) > evals_diff._MAX_GRID_VOXELS:
        return {**empty, "source_similarity_measured": 0.0}
    masks = [
        evals_diff._occupancy_mask(mesh, voxel_size, min_bound, max_bound, dimensions)
        for mesh in meshes
    ]
    source_voxels = int(masks[0].sum())
    candidate_voxels = int(masks[1].sum())
    if source_voxels == 0:
        return empty
    added = int(np.logical_and(masks[1], np.logical_not(masks[0])).sum())
    removed = int(np.logical_and(masks[0], np.logical_not(masks[1])).sum())
    return {
        "source_similarity_measured": evals_diff._f1_from_masks(masks[0], masks[1]),
        "source_voxels": source_voxels,
        "candidate_voxels": candidate_voxels,
        "growth_ratio": candidate_voxels / source_voxels,
        "added_fraction": added / source_voxels,
        "removed_fraction": removed / source_voxels,
    }


def _case_dirs(run_dir: Path) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for path in sorted((run_dir / "cases").glob("*/case_summary.json")):
        value = _read_object(path)
        request_id = value.get("request_id")
        if not isinstance(request_id, str):
            raise TypeError(f"Missing request_id in {path}")
        if request_id in output:
            raise ValueError(f"Duplicate case summaries for {request_id}")
        output[request_id] = path.parent
    return output


def _ranking_by_route(case_dir: Path | None) -> dict[str, dict[str, Any]]:
    if case_dir is None:
        return {}
    path = case_dir / "run_01" / "portfolio.json"
    if not path.is_file():
        return {}
    ranking = _read_object(path).get("ranking")
    if not isinstance(ranking, list):
        return {}
    return {
        str(record["route"]): record
        for record in ranking
        if isinstance(record, dict) and isinstance(record.get("route"), str)
    }


def _shipped_route(case_dir: Path | None) -> str | None:
    if case_dir is None:
        return None
    summary = _read_object(case_dir / "case_summary.json")
    route = summary.get("selected_route")
    return route if isinstance(route, str) else None


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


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


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in CSV_COLUMNS})


if __name__ == "__main__":
    main()
