#!/usr/bin/env python3
"""Republish an existing Public-48 run's candidate meshes and re-score it.

Candidate B-reps are taken verbatim from the source run; only the STL
tessellation is redone, through :mod:`src.utils.mesh_export`, so the mesh is
accurate to a fraction of the scorer's own voxel edge instead of CadQuery's
edge-relative default.

A candidate whose published STL is byte-identical to the benchmark's own start
mesh is a no-op publication (the ``passthrough`` floor). Re-tessellating it
would replace an exact copy with an approximation, so those are copied through
untouched -- which is what the harness itself does.

Ground truth is opened only by ``score.py``, post hoc, exactly as in a normal
scoring pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import cadquery as cq

from experiments.public48.cases import DATA, load_cases
from experiments.public48.score import score_run
from src.utils.mesh_export import export_stl, shape_deflection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--indices", default="")
    parser.add_argument("--skip-score", action="store_true")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def republish(run_dir: Path, out_dir: Path, indices: set[int] | None) -> list[dict]:
    """Re-tessellate every edited candidate in ``run_dir`` into ``out_dir``."""

    source_stl_by_request = {
        case.request_id: (DATA / case.source_stl_rel).resolve()
        for case in load_cases()
    }
    out_cases = out_dir / "cases"
    out_cases.mkdir(parents=True, exist_ok=True)
    report: list[dict[str, Any]] = []
    for summary_path in sorted((run_dir / "cases").glob("*/case_summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        index = int(summary["index"])
        if indices is not None and index not in indices:
            continue
        case_dir = out_cases / summary_path.parent.name
        case_dir.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "index": index,
            "request_id": summary["request_id"],
            "selected_route": summary.get("selected_route"),
        }
        step_raw = summary.get("candidate_step")
        stl_raw = summary.get("candidate_stl")
        step_path = Path(step_raw).resolve() if isinstance(step_raw, str) else None
        stl_path = Path(stl_raw).resolve() if isinstance(stl_raw, str) else None
        reference_stl = source_stl_by_request.get(summary["request_id"])

        verbatim = (
            stl_path is not None
            and stl_path.is_file()
            and reference_stl is not None
            and reference_stl.is_file()
            and file_sha256(stl_path) == file_sha256(reference_stl)
        )
        if verbatim:
            record["action"] = "kept_benchmark_start_mesh"
            record["candidate_stl"] = str(stl_path)
        elif step_path is not None and step_path.is_file():
            shape = cq.importers.importStep(str(step_path))
            destination = case_dir / "candidate.stl"
            record["deflection_mm"] = shape_deflection(shape)
            export_stl(shape, destination)
            record["action"] = "reexported"
            record["candidate_stl"] = str(destination.resolve())
            record["mb_before"] = (
                round(stl_path.stat().st_size / 1e6, 3)
                if stl_path is not None and stl_path.is_file()
                else None
            )
            record["mb_after"] = round(destination.stat().st_size / 1e6, 3)
            summary["candidate_stl"] = str(destination.resolve())
        else:
            record["action"] = "no_candidate"
        (case_dir / "case_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        report.append(record)
        print(json.dumps(record), flush=True)

    run_summary_path = run_dir / "summary.json"
    if run_summary_path.is_file():
        shutil.copyfile(run_summary_path, out_dir / "summary.json")
    return report


def main() -> None:
    args = parse_args()
    indices = (
        {int(value) for value in args.indices.split(",")} if args.indices else None
    )
    out_dir = args.out_dir.resolve()
    report = republish(args.run_dir.resolve(), out_dir, indices)
    report_name = (
        f"republish_report_{args.indices.replace(',', '-')}.json"
        if args.indices
        else "republish_report.json"
    )
    (out_dir / report_name).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.skip_score:
        return
    selected = (
        [case for case in load_cases() if case.index in indices]
        if indices is not None
        else None
    )
    payload = score_run(out_dir, out_dir / "scores", cases=selected)
    print(
        json.dumps(
            {
                "n_produced": payload["n_produced"],
                "means": payload["means"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
