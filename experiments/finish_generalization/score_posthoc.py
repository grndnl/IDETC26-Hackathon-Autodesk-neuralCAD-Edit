#!/usr/bin/env python3
"""Score frozen Milestone 13 outcomes after held-back references are opened."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cadquery as cq
import numpy as np
import open3d as o3d

from experiments.camera_ablation.posthoc_verify_targets import gt_step_paths
from src.harnesses.neuralcad.trace import file_sha256
from src.utils.evals_diff import diff_f1, volumetric_f1
from src.utils.evals_feature_geometric import chamfer_similarity_norm

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(
    "experiments/finish_generalization/artifacts/"
    "milestone13_finish_generalization_v2/posthoc_scores"
)


@dataclass(frozen=True)
class Case:
    label: str
    request_id: str
    instruction: str
    source: str
    candidates: tuple[tuple[str, str, str], ...]


CASES = (
    Case(
        label="heatbreak-chamfer",
        request_id="B7A2N74ZJBF9MZHU_1770169445.8914912",
        instruction=(
            "Add chamfer to main/biggest cylindrical section of Heatbreak "
            "body/component. The chamfer should be same size as present on top "
            "of the part, but should be added to the lower edge of the cylinder. "
            "This should allow easier insertion of the part during assembly."
        ),
        source=(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770169581.2959814.step"
        ),
        candidates=(
            (
                "frozen_batch_b_candidate",
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v1/batch_b/runs/"
                "heatbreak-chamfer/candidate.step",
                "accepted source-only Batch B execution",
            ),
        ),
    ),
    Case(
        label="bracket-hole-chamfer",
        request_id="ZK22J6VYRKQ2RTFD_1758875163.609787",
        instruction="Add 0.2 mm chamfer to the hole edges to improve fitting.",
        source=("data/edit_192_external/breps/ZK22J6VYRKQ2RTFD_1758875194.249227.step"),
        candidates=(
            (
                "frozen_batch_b_candidate",
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v1/batch_b/runs/"
                "bracket-hole-chamfer/candidate.step",
                "accepted source-only Batch B execution",
            ),
        ),
    ),
    Case(
        label="coffee-opening",
        request_id="B7A2N74ZJBF9MZHU_1770174519.556716",
        instruction=(
            "Add rectangular openining to the lower back of the coffee machine, "
            "which might serve as draft location for plug and main ON/OFF switch. "
            "Opening should be 20cm x 10cm and 3cm deep rectangle with roundend "
            "corners (radius 1cm). Position should be more or less equally "
            "distanced from bottom and sides of the device."
        ),
        source=("data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174682.209837.step"),
        candidates=(
            (
                "rejected_wrong_side_attempt_1",
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_b/runs/coffee-opening/"
                "execution_attempt_01/candidate.step",
                "visual reviewer rejected underside cut",
            ),
            (
                "rejected_wrong_side_attempt_2",
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_b/runs/coffee-opening/"
                "execution_attempt_02/candidate.step",
                "visual reviewer rejected second underside cut",
            ),
        ),
    ),
    Case(
        label="wheel-slot-fillet",
        request_id="4S7JQK6ZQMAD25GL_1758863141.735564",
        instruction=(
            "Add a 2 millimetre fillet to the edges of the scrolling wheel slot "
            "to ensure a smooth surface."
        ),
        source=(
            "data/edit_192_external/breps/4S7JQK6ZQMAD25GL_1758863189.5437753.step"
        ),
        candidates=(
            (
                "posthoc_schema_salvage",
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/posthoc_diagnostics/"
                "wheel-slot-schema-salvage/candidate.step",
                "same frozen model response after redundant selector normalization",
            ),
        ),
    ),
    Case(
        label="fillet-to-chamfer",
        request_id="SUJ2G2UMJQR7PMBX_1759209917.917027",
        instruction=(
            "Hi , Please remove the fillet at the front center and add a 1 "
            "millimeter chamfer instead"
        ),
        source=(
            "data/edit_192_external/breps/SUJ2G2UMJQR7PMBX_1759209969.3178794.step"
        ),
        candidates=(),
    ),
    Case(
        label="all-edge-rounds",
        request_id="F332D3FXML85WLR2_1769424096.996583",
        instruction="Add rounds to all edges of the part. R=0,2mm",
        source=(
            "data/edit_192_external/breps/F332D3FXML85WLR2_1769424114.3880424.step"
        ),
        candidates=(
            (
                "posthoc_rejected_partial_28_of_36",
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/posthoc_diagnostics/"
                "all-edge-topology-complete/checkpoints/step_01.step",
                "diagnostic only; completeness gate rejected four remaining sharp edges",
            ),
        ),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def export_step(step_path: Path, stl_path: Path) -> None:
    imported = cq.importers.importStep(str(step_path))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(root).__name__}")
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(root, str(stl_path))


def metric_scores(gt: Path, prediction: Path, source: Path) -> dict[str, float]:
    database = SimpleNamespace(root_dir="/")
    o3d.utility.random.seed(42)
    np.random.seed(42)
    return {
        "normalized_chamfer_similarity": round(
            float(chamfer_similarity_norm(str(gt), str(prediction), database)), 6
        ),
        "volumetric_f1": round(
            float(volumetric_f1(str(gt), str(prediction), database)), 6
        ),
        "diff_f1": round(
            float(
                diff_f1(
                    str(gt),
                    str(prediction),
                    database,
                    start_rel=str(source),
                )
            ),
            6,
        ),
    }


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite post-hoc evidence: {output}")
    references = gt_step_paths([case.request_id for case in CASES])
    records: list[dict[str, Any]] = []
    for index, case in enumerate(CASES, start=1):
        print(f"[{index}/{len(CASES)}] {case.label}", flush=True)
        source_step = REPO_ROOT / case.source
        gt_step = references[case.request_id]
        mesh_dir = output / "meshes" / case.label
        source_stl = mesh_dir / "source.stl"
        gt_stl = mesh_dir / "human_reference.stl"
        export_step(source_step, source_stl)
        export_step(gt_step, gt_stl)
        scores = {"no_edit_source": metric_scores(gt_stl, source_stl, source_stl)}
        candidate_records = []
        for candidate_label, relative_path, interpretation in case.candidates:
            candidate_step = REPO_ROOT / relative_path
            candidate_stl = mesh_dir / f"{candidate_label}.stl"
            export_step(candidate_step, candidate_stl)
            scores[candidate_label] = metric_scores(
                gt_stl,
                candidate_stl,
                source_stl,
            )
            candidate_records.append(
                {
                    "label": candidate_label,
                    "interpretation": interpretation,
                    "step_path": str(candidate_step.relative_to(REPO_ROOT)),
                    "step_sha256": file_sha256(candidate_step),
                }
            )
        records.append(
            {
                "label": case.label,
                "request_id": case.request_id,
                "instruction": case.instruction,
                "source_step": str(source_step.relative_to(REPO_ROOT)),
                "source_step_sha256": file_sha256(source_step),
                "human_reference_step": str(gt_step.relative_to(REPO_ROOT)),
                "human_reference_step_sha256": file_sha256(gt_step),
                "ground_truth_mapping": (
                    "request.user -> edits(request,user).brep_end -> breps.step"
                ),
                "candidates": candidate_records,
                "scores": scores,
            }
        )
    write_json(
        output / "scores.json",
        {
            "experiment": "milestone13_finish_generalization_v2",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "ground_truth_access": "post-generation only",
            "metric_direction": {
                "normalized_chamfer_similarity": "higher is better",
                "volumetric_f1": "higher is better",
                "diff_f1": "higher is better; compares changed regions",
            },
            "cases": records,
        },
    )
    print(output / "scores.json", flush=True)


if __name__ == "__main__":
    main()
