#!/usr/bin/env python3
"""Open human references only after the loop candidates are frozen and score them."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.camera_ablation.posthoc_verify_targets import gt_step_paths
from experiments.typed_execution.score_posthoc import export_step_to_stl, metric_scores
from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = Path(
    "experiments/closed_loop/artifacts/run_v1/source_only_manifest.json"
)
POSTHOC_DIR = Path("experiments/closed_loop/artifacts/run_v1/posthoc")
ZERO_SCORE = {
    "normalized_chamfer_similarity": 0.0,
    "volumetric_f1": 0.0,
    "diff_f1": 0.0,
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def relative(path: Path) -> str:
    return str(path.absolute().relative_to(REPO_ROOT))


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if POSTHOC_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite post-hoc evidence: {POSTHOC_DIR}")

    source = read_json(SOURCE_MANIFEST)
    if not source["candidate_policy_frozen_before_posthoc"]:
        raise RuntimeError("Candidate policy was not frozen before reference access")
    request_ids = [record["request_id"] for record in source["tasks"]]
    references = gt_step_paths(request_ids)
    scored_tasks: list[dict[str, Any]] = []

    for record in source["tasks"]:
        label = record["label"]
        source_step = Path(record["source_step"])
        gt_step = references[record["request_id"]]
        mesh_dir = POSTHOC_DIR / "meshes" / label
        source_stl = mesh_dir / "source.stl"
        gt_stl = mesh_dir / "human_gt.stl"
        export_step_to_stl(source_step, source_stl)
        export_step_to_stl(gt_step, gt_stl)

        gt_task = EditTask(
            request_id=f"{record['request_id']}-human-gt-posthoc",
            instruction=record["instruction"],
            step_path=gt_step,
        )
        gt_packet = build_grounded_view_packet(
            gt_task,
            canonical_camera_set(),
            POSTHOC_DIR / "views" / label / "human_gt",
            marker_mode="none",
            width=1024,
            height=1024,
        )
        gt_packet_path = POSTHOC_DIR / "packets" / f"{label}-human-gt.json"
        write_json(gt_packet_path, gt_packet.model_dump(mode="json"))

        no_edit_scores = metric_scores(gt_stl, source_stl, source_stl)
        candidate_scores: dict[str, float] | None = None
        if record["candidate_step"] is not None:
            candidate_stl = mesh_dir / "candidate.stl"
            export_step_to_stl(Path(record["candidate_step"]), candidate_stl)
            candidate_scores = metric_scores(gt_stl, candidate_stl, source_stl)

        scored_tasks.append(
            {
                "label": label,
                "request_id": record["request_id"],
                "status": record["status"],
                "failure_stage": record["failure_stage"],
                "official_submission_eligible": record["official_submission_eligible"],
                "source_step": record["source_step"],
                "candidate_step": record["candidate_step"],
                "human_gt_step": relative(gt_step),
                "human_gt_step_sha256": file_sha256(gt_step),
                "human_gt_packet": relative(gt_packet_path),
                "scores": {
                    "no_edit_baseline": no_edit_scores,
                    "official_loop_output": (
                        candidate_scores
                        if record["official_submission_eligible"]
                        and candidate_scores is not None
                        else ZERO_SCORE
                    ),
                    "rejected_candidate_diagnostic": (
                        candidate_scores
                        if not record["official_submission_eligible"]
                        else None
                    ),
                },
            }
        )

    write_json(
        POSTHOC_DIR / "scores.json",
        {
            "experiment": "closed-loop-replay-v1-posthoc",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_manifest": str(SOURCE_MANIFEST),
            "source_manifest_sha256": file_sha256(SOURCE_MANIFEST),
            "ground_truth_exposed_during_candidate_generation": False,
            "failed_or_rejected_submission_policy": "score all three metrics as 0.0",
            "tasks": scored_tasks,
        },
    )
    print(POSTHOC_DIR / "scores.json")


if __name__ == "__main__":
    main()
