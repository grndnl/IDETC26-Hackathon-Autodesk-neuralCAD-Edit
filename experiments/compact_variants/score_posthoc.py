#!/usr/bin/env python3
"""Score frozen compact-harness candidates after opening human references."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.camera_ablation.posthoc_verify_targets import gt_step_paths
from experiments.compact_variants.common import (
    REPO_ROOT,
    read_json,
    relative,
    write_json,
)
from experiments.typed_execution.score_posthoc import export_step_to_stl, metric_scores
from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256

SOURCE_MANIFEST = Path(
    "experiments/compact_variants/artifacts/live_terra_v1/manifest.json"
)
POSTHOC_DIR = Path("experiments/compact_variants/artifacts/live_terra_v1/posthoc")


def _render_packet(
    *,
    request_id: str,
    instruction: str,
    step_path: Path,
    output_dir: Path,
) -> Path:
    packet = build_grounded_view_packet(
        EditTask(
            request_id=request_id,
            instruction=instruction,
            step_path=step_path,
        ),
        canonical_camera_set(),
        output_dir / "views",
        marker_mode="none",
        width=1024,
        height=1024,
    )
    packet_path = output_dir / "packet.json"
    write_json(packet_path, packet.model_dump(mode="json"))
    return packet_path


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if POSTHOC_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite post-hoc evidence: {POSTHOC_DIR}")

    source = read_json(SOURCE_MANIFEST)
    if not source["candidate_policy_frozen_before_posthoc"]:
        raise RuntimeError("Candidate policy was not frozen before reference access")
    if source["ground_truth_opened"] or source["reference_edit_opened"]:
        raise RuntimeError("Candidate generation manifest is not source-only")

    request_ids = [record["request_id"] for record in source["tasks"]]
    references = gt_step_paths(request_ids)
    scored_tasks: list[dict[str, Any]] = []
    for record in source["tasks"]:
        label = record["label"]
        print(f"Scoring {label} after candidate freeze", flush=True)
        source_step = Path(record["source_step"])
        gt_step = references[record["request_id"]]
        mesh_dir = POSTHOC_DIR / "meshes" / label
        source_stl = mesh_dir / "source.stl"
        gt_stl = mesh_dir / "human_gt.stl"
        export_step_to_stl(source_step, source_stl)
        export_step_to_stl(gt_step, gt_stl)

        gt_packet = _render_packet(
            request_id=f"{record['request_id']}-human-gt-posthoc",
            instruction=record["instruction"],
            step_path=gt_step,
            output_dir=POSTHOC_DIR / "rendered" / label / "human_gt",
        )
        no_edit = metric_scores(gt_stl, source_stl, source_stl)
        variants = []
        for candidate in record["candidate_variants"]:
            variant_id = candidate["variant_id"]
            candidate_step_value = candidate["candidate_step"]
            if candidate_step_value is None:
                variants.append(
                    {
                        **candidate,
                        "scores": None,
                        "candidate_packet": None,
                    }
                )
                continue
            candidate_step = Path(candidate_step_value)
            safe_id = variant_id.replace("/", "_")
            candidate_stl = mesh_dir / f"{safe_id}.stl"
            export_step_to_stl(candidate_step, candidate_stl)
            packet_path = _render_packet(
                request_id=(f"{record['request_id']}-{safe_id}-candidate-posthoc"),
                instruction=record["instruction"],
                step_path=candidate_step,
                output_dir=POSTHOC_DIR / "rendered" / label / safe_id,
            )
            variants.append(
                {
                    "variant_id": variant_id,
                    "selected_by_source_router": candidate["selected_by_source_router"],
                    "loop_status": candidate["status"],
                    "candidate_step": candidate_step_value,
                    "candidate_step_sha256": file_sha256(candidate_step),
                    "candidate_packet": relative(packet_path),
                    "scores": metric_scores(gt_stl, candidate_stl, source_stl),
                }
            )
            print(f"  scored {variant_id}", flush=True)

        scored_tasks.append(
            {
                "label": label,
                "request_id": record["request_id"],
                "instruction": record["instruction"],
                "source_step": record["source_step"],
                "source_packet": record["planner_packet"],
                "human_gt_step": relative(gt_step),
                "human_gt_step_sha256": file_sha256(gt_step),
                "human_gt_packet": relative(gt_packet),
                "no_edit_baseline": no_edit,
                "selected_variant_id": record["selected_variant_id"],
                "candidate_variants": variants,
            }
        )

    write_json(
        POSTHOC_DIR / "scores.json",
        {
            "experiment": "compact-multimodal-bounded-variants-v1-posthoc",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_manifest": relative(SOURCE_MANIFEST),
            "source_manifest_sha256": file_sha256(SOURCE_MANIFEST),
            "ground_truth_exposed_during_candidate_generation": False,
            "metric_direction": {
                "normalized_chamfer_similarity": "higher is better",
                "volumetric_f1": "higher is better",
                "diff_f1": "higher is better",
            },
            "tasks": scored_tasks,
        },
    )
    print(POSTHOC_DIR / "scores.json", flush=True)


if __name__ == "__main__":
    main()
