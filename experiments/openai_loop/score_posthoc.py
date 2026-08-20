#!/usr/bin/env python3
"""Open human references only after the OpenAI-only candidate run is frozen."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.camera_ablation.posthoc_verify_targets import gt_step_paths
from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from experiments.coverage_pilot.score_posthoc import make_comparison_board
from experiments.openai_loop.common import REPO_ROOT, read_json, write_json
from experiments.typed_execution.score_posthoc import export_step_to_stl, metric_scores
from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256

RUN_DIR = Path("experiments/openai_loop/artifacts/terra_terra_v3")
SOURCE_MANIFEST = RUN_DIR / "manifest.json"
POSTHOC_DIR = RUN_DIR / "posthoc"


def relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        parts = resolved.parts
        try:
            data_index = parts.index("data")
        except ValueError:
            raise ValueError(
                f"Path is outside the experiment checkout: {path}"
            ) from None
        return str(Path(*parts[data_index:]))


def candidate_paths(trace_dir: Path) -> tuple[Path, Path]:
    steps = sorted(trace_dir.glob("execution_attempt_*/candidate.step"))
    meshes = sorted(trace_dir.glob("execution_attempt_*/candidate.stl"))
    if len(steps) != 1 or len(meshes) != 1:
        raise RuntimeError(
            f"Expected one accepted candidate under {trace_dir}, "
            f"found {len(steps)} STEP and {len(meshes)} STL files."
        )
    return steps[0], meshes[0]


def source_board_packet(packet: dict[str, Any]) -> dict[str, Any]:
    """Adapt plain review views to the older comparison-board input contract."""

    source = packet["source_views"]
    for view in source["views"]:
        view["grounded_path"] = view["plain_path"]
    return source


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if POSTHOC_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {POSTHOC_DIR}")

    source = read_json(SOURCE_MANIFEST)
    if source["ground_truth_opened"] or source["reference_edit_opened"]:
        raise RuntimeError("The generation manifest claims reference leakage")
    if any(task["status"] != "executed" for task in source["tasks"]):
        raise RuntimeError("Post-hoc scoring requires three frozen executed candidates")

    request_ids = [task["request_id"] for task in source["tasks"]]
    ground_truth = gt_step_paths(request_ids)
    scored: list[dict[str, Any]] = []
    for record in source["tasks"]:
        label = record["label"]
        request_id = record["request_id"]
        trace_dir = RUN_DIR / record["trace_dir"]
        candidate_step, candidate_stl = candidate_paths(trace_dir)
        source_step = Path(record["source_step"])
        gt_step = ground_truth[request_id]

        mesh_dir = POSTHOC_DIR / "meshes" / label
        source_stl = mesh_dir / "source.stl"
        gt_stl = mesh_dir / "human_gt.stl"
        export_step_to_stl(source_step, source_stl)
        export_step_to_stl(gt_step, gt_stl)
        scores = {
            "start_no_edit": metric_scores(gt_stl, source_stl, source_stl),
            "openai_harness": metric_scores(gt_stl, candidate_stl, source_stl),
        }

        gt_task = EditTask(
            request_id=f"{request_id}-human-gt-posthoc",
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
        gt_sheet = POSTHOC_DIR / "contact_sheets" / f"{label}-human-gt.png"
        make_contact_sheet(
            gt_packet,
            gt_sheet,
            grounded=False,
            task_label=f"{label} · human reference (post-hoc)",
        )

        packet = read_json(RUN_DIR / record["review_packet"])
        board = POSTHOC_DIR / "comparison_boards" / f"{label}.png"
        make_comparison_board(
            label=label,
            instruction=record["instruction"],
            source_packet=source_board_packet(packet),
            candidate_packet=packet["candidate_views"],
            gt_packet=gt_packet.model_dump(mode="json"),
            clarification_questions=[],
            destination=board,
        )
        scored.append(
            {
                "label": label,
                "request_id": request_id,
                "instruction": record["instruction"],
                "source_step": str(source_step),
                "candidate_step": relative(candidate_step),
                "candidate_step_sha256": file_sha256(candidate_step),
                "human_gt_step": relative(gt_step),
                "human_gt_step_sha256": file_sha256(gt_step),
                "scores": scores,
                "human_gt_packet": relative(gt_packet_path),
                "human_gt_contact_sheet": relative(gt_sheet),
                "comparison_board": relative(board),
            }
        )

    write_json(
        POSTHOC_DIR / "scores.json",
        {
            "experiment": "openai-only-broader-edit-loop-v1 post-hoc scoring",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_manifest": str(SOURCE_MANIFEST),
            "source_manifest_sha256": file_sha256(SOURCE_MANIFEST),
            "ground_truth_exposed_during_candidate_generation": False,
            "tasks": scored,
        },
    )
    print(POSTHOC_DIR / "scores.json")


if __name__ == "__main__":
    main()
