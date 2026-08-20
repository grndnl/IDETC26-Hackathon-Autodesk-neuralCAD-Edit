#!/usr/bin/env python3
"""Score frozen candidates and build explicitly post-hoc diagnostic controls."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cadquery as cq
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont, ImageOps

from experiments.camera_ablation.posthoc_verify_targets import gt_step_paths
from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from src.harnesses.neuralcad import (
    EditPlan,
    EditTask,
    Harness,
    HarnessStatus,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import CheckIssue, SceneSnapshot
from src.harnesses.neuralcad.trace import file_sha256
from src.utils.evals_diff import diff_f1, volumetric_f1
from src.utils.evals_feature_geometric import chamfer_similarity_norm

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = Path(
    "experiments/typed_execution/artifacts/run_v1/source_only_manifest.json"
)
POSTHOC_DIR = Path("experiments/typed_execution/artifacts/run_v1/posthoc")
ORACLE_PIN_PARAMETERS = {"pin_radius_mm": 2.9, "length_mm": 32.0}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def export_step_to_stl(step_path: Path, stl_path: Path) -> None:
    imported = cq.importers.importStep(str(step_path))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(root).__name__}")
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(root, str(stl_path))


class OraclePinPlanner:
    """Post-hoc ceiling control using dimensions measured from the human edit."""

    name = "posthoc-oracle-pin-control"
    metadata = PlannerMetadata(model="posthoc-oracle-parameter-control-v1")

    def __init__(self, target_handles: list[str]) -> None:
        self._target_handles = target_handles

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> EditPlan:
        if feedback:
            raise RuntimeError("Oracle control does not retry plans")
        return EditPlan.model_validate(
            {
                "source_sha256": snapshot.source_sha256,
                "summary": "Post-hoc executor ceiling using human pin dimensions.",
                "steps": [
                    {
                        "step_id": "oracle-bearing-pin",
                        "operation": "add_coaxial_pin",
                        "target_handles": self._target_handles,
                        "parameters": ORACLE_PIN_PARAMETERS,
                        "note": "Dimensions are ground-truth-derived and non-deployable.",
                    }
                ],
                "invariants": [
                    "Use the same typed executor and resolved bore targets."
                ],
                "success_criteria": ["Measure the executor's geometric ceiling only."],
            }
        )


def metric_scores(gt: Path, prediction: Path, start: Path) -> dict[str, float]:
    root = SimpleNamespace(root_dir="/")
    o3d.utility.random.seed(42)
    np.random.seed(42)
    chamfer = chamfer_similarity_norm(
        str(gt.resolve()), str(prediction.resolve()), root
    )
    volume = volumetric_f1(str(gt.resolve()), str(prediction.resolve()), root)
    edit_diff = diff_f1(
        str(gt.resolve()),
        str(prediction.resolve()),
        root,
        start_rel=str(start.resolve()),
    )
    return {
        "normalized_chamfer_similarity": round(float(chamfer), 6),
        "volumetric_f1": round(float(volume), 6),
        "diff_f1": round(float(edit_diff), 6),
    }


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size=size)


def panel(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return ImageOps.pad(image, size, method=Image.Resampling.LANCZOS, color="white")


def make_visual_board(
    *,
    label: str,
    instruction: str,
    source_packet: dict[str, Any],
    candidate_packet: dict[str, Any],
    gt_packet: dict[str, Any],
    destination: Path,
) -> None:
    view_indices = (0, 1)
    columns = (
        ("1 · Source + resolved target", source_packet, True, "#7f1d1d"),
        ("2 · Harness candidate", candidate_packet, False, "#155e75"),
        ("3 · Human reference", gt_packet, False, "#3f6212"),
    )
    tile = 610
    margin = 34
    gap = 22
    title_height = 138
    caption_height = 52
    width = margin * 2 + tile * 3 + gap * 2
    height = title_height + (tile + caption_height) * 2 + gap + margin
    canvas = Image.new("RGB", (width, height), "#eef2f7")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 24),
        label.replace("-", " ").title(),
        font=font(34, bold=True),
        fill="#0f172a",
    )
    draw.text((margin, 74), instruction, font=font(18), fill="#475569")

    for column, (title, packet, grounded, color) in enumerate(columns):
        for row, view_index in enumerate(view_indices):
            view = packet["views"][view_index]
            path_key = "grounded_path" if grounded else "plain_path"
            image_path = Path(view[path_key])
            x = margin + column * (tile + gap)
            y = title_height + row * (tile + caption_height + gap)
            canvas.paste(panel(image_path, (tile, tile)), (x, y))
            draw.rectangle((x, y, x + tile, y + tile), outline="#94a3b8", width=2)
            draw.rectangle((x, y, x + tile, y + 44), fill=color)
            draw.text((x + 14, y + 10), title, font=font(20, bold=True), fill="white")
            camera_name = view["camera"]["spec"]["name"]
            draw.text(
                (x + 12, y + tile + 12),
                f"View: {camera_name}",
                font=font(17, bold=True),
                fill="#334155",
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if POSTHOC_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {POSTHOC_DIR}")

    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    gt_paths = gt_step_paths([task["request_id"] for task in source["tasks"]])
    scored_tasks = []
    for record in source["tasks"]:
        label = record["label"]
        request_id = record["request_id"]
        source_step = Path(record["source_step"])
        candidate_step = Path(record["candidate_step"])
        gt_step = gt_paths[request_id]
        mesh_dir = POSTHOC_DIR / "meshes" / label
        source_stl = mesh_dir / "source.stl"
        gt_stl = mesh_dir / "human_gt.stl"
        export_step_to_stl(source_step, source_stl)
        export_step_to_stl(gt_step, gt_stl)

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

        candidates = {
            "start_no_edit": source_stl,
            "source_only_harness": Path(record["candidate_stl"]),
        }
        oracle_record = None
        if label == "bearing-pin":
            plan = json.loads(
                (Path(record["trace_dir"]) / "attempt_01_plan.json").read_text(
                    encoding="utf-8"
                )
            )
            handles = plan["steps"][0]["target_handles"]
            task = EditTask(
                request_id=request_id,
                instruction=record["instruction"],
                step_path=source_step,
            )
            oracle_result = Harness(
                planner=OraclePinPlanner(handles),
                max_attempts=1,
                execute=True,
            ).run(task, POSTHOC_DIR / "oracle_control" / label)
            if (
                oracle_result.status != HarnessStatus.EXECUTED
                or oracle_result.execution is None
            ):
                raise RuntimeError(
                    f"Bearing oracle control failed: {oracle_result.error}"
                )
            candidates["posthoc_oracle_parameter_control"] = Path(
                oracle_result.execution.output_stl_path
            )
            oracle_record = {
                "ground_truth_derived": True,
                "deployable": False,
                "parameters": ORACLE_PIN_PARAMETERS,
                "result_path": str(
                    POSTHOC_DIR / "oracle_control" / label / "result.json"
                ),
            }

        scores = {
            name: metric_scores(gt_stl, prediction, source_stl)
            for name, prediction in candidates.items()
        }
        source_packet = json.loads(
            Path(record["source_packet"]).read_text(encoding="utf-8")
        )
        candidate_packet = json.loads(
            Path(record["candidate_packet"]).read_text(encoding="utf-8")
        )
        board_path = POSTHOC_DIR / "comparison_boards" / f"{label}.png"
        make_visual_board(
            label=label,
            instruction=record["instruction"],
            source_packet=source_packet,
            candidate_packet=candidate_packet,
            gt_packet=gt_packet.model_dump(mode="json"),
            destination=board_path,
        )
        scored_tasks.append(
            {
                "request_id": request_id,
                "label": label,
                "instruction": record["instruction"],
                "source_step": str(source_step),
                "human_gt_step": str(gt_step),
                "candidate_step": str(candidate_step),
                "candidate_step_sha256": file_sha256(candidate_step),
                "scores": scores,
                "oracle_control": oracle_record,
                "human_gt_contact_sheet": str(gt_sheet),
                "comparison_board": str(board_path),
            }
        )

    score_path = POSTHOC_DIR / "scores.json"
    write_json(
        score_path,
        {
            "experiment": "known-target typed execution v1 post-hoc scoring",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_manifest": str(SOURCE_MANIFEST),
            "source_manifest_sha256": file_sha256(SOURCE_MANIFEST),
            "ground_truth_exposed_during_candidate_generation": False,
            "metrics": {
                "normalized_chamfer_similarity": "higher is better",
                "volumetric_f1": "higher is better",
                "diff_f1": "higher is better; compares changed regions",
            },
            "tasks": scored_tasks,
        },
    )
    print(score_path)


if __name__ == "__main__":
    main()
