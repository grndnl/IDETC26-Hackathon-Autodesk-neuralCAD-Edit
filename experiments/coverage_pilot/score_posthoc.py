#!/usr/bin/env python3
"""Score frozen coverage candidates and render post-hoc comparison boards."""

from __future__ import annotations

import json
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from experiments.camera_ablation.posthoc_verify_targets import gt_step_paths
from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from experiments.typed_execution.score_posthoc import (
    export_step_to_stl,
    font,
    metric_scores,
    panel,
)
from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = Path(
    "experiments/coverage_pilot/artifacts/run_v1/source_only_manifest.json"
)
POSTHOC_DIR = Path("experiments/coverage_pilot/artifacts/run_v1/posthoc")
VIEW_INDICES = (0, 3)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def relative(path: Path) -> str:
    return str(path.absolute().relative_to(REPO_ROOT))


def wrapped_lines(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False)


def make_comparison_board(
    *,
    label: str,
    instruction: str,
    source_packet: dict[str, Any],
    candidate_packet: dict[str, Any] | None,
    gt_packet: dict[str, Any],
    clarification_questions: list[str],
    destination: Path,
) -> None:
    tile = 600
    margin = 38
    gap = 24
    title_height = 175
    caption_height = 48
    width = margin * 2 + tile * 3 + gap * 2
    height = title_height + (tile + caption_height) * 2 + gap + margin
    canvas = Image.new("RGB", (width, height), "#eef2f7")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 22),
        label.replace("-", " ").title(),
        font=font(34, bold=True),
        fill="#0f172a",
    )
    for line_index, line in enumerate(wrapped_lines(instruction, 115)[:3]):
        draw.text(
            (margin, 72 + line_index * 27),
            line,
            font=font(18),
            fill="#475569",
        )

    columns: tuple[tuple[str, dict[str, Any], bool, str], ...] = (
        ("1 · Source + target", source_packet, True, "#7f1d1d"),
        (
            "2 · Typed candidate",
            candidate_packet or source_packet,
            False,
            "#155e75" if candidate_packet is not None else "#9a5a0a",
        ),
        ("3 · Human reference", gt_packet, False, "#3f6212"),
    )
    for column, (title, packet, grounded, color) in enumerate(columns):
        for row, view_index in enumerate(VIEW_INDICES):
            x = margin + column * (tile + gap)
            y = title_height + row * (tile + caption_height + gap)
            if column == 1 and candidate_packet is None:
                draw.rounded_rectangle(
                    (x, y, x + tile, y + tile),
                    radius=16,
                    fill="#fff5df",
                    outline="#d99a30",
                    width=3,
                )
                draw.rectangle((x, y, x + tile, y + 48), fill=color)
                draw.text(
                    (x + 14, y + 11),
                    "2 · Clarification required",
                    font=font(20, bold=True),
                    fill="white",
                )
                draw.text(
                    (x + 28, y + 82),
                    "No geometry generated",
                    font=font(30, bold=True),
                    fill="#78350f",
                )
                line_y = y + 145
                for number, question in enumerate(clarification_questions, start=1):
                    for line_index, line in enumerate(wrapped_lines(question, 49)):
                        prefix = f"{number}. " if line_index == 0 else "   "
                        draw.text(
                            (x + 32, line_y),
                            prefix + line,
                            font=font(20),
                            fill="#713f12",
                        )
                        line_y += 31
                    line_y += 18
                draw.text(
                    (x + 32, y + tile - 70),
                    "Abstention is the measured harness output.",
                    font=font(18, bold=True),
                    fill="#713f12",
                )
                continue

            view = packet["views"][view_index]
            path_key = "grounded_path" if grounded else "plain_path"
            image_path = Path(view[path_key])
            canvas.paste(panel(image_path, (tile, tile)), (x, y))
            draw.rectangle((x, y, x + tile, y + tile), outline="#94a3b8", width=2)
            draw.rectangle((x, y, x + tile, y + 48), fill=color)
            draw.text((x + 14, y + 11), title, font=font(20, bold=True), fill="white")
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
    if not source["candidate_policy_frozen_before_posthoc"]:
        raise RuntimeError("Candidate policy is not frozen")
    request_ids = [task["request_id"] for task in source["tasks"]]
    gt_paths = gt_step_paths(request_ids)
    scored_tasks: list[dict[str, Any]] = []

    for record in source["tasks"]:
        label = record["label"]
        request_id = record["request_id"]
        source_step = Path(record["source_step"])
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

        candidates = {"start_no_edit": source_stl}
        candidate_packet: dict[str, Any] | None = None
        if record["status"] == "executed":
            candidates["source_only_harness"] = Path(record["candidate_stl"])
            candidate_packet = json.loads(
                Path(record["candidate_packet"]).read_text(encoding="utf-8")
            )
        scores = {
            name: metric_scores(gt_stl, prediction, source_stl)
            for name, prediction in candidates.items()
        }

        source_packet = json.loads(
            Path(record["source_packet"]).read_text(encoding="utf-8")
        )
        board_path = POSTHOC_DIR / "comparison_boards" / f"{label}.png"
        make_comparison_board(
            label=label,
            instruction=record["instruction"],
            source_packet=source_packet,
            candidate_packet=candidate_packet,
            gt_packet=gt_packet.model_dump(mode="json"),
            clarification_questions=record["clarification_questions"],
            destination=board_path,
        )
        scored_tasks.append(
            {
                "request_id": request_id,
                "label": label,
                "instruction": record["instruction"],
                "status": record["status"],
                "source_step": record["source_step"],
                "human_gt_step": relative(gt_step),
                "human_gt_step_sha256": file_sha256(gt_step),
                "candidate_step": record.get("candidate_step"),
                "candidate_step_sha256": record.get("candidate_step_sha256"),
                "scores": scores,
                "clarification_questions": record["clarification_questions"],
                "unresolved_parameters": record["unresolved_parameters"],
                "human_gt_contact_sheet": relative(gt_sheet),
                "comparison_board": relative(board_path),
            }
        )

    score_path = POSTHOC_DIR / "scores.json"
    write_json(
        score_path,
        {
            "experiment": "typed execution coverage pilot v1 post-hoc scoring",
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
