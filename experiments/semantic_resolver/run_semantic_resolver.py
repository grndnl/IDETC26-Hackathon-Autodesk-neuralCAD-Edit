#!/usr/bin/env python3
"""Generate source-only geometric shortlists and sparse visual packets."""

from __future__ import annotations

import json
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from src.harnesses.neuralcad import (
    EditTask,
    GroundedViewPacket,
    TargetResolution,
    build_grounded_view_packet,
    canonical_camera_set,
    resolve_target_candidates,
)
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = Path("experiments/camera_ablation/artifacts/run_v4/manifest.json")
DEFAULT_OUTPUT = Path("experiments/semantic_resolver/artifacts/run_v1")
TASK_LABELS = {"bearing-pin", "blade-fillet"}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size=size)


def fit_panel(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return ImageOps.pad(
        image,
        size,
        method=Image.Resampling.LANCZOS,
        color="white",
    )


def wrapped_lines(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False)


def make_comparison_board(
    *,
    label: str,
    instruction: str,
    dense_path: Path,
    packet: GroundedViewPacket,
    resolution: TargetResolution,
    destination: Path,
) -> None:
    sparse_path_raw = packet.views[0].grounded_path
    if sparse_path_raw is None:
        raise ValueError("Sparse comparison requires grounded images")
    sparse_path = Path(sparse_path_raw)
    canvas = Image.new("RGB", (1800, 1210), "#f4f7fb")
    draw = ImageDraw.Draw(canvas)
    title_font = font(36, bold=True)
    subtitle_font = font(21)
    panel_font = font(25, bold=True)
    body_font = font(18)
    small_font = font(15)

    draw.text(
        (42, 30),
        label.replace("-", " ").title(),
        font=title_font,
        fill="#14213d",
    )
    instruction_lines = wrapped_lines(instruction, 112)
    for index, line in enumerate(instruction_lines[:2]):
        draw.text(
            (42, 80 + index * 28),
            line,
            font=subtitle_font,
            fill="#526079",
        )

    panel_y = 145
    panel_size = (820, 690)
    dense = fit_panel(dense_path, panel_size)
    sparse = fit_panel(sparse_path, panel_size)
    canvas.paste(dense, (42, panel_y))
    canvas.paste(sparse, (938, panel_y))
    draw.rectangle((42, panel_y, 862, panel_y + 690), outline="#bac5d3", width=2)
    draw.rectangle((938, panel_y, 1758, panel_y + 690), outline="#bac5d3", width=2)
    draw.rectangle((42, panel_y, 862, panel_y + 50), fill="#742a2a")
    draw.rectangle((938, panel_y, 1758, panel_y + 50), fill="#155e75")
    draw.text(
        (62, panel_y + 10),
        "Before: 14 mixed handles",
        font=panel_font,
        fill="white",
    )
    draw.text(
        (958, panel_y + 10),
        "After: 3 geometry-filtered candidates",
        font=panel_font,
        fill="white",
    )

    marker_by_handle = {item.handle: item for item in packet.candidates}
    card_y = 870
    card_width = 548
    for index, candidate in enumerate(resolution.candidates):
        marker = marker_by_handle[candidate.handle]
        x = 42 + index * (card_width + 36)
        draw.rounded_rectangle(
            (x, card_y, x + card_width, 1172),
            radius=14,
            fill="white",
            outline="#c5d0dd",
            width=2,
        )
        draw.rounded_rectangle(
            (x + 18, card_y + 18, x + 88, card_y + 58),
            radius=8,
            fill="#155e75",
        )
        draw.text(
            (x + 28, card_y + 24),
            marker.marker_id,
            font=body_font,
            fill="white",
        )
        draw.text(
            (x + 105, card_y + 20),
            f"rank {candidate.rank} · score {candidate.score:.2f}",
            font=body_font,
            fill="#14213d",
        )
        draw.text(
            (x + 18, card_y + 76),
            candidate.measurement,
            font=body_font,
            fill="#14213d",
        )
        draw.text(
            (x + 18, card_y + 110),
            candidate.handle,
            font=small_font,
            fill="#526079",
        )
        evidence = " ".join(candidate.evidence[:2])
        for line_index, line in enumerate(wrapped_lines(evidence, 54)[:5]):
            draw.text(
                (x + 18, card_y + 150 + line_index * 25),
                line,
                font=small_font,
                fill="#334155",
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if DEFAULT_OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {DEFAULT_OUTPUT}")

    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    selected_tasks = [task for task in source["tasks"] if task["label"] in TASK_LABELS]
    if {task["label"] for task in selected_tasks} != TASK_LABELS:
        raise ValueError("Frozen source manifest is missing a resolver task")

    output_tasks = []
    for source_task in sorted(selected_tasks, key=lambda item: item["label"]):
        label = source_task["label"]
        task = EditTask(
            request_id=source_task["request_id"],
            instruction=source_task["instruction"],
            step_path=Path(source_task["source_step"]),
        )
        resolution = resolve_target_candidates(task, limit=3)
        resolution_path = DEFAULT_OUTPUT / "resolutions" / f"{label}.json"
        write_json(resolution_path, resolution.model_dump(mode="json"))

        packet = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            DEFAULT_OUTPUT / "views" / label / "canonical",
            marker_mode="handles",
            candidate_handles=[item.handle for item in resolution.candidates],
            width=1024,
            height=1024,
        )
        packet_path = DEFAULT_OUTPUT / "packets" / f"{label}.json"
        write_json(packet_path, packet.model_dump(mode="json"))

        sheet_path = DEFAULT_OUTPUT / "contact_sheets" / f"{label}.png"
        make_contact_sheet(
            packet,
            sheet_path,
            grounded=True,
            task_label=f"{label} · sparse semantic resolver",
        )
        dense_path = (
            Path("experiments/camera_ablation/artifacts/run_v4/views")
            / label
            / "canonical/00_toprightiso_handles.png"
        )
        board_path = DEFAULT_OUTPUT / "comparison_boards" / f"{label}.png"
        make_comparison_board(
            label=label,
            instruction=task.instruction,
            dense_path=dense_path,
            packet=packet,
            resolution=resolution,
            destination=board_path,
        )

        dense_condition = next(
            condition
            for condition in source_task["conditions"]
            if condition["condition_id"] == "canonical_handles"
        )
        output_tasks.append(
            {
                "request_id": task.request_id,
                "label": label,
                "instruction": task.instruction,
                "source_step": str(task.step_path),
                "source_sha256": resolution.source_sha256,
                "dense_candidate_count": len(dense_condition["candidate_registry"]),
                "sparse_candidate_count": len(resolution.candidates),
                "resolution_path": str(resolution_path),
                "resolution_sha256": file_sha256(resolution_path),
                "packet_path": str(packet_path),
                "packet_sha256": file_sha256(packet_path),
                "dense_isometric_path": str(dense_path),
                "sparse_contact_sheet_path": str(sheet_path),
                "comparison_board_path": str(board_path),
            }
        )

    manifest_path = DEFAULT_OUTPUT / "manifest.json"
    write_json(
        manifest_path,
        {
            "experiment": "semantic geometric candidate resolver v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_manifest": str(SOURCE_MANIFEST),
            "source_manifest_sha256": file_sha256(SOURCE_MANIFEST),
            "oracle_read_during_resolution": False,
            "human_edit_read_during_resolution": False,
            "claim_scope": "candidate recall and visual simplification only",
            "tasks": output_tasks,
        },
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
