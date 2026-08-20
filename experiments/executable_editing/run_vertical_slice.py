#!/usr/bin/env python3
"""Execute two stored Batch C semantic recipes through the public harness."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFont, ImageOps

from experiments.camera_ablation.run_camera_ablation import make_contact_sheet
from experiments.intent_contract.run_batch_b import write_json
from src.harnesses.neuralcad import (
    EditTask,
    GroundedViewPacket,
    Harness,
    HarnessResult,
    HarnessStatus,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import CheckIssue, SceneSnapshot
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_C_DIR = REPO_ROOT / "experiments/intent_repair/artifacts/batch_c_v1"
OUTPUT_DIR = REPO_ROOT / "experiments/executable_editing/artifacts/run_v1"
TASK_LABELS = ("wheel-slot-fillet", "all-edge-rounds")


class StoredRecipePlanner:
    """Replay one immutable model response at the Planner seam."""

    name = "stored-batch-c-semantic-recipe"

    def __init__(self, response: dict[str, Any], response_path: Path) -> None:
        self._response = response
        self.metadata = PlannerMetadata(
            model="gpt-5.6-sol-stored-recipe",
            model_config_sha256=file_sha256(response_path),
        )

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> dict[str, Any]:
        if feedback:
            raise RuntimeError("The frozen stored recipe cannot be regenerated")
        return self._response


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path: str | Path) -> str:
    candidate = Path(path)
    if not candidate.is_absolute():
        return str(candidate)
    return str(candidate.relative_to(REPO_ROOT))


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(
        str(Path("/usr/share/fonts/truetype/dejavu") / name),
        size=size,
    )


def change_map(source: Image.Image, candidate: Image.Image) -> Image.Image:
    difference = ImageChops.difference(source, candidate).convert("L")
    difference = ImageEnhance.Contrast(difference).enhance(5.0)
    mask = difference.point(lambda value: 0 if value < 8 else min(255, value * 3))
    heat = Image.new("RGB", source.size, "#ff3b4e")
    background = (
        ImageOps.grayscale(source)
        .convert("RGB")
        .point(lambda value: int(242 + (value / 255) * 13))
    )
    return Image.composite(heat, background, mask)


def make_change_board(
    source: GroundedViewPacket,
    candidate: GroundedViewPacket,
    destination: Path,
    *,
    title: str,
) -> None:
    view_indices = (0, 1, 3)
    tile = 440
    label_height = 52
    margin = 34
    gap = 20
    title_height = 92
    columns = 3
    rows = len(view_indices)
    canvas = Image.new(
        "RGB",
        (
            margin * 2 + columns * tile + (columns - 1) * gap,
            title_height + rows * (tile + label_height + gap) + margin,
        ),
        "#f3f6f8",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 24), title, font=font(32, bold=True), fill="#172331")
    headers = ("SOURCE", "CANDIDATE", "PIXEL CHANGE MAP")
    for row, index in enumerate(view_indices):
        source_image = Image.open(source.views[index].plain_path).convert("RGB")
        candidate_image = Image.open(candidate.views[index].plain_path).convert("RGB")
        images = (
            source_image,
            candidate_image,
            change_map(source_image, candidate_image),
        )
        for column, (header, image) in enumerate(zip(headers, images, strict=True)):
            x = margin + column * (tile + gap)
            y = title_height + row * (tile + label_height + gap)
            fitted = ImageOps.contain(image, (tile, tile))
            panel = Image.new("RGB", (tile, tile), "white")
            panel.paste(
                fitted,
                ((tile - fitted.width) // 2, (tile - fitted.height) // 2),
            )
            canvas.paste(panel, (x, y))
            draw.rectangle((x, y, x + tile, y + tile), outline="#cad4dd", width=2)
            label = f"{header} · {source.views[index].camera.spec.name}"
            draw.text(
                (x + 8, y + tile + 12),
                label,
                font=font(18, bold=True),
                fill="#273746",
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def render_result(
    task: EditTask,
    result: HarnessResult,
    task_dir: Path,
) -> dict[str, Any]:
    if result.execution is None or result.plan is None:
        raise ValueError("Visible editing slice requires an execution candidate")
    source_packet = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        task_dir / "views/source",
        marker_mode="none",
        width=1024,
        height=1024,
    )
    source_sheet = task_dir / "contact_sheets/source.png"
    make_contact_sheet(
        source_packet,
        source_sheet,
        grounded=False,
        task_label=f"{task.request_id} · source",
    )

    candidate_task = EditTask(
        request_id=f"{task.request_id}-candidate",
        instruction=task.instruction,
        step_path=Path(result.execution.output_step_path),
    )
    candidate_packet = build_grounded_view_packet(
        candidate_task,
        canonical_camera_set(),
        task_dir / "views/candidate",
        marker_mode="none",
        width=1024,
        height=1024,
    )
    candidate_sheet = task_dir / "contact_sheets/candidate.png"
    make_contact_sheet(
        candidate_packet,
        candidate_sheet,
        grounded=False,
        task_label=f"{task.request_id} · {result.status.value} candidate",
    )

    step = result.execution.steps[0]
    marker_handles = (
        step.excluded_target_handles
        if step.excluded_target_handles
        else result.plan.steps[0].target_handles
    )
    target_sheet: Path | None = None
    target_packet_path: Path | None = None
    if 0 < len(marker_handles) <= 14:
        target_packet = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            task_dir / "views/targets",
            marker_mode="handles",
            candidate_handles=marker_handles,
            width=1024,
            height=1024,
        )
        target_sheet = task_dir / "contact_sheets/targets.png"
        make_contact_sheet(
            target_packet,
            target_sheet,
            grounded=True,
            task_label=(
                "excluded exact-radius edges"
                if step.excluded_target_handles
                else "compiled target edges"
            ),
        )
        target_packet_path = task_dir / "target_packet.json"
        write_json(target_packet_path, target_packet.model_dump(mode="json"))

    change_board = task_dir / "contact_sheets/source-candidate-change.png"
    make_change_board(
        source_packet,
        candidate_packet,
        change_board,
        title=f"{task.request_id} · exact source-to-candidate change",
    )
    write_json(task_dir / "source_packet.json", source_packet.model_dump(mode="json"))
    write_json(
        task_dir / "candidate_packet.json",
        candidate_packet.model_dump(mode="json"),
    )
    return {
        "source_contact_sheet": relative(source_sheet),
        "candidate_contact_sheet": relative(candidate_sheet),
        "target_contact_sheet": relative(target_sheet) if target_sheet else None,
        "target_packet": relative(target_packet_path) if target_packet_path else None,
        "change_board": relative(change_board),
    }


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {OUTPUT_DIR}")

    manifest = read_json(BATCH_C_DIR / "manifest.json")
    validation = read_json(BATCH_C_DIR / "final_validation.json")["rows"]
    records = []
    for label in TASK_LABELS:
        task_record = next(item for item in manifest["tasks"] if item["label"] == label)
        response_record = next(
            row
            for row in validation
            if row["request_id"] == task_record["request_id"]
            and row["condition"] == "routed_repair"
        )
        response_path = REPO_ROOT / response_record["selected_response_path"]
        response = read_json(response_path)
        prompt_record = next(
            item
            for item in manifest["items"]
            if item["request_id"] == task_record["request_id"]
            and item["condition"] == "routed_repair"
        )
        prompt = read_json(REPO_ROOT / prompt_record["prompt_path"])
        task = EditTask(
            request_id=task_record["request_id"],
            instruction=prompt["instruction"],
            step_path=REPO_ROOT / task_record["source_step"],
        )
        task_dir = OUTPUT_DIR / label
        result = Harness(
            planner=StoredRecipePlanner(response, response_path),
            max_attempts=1,
            execute=True,
        ).run(task, task_dir / "trace")
        if result.status not in {HarnessStatus.EXECUTED, HarnessStatus.PARTIAL}:
            raise RuntimeError(f"{label} did not produce a candidate: {result.error}")
        visuals = render_result(task, result, task_dir)
        assert result.plan is not None
        assert result.execution is not None
        execution_step = result.execution.steps[0]
        records.append(
            {
                "label": label,
                "request_id": task.request_id,
                "instruction": task.instruction,
                "source_step": relative(task.step_path),
                "stored_response": relative(response_path),
                "stored_response_sha256": file_sha256(response_path),
                "status": result.status.value,
                "complete": result.execution.complete,
                "compiled_target_count": len(result.plan.steps[0].target_handles),
                "applied_target_count": len(execution_step.applied_target_handles),
                "excluded_target_count": len(execution_step.excluded_target_handles),
                "excluded_target_handles": execution_step.excluded_target_handles,
                "requested_parameters": execution_step.requested_parameters,
                "applied_parameters": execution_step.applied_parameters,
                "unmet_requirements": execution_step.unmet_requirements,
                "source_solids": result.execution.source_solids,
                "output_solids": result.execution.output_solids,
                "volume_delta_mm3": result.execution.volume_delta_mm3,
                "candidate_step": relative(result.execution.output_step_path),
                "candidate_stl": relative(result.execution.output_stl_path),
                "result_path": relative(task_dir / "trace/result.json"),
                **visuals,
            }
        )

    write_json(
        OUTPUT_DIR / "manifest.json",
        {
            "experiment": "executable-editing-vertical-slice-v1",
            "created_utc": datetime.now(UTC).isoformat(),
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "model_calls_made": 0,
            "source_run": relative(BATCH_C_DIR),
            "tasks": records,
        },
    )
    print(OUTPUT_DIR / "manifest.json")


if __name__ == "__main__":
    main()
