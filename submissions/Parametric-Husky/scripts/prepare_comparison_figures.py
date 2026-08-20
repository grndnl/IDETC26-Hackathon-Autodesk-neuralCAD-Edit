#!/usr/bin/env python3
"""Create slide-ready visual comparisons for the five benchmark smoke requests.

Each PNG shows the official author ground truth, an independent human edit, the
organizer's original GPT-5.2 baseline, and our submitted result in the
same isometric view.  Geometry paths for the first three columns are resolved
from the local benchmark database, rather than inferred from file names.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from solutions.harness_v2.renderer import render_step_views
from src.utils.db import DatabaseManager
from src.utils.process_config import load_config


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submissions" / "Parametric-Husky" / "presentation" / "assets" / "comparison_figures"
OURS_ROOT = ROOT / "submissions" / "Parametric-Husky" / "outputs" / "HuskyForge-48"
VIEW = "toprightiso"
RENDER_SIZE = 900

CASES = (
    ("01", "SUJ2G2UMJQR7PMBX_1759209987.785593", "Convert rounded gear edges to spur teeth"),
    ("02", "3YH2WFSRM22W7DKT_1769773335.525203", "Add retaining heads to long pins"),
    ("03", "B7A2N74ZJBF9MZHU_1770174133.012106", "Extend the front lever by 5 cm"),
    ("04", "F332D3FXML85WLR2_1769607142.566352", "Add a third rotor blade and adjust the hub"),
    ("05", "ZK22J6VYRKQ2RTFD_1758874422.1403751", "Add connecting hole and grip grooves"),
)

COLUMNS = (
    ("ground_truth", "Ground Truth", (65, 105, 225)),
    ("human_edit", "Human Edit", (115, 90, 185)),
    ("gpt52_baseline", "GPT-5.2 Baseline", (210, 114, 32)),
    ("ours", "Ours", (17, 140, 96)),
)


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _step_path(database: DatabaseManager, brep_id: str) -> Path:
    brep = database.breps.find_one({"_id": brep_id})
    if not brep:
        raise RuntimeError(f"Missing B-rep {brep_id}")
    step = brep.get("step")
    relative = step[0] if isinstance(step, list) else step
    if not relative:
        raise RuntimeError(f"B-rep {brep_id} has no STEP geometry")
    path = Path(database.root_dir) / relative
    if not path.is_file():
        raise RuntimeError(f"Missing STEP geometry: {path}")
    return path


def _resolve_case(database: DatabaseManager, request_id: str) -> dict[str, Path]:
    request = database.requests.find_one({"_id": request_id})
    if not request:
        raise RuntimeError(f"Missing request {request_id}")
    requester = request["user"]
    human_users = {user["_id"] for user in database.users.find() if user.get("is_human", True)}
    edits = list(database.edits.find({"request": request_id}))

    author = next(edit for edit in edits if edit.get("user") == requester)
    independent_humans = [
        edit for edit in edits
        if edit.get("user") in human_users and edit.get("user") != requester
    ]
    if not independent_humans:
        raise RuntimeError(f"No independent human edit for {request_id}")
    human = max(independent_humans, key=lambda edit: edit.get("end_time") or 0)
    baseline = next(edit for edit in edits if edit.get("user") == "gpt-5.2_cadquery-script")
    ours = OURS_ROOT / request_id / "model.step"
    if not ours.is_file():
        raise RuntimeError(f"Missing HuskyForge submission artifact: {ours}")

    return {
        "ground_truth": _step_path(database, author["brep_end"]),
        "human_edit": _step_path(database, human["brep_end"]),
        "gpt52_baseline": _step_path(database, baseline["brep_end"]),
        "ours": ours,
    }


def _render(case_dir: Path, paths: dict[str, Path]) -> dict[str, Path]:
    rendered: dict[str, Path] = {}
    for key, _, _ in COLUMNS:
        target = case_dir / "renders" / f"{key}.png"
        if not target.is_file():
            result = render_step_views(
                paths[key], target.parent, views=(VIEW,), role=key,
                image_size=RENDER_SIZE, label=False,
            )
            generated = result[VIEW]
            generated.rename(target)
        rendered[key] = target
    return rendered


def _make_figure(case_number: str, request_id: str, short_title: str, request_text: str, rendered: dict[str, Path]) -> Path:
    margin, gap = 42, 24
    title_h, label_h, footer_h = 146, 66, 28
    width = margin * 2 + RENDER_SIZE * len(COLUMNS) + gap * (len(COLUMNS) - 1)
    height = title_h + label_h + RENDER_SIZE + footer_h
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(36, bold=True)
    request_font = _font(23)
    label_font = _font(25, bold=True)
    small_font = _font(16)
    draw.text((margin, 22), f"Request {case_number}  |  {short_title}", font=title_font, fill=(18, 28, 45))
    draw.text((margin, 76), request_text, font=request_font, fill=(65, 72, 84))

    for index, (key, label, color) in enumerate(COLUMNS):
        left = margin + index * (RENDER_SIZE + gap)
        draw.rounded_rectangle((left, title_h, left + RENDER_SIZE, title_h + label_h - 10), radius=8, fill=color)
        text_box = draw.textbbox((0, 0), label, font=label_font)
        text_width = text_box[2] - text_box[0]
        draw.text((left + (RENDER_SIZE - text_width) / 2, title_h + 13), label, font=label_font, fill="white")
        with Image.open(rendered[key]) as source:
            image = source.convert("RGB")
        if image.size != (RENDER_SIZE, RENDER_SIZE):
            image.thumbnail((RENDER_SIZE, RENDER_SIZE), Image.Resampling.LANCZOS)
            panel = Image.new("RGB", (RENDER_SIZE, RENDER_SIZE), "white")
            panel.paste(image, ((RENDER_SIZE - image.width) // 2, (RENDER_SIZE - image.height) // 2))
            image = panel
        canvas.paste(image, (left, title_h + label_h))
        draw.rectangle((left, title_h + label_h, left + RENDER_SIZE - 1, title_h + label_h + RENDER_SIZE - 1), outline=(225, 229, 235), width=2)

    draw.text((margin, height - 24), f"Benchmark request ID: {request_id}  •  Common isometric view", font=small_font, fill=(108, 116, 128))
    result = OUT / f"{case_number}_{request_id}.png"
    canvas.save(result, quality=95)
    return result


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    database = DatabaseManager(load_config("src/config/edit_192_external.json"))
    manifest: list[dict[str, object]] = []
    for number, request_id, short_title in CASES:
        request = database.requests.find_one({"_id": request_id})
        assert request
        paths = _resolve_case(database, request_id)
        case_dir = OUT / f"{number}_{request_id}"
        rendered = _render(case_dir, paths)
        figure = _make_figure(number, request_id, short_title, request["text"], rendered)
        manifest.append({
            "figure": figure.name,
            "request_id": request_id,
            "request": request["text"],
            "geometry": {key: str(value.relative_to(ROOT)) for key, value in paths.items()},
        })
        print(figure)
    (OUT / "README.md").write_text(
        "# Slide-ready comparison figures\n\n"
        "Each PNG is a four-column comparison in a common top-right isometric view. "
        "`Ground Truth` is the request author's reference edit; `Human Edit` is the independent human baseline; "
        "the GPT-5.2 column is the organizer's original `gpt-5.2_cadquery-script` result; and `Ours` is the submitted HuskyForge-48 model.\n"
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
