"""Autodesk AIS renderer entry point used behind a captured subprocess."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from src.cad_workbench.shape_backend import load_step
from src.utils.cadquery_rendering import render_scene_to_png, render_to_png


VIEW_DIRECTIONS = {
    "toprightiso": (1.0, -1.0, 1.0),
    "front": (0.0, 0.0, 1.0),
    "back": (0.0, 0.0, -1.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "top": (0.0, 1.0, 0.0),
    "bottom": (0.0, -1.0, 0.0),
}


def _entity(shape, descriptor: dict[str, object]):
    entities = {
        "body": shape.Solids,
        "face": shape.Faces,
        "edge": shape.Edges,
    }
    kind = str(descriptor["entity_kind"])
    try:
        return entities[kind]()[int(descriptor["entity_index"])]
    except (KeyError, IndexError, ValueError) as error:
        raise ValueError(f"invalid sparse render entity: {descriptor}") from error


def _highlight_entities(shape, request: dict[str, object]) -> list[object]:
    descriptors = list(request.get("highlights", []))
    descriptors.extend(dict(request.get("marks", {})).values())
    seen: set[tuple[str, int]] = set()
    entities: list[object] = []
    for descriptor in descriptors:
        key = (str(descriptor["entity_kind"]), int(descriptor["entity_index"]))
        if key in seen:
            continue
        seen.add(key)
        entities.append(_entity(shape, descriptor))
    return entities


def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    magnitude = math.sqrt(sum(value * value for value in vector))
    return tuple(value / magnitude for value in vector)


def _cross(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _overlay_mark_labels(shape, request: dict[str, object]) -> None:
    marks = dict(request.get("marks", {}))
    if not marks:
        return
    camera = request["camera"]
    direction = _unit(tuple(float(value) for value in camera["direction"]))
    requested_up = _unit(tuple(float(value) for value in camera["up"]))
    right = _unit(_cross(direction, requested_up))
    up = _unit(_cross(right, direction))
    target = tuple(float(value) for value in camera["target"])
    scale = float(camera["scale"])
    width, height = int(camera["width"]), int(camera["height"])
    aspect = width / height
    output_path = Path(request["output_path"])
    with Image.open(output_path).convert("RGB") as image:
        draw = ImageDraw.Draw(image)
        for label, descriptor in marks.items():
            center = _entity(shape, descriptor).Center()
            relative = (
                center.x - target[0],
                center.y - target[1],
                center.z - target[2],
            )
            normalized_x = 0.5 + sum(
                relative[index] * right[index] for index in range(3)
            ) / (2.0 * scale * aspect)
            normalized_y = 0.5 - sum(
                relative[index] * up[index] for index in range(3)
            ) / (2.0 * scale)
            pixel_x = round(normalized_x * (width - 1))
            pixel_y = round(normalized_y * (height - 1))
            draw.ellipse(
                (pixel_x - 6, pixel_y - 6, pixel_x + 6, pixel_y + 6),
                fill=(230, 25, 25),
                outline=(255, 255, 255),
                width=1,
            )
            draw.text((pixel_x + 8, pixel_y - 8), str(label), fill=(230, 25, 25))
        image.save(output_path)


def _render_explicit_scene(shape, request: dict[str, object]) -> None:
    camera = request.get("camera")
    output_path = request.get("output_path")
    if not isinstance(camera, dict) or not isinstance(output_path, str):
        raise ValueError("explicit render scene requires camera and output_path")
    render_scene_to_png(
        shape,
        output_path,
        width=int(camera["width"]),
        height=int(camera["height"]),
        camera=camera,
        highlight_shapes=_highlight_entities(shape, request),
    )
    _overlay_mark_labels(shape, request)


def run(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    shape = load_step(Path(request["step_path"])).val()
    if "scenes" in request:
        scenes = request["scenes"]
        if not isinstance(scenes, list) or not scenes:
            raise ValueError("explicit render batch requires at least one scene")
        names: set[str] = set()
        for scene in scenes:
            if not isinstance(scene, dict):
                raise ValueError("explicit render scene must be an object")
            name = scene.get("name")
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("explicit render scene names must be unique text")
            names.add(name)
            _render_explicit_scene(shape, scene)
        return 0
    if "camera" in request:
        _render_explicit_scene(shape, request)
        return 0
    width, height = request["size"]
    output_dir = Path(request["output_dir"])
    for view_name in request["views"]:
        render_to_png(
            shape,
            output_dir / f"tmp_{view_name}.png",
            proj=VIEW_DIRECTIONS[view_name],
            width=int(width),
            height=int(height),
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        return 2
    return run(Path(arguments[0]).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
