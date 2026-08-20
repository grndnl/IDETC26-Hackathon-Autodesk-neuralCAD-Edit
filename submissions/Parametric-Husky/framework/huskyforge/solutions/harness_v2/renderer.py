from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import cadquery as cq

from .observer import load_shape


# Direction labels plus rotations from VTK's fitted +Z default camera.  We do
# not provide an absolute camera position: CadQuery then calls ResetCamera(),
# which prevents the clipped/over-zoomed renders produced by an arbitrary
# position combined with parallel projection.
CAMERAS: dict[str, tuple[tuple[float, float, float], tuple[float, float]]] = {
    "toprightiso": ((1.0, -1.0, 1.0), (-35.264, 45.0)),
    "front": ((0.0, 0.0, 1.0), (0.0, 0.0)),
    "back": ((0.0, 0.0, -1.0), (0.0, 180.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, -90.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 90.0)),
    "top": ((0.0, 1.0, 0.0), (-90.0, 0.0)),
    "bottom": ((0.0, -1.0, 0.0), (90.0, 0.0)),
}

FINAL_VIEW_NAMES = tuple(CAMERAS)
DEFAULT_STARTER_VIEWS = ("toprightiso", "front", "top")


def _label_image(path: Path, *, view_name: str, camera: tuple[float, float, float], units: str, role: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(path) as source:
        image = source.convert("RGB")
    header_height = max(42, image.height // 16)
    canvas = Image.new("RGB", (image.width, image.height + header_height), "white")
    canvas.paste(image, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    label = f"{role.upper()} | {view_name} | camera={camera} | units={units}"
    draw.rectangle((0, 0, image.width, header_height), fill=(245, 247, 250))
    draw.text((10, max(4, header_height // 3)), label, fill=(20, 25, 35), font=font)
    canvas.save(path)


def render_step_views(
    step_path: str | Path,
    output_dir: str | Path,
    *,
    views: Iterable[str] = DEFAULT_STARTER_VIEWS,
    role: str,
    units: str = "mm",
    image_size: int = 640,
    annotations: Iterable[dict[str, Any]] = (),
    trihedron: bool = False,
    label: bool = True,
) -> dict[str, Path]:
    """Render reproducible labeled views using CadQuery's VTK backend."""

    from cadquery.vis import show

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    shape = load_shape(step_path)
    rendered: dict[str, Path] = {}
    annotation_records = list(annotations)

    for view_name in views:
        if view_name not in CAMERAS:
            raise ValueError(f"Unknown camera view: {view_name}")
        direction, (elevation, azimuth) = CAMERAS[view_name]
        target = output / f"{role}_{view_name}.png"
        actors = []
        if annotation_records:
            from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

            for annotation in annotation_records:
                label = annotation.get("label")
                position = annotation.get("position_mm")
                if not isinstance(label, str) or not label:
                    raise ValueError("Render annotation label must be non-empty")
                if not isinstance(position, list) or len(position) != 3:
                    raise ValueError("Render annotation position_mm must be a 3-vector")
                actor = vtkBillboardTextActor3D()
                actor.SetInput(label)
                actor.SetPosition(*(float(value) for value in position))
                text_property = actor.GetTextProperty()
                text_property.SetColor(0.72, 0.0, 0.55)
                text_property.SetFontSize(max(14, image_size // 32))
                text_property.SetBold(True)
                text_property.SetBackgroundColor(1.0, 1.0, 0.82)
                text_property.SetBackgroundOpacity(0.82)
                actors.append(actor)
        show(
            shape.wrapped,
            *actors,
            screenshot=str(target),
            interact=False,
            width=image_size,
            height=image_size,
            roll=0.0,
            elevation=elevation,
            azimuth=azimuth,
            zoom=0.85,
            trihedron=trihedron,
            gradient=False,
            bgcolor=(1.0, 1.0, 1.0),
            # VTK's edge flag reveals tessellation triangles rather than B-rep
            # boundaries, which obscures small CAD features.
            edges=False,
            orthographic=True,
            specular=True,
        )
        if not target.exists() or target.stat().st_size == 0:
            raise RuntimeError(f"Rendering did not produce {target}")
        if label:
            # Submission artifacts are plain renders; the banner is for prompt
            # and audit images, where the camera and units must travel with the
            # picture.
            _label_image(target, view_name=view_name, camera=direction, units=units, role=role)
        rendered[view_name] = target
    return rendered


def export_stl(step_path: str | Path, target: str | Path) -> Path:
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shape = load_shape(step_path)
    cq.exporters.export(shape, str(target_path), exportType="STL", tolerance=0.01, angularTolerance=0.1)
    if not target_path.exists() or target_path.stat().st_size == 0:
        raise RuntimeError(f"STL export did not produce {target_path}")
    return target_path


def export_step_roundtrip(step_path: str | Path, target: str | Path) -> Path:
    """Create the controller-owned STEP round-trip used to calibrate no-op noise."""

    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shape = load_shape(step_path)
    cq.exporters.export(shape, str(target_path), exportType="STEP")
    if not target_path.exists() or target_path.stat().st_size == 0:
        raise RuntimeError(f"STEP round-trip did not produce {target_path}")
    return target_path
