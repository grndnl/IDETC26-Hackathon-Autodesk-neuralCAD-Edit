"""Deterministic multi-view rendering with source-feature grounding overlays."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import cadquery as cq
from OCP.AIS import AIS_InteractiveContext, AIS_Shaded, AIS_Shape  # ty: ignore[unresolved-import]
from OCP.Aspect import Aspect_DisplayConnection  # ty: ignore[unresolved-import]
from OCP.Aspect import Aspect_POM_Fill  # ty: ignore[unresolved-import]
from OCP.Aspect import Aspect_TypeOfLine  # ty: ignore[unresolved-import]
from OCP.Graphic3d import Graphic3d_Camera  # ty: ignore[unresolved-import]
from OCP.Graphic3d import Graphic3d_MaterialAspect  # ty: ignore[unresolved-import]
from OCP.OpenGl import OpenGl_GraphicDriver  # ty: ignore[unresolved-import]
from OCP.Prs3d import Prs3d_LineAspect  # ty: ignore[unresolved-import]
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB  # ty: ignore[unresolved-import]
from OCP.V3d import V3d_View, V3d_Viewer  # ty: ignore[unresolved-import]
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field, model_validator

from .level_reconstruction import interior_face_witnesses
from .models import EditTask, GeometricFeature, SceneSnapshot, StrictModel, Vector3
from .observer import _shape_records, inspect_step
from .step_appearance import (
    FALLBACK_DISPLAY_RGB,
    ColorSource,
    DisplayScene,
    step_display_scene,
)
from .trace import file_sha256
from .visibility import GeometryVisibility, VisibilityStatus

CameraFamily = Literal["canonical", "orbit", "target"]
MarkerMode = Literal["none", "handles"]


MAX_MARKERS_PER_IMAGE = 3


def _normalize(vector: Vector3) -> Vector3:
    length = math.sqrt(sum(component * component for component in vector))
    if length < 1e-12:
        raise ValueError("Vector must be non-zero")
    normalized = tuple(component / length for component in vector)
    return (normalized[0], normalized[1], normalized[2])


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


class CameraSpec(StrictModel):
    """One deterministic orthographic source camera."""

    name: str = Field(min_length=1)
    family: CameraFamily
    sequence_index: int = Field(ge=0)
    eye_offset_direction_xyz: Vector3
    up_xyz: Vector3
    projection: Literal["orthographic"] = "orthographic"

    @model_validator(mode="after")
    def validate_axes(self) -> CameraSpec:
        direction = _normalize(self.eye_offset_direction_xyz)
        up = _normalize(self.up_xyz)
        if abs(_dot(direction, up)) > 0.98:
            raise ValueError("Camera direction and up vectors are nearly parallel")
        return self


class FeatureMarker(StrictModel):
    """A compact marker tied directly to one input-scoped BREP handle."""

    marker_id: str = Field(pattern=r"^[HC]\d{2}$")
    handle: str = Field(min_length=1)
    kind: Literal["solid", "face", "edge"]
    geometry_type: str = Field(min_length=1)
    center_xyz_mm: Vector3
    measurement: str = Field(min_length=1)


class ProjectedMarker(StrictModel):
    marker_id: str
    handle: str
    u_px: int
    v_px: int
    in_frame: bool
    visible: bool
    visibility_status: VisibilityStatus
    occlusion_distance_mm: float | None = None


class CameraRecord(StrictModel):
    """Exact post-fit camera state used to render one image."""

    spec: CameraSpec
    eye_xyz: Vector3
    center_xyz: Vector3
    view_direction_xyz: Vector3
    up_xyz: Vector3
    right_xyz: Vector3
    view_dimensions_xyz: Vector3
    scale: float
    aspect: float
    orientation_matrix: tuple[tuple[float, ...], ...]
    projection_matrix: tuple[tuple[float, ...], ...]


class MarkerBoard(StrictModel):
    """One overlay image carrying at most ``MAX_MARKERS_PER_IMAGE`` drawn markers.

    Milestone 3B measured that dense handle overlays reduce plan quality, so extra
    candidates are published as further boards instead of further labels.
    """

    board_index: int = Field(ge=1)
    image_path: str
    image_sha256: str = Field(min_length=64, max_length=64)
    projected_markers: tuple[ProjectedMarker, ...] = Field(
        default=(), max_length=MAX_MARKERS_PER_IMAGE
    )


class GroundedView(StrictModel):
    """One camera's renders.

    ``projected_markers`` is the complete projection record for the camera and is
    used for ranking; it is never the content of one image.  ``marker_boards``
    carries what each rendered image actually shows, capped per board.
    """

    camera: CameraRecord
    plain_path: str
    plain_sha256: str
    grounded_path: str | None = None
    grounded_sha256: str | None = None
    projected_markers: tuple[ProjectedMarker, ...] = ()
    marker_boards: tuple[MarkerBoard, ...] = ()


class GroundedViewPacket(StrictModel):
    """The deep-module result consumed by prompts, reports, and tests."""

    request_id: str
    source_path: str
    source_sha256: str
    camera_family: CameraFamily
    marker_mode: MarkerMode
    width_px: int
    height_px: int
    color_source: ColorSource = "none"
    """Where the shading colours in these images came from.

    ``"none"`` is a statement about the input, not a rendering fault: the STEP
    file declares no presentation entities, so every solid is the same grey and
    no colour word in a request can be grounded in these pixels.
    """

    candidates: tuple[FeatureMarker, ...]
    views: tuple[GroundedView, ...] = Field(min_length=7, max_length=7)

    @property
    def carries_source_color(self) -> bool:
        return self.color_source != "none"


class MatchedViewPair(StrictModel):
    """Two renders made with one copied OpenCascade camera matrix."""

    source_path: str
    source_sha256: str = Field(min_length=64, max_length=64)
    candidate_path: str
    candidate_sha256: str = Field(min_length=64, max_length=64)
    source_camera: CameraRecord
    candidate_camera: CameraRecord


CANONICAL_CAMERA_SPECS = (
    CameraSpec(
        name="toprightiso",
        family="canonical",
        sequence_index=0,
        eye_offset_direction_xyz=(1.0, -1.0, 1.0),
        up_xyz=(0.0, 1.0, 0.0),
    ),
    CameraSpec(
        name="front",
        family="canonical",
        sequence_index=1,
        eye_offset_direction_xyz=(0.0, 0.0, 1.0),
        up_xyz=(0.0, 1.0, 0.0),
    ),
    CameraSpec(
        name="back",
        family="canonical",
        sequence_index=2,
        eye_offset_direction_xyz=(0.0, 0.0, -1.0),
        up_xyz=(0.0, 1.0, 0.0),
    ),
    CameraSpec(
        name="top",
        family="canonical",
        sequence_index=3,
        eye_offset_direction_xyz=(0.0, 1.0, 0.0),
        up_xyz=(0.0, 0.0, -1.0),
    ),
    CameraSpec(
        name="bottom",
        family="canonical",
        sequence_index=4,
        eye_offset_direction_xyz=(0.0, -1.0, 0.0),
        up_xyz=(0.0, 0.0, 1.0),
    ),
    CameraSpec(
        name="left",
        family="canonical",
        sequence_index=5,
        eye_offset_direction_xyz=(-1.0, 0.0, 0.0),
        up_xyz=(0.0, 1.0, 0.0),
    ),
    CameraSpec(
        name="right",
        family="canonical",
        sequence_index=6,
        eye_offset_direction_xyz=(1.0, 0.0, 0.0),
        up_xyz=(0.0, 1.0, 0.0),
    ),
)


def canonical_camera_set() -> tuple[CameraSpec, ...]:
    """Return the repository's current one-iso plus six-orthographic set."""

    return CANONICAL_CAMERA_SPECS


def orbit_camera_set() -> tuple[CameraSpec, ...]:
    """Return seven ordered oblique views around the world Y axis."""

    cameras = []
    elevation_component = -0.65
    for index in range(7):
        azimuth_deg = index * (360.0 / 7.0)
        azimuth = math.radians(azimuth_deg)
        cameras.append(
            CameraSpec(
                name=f"orbit_{round(azimuth_deg):03d}",
                family="orbit",
                sequence_index=index,
                eye_offset_direction_xyz=(
                    round(math.sin(azimuth), 8),
                    elevation_component,
                    round(math.cos(azimuth), 8),
                ),
                up_xyz=(0.0, 1.0, 0.0),
            )
        )
    return tuple(cameras)


def select_feature_markers(
    features: Sequence[GeometricFeature], instruction: str, limit: int = 14
) -> tuple[FeatureMarker, ...]:
    """Select balanced host and operation-relevant source-feature candidates."""

    if limit < 1:
        raise ValueError("Marker limit must be positive")
    text = instruction.casefold()
    cylindrical = any(
        token in text for token in ("hole", "pin", "bearing", "cylind", "bore")
    )
    edge_edit = any(token in text for token in ("fillet", "radius", "edge"))
    face_edit = any(token in text for token in ("cutout", "face", "deep", "spanner"))

    ranked = sorted(
        features, key=lambda feature: (-_magnitude(feature), feature.handle)
    )
    selected: list[GeometricFeature] = []
    selected_handles: set[str] = set()

    def take(candidates: Iterable[GeometricFeature], count: int) -> None:
        for feature in candidates:
            if len(selected) >= limit or count <= 0:
                return
            if feature.handle in selected_handles:
                continue
            selected.append(feature)
            selected_handles.add(feature.handle)
            count -= 1

    solids = [feature for feature in ranked if feature.kind == "solid"]
    semantic_solids = _semantic_solid_candidates(solids, text)
    take(semantic_solids, min(4, limit))
    host_budget = max(1, min(3, limit // 4))
    take(solids, host_budget)
    remaining = limit - len(selected)
    if edge_edit:
        take((feature for feature in ranked if feature.kind == "edge"), remaining)
    elif face_edit:
        take((feature for feature in ranked if feature.kind == "face"), remaining)
    elif cylindrical:
        cylinder_budget = max(1, round(remaining * 0.65))
        take(
            (
                feature
                for feature in ranked
                if feature.kind != "solid"
                and feature.geometry_type in {"CIRCLE", "CYLINDER"}
            ),
            cylinder_budget,
        )
        take(
            (
                feature
                for feature in ranked
                if feature.kind == "face" and feature.geometry_type == "PLANE"
            ),
            limit - len(selected),
        )
    take(ranked, limit - len(selected))
    return _feature_markers(selected)


def _semantic_solid_candidates(
    solids: Sequence[GeometricFeature],
    instruction: str,
) -> list[GeometricFeature]:
    if "lever" in instruction:
        return [
            solid
            for solid in solids
            if _moderate_axial_bbox(solid.bbox_size_xyz_mm)
            and (solid.face_count or 0) <= 12
        ]
    if "button" in instruction:
        return [
            solid
            for solid in solids
            if 20.0 <= solid.bbox_size_xyz_mm[0] <= 80.0
            and 2.0 <= solid.bbox_size_xyz_mm[1] <= 20.0
            and 1.0 <= solid.bbox_size_xyz_mm[2] <= 12.0
            and solid.bbox_size_xyz_mm[0] >= 2.0 * solid.bbox_size_xyz_mm[1]
        ]
    return []


def _moderate_axial_bbox(size: Vector3) -> bool:
    major_index = max(range(3), key=size.__getitem__)
    cross = [value for index, value in enumerate(size) if index != major_index]
    return (
        3.0 <= size[major_index] / max(cross) <= 8.0
        and 8.0 <= min(cross)
        and max(cross) <= 60.0
        and math.isclose(cross[0], cross[1], rel_tol=0.08, abs_tol=0.5)
    )


def _feature_markers(
    features: Sequence[GeometricFeature],
    *,
    prefix: Literal["H", "C"] = "H",
) -> tuple[FeatureMarker, ...]:
    return tuple(
        FeatureMarker(
            marker_id=f"{prefix}{index:02d}",
            handle=feature.handle,
            kind=feature.kind,
            geometry_type=feature.geometry_type,
            center_xyz_mm=feature.center_xyz_mm,
            measurement=_measurement(feature),
        )
        for index, feature in enumerate(features, start=1)
    )


def feature_anchor_points(
    task: EditTask,
    handles: Sequence[str],
) -> tuple[Vector3, ...]:
    """Return points on the selected topology instead of void-centered centroids."""

    root = cq.importers.importStep(str(task.step_path.expanduser().resolve())).val()
    if not isinstance(root, cq.Shape):
        raise ValueError("Could not import source STEP for marker anchors")
    shapes: dict[str, cq.Shape] = {}
    for kind, items in (
        ("face", list(root.Faces())),
        ("edge", list(root.Edges())),
        ("solid", list(root.Solids())),
    ):
        shapes.update(
            {handle: shape for handle, _, shape in _shape_records(kind, items)}
        )
    anchors: list[Vector3] = []
    for handle in handles:
        shape = shapes[handle]
        try:
            if isinstance(shape, cq.Face):
                anchors.append(interior_face_witnesses(shape)[0])
                continue
            if isinstance(shape, cq.Edge):
                point = shape.positionAt(0.5)
            else:
                point = shape.Center()
        except Exception:  # noqa: BLE001 - exact topology center remains deterministic
            point = shape.Center()
        anchors.append((float(point.x), float(point.y), float(point.z)))
    return tuple(anchors)


def build_grounded_view_packet(
    task: EditTask,
    cameras: Sequence[CameraSpec],
    output_dir: Path,
    *,
    marker_mode: MarkerMode,
    marker_limit: int = 14,
    candidate_handles: Sequence[str] | None = None,
    candidate_colors_rgb: Sequence[Vector3] | None = None,
    candidate_anchor_xyz: Sequence[Vector3] | None = None,
    width: int = 1024,
    height: int = 1024,
    snapshot: SceneSnapshot | None = None,
) -> GroundedViewPacket:
    """Render seven source-only views and optionally ground BREP handles in pixels."""

    if len(cameras) != 7:
        raise ValueError(f"Expected seven cameras, received {len(cameras)}")
    if len({camera.name for camera in cameras}) != 7:
        raise ValueError("Camera names must be unique")
    families = {camera.family for camera in cameras}
    if len(families) != 1:
        raise ValueError("A packet cannot mix camera families")
    if width < 256 or height < 256:
        raise ValueError("View dimensions must be at least 256 pixels")
    if candidate_colors_rgb is not None:
        if candidate_handles is None:
            raise ValueError("Candidate colors require candidate handles")
        if len(candidate_colors_rgb) != len(candidate_handles):
            raise ValueError("Candidate colors must match candidate-handle count")
    if candidate_anchor_xyz is not None:
        if candidate_handles is None:
            raise ValueError("Candidate anchors require candidate handles")
        if len(candidate_anchor_xyz) != len(candidate_handles):
            raise ValueError("Candidate anchors must match candidate-handle count")

    output_dir.mkdir(parents=True, exist_ok=True)
    source_sha256 = file_sha256(task.step_path.expanduser().resolve())
    if snapshot is None:
        snapshot = inspect_step(
            EditTask(
                request_id=task.request_id,
                instruction=task.instruction,
                step_path=task.step_path,
            )
        )
    elif snapshot.source_sha256 != source_sha256:
        raise ValueError("Injected snapshot does not match the source STEP hash")
    if candidate_handles is None:
        candidates = select_feature_markers(
            snapshot.features, task.instruction, limit=marker_limit
        )
    else:
        if not candidate_handles:
            raise ValueError("candidate_handles must not be empty")
        if len(candidate_handles) > 14:
            raise ValueError("At most 14 candidate handles can be rendered")
        if len(set(candidate_handles)) != len(candidate_handles):
            raise ValueError("candidate_handles must be unique")
        feature_by_handle = {feature.handle: feature for feature in snapshot.features}
        unknown = [
            handle for handle in candidate_handles if handle not in feature_by_handle
        ]
        if unknown:
            raise ValueError(f"Unknown candidate handles: {', '.join(unknown)}")
        candidates = _feature_markers(
            [feature_by_handle[handle] for handle in candidate_handles],
            prefix="C",
        )
        anchors = (
            tuple(candidate_anchor_xyz)
            if candidate_anchor_xyz is not None
            else feature_anchor_points(task, candidate_handles)
        )
        candidates = tuple(
            marker.model_copy(update={"center_xyz_mm": anchor})
            for marker, anchor in zip(candidates, anchors, strict=True)
        )
    scene = _step_display_shapes(task.step_path)
    visibility = GeometryVisibility(task.step_path)
    view, context, retained = _create_scene(scene.shapes, width, height)
    highlight_overlays = (
        _create_highlight_overlays(
            context,
            _highlight_shapes(task.step_path, candidate_handles),
            candidate_colors_rgb,
        )
        if candidate_handles is not None and marker_mode == "handles"
        else []
    )
    retained.extend(highlight_overlays)

    rendered: list[
        tuple[CameraSpec, CameraRecord, Path, Path, tuple[ProjectedMarker, ...]]
    ] = []
    for camera in sorted(cameras, key=lambda item: item.sequence_index):
        view.SetProj(*_normalize(camera.eye_offset_direction_xyz))
        view.SetUp(*_normalize(camera.up_xyz))
        view.FitAll()
        view.Redraw()

        plain_path = output_dir / f"{camera.sequence_index:02d}_{camera.name}.png"
        if not view.Dump(str(plain_path)):
            raise RuntimeError(f"Failed to render {plain_path}")
        camera_record = _camera_record(camera, view)
        projected = tuple(
            _project_marker(
                marker,
                view,
                width,
                height,
                visibility,
                camera_record.view_direction_xyz,
            )
            for marker in candidates
        )
        overlay_base = plain_path
        if marker_mode == "handles" and highlight_overlays:
            for overlay in highlight_overlays:
                context.Display(overlay, AIS_Shaded, 0, False)
            context.UpdateCurrentViewer()
            view.Redraw()
            overlay_base = output_dir / (
                f"{camera.sequence_index:02d}_{camera.name}_targets.png"
            )
            if not view.Dump(str(overlay_base)):
                raise RuntimeError(f"Failed to render {overlay_base}")
            for overlay in highlight_overlays:
                context.Erase(overlay, False)
            context.UpdateCurrentViewer()
        rendered.append((camera, camera_record, plain_path, overlay_base, projected))
    context.RemoveAll(False)
    # OCP stores non-owning references, so keep the scene objects alive until the
    # final camera has been rendered.
    retained.clear()

    rendered_views: list[GroundedView] = []
    published: set[str] = set()
    for camera, camera_record, plain_path, overlay_base, projected in rendered:
        grounded_path: Path | None = None
        boards: tuple[MarkerBoard, ...] = ()
        if marker_mode == "handles":
            boards = _draw_marker_boards(
                overlay_base,
                output_dir,
                camera,
                camera_record,
                candidates,
                projected,
                published=published,
            )
            published.update(marker.marker_id for marker in boards[0].projected_markers)
            grounded_path = Path(boards[0].image_path)
        rendered_views.append(
            GroundedView(
                camera=camera_record,
                plain_path=str(plain_path),
                plain_sha256=file_sha256(plain_path),
                grounded_path=str(grounded_path) if grounded_path else None,
                grounded_sha256=(file_sha256(grounded_path) if grounded_path else None),
                projected_markers=projected if grounded_path else (),
                marker_boards=boards,
            )
        )
    return GroundedViewPacket(
        request_id=task.request_id,
        source_path=str(task.step_path),
        source_sha256=source_sha256,
        camera_family=next(iter(families)),
        marker_mode=marker_mode,
        width_px=width,
        height_px=height,
        color_source=scene.color_source,
        candidates=candidates,
        views=tuple(rendered_views),
    )


def build_matched_view_pair(
    task: EditTask,
    snapshot: SceneSnapshot,
    candidate_step: Path,
    camera: CameraSpec,
    output_dir: Path,
    *,
    width: int = 768,
    height: int = 768,
) -> MatchedViewPair:
    """Render source and candidate with an identical fitted camera."""

    source_step = task.step_path.expanduser().resolve()
    resolved_candidate = candidate_step.expanduser().resolve()
    if file_sha256(source_step) != snapshot.source_sha256:
        raise ValueError("Cross-review source snapshot is stale")
    if not resolved_candidate.is_file():
        raise FileNotFoundError(resolved_candidate)
    if width < 256 or height < 256:
        raise ValueError("View dimensions must be at least 256 pixels")
    output_dir.mkdir(parents=True, exist_ok=False)

    source_scene = _step_display_shapes(source_step)
    candidate_scene = _step_display_shapes(resolved_candidate)
    source_shapes, candidate_shapes = _color_matched_pair(source_scene, candidate_scene)
    fit_view, fit_context, fit_retained = _create_scene(
        (*source_shapes, *candidate_shapes), width, height
    )
    try:
        fit_view.SetProj(*_normalize(camera.eye_offset_direction_xyz))
        fit_view.SetUp(*_normalize(camera.up_xyz))
        fit_view.FitAll()
        fit_view.Redraw()
        matched_camera = Graphic3d_Camera()
        matched_camera.Copy(fit_view.Camera())
    finally:
        fit_context.RemoveAll(False)
        fit_retained.clear()

    source_path = output_dir / "source.png"
    source_view, source_context, source_retained = _create_scene(
        source_shapes, width, height
    )
    try:
        source_camera_copy = Graphic3d_Camera()
        source_camera_copy.Copy(matched_camera)
        source_view.SetAutoZFitMode(False)
        source_view.SetCamera(source_camera_copy)
        source_view.Redraw()
        if not source_view.Dump(str(source_path)):
            raise RuntimeError(f"Failed to render {source_path}")
        source_camera = _camera_record(camera, source_view)
    finally:
        source_context.RemoveAll(False)
        source_retained.clear()

    candidate_path = output_dir / "candidate.png"
    candidate_view, candidate_context, candidate_retained = _create_scene(
        candidate_shapes, width, height
    )
    try:
        candidate_camera_copy = Graphic3d_Camera()
        candidate_camera_copy.Copy(matched_camera)
        candidate_view.SetAutoZFitMode(False)
        candidate_view.SetCamera(candidate_camera_copy)
        candidate_view.Redraw()
        if not candidate_view.Dump(str(candidate_path)):
            raise RuntimeError(f"Failed to render {candidate_path}")
        candidate_camera = _camera_record(camera, candidate_view)
    finally:
        candidate_context.RemoveAll(False)
        candidate_retained.clear()

    if (
        source_camera.orientation_matrix != candidate_camera.orientation_matrix
        or source_camera.projection_matrix != candidate_camera.projection_matrix
    ):
        raise RuntimeError("Matched source and candidate camera matrices diverged")
    return MatchedViewPair(
        source_path=str(source_path),
        source_sha256=file_sha256(source_path),
        candidate_path=str(candidate_path),
        candidate_sha256=file_sha256(candidate_path),
        source_camera=source_camera,
        candidate_camera=candidate_camera,
    )


def _color_matched_pair(
    source: DisplayScene,
    candidate: DisplayScene,
) -> tuple[
    tuple[tuple[cq.Shape, Vector3], ...],
    tuple[tuple[cq.Shape, Vector3], ...],
]:
    """Shade a matched pair identically, or the reviewer sees a false difference.

    The executor writes its candidate through plain STEP, which carries no
    presentation entities, so a coloured source paired with its own candidate
    would differ in every pixel of every coloured solid.  A binary "is the
    intended change visible" judge reads that as a change.  When the two scenes
    disagree about carrying colour, both are rendered in the neutral grey, which
    is exactly what this view pair existed to compare before colour was
    recovered at all.
    """

    if source.carries_color == candidate.carries_color:
        return source.shapes, candidate.shapes
    return (
        tuple((shape, FALLBACK_DISPLAY_RGB) for shape, _rgb in source.shapes),
        tuple((shape, FALLBACK_DISPLAY_RGB) for shape, _rgb in candidate.shapes),
    )


def _highlight_shapes(
    step_path: Path,
    handles: Sequence[str],
) -> list[cq.Shape]:
    imported = cq.importers.importStep(str(step_path)).val()
    if not isinstance(imported, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(imported).__name__}")
    shapes_by_handle: dict[str, cq.Shape] = {}
    for kind, shapes in (
        ("solid", list(imported.Solids())),
        ("face", list(imported.Faces())),
        ("edge", list(imported.Edges())),
    ):
        shapes_by_handle.update(
            (handle, shape) for handle, _, shape in _shape_records(kind, shapes)
        )
    return [shapes_by_handle[handle] for handle in handles]


def _create_highlight_overlays(
    context: AIS_InteractiveContext,
    shapes: Sequence[cq.Shape],
    colors_rgb: Sequence[Vector3] | None = None,
) -> list[AIS_Shape]:
    overlays: list[AIS_Shape] = []
    colors = colors_rgb or ((0.95, 0.38, 0.02),) * len(shapes)
    for shape, rgb in zip(shapes, colors, strict=True):
        overlay = AIS_Shape(shape.wrapped)
        overlay.SetColor(Quantity_Color(*rgb, Quantity_TOC_RGB))
        overlay.SetTransparency(0.08)
        overlay.SetWidth(4.0)
        drawer = overlay.Attributes()
        drawer.SetupOwnShadingAspect()
        drawer.ShadingAspect().Aspect().SetPolygonOffsets(
            Aspect_POM_Fill,
            -2.0,
            -2.0,
        )
        context.Display(overlay, AIS_Shaded, 0, False)
        context.Erase(overlay, False)
        overlays.append(overlay)
    context.UpdateCurrentViewer()
    return overlays


def _measurement(feature: GeometricFeature) -> str:
    if feature.radius_mm is not None:
        return f"radius={feature.radius_mm:.3f} mm"
    if feature.length_mm is not None:
        return f"length={feature.length_mm:.3f} mm"
    if feature.area_mm2 is not None:
        return f"area={feature.area_mm2:.3f} mm2"
    if feature.volume_mm3 is not None:
        return f"volume={feature.volume_mm3:.3f} mm3"
    return "no scalar measurement"


def _magnitude(feature: GeometricFeature) -> float:
    for value in (feature.volume_mm3, feature.area_mm2, feature.length_mm):
        if value is not None:
            return value
    return 0.0


def _step_display_shapes(step_path: Path) -> DisplayScene:
    """Return the shapes to shade for one STEP, in the colours the file declares.

    This used to ask ``cq.Assembly.load`` for the file and paint the whole model
    one flat grey in the ``except`` branch.  That branch ran for every
    single-level source -- which is every source of the public benchmark -- so
    the harness threw away real per-solid colour on every render it has ever
    made.  :func:`~.step_appearance.step_display_scene` reads the same
    presentation entities through the XCAF document, keeps the assembly path for
    files whose colour lives in assembly structure, and reports the genuinely
    colourless case in ``color_source`` rather than through a swallowed
    exception.
    """

    return step_display_scene(str(step_path))


# Each scene deliberately opens its OWN Aspect_DisplayConnection, and that is
# not an oversight to be optimised away.  Caching one connection per process
# does stop the X-connection leak below, but it is fatal here: run_all executes
# every case in a forked child, and a cached connection is inherited across the
# fork.  Measured -- an inherited connection segfaults the child (exitcode -11)
# and takes the X server stream with it ("XIO: fatal IO error"), while opening
# one per scene survives the same fork test.  A pid-keyed cache is not enough;
# the inherited object is still live in the child.
#
# The cost of getting this right is a real leak: OCC never closes the X client
# connection when the wrapper is dropped, so a single long-lived process dies
# after roughly 150-300 scenes.  Only the review-board generator renders that
# many in one process, and it already recycles a worker every few cards
# (review_board.py --cards-per-process).  Every other caller renders far fewer
# scenes per process than the limit.


def _create_scene(
    display_shapes: Iterable[tuple[cq.Shape, tuple[float, float, float]]],
    width: int,
    height: int,
) -> tuple[V3d_View, AIS_InteractiveContext, list[object]]:
    display_connection = Aspect_DisplayConnection()
    driver = OpenGl_GraphicDriver(display_connection)
    viewer = V3d_Viewer(driver)
    viewer.SetDefaultLights()
    viewer.SetLightOn()
    context = AIS_InteractiveContext(viewer)
    view = viewer.CreateView()
    if sys.platform == "linux":
        from OCP.Xw import Xw_Window  # ty: ignore[unresolved-import]

        window = Xw_Window(display_connection, "grounded-views", 0, 0, width, height)
        # Virtual mode keeps OCCT from ever mapping this window to the X
        # server's visible surface -- see the matching comment and proof in
        # src/utils/cadquery_rendering.py and
        # tests/test_cadquery_rendering_offscreen.py.
        window.SetVirtual(True)
    elif sys.platform == "darwin":
        import AppKit
        from OCP.Cocoa import Cocoa_Window  # ty: ignore[unresolved-import]

        AppKit.NSApplication.sharedApplication()
        window = Cocoa_Window("grounded-views", 0, 0, width, height)
    else:
        raise RuntimeError("Grounded view rendering currently supports Linux and macOS")
    view.SetWindow(window)
    if not window.IsMapped():
        window.Map()
    view.SetBackgroundColor(Quantity_Color(1.0, 1.0, 1.0, Quantity_TOC_RGB))

    retained: list[object] = [display_connection, driver, viewer, window]
    for shape, rgb in display_shapes:
        ais_shape = AIS_Shape(shape.wrapped)
        material = Graphic3d_MaterialAspect()
        material.SetSpecularColor(Quantity_Color(0.15, 0.15, 0.15, Quantity_TOC_RGB))
        material.SetShininess(0.3)
        ais_shape.SetMaterial(material)
        ais_shape.SetColor(Quantity_Color(*_shaded_rgb(rgb), Quantity_TOC_RGB))
        drawer = ais_shape.Attributes()
        drawer.SetFaceBoundaryAspect(
            Prs3d_LineAspect(
                Quantity_Color(*_boundary_rgb(rgb), Quantity_TOC_RGB),
                Aspect_TypeOfLine.Aspect_TOL_SOLID,
                1.5,
            )
        )
        drawer.SetFaceBoundaryDraw(True)
        context.Display(ais_shape, AIS_Shaded, 0, False)
        retained.append(ais_shape)
    context.UpdateCurrentViewer()
    return view, context, retained


DARK_SHADING_FLOOR = 0.10
"""Lowest channel a body colour is shaded at.

``Opaque(25,25,25)`` shades to a near-uniform 0.01 under the viewer's default
lights: the body is a silhouette with no surface gradient at all, and a reader
cannot tell a boss from a slot on it.  Lifting the darkest channel to 0.10 keeps
the solid unmistakably the black one -- the next colour up in the same file is
0.91 -- while restoring enough gradient to read its faces.  The lift is a
constant offset applied to every channel, so hue and relative order survive it.
"""

LIGHT_LUMINANCE = 0.45
"""Above this relative luminance a body takes black face boundaries, below it white.

Face boundaries carry the topology the neutral render exists to show.  They were
unconditionally black, which is invisible on a black body: the one part of the
public benchmark whose colour a request actually names would have gained its
colour and lost its edges in the same change.
"""


def _relative_luminance(rgb: Vector3) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _shaded_rgb(rgb: Vector3) -> Vector3:
    """Lift a near-black body just enough to keep its surface gradient readable."""

    lift = max(0.0, DARK_SHADING_FLOOR - max(rgb))
    if lift <= 0.0:
        return rgb
    return (
        min(1.0, rgb[0] + lift),
        min(1.0, rgb[1] + lift),
        min(1.0, rgb[2] + lift),
    )


def _boundary_rgb(rgb: Vector3) -> Vector3:
    """Face-boundary colour that stays visible against this body colour."""

    if _relative_luminance(_shaded_rgb(rgb)) >= LIGHT_LUMINANCE:
        return (0.0, 0.0, 0.0)
    return (0.93, 0.93, 0.93)


def _xyz(value: Any) -> Vector3:
    return (
        round(float(value.X()), 8),
        round(float(value.Y()), 8),
        round(float(value.Z()), 8),
    )


def _matrix(value: Any) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(round(float(value.GetValue(row, col)), 10) for col in range(4))
        for row in range(4)
    )


def _camera_record(spec: CameraSpec, view: V3d_View) -> CameraRecord:
    camera = view.Camera()
    direction = _xyz(camera.Direction())
    up = _xyz(camera.OrthogonalizedUp())
    right = _normalize(_cross(direction, up))
    return CameraRecord(
        spec=spec,
        eye_xyz=_xyz(camera.Eye()),
        center_xyz=_xyz(camera.Center()),
        view_direction_xyz=direction,
        up_xyz=up,
        right_xyz=right,
        view_dimensions_xyz=_xyz(camera.ViewDimensions()),
        scale=round(float(camera.Scale()), 8),
        aspect=round(float(camera.Aspect()), 8),
        orientation_matrix=_matrix(camera.OrientationMatrix()),
        projection_matrix=_matrix(camera.ProjectionMatrix()),
    )


def _project_marker(
    marker: FeatureMarker,
    view: V3d_View,
    width: int,
    height: int,
    visibility: GeometryVisibility,
    view_direction_xyz: Vector3,
) -> ProjectedMarker:
    u_px, v_px = view.Convert(*marker.center_xyz_mm)
    in_frame = 0 <= u_px < width and 0 <= v_px < height
    evidence = visibility.assess(
        marker.handle,
        marker.center_xyz_mm,
        view_direction_xyz,
    )
    return ProjectedMarker(
        marker_id=marker.marker_id,
        handle=marker.handle,
        u_px=int(u_px),
        v_px=int(v_px),
        in_frame=in_frame,
        visible=in_frame and evidence.visible,
        visibility_status=evidence.status,
        occlusion_distance_mm=evidence.occlusion_distance_mm,
    )


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return (
        ImageFont.truetype(str(font_path), size=size)
        if font_path.is_file()
        else ImageFont.load_default()
    )


def _draw_marker_boards(
    overlay_base: Path,
    output_dir: Path,
    camera: CameraSpec,
    camera_record: CameraRecord,
    candidates: Sequence[FeatureMarker],
    projected: Sequence[ProjectedMarker],
    *,
    published: set[str] | None = None,
) -> tuple[MarkerBoard, ...]:
    """Split one camera's drawable markers into images of at most three markers.

    A crowded overlay measurably degrades planning, so the surplus candidates get
    their own boards from the same camera instead of extra labels on one image.
    The first board prefers candidates that no earlier camera has published yet, so
    the seven first boards together still cover a wide candidate set.
    """

    visible_ids = {marker.marker_id for marker in projected if marker.visible}
    drawable = [marker for marker in candidates if marker.marker_id in visible_ids]
    lead = [
        marker
        for marker in drawable
        if published is None or marker.marker_id not in published
    ][:MAX_MARKERS_PER_IMAGE]
    lead_ids = {marker.marker_id for marker in lead}
    if len(lead) < MAX_MARKERS_PER_IMAGE:
        for marker in drawable:
            if len(lead) == MAX_MARKERS_PER_IMAGE:
                break
            if marker.marker_id not in lead_ids:
                lead.append(marker)
                lead_ids.add(marker.marker_id)
    remaining = [marker for marker in drawable if marker.marker_id not in lead_ids]
    chunks: list[list[FeatureMarker]] = [lead] + [
        remaining[start : start + MAX_MARKERS_PER_IMAGE]
        for start in range(0, len(remaining), MAX_MARKERS_PER_IMAGE)
    ]
    projected_by_id = {marker.marker_id: marker for marker in projected}
    boards: list[MarkerBoard] = []
    for board_index, chunk in enumerate(chunks, start=1):
        suffix = "" if board_index == 1 else f"_b{board_index:02d}"
        image_path = output_dir / (
            f"{camera.sequence_index:02d}_{camera.name}_handles{suffix}.png"
        )
        _draw_grounded_overlay(
            overlay_base,
            image_path,
            camera_record,
            chunk,
            projected,
            board_label=(
                f"board {board_index}/{len(chunks)}" if len(chunks) > 1 else None
            ),
        )
        boards.append(
            MarkerBoard(
                board_index=board_index,
                image_path=str(image_path),
                image_sha256=file_sha256(image_path),
                projected_markers=tuple(
                    projected_by_id[marker.marker_id] for marker in chunk
                ),
            )
        )
    return tuple(boards)


def _draw_grounded_overlay(
    source_path: Path,
    target_path: Path,
    camera: CameraRecord,
    candidates: Sequence[FeatureMarker],
    projected: Sequence[ProjectedMarker],
    *,
    board_label: str | None = None,
) -> None:
    source = Image.open(source_path).convert("RGB")
    canvas = source.copy()
    draw = ImageDraw.Draw(canvas)
    title_font = _font(25)
    small_font = _font(15)
    colors = {"solid": "#2563eb", "face": "#d97706", "edge": "#7c3aed"}
    projected_by_id = {item.marker_id: item for item in projected}
    occupied_labels: list[tuple[int, int, int, int]] = []

    draw.rectangle((0, 0, source.width, 58), fill="#0f172a")
    direction = ", ".join(f"{value:+.2f}" for value in camera.view_direction_xyz)
    suffix = f"  |  {board_label}" if board_label else ""
    draw.text(
        (18, 14),
        f"{camera.spec.name}  |  eye→target ({direction}){suffix}",
        font=title_font,
        fill="white",
    )
    for marker in candidates:
        point = projected_by_id[marker.marker_id]
        if not point.visible:
            continue
        color = colors[marker.kind]
        label_x, label_y, label_box = _place_label(
            point.u_px,
            point.v_px,
            source.width,
            source.height,
            occupied_labels,
        )
        occupied_labels.append(label_box)
        draw.line(
            (point.u_px, point.v_px, label_x, label_y + 12),
            fill=color,
            width=3,
        )
        draw.ellipse(
            (point.u_px - 7, point.v_px - 7, point.u_px + 7, point.v_px + 7),
            fill="white",
            outline=color,
            width=4,
        )
        draw.rounded_rectangle(
            (label_x, label_y, label_x + 54, label_y + 28),
            radius=6,
            fill=color,
        )
        draw.text(
            (label_x + 7, label_y + 4),
            marker.marker_id,
            font=small_font,
            fill="white",
        )

    canvas.save(target_path)


def _place_label(
    point_x: int,
    point_y: int,
    width: int,
    height: int,
    occupied: Sequence[tuple[int, int, int, int]],
) -> tuple[int, int, tuple[int, int, int, int]]:
    label_width = 54
    label_height = 28
    candidates: list[tuple[int, int, tuple[int, int, int, int], float]] = []
    for radius in (34, 66, 98, 130):
        for angle_deg in (-45, 45, -135, 135, 0, 90, 180, -90):
            angle = math.radians(angle_deg)
            label_x = round(point_x + math.cos(angle) * radius)
            label_y = round(point_y + math.sin(angle) * radius)
            label_x = max(4, min(width - label_width - 4, label_x))
            label_y = max(64, min(height - label_height - 4, label_y))
            box = (
                label_x,
                label_y,
                label_x + label_width,
                label_y + label_height,
            )
            overlap = sum(_overlap_area(box, other) for other in occupied)
            candidates.append((label_x, label_y, box, overlap * 1000 + radius))
    label_x, label_y, box, _ = min(candidates, key=lambda item: item[-1])
    return label_x, label_y, box


def _overlap_area(
    left: tuple[int, int, int, int], right: tuple[int, int, int, int]
) -> int:
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    return width * height
