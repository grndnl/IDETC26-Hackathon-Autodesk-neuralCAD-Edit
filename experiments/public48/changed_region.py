#!/usr/bin/env python3
"""Changed-region measurement and zoomed rendering for the Public-48 board.

Many Public-48 requests are small features on large parts, so a whole-part view
cannot support an accept/reject judgement.  Request #13 is the archetype: the
human edit is one chamfer face that removes 0.425 mm3 from a 33 917 mm3 part
whose bounding-box diagonal is 138.8 mm.  Nothing about that edit is visible at
whole-part scale, and the official metrics cannot see it either.

This module answers two questions for one comparison (source against candidate,
or source against the post-hoc human reference):

``where and how big is the change`` (:func:`region_diff`, :func:`build_callout`)
    Points are sampled on both meshes and a point that lies farther than a
    threshold from the other mesh surface is *changed* - the same rule
    ``src.utils.evals_diff.surface_diff_chamfer`` uses, including its own
    distance-to-surface helper.  The first threshold tried is the metric's own
    ``1.5 x voxel``; when that finds nothing the threshold is halved down a
    bounded ladder until a coherent cluster appears, and the card reports how
    far below the metric threshold the change had to be chased.

``show it`` (:func:`render_zoom_pair`)
    The padded bounding box of the changed points is projected through the
    camera that ``grounded_views.build_matched_view_pair`` fitted, and the
    identical pixel window is cropped from both renders.  Both images therefore
    carry the *same* orientation and projection matrices by construction, which
    ``verify_review_board.py`` re-checks from the recorded fingerprints.  This
    is the repository's existing zoom convention: ``focused_views`` also crops a
    bounded window out of a fitted parent view rather than inventing a camera.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

# Volume is measured over closed shells with an explicit relative tolerance.
# CadQuery's default ``Shape.Volume()`` is 0.2 mm3 out on request #13's part,
# which is half the size of the edit being reported, so it is not used here.
VOLUME_RELATIVE_TOLERANCE = 1e-5

# Metric constants, all taken from src/utils/evals_diff.py.
METRIC_VOXEL_DIVISOR = 128
METRIC_THRESHOLD_MULTIPLIER = 1.5
METRIC_SAMPLE_POINTS = 20_000

# Region extraction.
REGION_SAMPLE_POINTS = 120_000
TESSELLATION_TOLERANCE_MM = 0.5
MIN_CHANGED_POINTS = 4
MAX_LADDER_STEPS = 10
# Floor for the threshold ladder, relative to the source bounding-box diagonal.
# It only stops an unbounded descent: the tessellation deviation measured on an
# unchanged surface of the 138.8 mm request #13 part is 0.013 mm, and this floor
# is 0.0139 mm there.  Estimating the floor from the distance distribution does
# not work, because on a real edit that distribution's tail *is* the edit: doing
# so blocked detection on 18 of the 96 Public-48 comparisons.
LADDER_FLOOR_RELATIVE = 1e-4
CLUSTER_MAX_POINTS = 20_000
CLUSTER_KEEP_FRACTION = 0.2
SAMPLE_SEED = 0

# Zoom framing.
ZOOM_PAD_FRACTION = 0.40
ZOOM_OUTPUT_PX = 768
ZOOM_MAX_RENDER_PX = 3072
ZOOM_MIN_CROP_PX = 48
ZOOM_MIN_MAGNIFICATION = 1.15
ZOOM_VISIBLE_PIXEL_FRACTION = 0.01
ZOOM_CAMERA_ATTEMPTS = 2

ComparisonKind = Literal["candidate", "reference"]

_TESSELLATION_CACHE: dict[tuple[str, float], tuple[Any, Any]] = {}
_FACTS_CACHE: dict[str, ShapeFacts] = {}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ShapeFacts:
    """Whole-shape B-rep facts, read once per STEP file."""

    path: str
    volume_mm3: float
    solid_count: int
    face_count: int
    bbox_min_mm: tuple[float, float, float]
    bbox_max_mm: tuple[float, float, float]
    diagonal_mm: float


@dataclass(frozen=True, slots=True)
class RegionDiff:
    """Where two shapes differ, found with ``surface_diff_chamfer``'s rule."""

    changed: bool
    metric_threshold_mm: float
    metric_changed_points: int
    metric_sample_points: int
    detection_threshold_mm: float | None
    ladder_steps: int
    ladder_floor_mm: float
    region_sample_points: int
    changed_points: int
    clusters_kept: int
    clusters_dropped: int
    bbox_min_mm: tuple[float, float, float] | None
    bbox_max_mm: tuple[float, float, float] | None
    centroid_mm: tuple[float, float, float] | None
    note: str

    @property
    def extent_mm(self) -> tuple[float, float, float] | None:
        if self.bbox_min_mm is None or self.bbox_max_mm is None:
            return None
        return (
            self.bbox_max_mm[0] - self.bbox_min_mm[0],
            self.bbox_max_mm[1] - self.bbox_min_mm[1],
            self.bbox_max_mm[2] - self.bbox_min_mm[2],
        )

    @property
    def diagonal_mm(self) -> float | None:
        extent = self.extent_mm
        if extent is None:
            return None
        return float(sum(value * value for value in extent) ** 0.5)


@dataclass(frozen=True, slots=True)
class ChangeCallout:
    """The always-present numeric callout for one comparison."""

    kind: ComparisonKind
    source: ShapeFacts
    other: ShapeFacts
    volume_delta_mm3: float
    volume_delta_percent: float
    solid_delta: int
    face_delta: int
    voxel_mm: float
    voxel_volume_mm3: float
    voxel_basis: str
    region: RegionDiff
    region_fraction_of_diagonal: float | None
    volume_sub_voxel: bool
    thickness_sub_voxel: bool
    metric_blind: bool
    below_metric_resolution: bool
    headline: str
    detail: str
    rows: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ZoomPair:
    """One zoomed pair, or a recorded reason why none could be produced."""

    kind: ComparisonKind
    produced: bool
    reason: str
    source_path: Path | None = None
    other_path: Path | None = None
    camera_name: str | None = None
    matched: bool | None = None
    source_orientation_sha256: str | None = None
    other_orientation_sha256: str | None = None
    source_projection_sha256: str | None = None
    other_projection_sha256: str | None = None
    render_px: int | None = None
    crop_px: tuple[int, int, int, int] | None = None
    magnification: float | None = None
    pixel_difference: float | None = None
    cameras_tried: tuple[str, ...] = ()
    box_min_mm: tuple[float, float, float] | None = None
    box_max_mm: tuple[float, float, float] | None = None


# --------------------------------------------------------------------------- #
# Shape facts and meshes
# --------------------------------------------------------------------------- #


def shape_facts(step_path: Path) -> ShapeFacts:
    """Volume, solid and face counts, and bounding box of one STEP file."""

    import cadquery as cq  # noqa: PLC0415

    key = str(step_path.resolve())
    cached = _FACTS_CACHE.get(key)
    if cached is not None:
        return cached
    shape = cq.importers.importStep(key).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError(f"Expected a CadQuery Shape from {step_path}")
    box = shape.BoundingBox()
    facts = ShapeFacts(
        path=key,
        volume_mm3=_volume_mm3(shape),
        solid_count=len(shape.Solids()),
        face_count=len(shape.Faces()),
        bbox_min_mm=(float(box.xmin), float(box.ymin), float(box.zmin)),
        bbox_max_mm=(float(box.xmax), float(box.ymax), float(box.zmax)),
        diagonal_mm=float(
            (float(box.xlen) ** 2 + float(box.ylen) ** 2 + float(box.zlen) ** 2) ** 0.5
        ),
    )
    _FACTS_CACHE[key] = facts
    return facts


def _volume_mm3(shape: Any) -> float:
    """Closed-shell volume at a stated tolerance, not the fast default.

    ``BRepGProp.VolumeProperties`` with an explicit ``Eps`` converges to
    33 916.710 mm3 on request #13's source, where CadQuery's default
    ``Shape.Volume()`` returns 33 916.910 mm3.  A 0.2 mm3 systematic error is
    half the edit this board has to report, so the tolerance is not optional.
    An unclosed shape has no closed-shell volume; that case falls back to the
    same computation over every shell.
    """

    try:
        from OCP.BRepGProp import (  # noqa: PLC0415
            BRepGProp,  # ty: ignore[unresolved-import]
        )
        from OCP.GProp import (  # noqa: PLC0415
            GProp_GProps,  # ty: ignore[unresolved-import]
        )
    except ImportError:  # pragma: no cover - OCP ships with CadQuery
        return float(shape.Volume())
    for only_closed in (True, False):
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(
            shape.wrapped, properties, VOLUME_RELATIVE_TOLERANCE, only_closed, False
        )
        volume = float(properties.Mass())
        if volume > 0.0:
            return volume
    return float(shape.Volume())


def tessellation(
    step_path: Path, tolerance_mm: float = TESSELLATION_TOLERANCE_MM
) -> tuple[Any, Any]:
    """Return ``(vertices, triangles)`` arrays, tessellated once per file."""

    import cadquery as cq  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    key = (str(step_path.resolve()), float(tolerance_mm))
    cached = _TESSELLATION_CACHE.get(key)
    if cached is not None:
        return cached
    shape = cq.importers.importStep(key[0]).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError(f"Expected a CadQuery Shape from {step_path}")
    vertices, triangles = shape.tessellate(tolerance_mm)
    value = (
        np.array([[float(v.x), float(v.y), float(v.z)] for v in vertices], dtype=float),
        np.array(triangles, dtype=np.int32),
    )
    _TESSELLATION_CACHE[key] = value
    return value


def triangle_mesh(
    step_path: Path, tolerance_mm: float = TESSELLATION_TOLERANCE_MM
) -> Any:
    """Build the Open3D mesh the metric-style diff samples and queries."""

    import open3d as o3d  # noqa: PLC0415

    vertices, triangles = tessellation(step_path, tolerance_mm)
    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangles),
    )


def clear_caches() -> None:
    """Drop cached tessellations between cards so memory stays bounded."""

    _TESSELLATION_CACHE.clear()
    _FACTS_CACHE.clear()


def metric_voxel(source: ShapeFacts, reference: ShapeFacts | None) -> tuple[float, str]:
    """One metric voxel: ``min(source, ground truth diagonal) / 128``.

    ``_shared_voxel_frame`` sizes the voxel from the *reference* meshes only,
    so the resolution is fixed per request.  Without ``--with-reference`` the
    board must not open ground truth, and the source diagonal alone is used;
    the returned basis string says which happened.
    """

    if reference is None:
        return (
            source.diagonal_mm / METRIC_VOXEL_DIVISOR,
            "source bbox diagonal / 128 (ground truth not opened on this board)",
        )
    return (
        min(source.diagonal_mm, reference.diagonal_mm) / METRIC_VOXEL_DIVISOR,
        "min(source, ground-truth bbox diagonal) / 128",
    )


# --------------------------------------------------------------------------- #
# Changed region
# --------------------------------------------------------------------------- #


def region_diff(
    source_step: Path,
    other_step: Path,
    *,
    voxel_mm: float,
    tolerance_mm: float = TESSELLATION_TOLERANCE_MM,
) -> RegionDiff:
    """Locate the changed surface region between two shapes.

    The rule is ``surface_diff_chamfer``'s: sample points on both meshes and
    keep the points that lie farther than ``threshold`` from the other mesh
    surface, measured with that module's own ``_dist_to_mesh``.  The first
    threshold is the metric's ``1.5 x voxel``.  When that finds nothing the
    threshold is halved until points appear or the tessellation noise floor is
    reached, because an edit the metric cannot see still has to be shown.
    """

    import numpy as np  # noqa: PLC0415
    from src.utils.evals_diff import _dist_to_mesh  # noqa: PLC0415

    source_mesh = triangle_mesh(source_step, tolerance_mm)
    other_mesh = triangle_mesh(other_step, tolerance_mm)
    metric_threshold = METRIC_THRESHOLD_MULTIPLIER * voxel_mm

    metric_source = _sample(source_mesh, METRIC_SAMPLE_POINTS)
    metric_other = _sample(other_mesh, METRIC_SAMPLE_POINTS)
    metric_changed = int(
        (_dist_to_mesh(metric_source, other_mesh) > metric_threshold).sum()
        + (_dist_to_mesh(metric_other, source_mesh) > metric_threshold).sum()
    )

    query_source = np.vstack(
        [_sample(source_mesh, REGION_SAMPLE_POINTS), np.asarray(source_mesh.vertices)]
    )
    query_other = np.vstack(
        [_sample(other_mesh, REGION_SAMPLE_POINTS), np.asarray(other_mesh.vertices)]
    )
    distance_source = _dist_to_mesh(query_source, other_mesh)
    distance_other = _dist_to_mesh(query_other, source_mesh)
    sample_count = int(len(query_source) + len(query_other))
    diagonal = float(np.linalg.norm(np.ptp(np.asarray(source_mesh.vertices), axis=0)))
    ladder_floor = max(LADDER_FLOOR_RELATIVE * diagonal, 1e-6)

    threshold = metric_threshold
    for step in range(MAX_LADDER_STEPS):
        changed = np.vstack(
            [
                query_source[distance_source > threshold],
                query_other[distance_other > threshold],
            ]
        )
        if len(changed) >= MIN_CHANGED_POINTS:
            kept, dropped, points = _dominant_clusters(changed, threshold)
            if len(points) >= MIN_CHANGED_POINTS:
                return RegionDiff(
                    changed=True,
                    metric_threshold_mm=metric_threshold,
                    metric_changed_points=metric_changed,
                    metric_sample_points=2 * METRIC_SAMPLE_POINTS,
                    detection_threshold_mm=float(threshold),
                    ladder_steps=step,
                    ladder_floor_mm=ladder_floor,
                    region_sample_points=sample_count,
                    changed_points=int(len(points)),
                    clusters_kept=kept,
                    clusters_dropped=dropped,
                    bbox_min_mm=_vector(points.min(axis=0)),
                    bbox_max_mm=_vector(points.max(axis=0)),
                    centroid_mm=_vector(points.mean(axis=0)),
                    note=_ladder_note(step, threshold, metric_threshold),
                )
        next_threshold = threshold / 2.0
        if next_threshold < ladder_floor:
            break
        threshold = next_threshold

    return RegionDiff(
        changed=False,
        metric_threshold_mm=metric_threshold,
        metric_changed_points=metric_changed,
        metric_sample_points=2 * METRIC_SAMPLE_POINTS,
        detection_threshold_mm=None,
        ladder_steps=MAX_LADDER_STEPS,
        ladder_floor_mm=ladder_floor,
        region_sample_points=sample_count,
        changed_points=0,
        clusters_kept=0,
        clusters_dropped=0,
        bbox_min_mm=None,
        bbox_max_mm=None,
        centroid_mm=None,
        note=(
            "No changed surface at any threshold from the metric's "
            f"{metric_threshold:.4f} mm down to the ladder floor of "
            f"{ladder_floor:.5f} mm"
        ),
    )


def _sample(mesh: Any, count: int) -> Any:
    """Uniform surface samples, seeded so a rebuilt board is reproducible.

    This Open3D build takes no ``seed`` argument on the sampler, so the shared
    generator is re-seeded before every draw instead.
    """

    import numpy as np  # noqa: PLC0415
    import open3d as o3d  # noqa: PLC0415

    o3d.utility.random.seed(SAMPLE_SEED)
    cloud = mesh.sample_points_uniformly(number_of_points=count)
    return np.asarray(cloud.points, dtype=float)


def _dominant_clusters(points: Any, threshold: float) -> tuple[int, int, Any]:
    """Drop stray points so tessellation noise cannot inflate the region box."""

    import numpy as np  # noqa: PLC0415
    import open3d as o3d  # noqa: PLC0415

    if len(points) > CLUSTER_MAX_POINTS:
        return 1, 0, points
    span = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    epsilon = max(4.0 * threshold, span / 32.0, 1e-6)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        labels = np.asarray(cloud.cluster_dbscan(eps=epsilon, min_points=2))
    if labels.size == 0 or labels.max() < 0:
        return 1, 0, points
    counts = np.bincount(labels[labels >= 0])
    keep = np.nonzero(counts >= max(2, CLUSTER_KEEP_FRACTION * counts.max()))[0]
    mask = np.isin(labels, keep)
    if not mask.any():
        return 1, 0, points
    return int(len(keep)), int(len(counts) - len(keep)), points[mask]


def _ladder_note(step: int, threshold: float, metric_threshold: float) -> str:
    if step == 0:
        return (
            "Found at the metric's own threshold "
            f"({metric_threshold:.4f} mm = 1.5 voxel)"
        )
    return (
        f"Found only at {threshold:.4f} mm, which is 1/{2**step} of the metric's "
        f"{metric_threshold:.4f} mm threshold: the official diff metrics sample "
        "no changed surface here at all"
    )


# --------------------------------------------------------------------------- #
# Numeric callout
# --------------------------------------------------------------------------- #


def build_callout(
    kind: ComparisonKind,
    source: ShapeFacts,
    other: ShapeFacts,
    region: RegionDiff,
    *,
    voxel_mm: float,
    voxel_basis: str,
) -> ChangeCallout:
    """Assemble the numeric callout, including the sub-voxel classification."""

    volume_delta = other.volume_mm3 - source.volume_mm3
    volume_percent = (
        100.0 * volume_delta / source.volume_mm3 if source.volume_mm3 else 0.0
    )
    voxel_volume = voxel_mm**3
    extent = region.extent_mm
    diagonal = region.diagonal_mm
    fraction = (
        diagonal / source.diagonal_mm
        if diagonal is not None and source.diagonal_mm
        else None
    )
    volume_sub_voxel = abs(volume_delta) < voxel_volume
    thickness_sub_voxel = extent is not None and min(extent) < voxel_mm
    metric_blind = region.metric_changed_points == 0
    identical = (
        not region.changed
        and volume_delta == 0.0
        and other.solid_count == source.solid_count
        and other.face_count == source.face_count
    )
    # Nothing changed at all is not a resolution problem, so it is not flagged
    # as one; the flag means "something changed that the metrics cannot see".
    below = (metric_blind or volume_sub_voxel) and not identical

    label = "candidate" if kind == "candidate" else "human reference"
    if identical and other.path == source.path:
        headline = (
            f"No change at all: the {label} STEP is the same file as the source, "
            "so there is nothing to see in the images below."
        )
    elif identical:
        headline = (
            f"No measurable change: source and {label} have the same volume, the "
            "same solid count, and the same face count, and no changed surface "
            "region was found."
        )
    elif not region.changed:
        headline = (
            f"No changed surface region found between source and {label} at any "
            f"threshold from the metric's {region.metric_threshold_mm:.4f} mm down "
            f"to {region.ladder_floor_mm:.5f} mm, so any difference is behind "
            "surfaces both shapes share; the volume difference is "
            f"{volume_delta:+.4f} mm3."
        )
    else:
        headline = (
            f"Change vs {label}: {volume_delta:+.4f} mm3 "
            f"({volume_percent:+.4f}% of the source), {other.solid_count - source.solid_count:+d} "
            f"solids, {other.face_count - source.face_count:+d} faces, in a region "
            f"{_extent_text(extent)} centred at {_point_text(region.centroid_mm)}."
        )
    if below and region.changed:
        detail = "BELOW METRIC RESOLUTION: " + _resolution_reason(
            metric_blind, volume_sub_voxel, voxel_mm, voxel_volume, volume_delta
        )
    elif below:
        detail = (
            "BELOW METRIC RESOLUTION: one metric voxel is "
            f"{voxel_mm:.4f} mm ({voxel_volume:.4f} mm3) and no changed surface "
            "was found at all, yet the shapes are not identical: the difference "
            "is enclosed by surfaces both shapes share."
        )
    elif identical:
        detail = (
            f"Nothing to resolve: one metric voxel is {voxel_mm:.4f} mm "
            f"({voxel_volume:.4f} mm3) and the two shapes are indistinguishable."
        )
    else:
        detail = (
            f"Resolvable by the metrics: one voxel is {voxel_mm:.4f} mm "
            f"({voxel_volume:.4f} mm3) and the metric-threshold pass sampled "
            f"{region.metric_changed_points} changed points."
        )

    rows: list[tuple[str, str]] = [
        (
            "Volume",
            f"{source.volume_mm3:,.3f} -> {other.volume_mm3:,.3f} mm3 "
            f"({volume_delta:+.4f} mm3, {volume_percent:+.4f}%), closed-shell "
            f"volume at relative tolerance {VOLUME_RELATIVE_TOLERANCE:g}",
        ),
        (
            "Solids / faces",
            f"{source.solid_count} -> {other.solid_count} solids "
            f"({other.solid_count - source.solid_count:+d}), "
            f"{source.face_count} -> {other.face_count} faces "
            f"({other.face_count - source.face_count:+d})",
        ),
        ("Changed-region centroid", _point_text(region.centroid_mm)),
        ("Changed-region size", _extent_text(extent)),
        (
            "Region vs source diagonal",
            "no region"
            if fraction is None
            else f"{diagonal:.3f} mm / {source.diagonal_mm:.3f} mm = "
            f"{100.0 * fraction:.3f}% of the source bbox diagonal",
        ),
        (
            "Metric voxel",
            f"{voxel_mm:.4f} mm ({voxel_volume:.4f} mm3), {voxel_basis}",
        ),
        (
            "Metric-threshold pass",
            f"{region.metric_changed_points} of {region.metric_sample_points} "
            f"uniform samples change at 1.5 voxel = "
            f"{region.metric_threshold_mm:.4f} mm",
        ),
        ("Detection", region.note),
        (
            "Sub-voxel tests",
            f"volume delta < one voxel: {_yes(volume_sub_voxel)}; "
            f"thinnest region extent < one voxel: {_yes(thickness_sub_voxel)}; "
            f"metric-threshold pass blind: {_yes(metric_blind)}",
        ),
    ]
    return ChangeCallout(
        kind=kind,
        source=source,
        other=other,
        volume_delta_mm3=volume_delta,
        volume_delta_percent=volume_percent,
        solid_delta=other.solid_count - source.solid_count,
        face_delta=other.face_count - source.face_count,
        voxel_mm=voxel_mm,
        voxel_volume_mm3=voxel_volume,
        voxel_basis=voxel_basis,
        region=region,
        region_fraction_of_diagonal=fraction,
        volume_sub_voxel=volume_sub_voxel,
        thickness_sub_voxel=thickness_sub_voxel,
        metric_blind=metric_blind,
        below_metric_resolution=below,
        headline=headline,
        detail=detail,
        rows=tuple(rows),
    )


def _resolution_reason(
    metric_blind: bool,
    volume_sub_voxel: bool,
    voxel_mm: float,
    voxel_volume: float,
    volume_delta: float,
) -> str:
    reasons: list[str] = []
    if metric_blind:
        reasons.append(
            "the metric-threshold pass (1.5 voxel, the surface_diff_chamfer rule) "
            "samples no changed surface at all"
        )
    if volume_sub_voxel:
        reasons.append(
            f"the {abs(volume_delta):.4f} mm3 volume difference is smaller than one "
            f"voxel ({voxel_volume:.4f} mm3)"
        )
    return (
        f"one metric voxel is {voxel_mm:.4f} mm and "
        + " and ".join(reasons)
        + ". Judge this edit from the zoom and the numbers, not from the "
        "whole-part images or the scores."
    )


def _yes(value: bool) -> str:
    return "yes" if value else "no"


def _point_text(point: tuple[float, float, float] | None) -> str:
    if point is None:
        return "no changed region"
    return f"({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) mm"


def _extent_text(extent: tuple[float, float, float] | None) -> str:
    if extent is None:
        return "no changed region"
    return f"{extent[0]:.3f} x {extent[1]:.3f} x {extent[2]:.3f} mm"


# --------------------------------------------------------------------------- #
# Zoomed render pair
# --------------------------------------------------------------------------- #


def padded_box(
    region: RegionDiff, source: ShapeFacts, *, voxel_mm: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Pad the changed-region box so the reviewer sees its surroundings."""

    if region.bbox_min_mm is None or region.bbox_max_mm is None:
        return None
    extent = region.extent_mm
    assert extent is not None
    pad = max(
        ZOOM_PAD_FRACTION * max(extent),
        0.02 * source.diagonal_mm,
        2.0 * voxel_mm,
    )
    low = tuple(region.bbox_min_mm[axis] - pad for axis in range(3))
    high = tuple(region.bbox_max_mm[axis] + pad for axis in range(3))
    return (
        (low[0], low[1], low[2]),
        (high[0], high[1], high[2]),
    )


def project_points(points: Any, camera: Any, width: int, height: int) -> Any:
    """Project world points to pixels through a fitted orthographic camera.

    Validated against five rendered cameras: the projected extent of the
    tessellated source matches the rendered silhouette to within one pixel.
    """

    import numpy as np  # noqa: PLC0415

    centre = np.asarray(camera.center_xyz, dtype=float)
    right = np.asarray(camera.right_xyz, dtype=float)
    up = np.asarray(camera.up_xyz, dtype=float)
    view_width = float(camera.view_dimensions_xyz[0])
    view_height = float(camera.view_dimensions_xyz[1])
    delta = np.asarray(points, dtype=float) - centre
    return np.stack(
        [
            (delta @ right / view_width + 0.5) * width,
            (0.5 - delta @ up / view_height) * height,
        ],
        axis=-1,
    )


def crop_window(
    box: tuple[tuple[float, float, float], tuple[float, float, float]],
    camera: Any,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Square pixel window covering the padded region box, clamped to the image."""

    import numpy as np  # noqa: PLC0415

    low, high = box
    corners = np.array(
        [
            [
                low[0] if a else high[0],
                low[1] if b else high[1],
                low[2] if c else high[2],
            ]
            for a in (True, False)
            for b in (True, False)
            for c in (True, False)
        ],
        dtype=float,
    )
    projected = project_points(corners, camera, width, height)
    x_low = float(projected[:, 0].min())
    x_high = float(projected[:, 0].max())
    y_low = float(projected[:, 1].min())
    y_high = float(projected[:, 1].max())
    side = max(x_high - x_low, y_high - y_low, float(ZOOM_MIN_CROP_PX))
    side = min(side, float(min(width, height)))
    centre_x = 0.5 * (x_low + x_high)
    centre_y = 0.5 * (y_low + y_high)
    size = int(round(side))
    left = int(round(min(max(centre_x - side / 2.0, 0.0), width - side)))
    top = int(round(min(max(centre_y - side / 2.0, 0.0), height - side)))
    return left, top, size, size


def render_px_for(fraction: float) -> int:
    """Choose the render size that makes the crop about ``ZOOM_OUTPUT_PX`` wide."""

    if fraction <= 0.0:
        return ZOOM_MAX_RENDER_PX
    wanted = ZOOM_OUTPUT_PX / fraction
    stepped = int(64 * round(wanted / 64.0))
    return max(ZOOM_OUTPUT_PX, min(ZOOM_MAX_RENDER_PX, stepped))


def render_zoom_pair(
    kind: ComparisonKind,
    task: Any,
    snapshot: Any,
    other_step: Path,
    cameras: Sequence[Any],
    box: tuple[tuple[float, float, float], tuple[float, float, float]],
    work_dir: Path,
    *,
    output_px: int = ZOOM_OUTPUT_PX,
    known_camera_records: Sequence[Any | None] = (),
) -> ZoomPair:
    """Render source and ``other_step`` framed on ``box`` through one camera.

    ``build_matched_view_pair`` fits one camera over both shapes and copies its
    matrices into both renders, so the two images already share an orientation
    and a projection matrix.  The zoom is the identical pixel window cropped out
    of both, which cannot desynchronise the cameras.

    ``known_camera_records`` supplies, per camera, the ``CameraRecord`` of a
    whole-part pair the board already rendered at ``output_px`` with that same
    camera, which saves re-rendering it only to measure the crop fraction.
    """

    from src.harnesses.neuralcad.grounded_views import (  # noqa: PLC0415
        build_matched_view_pair,
    )

    if not cameras:
        return ZoomPair(kind=kind, produced=False, reason="no camera was available")

    tried: list[str] = []
    best: ZoomPair | None = None
    for index, camera in enumerate(cameras[:ZOOM_CAMERA_ATTEMPTS]):
        known = (
            known_camera_records[index] if index < len(known_camera_records) else None
        )
        probe = None
        if known is None:
            probe_dir = work_dir / f"probe_{index:02d}"
            shutil.rmtree(probe_dir, ignore_errors=True)
            probe = build_matched_view_pair(
                task,
                snapshot,
                other_step,
                camera,
                probe_dir,
                width=output_px,
                height=output_px,
            )
            known = probe.source_camera
        _, _, size, _ = crop_window(box, known, output_px, output_px)
        magnification = output_px / float(size)
        if magnification < ZOOM_MIN_MAGNIFICATION:
            return ZoomPair(
                kind=kind,
                produced=False,
                reason=(
                    "the changed region already fills "
                    f"{100.0 * size / output_px:.0f}% of the whole-part view at "
                    f"camera {camera.name}, so a zoom would magnify it only "
                    f"{magnification:.2f}x: the matched pair above is already "
                    "the closest matched view of the change"
                ),
                camera_name=camera.name,
                magnification=magnification,
                cameras_tried=(camera.name,),
                box_min_mm=box[0],
                box_max_mm=box[1],
            )
        render_px = max(output_px, render_px_for(size / float(output_px)))
        if probe is not None and render_px == output_px:
            pair = probe
        else:
            zoom_dir = work_dir / f"zoom_{index:02d}"
            shutil.rmtree(zoom_dir, ignore_errors=True)
            pair = build_matched_view_pair(
                task,
                snapshot,
                other_step,
                camera,
                zoom_dir,
                width=render_px,
                height=render_px,
            )
        window = crop_window(box, pair.source_camera, render_px, render_px)
        source_path = Path(pair.source_path).with_name("zoom_source.png")
        other_path = Path(pair.candidate_path).with_name("zoom_other.png")
        _crop_and_save(Path(pair.source_path), source_path, window, output_px)
        _crop_and_save(Path(pair.candidate_path), other_path, window, output_px)
        difference = _pixel_difference(source_path, other_path)
        tried.append(camera.name)
        candidate = ZoomPair(
            kind=kind,
            produced=True,
            reason=(
                f"cropped from a {render_px} px matched pair at camera "
                f"{camera.name}; both images carry the same fitted camera matrices"
            ),
            source_path=source_path,
            other_path=other_path,
            camera_name=camera.name,
            matched=(
                pair.source_camera.orientation_matrix
                == pair.candidate_camera.orientation_matrix
                and pair.source_camera.projection_matrix
                == pair.candidate_camera.projection_matrix
            ),
            source_orientation_sha256=matrix_sha256(
                pair.source_camera.orientation_matrix
            ),
            other_orientation_sha256=matrix_sha256(
                pair.candidate_camera.orientation_matrix
            ),
            source_projection_sha256=matrix_sha256(
                pair.source_camera.projection_matrix
            ),
            other_projection_sha256=matrix_sha256(
                pair.candidate_camera.projection_matrix
            ),
            render_px=render_px,
            crop_px=window,
            magnification=render_px / float(window[2]) if window[2] else None,
            pixel_difference=difference,
            cameras_tried=tuple(tried),
            box_min_mm=box[0],
            box_max_mm=box[1],
        )
        if best is None or (candidate.pixel_difference or 0.0) > (
            best.pixel_difference or 0.0
        ):
            best = candidate
        if difference >= ZOOM_VISIBLE_PIXEL_FRACTION:
            break
    if best is None:  # pragma: no cover - the loop always runs at least once
        return ZoomPair(kind=kind, produced=False, reason="no zoom pair was rendered")
    return replace(best, cameras_tried=tuple(tried))


def _crop_and_save(
    source: Path, destination: Path, window: tuple[int, int, int, int], output_px: int
) -> None:
    from PIL import Image  # noqa: PLC0415

    left, top, width, height = window
    with Image.open(source) as image:
        crop = image.convert("RGB").crop((left, top, left + width, top + height))
        crop.resize((output_px, output_px), Image.Resampling.LANCZOS).save(destination)


def _pixel_difference(left: Path, right: Path) -> float:
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    with Image.open(left) as first, Image.open(right) as second:
        one = np.asarray(first.convert("RGB"), dtype=np.int16)
        two = np.asarray(second.convert("RGB"), dtype=np.int16)
    if one.shape != two.shape:
        return 1.0
    return float(np.any(np.abs(one - two) > 8, axis=-1).mean())


def matrix_sha256(matrix: Sequence[Sequence[float]]) -> str:
    """Fingerprint one camera matrix exactly as the board does."""

    payload = json.dumps(
        [[float(value) for value in row] for row in matrix], sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _vector(values: Any) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))
