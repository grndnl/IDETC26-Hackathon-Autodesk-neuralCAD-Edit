"""Source-only opposite-side relation discovery and named-plane resolution.

The relation interface retains bounded connected edge families across every
axis-aligned opposite-side hypothesis.  Each target family carries private
comparison topology from the reflected side so vision can inspect the relation
before choosing it.  It does not decide which family the requester means or
infer an edit radius.

The resolver interface answers a different question.  A request may name a
global datum plane ("the ZX plane") that no longer exists in the source: Fusion
360 construction planes do not survive STEP export, so the named plane must be
recovered from the solid itself.  :func:`resolve_symmetry_plane` measures every
plausible offset along the named plane's normal axis and reports the ranked
evidence rather than defaulting to the world origin.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from OCP.BRepClass3d import BRepClass3d_SolidClassifier  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Sphere, GeomAbs_Torus  # ty: ignore[unresolved-import]
from OCP.gp import gp_Pnt  # ty: ignore[unresolved-import]
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON  # ty: ignore[unresolved-import]
from OCP.TopExp import TopExp  # ty: ignore[unresolved-import]
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape  # ty: ignore[unresolved-import]

from .models import EditTask, Operation, SceneSnapshot, StrictModel, Vector3
from .observer import FeatureKind, _shape_records
from .trace import file_sha256

_AXIS_RELATIONS = (
    (0, "X", "YZ"),
    (1, "Y", "XZ"),
    (2, "Z", "XY"),
)
_LARGE_REGION_CUES = (
    "bigger part",
    "larger part",
    "big part",
    "large part",
    "bigger body",
    "larger body",
    "main body",
)


def discover_opposite_side_edge_families(
    task: EditTask,
    snapshot: SceneSnapshot,
    *,
    max_groups: int = 14,
) -> Sequence[dict[str, Any]]:
    """Return balanced target/reference candidates across source relations."""

    if not 1 <= max_groups <= 14:
        raise ValueError("max_groups must be between 1 and 14")
    source = Path(task.step_path).expanduser().resolve()
    if file_sha256(source) != snapshot.source_sha256:
        raise ValueError("Opposite-side discovery received a stale source snapshot")
    root = cq.importers.importStep(str(source)).val()
    if not isinstance(root, cq.Shape):
        raise ValueError("Could not import source STEP for opposite-side discovery")

    solid_records = _shape_records("solid", list(root.Solids()))
    edge_records = {
        handle: cast(cq.Edge, edge)
        for handle, _, edge in _shape_records("edge", list(root.Edges()))
    }
    feature_by_handle = {feature.handle: feature for feature in snapshot.features}
    ranked_solids = sorted(
        solid_records,
        key=lambda item: (-float(item[2].Volume()), item[0]),
    )[:3]
    buckets: list[list[dict[str, Any]]] = []
    for owner_rank, (owner_handle, _, owner) in enumerate(ranked_solids):
        semantic_region = (
            _large_cross_section_region(owner)
            if any(cue in task.instruction.casefold() for cue in _LARGE_REGION_CUES)
            else None
        )
        line_handles = [
            feature.handle
            for feature in snapshot.features
            if feature.kind == "edge"
            and feature.geometry_type == "LINE"
            and owner_handle in feature.owner_solid_handles
            and feature.handle in edge_records
            and (
                semantic_region is None
                or _feature_region_overlap(
                    feature,
                    semantic_region[0],
                    semantic_region[1],
                    semantic_region[2],
                )
                >= 0.6
            )
        ]
        if not line_handles:
            continue
        owner_edge_handles = [
            feature.handle
            for feature in snapshot.features
            if feature.kind == "edge"
            and owner_handle in feature.owner_solid_handles
            and feature.handle in edge_records
            and (
                semantic_region is None
                or _feature_region_overlap(
                    feature,
                    semantic_region[0],
                    semantic_region[1],
                    semantic_region[2],
                )
                >= 0.6
            )
        ]
        for axis, axis_name, plane, coordinate, mismatch_ratio in _axis_relations(
            owner
        ):
            if semantic_region is not None and axis == semantic_region[0]:
                continue
            for target_sign in (1, -1):
                target_handles = [
                    handle
                    for handle in line_handles
                    if target_sign
                    * (feature_by_handle[handle].center_xyz_mm[axis] - coordinate)
                    > 1e-5
                ]
                reference_candidates = [
                    handle
                    for handle in owner_edge_handles
                    if target_sign
                    * (feature_by_handle[handle].center_xyz_mm[axis] - coordinate)
                    < -1e-5
                ]
                clusters = _connected_edge_clusters(target_handles, edge_records)
                drafts = []
                for handles in clusters:
                    comparison = _comparison_handles(
                        handles,
                        reference_candidates,
                        feature_by_handle,
                        axis,
                        coordinate,
                    )
                    if comparison is None:
                        continue
                    reference_handles, reference_marker, reflection_error = comparison
                    representative = max(
                        handles,
                        key=lambda handle: (
                            feature_by_handle[handle].length_mm or 0.0,
                            handle,
                        ),
                    )
                    total_length = sum(
                        feature_by_handle[handle].length_mm or 0.0 for handle in handles
                    )
                    target_side = "positive" if target_sign > 0 else "negative"
                    reference_side = "negative" if target_sign > 0 else "positive"
                    region_phrase = (
                        " within the source-derived high-cross-section body region"
                        if semantic_region is not None
                        else ""
                    )
                    drafts.append(
                        {
                            "member_kind": "edge",
                            "member_handles": tuple(handles),
                            "marker_handles": (representative,),
                            "reference_handles": reference_handles,
                            "reference_marker_handles": (reference_marker,),
                            "compatible_operations": (Operation.FILLET_EDGES,),
                            "semantic_summary": (
                                f"Connected sharp-edge family on the "
                                f"{target_side}-{axis_name} side of a candidate "
                                f"{plane} source relation{region_phrase} "
                                f"({len(handles)} edges, "
                                f"total length {total_length:.3f} mm). Compare the "
                                f"marked target with its marked reflected "
                                f"{reference_side}-{axis_name} reference before "
                                "choosing; the axis is a hypothesis, not a semantic "
                                "front/left label."
                            ),
                            "source_evidence": {
                                "query": "opposite_side_correspondence",
                                "relation_plane": plane,
                                "relation_axis": axis_name,
                                "relation_coordinate_mm": round(coordinate, 6),
                                "target_side": target_side,
                                "reference_side": reference_side,
                                "symmetry_mismatch_ratio": round(mismatch_ratio, 8),
                                "connected_edge_count": len(handles),
                                "paired_reference_edge_count": len(reference_handles),
                                "mean_reflection_error_mm": round(reflection_error, 6),
                                "total_edge_length_mm": round(total_length, 6),
                                "owner_rank": owner_rank + 1,
                                **(
                                    {
                                        "semantic_region_axis": "XYZ"[
                                            semantic_region[0]
                                        ],
                                        "semantic_region_min_mm": round(
                                            semantic_region[1], 6
                                        ),
                                        "semantic_region_max_mm": round(
                                            semantic_region[2], 6
                                        ),
                                        "semantic_region_peak_to_median_ratio": round(
                                            semantic_region[3], 6
                                        ),
                                    }
                                    if semantic_region is not None
                                    else {}
                                ),
                            },
                            "_rank_key": (
                                -total_length,
                                reflection_error,
                                tuple(feature_by_handle[representative].center_xyz_mm),
                            ),
                        }
                    )
                drafts.sort(
                    key=lambda item: cast(
                        tuple[float, float, tuple[float, float, float]],
                        item["_rank_key"],
                    )
                )
                if drafts:
                    buckets.append(drafts)

    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < max_groups:
        added = False
        for bucket in buckets:
            if depth >= len(bucket):
                continue
            selected.append(bucket[depth])
            added = True
            if len(selected) == max_groups:
                break
        if not added:
            break
        depth += 1
    for draft in selected:
        draft.pop("_rank_key", None)
    return selected


def _large_cross_section_region(
    owner: cq.Shape,
    *,
    bins: int = 12,
) -> tuple[int, float, float, float] | None:
    """Find a dominant-axis interval whose cross-section is distinctly larger."""

    box = owner.BoundingBox()
    sizes = (float(box.xlen), float(box.ylen), float(box.zlen))
    axis = max(range(3), key=sizes.__getitem__)
    if sizes[axis] < 1.5 * sorted(sizes)[-2]:
        return None
    minima = (float(box.xmin), float(box.ymin), float(box.zmin))
    maxima = (float(box.xmax), float(box.ymax), float(box.zmax))
    step = sizes[axis] / bins
    padding = max(sizes) * 1e-6
    areas: list[float] = []
    for index in range(bins):
        origin = [value - padding for value in minima]
        extents = [maxima[i] - minima[i] + 2.0 * padding for i in range(3)]
        origin[axis] = minima[axis] + index * step
        extents[axis] = step
        slab = cq.Solid.makeBox(
            float(extents[0]),
            float(extents[1]),
            float(extents[2]),
            cq.Vector(*origin),
        )
        areas.append(_volume(owner.intersect(slab)) / step)
    ordered = sorted(areas)
    median = (ordered[bins // 2 - 1] + ordered[bins // 2]) / 2.0
    peak = max(areas)
    if median <= 1e-8 or peak / median < 1.35:
        return None
    threshold = max(0.75 * peak, 1.25 * median)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, area in enumerate((*areas, 0.0)):
        if area >= threshold and start is None:
            start = index
        elif area < threshold and start is not None:
            runs.append((start, index))
            start = None
    if not runs:
        return None
    lower_index, upper_index = max(
        runs,
        key=lambda run: (
            sum(areas[run[0] : run[1]]),
            run[1] - run[0],
            -run[0],
        ),
    )
    return (
        axis,
        minima[axis] + lower_index * step,
        minima[axis] + upper_index * step,
        peak / median,
    )


def _feature_region_overlap(
    feature: Any,
    axis: int,
    minimum: float,
    maximum: float,
) -> float:
    center = float(feature.center_xyz_mm[axis])
    span = float(feature.bbox_size_xyz_mm[axis])
    if span <= 1e-8:
        return 1.0 if minimum - 1e-5 <= center <= maximum + 1e-5 else 0.0
    feature_min = center - span / 2.0
    feature_max = center + span / 2.0
    overlap = max(0.0, min(feature_max, maximum) - max(feature_min, minimum))
    return overlap / span


def _axis_relations(
    owner: cq.Shape,
) -> tuple[tuple[int, str, str, float, float], ...]:
    box = owner.BoundingBox()
    centers = (
        (float(box.xmin) + float(box.xmax)) / 2.0,
        (float(box.ymin) + float(box.ymax)) / 2.0,
        (float(box.zmin) + float(box.zmax)) / 2.0,
    )
    volume = float(owner.Volume())
    if volume <= 1e-8:
        return ()
    candidates: list[tuple[int, str, str, float, float]] = []
    for axis, axis_name, plane in _AXIS_RELATIONS:
        coordinate = centers[axis]
        base_point_values = [0.0, 0.0, 0.0]
        base_point_values[axis] = coordinate
        base_point = cast(
            tuple[float, float, float],
            tuple(float(value) for value in base_point_values),
        )
        try:
            mirrored = owner.mirror(plane, base_point)
            source_excess = owner.cut(mirrored)
            mirror_excess = mirrored.cut(owner)
        except Exception:  # noqa: BLE001 - one unusable relation is not fatal
            continue
        mismatch = _volume(source_excess) + _volume(mirror_excess)
        if mismatch <= 1e-7:
            continue
        candidates.append((axis, axis_name, plane, coordinate, mismatch / volume))
    return tuple(candidates)


def _comparison_handles(
    target_handles: list[str],
    reference_candidates: list[str],
    feature_by_handle: dict[str, Any],
    axis: int,
    coordinate: float,
) -> tuple[tuple[str, ...], str, float] | None:
    """Match each target edge to its nearest reflected opposite-side edge."""

    if not reference_candidates:
        return None
    matches: list[str] = []
    errors: list[float] = []
    representative = max(
        target_handles,
        key=lambda handle: (feature_by_handle[handle].length_mm or 0.0, handle),
    )
    representative_match = ""
    for target in target_handles:
        center = list(feature_by_handle[target].center_xyz_mm)
        center[axis] = 2.0 * coordinate - center[axis]
        target_length = feature_by_handle[target].length_mm or 0.0

        def score(candidate: str) -> tuple[float, float, str]:
            candidate_feature = feature_by_handle[candidate]
            distance = math.dist(center, candidate_feature.center_xyz_mm)
            length_delta = abs(target_length - (candidate_feature.length_mm or 0.0))
            return distance, length_delta, candidate

        match = min(reference_candidates, key=score)
        error = math.dist(center, feature_by_handle[match].center_xyz_mm)
        if match not in matches:
            matches.append(match)
        errors.append(error)
        if target == representative:
            representative_match = match
    return (
        tuple(matches),
        representative_match or matches[0],
        sum(errors) / len(errors),
    )


def _side_volumes(
    shape: cq.Shape,
    box: cq.BoundBox,
    axis: int,
    coordinate: float,
) -> tuple[float, float]:
    padding = max(float(box.xlen), float(box.ylen), float(box.zlen), 1.0) * 1e-6
    minimum = [
        float(box.xmin) - padding,
        float(box.ymin) - padding,
        float(box.zmin) - padding,
    ]
    maximum = [
        float(box.xmax) + padding,
        float(box.ymax) + padding,
        float(box.zmax) + padding,
    ]
    negative_size = [maximum[index] - minimum[index] for index in range(3)]
    negative_size[axis] = coordinate - minimum[axis]
    positive_origin = list(minimum)
    positive_origin[axis] = coordinate
    positive_size = [maximum[index] - positive_origin[index] for index in range(3)]
    negative_half = cq.Solid.makeBox(
        float(negative_size[0]),
        float(negative_size[1]),
        float(negative_size[2]),
        cq.Vector(*minimum),
    )
    positive_half = cq.Solid.makeBox(
        float(positive_size[0]),
        float(positive_size[1]),
        float(positive_size[2]),
        cq.Vector(*positive_origin),
    )
    return _volume(shape.intersect(negative_half)), _volume(
        shape.intersect(positive_half)
    )


def _connected_edge_clusters(
    handles: list[str],
    edges: dict[str, cq.Edge],
) -> list[list[str]]:
    endpoints = {handle: _edge_endpoints(edges[handle]) for handle in handles}
    remaining = set(handles)
    clusters: list[list[str]] = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        cluster = [seed]
        frontier = [seed]
        while frontier:
            current = frontier.pop()
            connected = [
                candidate
                for candidate in remaining
                if _share_endpoint(endpoints[current], endpoints[candidate])
            ]
            for candidate in connected:
                remaining.remove(candidate)
                frontier.append(candidate)
                cluster.append(candidate)
        clusters.append(sorted(cluster))
    return clusters


def _edge_endpoints(edge: cq.Edge) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        (float(vertex.Center().x), float(vertex.Center().y), float(vertex.Center().z))
        for vertex in edge.Vertices()
    )


def _share_endpoint(
    left: tuple[tuple[float, float, float], ...],
    right: tuple[tuple[float, float, float], ...],
) -> bool:
    return any(math.dist(a, b) <= 1e-4 for a in left for b in right)


def _volume(shape: cq.Shape) -> float:
    return sum(float(solid.Volume()) for solid in shape.Solids())


# --------------------------------------------------------------------------
# Named-plane resolution
#
# A request that names a global datum plane ("make the part symmetrical with
# respect to the ZX plane") names something the STEP file does not contain.
# Fusion 360 exports carry no DATUM, CONSTRUCTION_GEOMETRY or SHAPE_ASPECT
# entities, so the plane has to be recovered from the solid.  The MIRROR
# capability's default -- the world origin -- is only one of several offsets
# along the named normal, and on measured sources it is frequently the worst
# one.
# --------------------------------------------------------------------------

SymmetryAxis = Literal["x", "y", "z"]
SymmetryPlaneName = Literal["XY", "XZ", "YZ"]
SymmetryIntent = Literal["complete_symmetry", "mirror_about"]
PlaneOffsetOrigin = Literal["bbox_mid", "centroid", "planar_face", "world_zero"]

#: A named datum plane constrains only its normal, so the resolver's whole
#: search is one-dimensional: "the ZX plane" fixes the normal to Y and leaves
#: the offset free.
_PLANE_NORMAL_AXIS: dict[str, SymmetryAxis] = {"XZ": "y", "YZ": "x", "XY": "z"}
_AXIS_INDEX: dict[SymmetryAxis, int] = {"x": 0, "y": 1, "z": 2}
_AXIS_MIRROR_PLANE: dict[SymmetryAxis, SymmetryPlaneName] = {
    "x": "YZ",
    "y": "XZ",
    "z": "XY",
}

#: Overlap below this fraction means the mirrored copy shares (almost) no
#: material with the original, so the plane is a bounding face rather than a
#: symmetry plane.
#:
#: [COMPUTED] Measured on the request-6 source
#: ``B7A2N74ZJBF9MZHU_1770167964.8837814.step``: the two y bounding faces
#: (y=0 and y=15) both score exactly ``0.0`` while the lowest overlap of any
#: plane that actually cuts the solid is ``0.0655`` (x=10).  The threshold sits
#: inside that empty band, leaving five percentage points of margin for sliver
#: intersections that a boolean can report as a tiny positive volume.
DEGENERATE_OVERLAP_FRACTION = 0.05

#: Overlap at or above this fraction means the solid is already symmetric about
#: the plane, so a "make it symmetric" edit has nothing to add there.
#:
#: [COMPUTED] Mirroring an exactly symmetric solid and intersecting it with
#: itself returns ``1.000000000000`` for a box, an offset box, an all-edge
#: filleted box and a cylinder -- OpenCascade introduces no measurable drift.
#: The highest *near*-symmetric overlap measured on the request-6 source is
#: ``0.99154`` (x=0).  The threshold sits in the gap between them.
UNITY_OVERLAP_FRACTION = 0.995

#: Two candidate offsets closer than this are the same plane.  Scale-relative
#: so a large part cannot collapse genuinely distinct offsets; the smallest
#: distinct offset gap measured on the request-6 source is ``0.0935 mm``.
_OFFSET_DEDUPE_TOLERANCE_MM = 1e-6

#: ``1 - 1e-4`` is about 0.81 degrees, which absorbs STEP export noise without
#: admitting a face that is merely nearly parallel to the named normal.
_AXIS_PARALLEL_COSINE = 1.0 - 1e-4

#: A shape below this volume cannot produce a meaningful overlap ratio.
_MINIMUM_RESOLVER_VOLUME_MM3 = 1e-9

#: "Make it symmetric" is a completion request; "mirror it" is a transform
#: request.  Only the first implies the requester expects the current geometry
#: to be *changed* into symmetry, which is what makes an already-unity plane the
#: wrong answer for it.
_COMPLETE_SYMMETRY_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmakes?\b[^.;]{0,80}?\bsymmetr(?:ic|ical|y)\b"),
    re.compile(
        r"\bsymmetr(?:ic|ical)\b[^.;]{0,40}?\b(?:with respect to|about|across|around)\b"
    ),
)


class PlaneCandidate(StrictModel):
    """One measured offset along the named plane's normal axis."""

    axis: SymmetryAxis
    offset_mm: float
    overlap_fraction: float
    origin: PlaneOffsetOrigin
    degenerate: bool


class ResolvedSymmetryPlane(StrictModel):
    """The chosen datum plane and the full ranked evidence behind it."""

    plane: SymmetryPlaneName
    axis: SymmetryAxis
    base_point_xyz_mm: Vector3
    overlap_fraction: float
    intent: SymmetryIntent
    rationale: str
    candidates: tuple[PlaneCandidate, ...]


def symmetry_intent_from_request(instruction: str) -> SymmetryIntent:
    """Classify what a request wants from a mirror plane.

    ``"make the part symmetrical with respect to ZX plane"`` asks for the plane
    the part is *nearly* symmetric about, because the edit exists to close the
    remaining gap.  ``"mirror the bracket about the XY plane"`` asks for the
    best available symmetry plane with no such exclusion.  Unrecognised text
    falls back to ``"mirror_about"``, the operation's own literal meaning.

    Keep every cue here so the mapping stays testable and extensible.
    """

    text = instruction.casefold()
    if any(pattern.search(text) for pattern in _COMPLETE_SYMMETRY_CUES):
        return "complete_symmetry"
    if "mirror" in text:
        return "mirror_about"
    if "symmetr" in text:
        return "complete_symmetry"
    return "mirror_about"


def resolve_symmetry_plane(
    shape: cq.Shape,
    plane: str,
    *,
    intent: str = "complete_symmetry",
) -> ResolvedSymmetryPlane | None:
    """Recover the offset of a named datum plane from the solid itself.

    Enumerates the bbox mid-plane, the volume-weighted centroid, world zero and
    every distinct planar-face offset whose normal is parallel to the named
    plane's normal, mirrors the solid about each and scores it as
    ``volume(mirror INTERSECT original) / volume(original)``.

    Returns ``None`` when the plane name is unknown, the shape carries no usable
    volume, or no candidate clears :data:`DEGENERATE_OVERLAP_FRACTION`.  Every
    kernel call is guarded, so a shape whose booleans all fail yields ``None``
    rather than an exception: a resolver that raises would convert a missing
    assumption into a lost candidate, and a missing candidate scores 0.0.
    """

    axis = _PLANE_NORMAL_AXIS.get(plane.strip().upper() if plane else "")
    if axis is None:
        return None
    plane_name = cast(SymmetryPlaneName, plane.strip().upper())
    resolved_intent: SymmetryIntent = (
        "mirror_about" if intent == "mirror_about" else "complete_symmetry"
    )
    base_volume = _guarded_volume(shape)
    if base_volume <= _MINIMUM_RESOLVER_VOLUME_MM3:
        return None

    measured = [
        PlaneCandidate(
            axis=axis,
            offset_mm=offset,
            overlap_fraction=_mirror_overlap_fraction(shape, axis, offset, base_volume),
            origin=origin,
            degenerate=False,
        )
        for offset, origin in _candidate_offsets(shape, axis)
    ]
    if not measured:
        return None
    candidates = tuple(
        sorted(
            (
                candidate.model_copy(
                    update={
                        "degenerate": candidate.overlap_fraction
                        < DEGENERATE_OVERLAP_FRACTION
                    }
                )
                for candidate in measured
            ),
            key=lambda candidate: (-candidate.overlap_fraction, candidate.offset_mm),
        )
    )
    usable = [candidate for candidate in candidates if not candidate.degenerate]
    if not usable:
        return None

    incomplete = [
        candidate
        for candidate in usable
        if candidate.overlap_fraction < UNITY_OVERLAP_FRACTION
    ]
    if resolved_intent == "complete_symmetry" and incomplete:
        chosen = incomplete[0]
        reason = (
            f"{plane_name} normal is {axis}; the part is {chosen.overlap_fraction:.4f} "
            f"symmetric about {axis}={chosen.offset_mm:.6f} mm "
            f"({chosen.origin}), the highest non-degenerate overlap still below "
            f"{UNITY_OVERLAP_FRACTION}, so that is the plane the requested "
            "symmetry completes."
        )
    elif resolved_intent == "complete_symmetry":
        chosen = usable[0]
        reason = (
            f"{plane_name} normal is {axis}; every non-degenerate candidate is "
            f"already at or above {UNITY_OVERLAP_FRACTION} overlap, so the part is "
            f"already symmetric about {axis}={chosen.offset_mm:.6f} mm "
            f"({chosen.origin}) and this edit has nothing to complete."
        )
    else:
        chosen = usable[0]
        reason = (
            f"{plane_name} normal is {axis}; {axis}={chosen.offset_mm:.6f} mm "
            f"({chosen.origin}) is the highest non-degenerate overlap "
            f"({chosen.overlap_fraction:.4f}) for a plain mirror."
        )
    degenerate_note = ", ".join(
        f"{axis}={candidate.offset_mm:.6f} ({candidate.origin})"
        for candidate in candidates
        if candidate.degenerate
    )
    if degenerate_note:
        reason += f" Rejected as degenerate: {degenerate_note}."

    base_point = [0.0, 0.0, 0.0]
    base_point[_AXIS_INDEX[axis]] = chosen.offset_mm
    return ResolvedSymmetryPlane(
        plane=plane_name,
        axis=axis,
        base_point_xyz_mm=(base_point[0], base_point[1], base_point[2]),
        overlap_fraction=chosen.overlap_fraction,
        intent=resolved_intent,
        rationale=reason,
        candidates=candidates,
    )


def _candidate_offsets(
    shape: cq.Shape,
    axis: SymmetryAxis,
) -> tuple[tuple[float, PlaneOffsetOrigin], ...]:
    """Propose every offset worth measuring, first proposal wins a tie.

    ``world_zero`` is proposed before the planar faces so that the offset the
    MIRROR capability would otherwise have defaulted to always appears in the
    evidence under that name, even when a bounding face sits on it.
    """

    index = _AXIS_INDEX[axis]
    proposals: list[tuple[float, PlaneOffsetOrigin]] = []
    box = _guarded_bounding_box(shape)
    span = 1.0
    if box is not None:
        minima = (float(box.xmin), float(box.ymin), float(box.zmin))
        maxima = (float(box.xmax), float(box.ymax), float(box.zmax))
        span = max(float(box.xlen), float(box.ylen), float(box.zlen), 1.0)
        proposals.append(((minima[index] + maxima[index]) / 2.0, "bbox_mid"))
    centroid = _guarded_centroid(shape)
    if centroid is not None:
        proposals.append((centroid[index], "centroid"))
    proposals.append((0.0, "world_zero"))
    proposals.extend(
        (offset, "planar_face") for offset in _planar_face_offsets(shape, axis)
    )

    tolerance = max(_OFFSET_DEDUPE_TOLERANCE_MM, span * _OFFSET_DEDUPE_TOLERANCE_MM)
    kept: list[tuple[float, PlaneOffsetOrigin]] = []
    for offset, origin in proposals:
        if any(abs(offset - existing) <= tolerance for existing, _ in kept):
            continue
        kept.append((offset, origin))
    return tuple(kept)


def _planar_face_offsets(shape: cq.Shape, axis: SymmetryAxis) -> tuple[float, ...]:
    """Return each distinct planar-face offset whose normal follows ``axis``."""

    index = _AXIS_INDEX[axis]
    try:
        faces = list(shape.Faces())
    except Exception:  # noqa: BLE001 - an unreadable shell is not fatal here
        return ()
    offsets: list[float] = []
    for face in faces:
        try:
            if face.geomType() != "PLANE":
                continue
            normal = face.normalAt()
            components = (float(normal.x), float(normal.y), float(normal.z))
            if abs(components[index]) < _AXIS_PARALLEL_COSINE:
                continue
            center = face.Center()
            offsets.append(float((center.x, center.y, center.z)[index]))
        except Exception:  # noqa: BLE001 - one unusable face is not fatal
            continue
    return tuple(sorted(offsets))


def _mirror_overlap_fraction(
    shape: cq.Shape,
    axis: SymmetryAxis,
    offset: float,
    base_volume: float,
) -> float:
    """Score one plane; a failed boolean scores 0.0 and never raises."""

    base_point = [0.0, 0.0, 0.0]
    base_point[_AXIS_INDEX[axis]] = offset
    try:
        mirrored = shape.mirror(
            _AXIS_MIRROR_PLANE[axis],
            (base_point[0], base_point[1], base_point[2]),
        )
        shared = mirrored.intersect(shape)
    except Exception:  # noqa: BLE001 - a failed candidate is evidence, not a stop
        return 0.0
    volume = _guarded_volume(shared)
    if volume <= 0.0 or base_volume <= 0.0:
        return 0.0
    return min(volume / base_volume, 1.0)


def _guarded_volume(shape: cq.Shape) -> float:
    try:
        return _volume(shape)
    except Exception:  # noqa: BLE001 - an unmeasurable shape scores nothing
        return 0.0


def _guarded_bounding_box(shape: cq.Shape) -> cq.BoundBox | None:
    try:
        return shape.BoundingBox()
    except Exception:  # noqa: BLE001 - fall back to the remaining proposals
        return None


def _guarded_centroid(shape: cq.Shape) -> Vector3 | None:
    """Volume-weighted centroid; ``Shape.Center`` raises on some compounds."""

    try:
        solids = list(shape.Solids())
        total = sum(float(solid.Volume()) for solid in solids)
        if total <= _MINIMUM_RESOLVER_VOLUME_MM3:
            return None
        centers = [(float(solid.Volume()), solid.Center()) for solid in solids]
    except Exception:  # noqa: BLE001 - fall back to the remaining proposals
        return None
    return (
        sum(volume * float(center.x) for volume, center in centers) / total,
        sum(volume * float(center.y) for volume, center in centers) / total,
        sum(volume * float(center.z) for volume, center in centers) / total,
    )


# --------------------------------------------------------------------------
# Odd-one-out by symmetry
#
# Two measured Public-48 failures share one shape.  Request 10 ("one of the
# long edges of the blade does not have a radius") and request 16 ("left side
# of the whistle is missing radii ... radii must be same as the ones on the
# other side") both name a target by what it is NOT: the member of a repeated
# or mirrored family that differs from its siblings.  Neither request carries
# the information needed to pick the edge, and request 16 does not even carry
# the radius -- both are recoverable from the solid alone.
#
# The detector states that as one geometric rule.  A convex corner is either
# sharp (two faces meeting at a non-zero dihedral) or blended (the two faces
# separated by a rolling-ball surface tangent to both).  Under a symmetry
# operation that maps the solid to itself, a sharp corner should map onto a
# corner of the same finish.  When it instead maps into the void a blend
# carved out, the corner is the odd one out and the blend carries the radius
# the siblings already have.
#
# The map is exact enough to test analytically.  A convex corner of interior
# angle ``theta`` blended with radius ``R`` puts the removed sharp apex at
# ``R * (1 / sin(theta / 2) - 1)`` from the blend surface, so the detector
# predicts that offset from the source corner and measures it at the mirrored
# apex.  It never searches for "an edge that looks similar" -- the offset test
# is what makes a family a family.
# --------------------------------------------------------------------------

OddOneOutKind = Literal["edge", "face"]
BlendKind = Literal["CYLINDER", "SPHERE", "TORUS"]

#: An operation whose mirrored copy shares less than this fraction of the
#: solid's volume describes a different shape, not a different finish.
#:
#: [COMPUTED] A missing blend is a small fraction of a part.  The request-10
#: blade solid loses ``3296.9`` of ``95495.3`` mm3 to its missing round
#: (3.45%) and the request-16 whistle loses ``33515.0`` of ``2297679.5`` mm3
#: (1.46%).  The two solids' true relations measure ``0.913283`` (C2 about Y
#: through the bbox centre) and ``0.932381`` (mirror about z=-395); the best
#: *spurious* near-relation on the blade solid is its airfoil top/bottom
#: mirror at ``0.861855``.  0.90 sits in that gap.
MIN_SYMMETRY_OVERLAP_FRACTION = 0.90

#: Two faces are tangent along a shared edge when their outward normals agree
#: to within ~0.81 degrees.  Kernel-built blends are tangent to machine
#: precision; the slack only absorbs STEP export rounding.
_TANGENT_NORMAL_COSINE = 0.9999

#: How far the measured apex offset may sit from the predicted one.
#:
#: [COMPUTED] On both measured sources every true correspondence lands at
#: ``0.0000`` mm of prediction error, because the mirrored regions are exactly
#: symmetric where they exist at all.  The nearest *false* correspondence is
#: ``0.3529`` mm (whistle, R=30) and ``0.3942`` mm (blade, R=3.175).  A band of
#: ``max(0.01 * R, 0.02 mm)`` is 0.30 mm at R=30 and 0.03 mm at R=3.175, so it
#: keeps every true match with the full 0.0 mm margin and rejects the nearest
#: false match by at least 3.7x.
_BLEND_APEX_RELATIVE_TOLERANCE = 0.01
_BLEND_APEX_ABSOLUTE_TOLERANCE_MM = 0.02

#: A straight edge rounds into a cylinder whose axis is parallel to it, so a
#: cylindrical blend proposed for a LINE edge must line up to ~2.6 degrees.
_BLEND_AXIS_COSINE = 0.999

#: Probe offset used to orient a face normal and to test corner convexity,
#: as a fraction of the solid's bounding-box diagonal.
_CONTAINMENT_PROBE_FRACTION = 1.0e-4

#: Containment tolerance handed to the OpenCascade solid classifier.
_SOLID_CLASSIFIER_TOLERANCE_MM = 1.0e-6

#: Planar-face offsets per axis considered as mirror candidates before the
#: budget in ``max_operations`` applies.  Bounded so an assembly-sized shell
#: cannot turn relation discovery into hundreds of booleans.
_MAX_PLANAR_OFFSETS_PER_AXIS = 8


class OddOneOut(StrictModel):
    """One member of a repeated family whose finish differs from its siblings.

    ``handle`` matches the handle :func:`~.observer.inspect_step` assigns to
    the same sub-shape, so a caller can hand it straight to a target contract.
    ``sibling_radius_mm`` is the radius the siblings already carry, measured
    from their blend surface rather than parsed out of the request.
    """

    kind: OddOneOutKind
    handle: str
    family_handles: tuple[str, ...]
    difference: str
    sibling_radius_mm: float | None
    confidence: float
    symmetry: str
    symmetry_overlap: float


@dataclass(frozen=True, slots=True)
class _SymmetryOperation:
    """An involutive axis-aligned mirror or half-turn, with its overlap score."""

    label: str
    overlap: float
    signs: tuple[float, float, float]
    translation: tuple[float, float, float]

    def point(self, value: Vector3) -> Vector3:
        return (
            self.signs[0] * value[0] + self.translation[0],
            self.signs[1] * value[1] + self.translation[1],
            self.signs[2] * value[2] + self.translation[2],
        )

    def direction(self, value: Vector3) -> Vector3:
        return (
            self.signs[0] * value[0],
            self.signs[1] * value[1],
            self.signs[2] * value[2],
        )


@dataclass(slots=True)
class _BlendFace:
    """A rolling-ball face that is tangent to at least one neighbour."""

    handle: str
    kind: BlendKind
    radius_mm: float
    location: Vector3
    axis: Vector3 | None
    major_radius_mm: float | None
    bounds: tuple[float, float, float, float, float, float]
    seams: list[tuple[str, Vector3 | None]]

    def surface_distance(self, point: Vector3) -> float:
        """Distance from ``point`` to this face's untrimmed analytic surface."""

        if self.kind == "SPHERE":
            return abs(math.dist(point, self.location) - self.radius_mm)
        axis = self.axis or (0.0, 0.0, 1.0)
        offset = [point[index] - self.location[index] for index in range(3)]
        height = sum(offset[index] * axis[index] for index in range(3))
        radial = math.sqrt(
            max(0.0, sum(value * value for value in offset) - height * height)
        )
        if self.kind == "CYLINDER":
            return abs(radial - self.radius_mm)
        major = self.major_radius_mm or 0.0
        return abs(math.hypot(radial - major, height) - self.radius_mm)

    def near_bounds(self, point: Vector3, padding: float) -> bool:
        """Reject an apex that projects outside the trimmed face's extent."""

        return all(
            self.bounds[index] - padding
            <= point[index]
            <= self.bounds[3 + index] + padding
            for index in range(3)
        )


@dataclass(slots=True)
class _SharpEdge:
    """A convex edge whose two host faces meet at a measurable dihedral."""

    handle: str
    geometry_type: str
    length_mm: float
    midpoint: Vector3
    direction: Vector3 | None
    interior_angle_deg: float
    host_face_handles: tuple[str, ...]


@dataclass(slots=True)
class _Match:
    sharp: _SharpEdge
    blend: _BlendFace
    operation: _SymmetryOperation
    measured_mm: float
    expected_mm: float
    tolerance_mm: float
    siblings: tuple[str, ...]

    @property
    def confidence(self) -> float:
        """Deterministic ranking score, not a calibrated probability.

        It combines how symmetric the solid actually is, how exactly the
        predicted apex offset was met, and how many siblings back the family
        up.  Ranking is the only thing it is fit for.
        """

        error = abs(self.measured_mm - self.expected_mm)
        agreement = 1.0 - min(1.0, error / self.tolerance_mm)
        family = min(len(self.siblings), 3) / 3.0
        score = self.operation.overlap * (0.60 + 0.25 * agreement + 0.15 * family)
        return round(min(1.0, max(0.0, score)), 6)


def find_symmetry_odd_ones_out(
    shape: cq.Shape,
    *,
    plane: str | ResolvedSymmetryPlane | None = None,
    kind: OddOneOutKind = "edge",
    max_solids: int = 8,
    max_operations: int = 48,
) -> tuple[OddOneOut, ...]:
    """Find the members of a mirrored or repeated family that lack a blend.

    Runs per solid: each solid's own near-symmetries are searched, because a
    multi-body source is rarely symmetric as a whole (the request-10 propeller
    scores ``0.42`` as a compound and ``0.913`` on the blade solid alone).

    ``plane`` restricts the search to mirrors about one named datum plane and
    is resolved with :func:`resolve_symmetry_plane`, whose full ranked
    candidate list is used rather than only its single choice: the resolver
    answers "which offset does the request mean", which is a different
    question from "which offset does the finish evidence agree with".
    ``plane=None`` searches axis-aligned mirrors and half-turns instead.

    ``kind="face"`` lifts the same evidence to the faces that host the sharp
    edges, which is the useful form when a whole side is missing its radii.

    Only convex corners are reported.  A concave blend puts its removed apex
    inside the material, where an exactly symmetric neighbour is
    indistinguishable from a missing one, so concave families are out of scope
    rather than guessed at.
    """

    if kind not in ("edge", "face"):
        raise ValueError("kind must be 'edge' or 'face'")
    if max_solids < 1:
        raise ValueError("max_solids must be at least 1")
    if max_operations < 1:
        raise ValueError("max_operations must be at least 1")

    edge_handles = _handle_index("edge", shape.Edges())
    face_handles = _handle_index("face", shape.Faces())
    solids = sorted(
        _guarded_solids(shape),
        key=lambda solid: (-_guarded_volume(solid), _center_key(solid)),
    )[:max_solids]

    matches: list[_Match] = []
    for solid in solids:
        matches.extend(
            _solid_odd_ones_out(
                solid,
                edge_handles,
                face_handles,
                plane,
                max_operations,
            )
        )
    if kind == "edge":
        return _edge_findings(matches)
    return _face_findings(matches)


def _solid_odd_ones_out(
    solid: cq.Shape,
    edge_handles: dict[Any, str],
    face_handles: dict[Any, str],
    plane: str | ResolvedSymmetryPlane | None,
    max_operations: int,
) -> list[_Match]:
    operations = _symmetry_operations(solid, plane, max_operations)
    if not operations:
        return []
    classified = _classify_finish(solid, edge_handles, face_handles)
    if classified is None:
        return []
    blends, sharps, inside = classified
    if not blends or not sharps:
        return []

    best: dict[str, _Match] = {}
    for operation in operations:
        for sharp in sharps:
            apex = operation.point(sharp.midpoint)
            if inside(apex):
                continue
            half = math.radians(sharp.interior_angle_deg / 2.0)
            if math.sin(half) <= 0.0:
                continue
            for blend in blends:
                match = _match_blend(sharp, blend, operation, apex, half)
                if match is None:
                    continue
                current = best.get(sharp.handle)
                if current is None or _match_rank(match) < _match_rank(current):
                    best[sharp.handle] = match
    return list(best.values())


def _match_blend(
    sharp: _SharpEdge,
    blend: _BlendFace,
    operation: _SymmetryOperation,
    apex: Vector3,
    half_angle_rad: float,
) -> _Match | None:
    """Test one blend as the sibling finish the sharp corner should have had."""

    radius = blend.radius_mm
    tolerance = max(
        _BLEND_APEX_RELATIVE_TOLERANCE * radius,
        _BLEND_APEX_ABSOLUTE_TOLERANCE_MM,
    )
    expected = radius * (1.0 / math.sin(half_angle_rad) - 1.0)
    if expected <= tolerance:
        # A corner this flat puts its blended apex within measurement noise of
        # the surface, so "already symmetric" and "missing a blend" cannot be
        # told apart.  Report neither.
        return None
    if not blend.near_bounds(apex, expected + tolerance):
        return None
    measured = blend.surface_distance(apex)
    if abs(measured - expected) > tolerance:
        return None
    mirrored = (
        operation.direction(sharp.direction) if sharp.direction is not None else None
    )
    if mirrored is not None and blend.kind == "CYLINDER" and blend.axis is not None:
        alignment = abs(sum(mirrored[i] * blend.axis[i] for i in range(3)))
        if alignment < _BLEND_AXIS_COSINE:
            return None
    return _Match(
        sharp=sharp,
        blend=blend,
        operation=operation,
        measured_mm=measured,
        expected_mm=expected,
        tolerance_mm=tolerance,
        siblings=_siblings(blend, mirrored),
    )


def _siblings(blend: _BlendFace, mirrored: Vector3 | None) -> tuple[str, ...]:
    """Return the blend's tangent seams, preferring the parallel ones."""

    if mirrored is not None:
        parallel = sorted(
            handle
            for handle, direction in blend.seams
            if direction is not None
            and abs(sum(mirrored[i] * direction[i] for i in range(3)))
            >= _BLEND_AXIS_COSINE
        )
        if parallel:
            return tuple(parallel)
    return tuple(sorted(handle for handle, _ in blend.seams))


def _match_rank(match: _Match) -> tuple[float, float, float, str]:
    return (
        abs(match.measured_mm - match.expected_mm),
        -match.operation.overlap,
        -match.blend.radius_mm,
        match.blend.handle,
    )


def _edge_findings(matches: Sequence[_Match]) -> tuple[OddOneOut, ...]:
    findings = [
        OddOneOut(
            kind="edge",
            handle=match.sharp.handle,
            family_handles=match.siblings,
            difference=(
                f"sharp {match.sharp.interior_angle_deg:.1f}-degree convex "
                f"{match.sharp.geometry_type} edge "
                f"({match.sharp.length_mm:.3f} mm) while {len(match.siblings)} "
                f"sibling seam(s) across {match.operation.label} are tangent to "
                f"an R{match.blend.radius_mm:.3f} mm {match.blend.kind} blend; "
                f"mirrored apex sits {match.measured_mm:.4f} mm from that blend "
                f"against {match.expected_mm:.4f} mm predicted for the radius"
            ),
            sibling_radius_mm=round(match.blend.radius_mm, 6),
            confidence=match.confidence,
            symmetry=match.operation.label,
            symmetry_overlap=round(match.operation.overlap, 6),
        )
        for match in matches
    ]
    return tuple(sorted(findings, key=lambda item: (-item.confidence, item.handle)))


def _face_findings(matches: Sequence[_Match]) -> tuple[OddOneOut, ...]:
    """Lift edge evidence onto the faces whose boundary lacks the blend."""

    grouped: dict[str, list[_Match]] = {}
    for match in matches:
        for handle in match.sharp.host_face_handles:
            grouped.setdefault(handle, []).append(match)
    findings: list[OddOneOut] = []
    for handle, group in grouped.items():
        leader = min(group, key=_match_rank)
        radii = sorted({round(item.blend.radius_mm, 6) for item in group})
        findings.append(
            OddOneOut(
                kind="face",
                handle=handle,
                family_handles=tuple(sorted({item.blend.handle for item in group})),
                difference=(
                    f"{len(group)} boundary edge(s) of this face are sharp while "
                    f"their {leader.operation.label} counterparts are tangent to "
                    f"blends of radius "
                    f"{', '.join(f'R{value:.3f} mm' for value in radii)}"
                ),
                sibling_radius_mm=round(leader.blend.radius_mm, 6),
                confidence=max(item.confidence for item in group),
                symmetry=leader.operation.label,
                symmetry_overlap=round(leader.operation.overlap, 6),
            )
        )
    return tuple(sorted(findings, key=lambda item: (-item.confidence, item.handle)))


# --------------------------------------------------------------------------
# Symmetry operation discovery
# --------------------------------------------------------------------------


def _symmetry_operations(
    solid: cq.Shape,
    plane: str | ResolvedSymmetryPlane | None,
    max_operations: int,
) -> tuple[_SymmetryOperation, ...]:
    """Score the axis-aligned relations this solid is nearly invariant under."""

    base_volume = _guarded_volume(solid)
    if base_volume <= _MINIMUM_RESOLVER_VOLUME_MM3:
        return ()
    if plane is not None:
        return _named_plane_operations(solid, plane, base_volume, max_operations)

    box = _guarded_bounding_box(solid)
    if box is None:
        return ()
    midpoint = (
        (float(box.xmin) + float(box.xmax)) / 2.0,
        (float(box.ymin) + float(box.ymax)) / 2.0,
        (float(box.zmin) + float(box.zmax)) / 2.0,
    )
    centroid = _guarded_centroid(solid) or midpoint

    operations: list[_SymmetryOperation] = []
    budget = max_operations
    for axis in ("x", "y", "z"):
        index = _AXIS_INDEX[axis]
        offsets = _bounded_offsets(solid, axis)
        for offset, origin in offsets:
            if budget <= 0:
                break
            budget -= 1
            overlap = _mirror_overlap_fraction(solid, axis, offset, base_volume)
            if overlap < MIN_SYMMETRY_OVERLAP_FRACTION:
                continue
            signs = [1.0, 1.0, 1.0]
            signs[index] = -1.0
            translation = [0.0, 0.0, 0.0]
            translation[index] = 2.0 * offset
            operations.append(
                _SymmetryOperation(
                    label=(
                        f"mirror_{_AXIS_MIRROR_PLANE[axis]}@{axis}="
                        f"{offset:.6f}({origin})"
                    ),
                    overlap=overlap,
                    signs=(signs[0], signs[1], signs[2]),
                    translation=(translation[0], translation[1], translation[2]),
                )
            )
        seen: set[tuple[float, float]] = set()
        for label, source in (("bbox_mid", midpoint), ("centroid", centroid)):
            others = [value for value in range(3) if value != index]
            key = (
                round(source[others[0]], 9),
                round(source[others[1]], 9),
            )
            if key in seen or budget <= 0:
                continue
            seen.add(key)
            budget -= 1
            overlap = _half_turn_overlap_fraction(solid, axis, key, base_volume)
            if overlap < MIN_SYMMETRY_OVERLAP_FRACTION:
                continue
            signs = [-1.0, -1.0, -1.0]
            signs[index] = 1.0
            translation = [0.0, 0.0, 0.0]
            translation[others[0]] = 2.0 * key[0]
            translation[others[1]] = 2.0 * key[1]
            operations.append(
                _SymmetryOperation(
                    label=(
                        f"half_turn_{axis.upper()}@{key[0]:.6f},{key[1]:.6f}({label})"
                    ),
                    overlap=overlap,
                    signs=(signs[0], signs[1], signs[2]),
                    translation=(translation[0], translation[1], translation[2]),
                )
            )
    return tuple(sorted(operations, key=lambda item: (-item.overlap, item.label)))


def _named_plane_operations(
    solid: cq.Shape,
    plane: str | ResolvedSymmetryPlane,
    base_volume: float,
    max_operations: int,
) -> tuple[_SymmetryOperation, ...]:
    """Mirror operations along one named datum plane's normal only."""

    if isinstance(plane, ResolvedSymmetryPlane):
        resolved: ResolvedSymmetryPlane | None = plane
        axis = plane.axis
    else:
        resolved = resolve_symmetry_plane(solid, plane)
        axis = _PLANE_NORMAL_AXIS.get(plane.strip().upper() if plane else "")
        if axis is None:
            return ()
    index = _AXIS_INDEX[axis]
    if resolved is not None:
        measured = [
            (candidate.offset_mm, candidate.overlap_fraction, candidate.origin)
            for candidate in resolved.candidates
        ]
    else:
        measured = [
            (
                offset,
                _mirror_overlap_fraction(solid, axis, offset, base_volume),
                origin,
            )
            for offset, origin in _bounded_offsets(solid, axis)
        ]
    operations: list[_SymmetryOperation] = []
    for offset, overlap, origin in measured[:max_operations]:
        if overlap < MIN_SYMMETRY_OVERLAP_FRACTION:
            continue
        signs = [1.0, 1.0, 1.0]
        signs[index] = -1.0
        translation = [0.0, 0.0, 0.0]
        translation[index] = 2.0 * offset
        operations.append(
            _SymmetryOperation(
                label=(
                    f"mirror_{_AXIS_MIRROR_PLANE[axis]}@{axis}={offset:.6f}({origin})"
                ),
                overlap=overlap,
                signs=(signs[0], signs[1], signs[2]),
                translation=(translation[0], translation[1], translation[2]),
            )
        )
    return tuple(sorted(operations, key=lambda item: (-item.overlap, item.label)))


def _bounded_offsets(
    solid: cq.Shape,
    axis: SymmetryAxis,
) -> tuple[tuple[float, PlaneOffsetOrigin], ...]:
    """``_candidate_offsets`` with the planar-face tail capped."""

    proposals = _candidate_offsets(solid, axis)
    anchors = [item for item in proposals if item[1] != "planar_face"]
    faces = [item for item in proposals if item[1] == "planar_face"]
    return tuple(anchors + faces[:_MAX_PLANAR_OFFSETS_PER_AXIS])


def _half_turn_overlap_fraction(
    solid: cq.Shape,
    axis: SymmetryAxis,
    through: tuple[float, float],
    base_volume: float,
) -> float:
    """Score a 180-degree rotation; a failed boolean scores 0.0 and never raises."""

    index = _AXIS_INDEX[axis]
    others = [value for value in range(3) if value != index]
    origin = [0.0, 0.0, 0.0]
    origin[others[0]] = through[0]
    origin[others[1]] = through[1]
    direction = [0.0, 0.0, 0.0]
    direction[index] = 1.0
    start = cq.Vector(origin[0], origin[1], origin[2])
    end = start + cq.Vector(direction[0], direction[1], direction[2])
    try:
        rotated = solid.rotate(start, end, 180.0)
        shared = rotated.intersect(solid)
    except Exception:  # noqa: BLE001 - a failed candidate is evidence, not a stop
        return 0.0
    volume = _guarded_volume(shared)
    if volume <= 0.0 or base_volume <= 0.0:
        return 0.0
    return min(volume / base_volume, 1.0)


# --------------------------------------------------------------------------
# Finish classification
# --------------------------------------------------------------------------


def _classify_finish(
    solid: cq.Shape,
    edge_handles: dict[Any, str],
    face_handles: dict[Any, str],
) -> tuple[list[_BlendFace], list[_SharpEdge], Any] | None:
    """Split one solid's edges into tangent blend seams and sharp convex corners."""

    box = _guarded_bounding_box(solid)
    if box is None:
        return None
    diagonal = math.dist(
        (float(box.xmin), float(box.ymin), float(box.zmin)),
        (float(box.xmax), float(box.ymax), float(box.zmax)),
    )
    if diagonal <= 0.0:
        return None
    probe = diagonal * _CONTAINMENT_PROBE_FRACTION
    try:
        inside = _containment_probe(solid)
        adjacency = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(
            solid.wrapped, TopAbs_EDGE, TopAbs_FACE, adjacency
        )
        edges = list(solid.Edges())
    except Exception:  # noqa: BLE001 - an unreadable solid contributes nothing
        return None

    blends: dict[str, _BlendFace] = {}
    sharps: list[_SharpEdge] = []
    for edge in edges:
        record = _edge_finish(edge, adjacency, inside, probe, edge_handles)
        if record is None:
            continue
        handle, faces, normals, direction = record
        agreement = sum(normals[0][i] * normals[1][i] for i in range(3))
        if agreement >= _TANGENT_NORMAL_COSINE:
            for face in faces:
                _register_blend(face, handle, direction, face_handles, blends)
            continue
        midpoint = _edge_midpoint(edge)
        if midpoint is None:
            continue
        outward = tuple(
            midpoint[i] + probe * (normals[0][i] - normals[1][i]) for i in range(3)
        )
        if inside((outward[0], outward[1], outward[2])):
            continue  # concave corner: out of scope, see the public docstring
        interior = 180.0 - math.degrees(math.acos(max(-1.0, min(1.0, agreement))))
        host_handles = tuple(
            sorted(
                handle_value
                for handle_value in (
                    face_handles.get(face.wrapped.TShape()) for face in faces
                )
                if handle_value is not None
            )
        )
        sharps.append(
            _SharpEdge(
                handle=handle,
                geometry_type=str(edge.geomType()),
                length_mm=float(edge.Length()),
                midpoint=midpoint,
                direction=direction,
                interior_angle_deg=interior,
                host_face_handles=host_handles,
            )
        )
    ordered = sorted(blends.values(), key=lambda item: item.handle)
    return ordered, sorted(sharps, key=lambda item: item.handle), inside


def _edge_finish(
    edge: cq.Edge,
    adjacency: Any,
    inside: Any,
    probe: float,
    edge_handles: dict[Any, str],
) -> tuple[str, list[cq.Face], tuple[Vector3, Vector3], Vector3 | None] | None:
    """Return the edge handle, its two hosts, outward normals and direction."""

    handle = edge_handles.get(edge.wrapped.TShape())
    if handle is None:
        return None
    try:
        faces = [cq.Face(item) for item in adjacency.FindFromKey(edge.wrapped)]
    except Exception:  # noqa: BLE001 - a seam without two hosts is not a corner
        return None
    if len(faces) != 2:
        return None
    midpoint = _edge_midpoint(edge)
    if midpoint is None:
        return None
    normals: list[Vector3] = []
    for face in faces:
        normal = _outward_normal(face, midpoint, inside, probe)
        if normal is None:
            return None
        normals.append(normal)
    return handle, faces, (normals[0], normals[1]), _edge_direction(edge)


def _outward_normal(
    face: cq.Face,
    point: Vector3,
    inside: Any,
    probe: float,
) -> Vector3 | None:
    """Face normal at ``point``, flipped so it points out of the material."""

    try:
        raw = face.normalAt(cq.Vector(point[0], point[1], point[2]))
    except Exception:  # noqa: BLE001 - an unusable host is not fatal
        return None
    normal = (float(raw.x), float(raw.y), float(raw.z))
    ahead = tuple(point[i] + probe * normal[i] for i in range(3))
    behind = tuple(point[i] - probe * normal[i] for i in range(3))
    outside_ahead = not inside((ahead[0], ahead[1], ahead[2]))
    outside_behind = not inside((behind[0], behind[1], behind[2]))
    if outside_ahead and not outside_behind:
        return normal
    if outside_behind and not outside_ahead:
        return (-normal[0], -normal[1], -normal[2])
    return None


def _register_blend(
    face: cq.Face,
    seam_handle: str,
    seam_direction: Vector3 | None,
    face_handles: dict[Any, str],
    blends: dict[str, _BlendFace],
) -> None:
    """Record ``face`` as a blend because it is tangent along ``seam_handle``."""

    handle = face_handles.get(face.wrapped.TShape())
    if handle is None:
        return
    existing = blends.get(handle)
    if existing is not None:
        existing.seams.append((seam_handle, seam_direction))
        return
    surface = _rolling_ball_surface(face)
    if surface is None:
        return
    kind, radius, location, axis, major = surface
    box = _guarded_bounding_box(face)
    if box is None or radius <= 0.0:
        return
    blends[handle] = _BlendFace(
        handle=handle,
        kind=kind,
        radius_mm=radius,
        location=location,
        axis=axis,
        major_radius_mm=major,
        bounds=(
            float(box.xmin),
            float(box.ymin),
            float(box.zmin),
            float(box.xmax),
            float(box.ymax),
            float(box.zmax),
        ),
        seams=[(seam_handle, seam_direction)],
    )


def _rolling_ball_surface(
    face: cq.Face,
) -> tuple[BlendKind, float, Vector3, Vector3 | None, float | None] | None:
    """Describe a cylinder, sphere or torus analytically; other types are None."""

    try:
        adaptor = BRepAdaptor_Surface(face.wrapped)
        surface_type = adaptor.GetType()
        if surface_type == GeomAbs_Cylinder:
            cylinder = adaptor.Cylinder()
            axis = cylinder.Axis()
            return (
                "CYLINDER",
                float(cylinder.Radius()),
                _gp_point(axis.Location()),
                _gp_direction(axis.Direction()),
                None,
            )
        if surface_type == GeomAbs_Sphere:
            sphere = adaptor.Sphere()
            return (
                "SPHERE",
                float(sphere.Radius()),
                _gp_point(sphere.Location()),
                None,
                None,
            )
        if surface_type == GeomAbs_Torus:
            torus = adaptor.Torus()
            axis = torus.Axis()
            return (
                "TORUS",
                float(torus.MinorRadius()),
                _gp_point(axis.Location()),
                _gp_direction(axis.Direction()),
                float(torus.MajorRadius()),
            )
    except Exception:  # noqa: BLE001 - an unreadable surface is not a blend
        return None
    return None


def _containment_probe(solid: cq.Shape) -> Any:
    """Return a reusable point-in-solid oracle for one immutable solid.

    ``cq.Shape.isInside`` rebuilds the classifier on every call, which turns a
    per-edge convexity test into minutes of kernel time on an assembly-sized
    B-rep.  Building it once gives identical answers.
    """

    classifier = BRepClass3d_SolidClassifier(solid.wrapped)

    def inside(point: Vector3) -> bool:
        classifier.Perform(
            gp_Pnt(point[0], point[1], point[2]),
            _SOLID_CLASSIFIER_TOLERANCE_MM,
        )
        return classifier.State() in (TopAbs_IN, TopAbs_ON)

    return inside


def _handle_index(kind: FeatureKind, shapes: Sequence[Any]) -> dict[Any, str]:
    """Map each sub-shape's identity onto the handle the observer would give it."""

    return {
        shape.wrapped.TShape(): handle
        for handle, _, shape in _shape_records(kind, list(shapes))
    }


def _guarded_solids(shape: cq.Shape) -> list[cq.Shape]:
    try:
        return list(shape.Solids())
    except Exception:  # noqa: BLE001 - an unreadable compound yields nothing
        return []


def _center_key(shape: cq.Shape) -> Vector3:
    try:
        center = shape.Center()
    except Exception:  # noqa: BLE001 - only used to break ordering ties
        return (0.0, 0.0, 0.0)
    return (
        round(float(center.x), 6),
        round(float(center.y), 6),
        round(float(center.z), 6),
    )


def _edge_midpoint(edge: cq.Edge) -> Vector3 | None:
    try:
        point = edge.positionAt(0.5)
    except Exception:  # noqa: BLE001 - a degenerate edge has no usable midpoint
        return None
    return (float(point.x), float(point.y), float(point.z))


def _edge_direction(edge: cq.Edge) -> Vector3 | None:
    """Unit direction of a straight edge; curved edges have none."""

    if str(edge.geomType()) != "LINE":
        return None
    try:
        tangent = edge.tangentAt(0.5)
    except Exception:  # noqa: BLE001 - an unusable tangent is not fatal
        return None
    return (float(tangent.x), float(tangent.y), float(tangent.z))


def _gp_point(value: Any) -> Vector3:
    return (float(value.X()), float(value.Y()), float(value.Z()))


def _gp_direction(value: Any) -> Vector3:
    return (float(value.X()), float(value.Y()), float(value.Z()))
