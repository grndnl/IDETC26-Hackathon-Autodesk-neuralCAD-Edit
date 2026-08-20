"""Deterministic STEP observation for the targeted harness."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import cadquery as cq

from .bore_families import (
    canonical_direction,
    coaxial_bore_families,
    cylinder_axis_and_radius,
    cylindrical_surfaces,
)
from .models import (
    BoundingBox,
    EditTask,
    GeometricFeature,
    GeometrySummary,
    SceneSnapshot,
    SourceView,
    Vector3,
)
from .periodicity import detect_periodic_families
from .trace import file_sha256

FeatureKind = Literal["solid", "face", "edge"]


def _vector(value: Any) -> Vector3:
    return (
        round(float(value.x), 6),
        round(float(value.y), 6),
        round(float(value.z), 6),
    )


def _canonical_direction(value: Any) -> Vector3:
    return canonical_direction(_vector(value))


def _bbox(shape: cq.Shape) -> BoundingBox:
    box = shape.BoundingBox()
    return BoundingBox(
        size_xyz_mm=(round(box.xlen, 6), round(box.ylen, 6), round(box.zlen, 6)),
        center_xyz_mm=_vector(box.center),
        min_xyz_mm=(round(box.xmin, 6), round(box.ymin, 6), round(box.zmin, 6)),
        max_xyz_mm=(round(box.xmax, 6), round(box.ymax, 6), round(box.zmax, 6)),
    )


def _raw_feature(kind: FeatureKind, shape: Any) -> dict[str, Any]:
    box = _bbox(shape)
    payload: dict[str, Any] = {
        "kind": kind,
        "geometry_type": str(shape.geomType()),
        "center_xyz_mm": _vector(shape.Center()),
        "bbox_size_xyz_mm": box.size_xyz_mm,
    }
    if kind == "solid":
        payload["volume_mm3"] = round(float(shape.Volume()), 6)
        payload["face_count"] = len(shape.Faces())
    elif kind == "face":
        payload["area_mm2"] = round(float(shape.Area()), 6)
        if shape.geomType() == "PLANE" and hasattr(shape, "normalAt"):
            payload["direction_xyz"] = _canonical_direction(shape.normalAt())
    else:
        payload["length_mm"] = round(float(shape.Length()), 6)
        if shape.geomType() == "CIRCLE" and hasattr(shape, "radius"):
            payload["radius_mm"] = round(float(shape.radius()), 6)
    return payload


def _shape_records(
    kind: FeatureKind, shapes: Sequence[Any]
) -> list[tuple[str, dict[str, Any], Any]]:
    """Pair deterministic handles with their raw imported shapes."""

    records = [(_raw_feature(kind, shape), shape) for shape in shapes]
    records.sort(
        key=lambda item: json.dumps(item[0], sort_keys=True, separators=(",", ":"))
    )
    indexed: list[tuple[str, dict[str, Any], Any]] = []
    for index, (payload, shape) in enumerate(records, start=1):
        signature = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(signature.encode()).hexdigest()[:10]
        indexed.append((f"{kind}:{index:04d}:{digest}", payload, shape))
    return indexed


def _derived_fields(kind: FeatureKind, shape: Any) -> dict[str, Any]:
    """Return record fields derived after handles are fixed.

    Everything here is deliberately kept out of ``_raw_feature``: that payload is
    both the sort key and the sha256 preimage of every handle, so adding a key to
    it renumbers and rehashes the whole inventory.  These fields are attached to
    the ``GeometricFeature`` instead, which the handle does not depend on.

    A cylindrical face carries the two numbers that define a hole or a pin - its
    axis and its radius - and those were previously discarded for every part the
    system has ever observed.  The axis is canonicalised by exactly the rule that
    already canonicalises plane normals, so an axis agrees with its negation.
    """

    if kind != "face":
        return {}
    axis_and_radius = cylinder_axis_and_radius(shape)
    if axis_and_radius is None:
        return {}
    direction, radius = axis_and_radius
    return {"direction_xyz": direction, "radius_mm": radius}


def _features(
    kind: FeatureKind,
    records: Sequence[tuple[str, dict[str, Any], Any]],
    *,
    solid_records: Sequence[tuple[str, dict[str, Any], Any]] = (),
) -> list[GeometricFeature]:
    features: list[GeometricFeature] = []
    for handle, payload, shape in records:
        owners: tuple[str, ...] = ()
        if kind != "solid":
            owners = tuple(
                solid_handle
                for solid_handle, _, solid in solid_records
                if _solid_contains(solid, shape, kind)
            )
        derived = {
            name: value
            for name, value in _derived_fields(kind, shape).items()
            if name not in payload
        }
        features.append(
            GeometricFeature(
                handle=handle,
                owner_solid_handles=owners,
                **payload,
                **derived,
            )
        )
    return features


def _solid_contains(solid: cq.Shape, shape: cq.Shape, kind: FeatureKind) -> bool:
    candidates = solid.Faces() if kind == "face" else solid.Edges()
    return any(item.wrapped.IsSame(shape.wrapped) for item in candidates)


def inspect_step(task: EditTask) -> SceneSnapshot:
    """Inspect one STEP input and return a deterministic scene snapshot."""

    step_path = task.step_path.expanduser().resolve()
    if not step_path.is_file():
        raise FileNotFoundError(f"STEP input does not exist: {step_path}")
    if step_path.suffix.lower() not in {".step", ".stp"}:
        raise ValueError(f"Expected .step or .stp input, got {step_path.suffix}")

    source_sha256 = file_sha256(step_path)
    snapshot = _inspect_geometry(str(step_path), source_sha256)
    views: list[SourceView] = []
    for name, raw_path in sorted(task.source_views.items()):
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Source view does not exist: {path}")
        views.append(SourceView(name=name, path=str(path), sha256=file_sha256(path)))
    return snapshot.model_copy(update={"views": tuple(views)})


@lru_cache(maxsize=32)
def _inspect_geometry(step_path_text: str, source_sha256: str) -> SceneSnapshot:
    """Cache immutable B-rep inventory by resolved path and content hash."""

    step_path = Path(step_path_text)
    imported = cq.importers.importStep(str(step_path))
    root = imported.val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(root).__name__}")

    solids = list(root.Solids())
    faces = list(root.Faces())
    edges = list(root.Edges())
    summary = GeometrySummary(
        valid=bool(root.isValid()),
        solids=len(solids),
        faces=len(faces),
        edges=len(edges),
        vertices=len(root.Vertices()),
        volume_mm3=round(sum(float(solid.Volume()) for solid in solids), 6),
        area_mm2=round(sum(float(face.Area()) for face in faces), 6),
        bbox=_bbox(root),
        face_geometry_counts=dict(
            sorted(Counter(face.geomType() for face in faces).items())
        ),
        edge_geometry_counts=dict(
            sorted(Counter(edge.geomType() for edge in edges).items())
        ),
    )
    solid_records = _shape_records("solid", solids)
    face_records = _shape_records("face", faces)
    edge_records = _shape_records("edge", edges)
    features = (
        _features("solid", solid_records)
        + _features("face", face_records, solid_records=solid_records)
        + _features("edge", edge_records, solid_records=solid_records)
    )
    bore_families = coaxial_bore_families(
        cylindrical_surfaces([(handle, shape) for handle, _, shape in face_records])
    )
    periodic = detect_periodic_families(
        [(handle, shape) for handle, _, shape in edge_records]
    )
    return SceneSnapshot(
        source_path=str(step_path),
        source_sha256=source_sha256,
        import_container=type(imported).__name__,
        root_shape=type(root).__name__,
        summary=summary,
        features=tuple(features),
        bore_families=bore_families,
        periodic_families=periodic,
        views=(),
    )
