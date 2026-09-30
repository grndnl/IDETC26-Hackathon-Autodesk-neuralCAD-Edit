"""Deterministic B-rep observation for imported STEP sources.

Produces the exact geometry facts the model is given in place of raw pixels:
topology counts, bounding box, mass properties, ranked faces and edges, and
feature candidates, projected down to a bounded provider-facing packet by
``compact_prompt_report``.

Known limitations
-----------------
- ``inspect_step`` is unbounded and calls into OpenCASCADE, which cannot be
  interrupted in-process. Twelve of the 48 benchmark sources exceed 1 MB and
  the largest (6.7 MB) pegs it indefinitely. Callers must use
  ``inspect_step_bounded``, which runs in a killable subprocess with a
  wall-clock budget (register B7). The unbounded entry point remains reachable
  and has been called by accident since.
- On timeout no partial observation is returned, so a pathological source
  yields no packet at all rather than a degraded one.
- ``compact_prompt_report`` truncates to a fixed face/edge budget. A request
  whose target entity falls outside the ranked window is unresolvable from the
  packet, and nothing reports that it was dropped.
"""

from __future__ import annotations

import math
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cadquery as cq

from .contracts import GeometryReport
from .features import (
    CANONICAL_GEOMETRY_DATUM_KINDS,
    detect_clevis_gap_features,
    detect_cylindrical_features,
    detect_generic_geometry_datums,
    detect_long_pin_features,
    detect_lowered_plateau_features,
    detect_paired_floor_features,
)
from .hashing import sha256_file, sha256_text


DEFAULT_SOURCE_OBSERVATION_TIMEOUT_SECONDS = 120.0
MAX_SOURCE_OBSERVATION_TIMEOUT_SECONDS = 600.0


class SourceObservationError(RuntimeError):
    """Fail-closed source-observation failure with bounded audit metadata."""

    status = "worker_error"

    def __init__(
        self,
        message: str,
        *,
        source_sha256: str,
        duration_seconds: float,
        diagnostic_sha256: str | None = None,
        worker_return_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.source_sha256 = source_sha256
        self.duration_seconds = round(float(duration_seconds), 6)
        self.diagnostic_sha256 = diagnostic_sha256
        self.worker_return_code = worker_return_code

    def audit_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source_sha256": self.source_sha256,
            "duration_seconds": self.duration_seconds,
            "diagnostic_sha256": self.diagnostic_sha256,
            "worker_return_code": self.worker_return_code,
            "partial_report_available": False,
        }


class SourceObservationTimeout(SourceObservationError):
    """The isolated source observer exceeded its configured wall-clock limit."""

    status = "timeout"

    def __init__(
        self,
        message: str,
        *,
        source_sha256: str,
        duration_seconds: float,
        timeout_seconds: float,
        diagnostic_sha256: str | None = None,
    ) -> None:
        super().__init__(
            message,
            source_sha256=source_sha256,
            duration_seconds=duration_seconds,
            diagnostic_sha256=diagnostic_sha256,
            worker_return_code=None,
        )
        self.timeout_seconds = float(timeout_seconds)

    def audit_payload(self) -> dict[str, Any]:
        return {
            **super().audit_payload(),
            "timeout_seconds": self.timeout_seconds,
        }


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _vector(value: Any) -> list[float]:
    if hasattr(value, "toTuple"):
        value = value.toTuple()
    return [_round(component) for component in value]


def _safe_number(callable_value, default: float = 0.0) -> float:
    try:
        value = float(callable_value())
        return value if math.isfinite(value) else default
    except Exception:
        return default


def _step_units(path: Path) -> dict[str, Any]:
    """Read the STEP unit declaration without exposing file metadata."""

    text = path.read_text(encoding="utf-8", errors="ignore")
    if re.search(r"SI_UNIT\s*\(\s*\.MILLI\.\s*,\s*\.METRE\.\s*\)", text, re.I):
        return {"length": "millimetre", "scale_to_mm": 1.0, "source": "STEP_SI_UNIT"}
    if re.search(r"SI_UNIT\s*\(\s*\$\s*,\s*\.METRE\.\s*\)", text, re.I):
        return {"length": "metre", "scale_to_mm": 1000.0, "source": "STEP_SI_UNIT"}
    if re.search(r"CONVERSION_BASED_UNIT\s*\(\s*['\"]INCH", text, re.I):
        return {"length": "inch", "scale_to_mm": 25.4, "source": "STEP_CONVERSION_BASED_UNIT"}
    return {
        "length": "unknown",
        "scale_to_mm": None,
        "source": "unresolved",
        "warning": "No supported STEP length-unit declaration was found.",
    }


def _cylinder_data(face: cq.Face) -> dict[str, Any]:
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Surface

        cylinder = BRepAdaptor_Surface(face.wrapped).Cylinder()
        direction = cylinder.Axis().Direction()
        location = cylinder.Location()
        return {
            "radius": _round(cylinder.Radius()),
            "axis": _vector((direction.X(), direction.Y(), direction.Z())),
            "axis_origin": _vector((location.X(), location.Y(), location.Z())),
        }
    except Exception:
        return {}


def _face_record(face: cq.Face, ordinal: int) -> dict[str, Any]:
    geom_type = str(face.geomType())
    record: dict[str, Any] = {
        "id": f"face_{ordinal:03d}",
        "type": geom_type,
        "area_mm2": _round(_safe_number(face.Area)),
        "center_mm": _vector(face.Center()),
    }
    try:
        record["normal"] = _vector(face.normalAt())
    except Exception:
        pass
    if geom_type == "CYLINDER":
        record.update(_cylinder_data(face))
    return record


def _edge_record(edge: cq.Edge, ordinal: int) -> dict[str, Any]:
    geom_type = str(edge.geomType())
    record: dict[str, Any] = {
        "id": f"edge_{ordinal:03d}",
        "type": geom_type,
        "length_mm": _round(_safe_number(edge.Length)),
        "center_mm": _vector(edge.Center()),
    }
    if geom_type in {"CIRCLE", "ELLIPSE"}:
        try:
            record["radius_mm"] = _round(edge.radius())
        except Exception:
            pass
    return record


def _face_sort_key(face: cq.Face) -> tuple[Any, ...]:
    center = face.Center().toTuple()
    return (
        str(face.geomType()),
        *(_round(value, 8) for value in center),
        _round(_safe_number(face.Area), 8),
    )


def _edge_sort_key(edge: cq.Edge) -> tuple[Any, ...]:
    center = edge.Center().toTuple()
    return (
        str(edge.geomType()),
        *(_round(value, 8) for value in center),
        _round(_safe_number(edge.Length), 8),
    )


def _balanced_entity_sample(
    records: list[dict[str, Any]],
    *,
    limit: int,
    measure_key: str,
    priority_types: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Mix globally dominant entities with per-geometry-type coverage."""

    dominant = sorted(records, key=lambda item: (-float(item[measure_key]), item["id"]))
    selected: list[dict[str, Any]] = dominant[: max(1, limit // 2)]
    selected_ids = {item["id"] for item in selected}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for item in dominant:
        by_type.setdefault(str(item["type"]), []).append(item)
    type_order = [item for item in priority_types if item in by_type]
    type_order.extend(sorted(item for item in by_type if item not in priority_types))
    depth = 0
    while len(selected) < limit:
        added = False
        for entity_type in type_order:
            bucket = by_type[entity_type]
            if depth < len(bucket) and bucket[depth]["id"] not in selected_ids:
                selected.append(bucket[depth])
                selected_ids.add(bucket[depth]["id"])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        depth += 1
    return selected


def load_shape(step_path: str | Path) -> cq.Shape:
    workplane = cq.importers.importStep(str(step_path))
    values = workplane.vals() if hasattr(workplane, "vals") else []
    if not values:
        raise ValueError("STEP import produced no shapes")
    if len(values) == 1:
        return values[0]
    return cq.Compound.makeCompound(values)


def inspect_step(
    step_path: str | Path,
    *,
    max_faces: int = 48,
    max_edges: int = 64,
) -> GeometryReport:
    """Create a bounded, exact B-rep observation packet."""

    path = Path(step_path).resolve()
    warnings: list[str] = []
    units = _step_units(path)
    if units["length"] == "unknown":
        warnings.append(units["warning"])

    shape = load_shape(path)
    bbox = shape.BoundingBox()
    faces = sorted(shape.Faces(), key=_face_sort_key)
    edges = sorted(shape.Edges(), key=_edge_sort_key)
    solids = shape.Solids()
    shells = shape.Shells()
    vertices = shape.Vertices()

    face_records = [_face_record(face, index + 1) for index, face in enumerate(faces)]
    edge_records = [_edge_record(edge, index + 1) for index, edge in enumerate(edges)]
    cylindrical_features = detect_cylindrical_features(
        shape, faces, face_records, edges, edge_records
    )
    legacy_feature_candidates = [
        *detect_paired_floor_features(shape, faces, face_records),
        *cylindrical_features,
        *detect_clevis_gap_features(shape, cylindrical_features),
        *detect_long_pin_features(shape, cylindrical_features),
        *detect_lowered_plateau_features(shape, faces, face_records),
    ]
    feature_candidates = [
        *legacy_feature_candidates,
        *detect_generic_geometry_datums(
            shape,
            faces,
            face_records,
            edges,
            edge_records,
            legacy_feature_candidates,
        ),
    ]

    # Keep the prompt/report bounded while retaining large analytic entities and
    # all circular/cylindrical evidence likely to matter for common edits.
    retained_faces = _balanced_entity_sample(
        face_records,
        limit=max_faces,
        measure_key="area_mm2",
        priority_types=("CYLINDER", "PLANE", "CONE", "TORUS", "SPHERE"),
    )
    retained_edges = _balanced_entity_sample(
        edge_records,
        limit=max_edges,
        measure_key="length_mm",
        priority_types=("CIRCLE", "ELLIPSE", "LINE", "BSPLINE"),
    )

    solid_volumes = [_safe_number(solid.Volume) for solid in solids]
    total_volume = sum(solid_volumes)
    if total_volume > 0:
        centers = [solid.Center().toTuple() for solid in solids]
        center_of_mass = [
            sum(center[axis] * volume for center, volume in zip(centers, solid_volumes, strict=True))
            / total_volume
            for axis in range(3)
        ]
    else:
        center_of_mass = bbox.center.toTuple()
        warnings.append("No positive-volume solid was available; center of mass falls back to bounding-box center.")
    total_area = sum(_safe_number(face.Area) for face in faces)

    return GeometryReport(
        schema_version="brep-observer-0.2",
        source_sha256=sha256_file(path),
        units=units,
        valid=bool(shape.isValid()),
        counts={
            "solids": len(solids),
            "shells": len(shells),
            "faces": len(faces),
            "edges": len(edges),
            "vertices": len(vertices),
            "faces_reported": len(retained_faces),
            "edges_reported": len(retained_edges),
            "feature_candidates": len(feature_candidates),
        },
        bounding_box={
            "min_mm": [_round(bbox.xmin), _round(bbox.ymin), _round(bbox.zmin)],
            "max_mm": [_round(bbox.xmax), _round(bbox.ymax), _round(bbox.zmax)],
            "size_mm": [_round(bbox.xlen), _round(bbox.ylen), _round(bbox.zlen)],
            "center_mm": _vector(bbox.center),
            "diagonal_mm": _round(math.sqrt(bbox.xlen**2 + bbox.ylen**2 + bbox.zlen**2)),
        },
        mass_properties={
            "volume_mm3": _round(total_volume),
            "area_mm2": _round(total_area),
            "center_of_mass_mm": _vector(center_of_mass),
        },
        surface_type_histogram=dict(sorted(Counter(str(face.geomType()) for face in faces).items())),
        curve_type_histogram=dict(sorted(Counter(str(edge.geomType()) for edge in edges).items())),
        faces=retained_faces,
        edges=retained_edges,
        feature_candidates=feature_candidates,
        warnings=warnings,
    )


def _diagnostic_text(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _worker_diagnostic_sha256(
    stdout: str | bytes | None, stderr: str | bytes | None
) -> str:
    return sha256_text(
        json.dumps(
            {"stdout": _diagnostic_text(stdout), "stderr": _diagnostic_text(stderr)},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def _validate_observation_bound(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool):
        raise ValueError("source observation timeout must be a finite number")
    try:
        timeout = float(timeout_seconds)
    except (TypeError, ValueError) as error:
        raise ValueError("source observation timeout must be a finite number") from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("source observation timeout must be positive and finite")
    if timeout > MAX_SOURCE_OBSERVATION_TIMEOUT_SECONDS:
        raise ValueError(
            "source observation timeout exceeds the closed 600 second maximum"
        )
    return timeout


def inspect_step_bounded(
    step_path: str | Path,
    *,
    timeout_seconds: float = DEFAULT_SOURCE_OBSERVATION_TIMEOUT_SECONDS,
    max_faces: int = 48,
    max_edges: int = 64,
) -> GeometryReport:
    """Inspect one immutable STEP in a killable subprocess.

    OpenCascade calls are native and cannot be safely interrupted inside the
    controller process.  The subprocess boundary gives every source a strict
    wall-clock budget and deliberately returns no partial observation on error.
    """

    timeout = _validate_observation_bound(timeout_seconds)
    for value, label in ((max_faces, "max_faces"), (max_edges, "max_edges")):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 512:
            raise ValueError(f"{label} must be an integer between 1 and 512")

    supplied = Path(step_path)
    if supplied.is_symlink():
        raise ValueError("source observation refuses symbolic-link inputs")
    try:
        source = supplied.resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError("source STEP does not exist") from error
    if not source.is_file():
        raise ValueError("source STEP must be a regular file")

    source_sha256 = sha256_file(source)
    started = time.monotonic()
    repository_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    with tempfile.TemporaryDirectory(prefix="bounded-step-observer-") as directory:
        output_path = Path(directory) / "report.json"
        command = [
            sys.executable,
            "-m",
            "solutions.harness_v2._observation_worker",
            "--source",
            str(source),
            "--output",
            str(output_path),
            "--max-faces",
            str(max_faces),
            "--max-edges",
            str(max_edges),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=repository_root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            duration = time.monotonic() - started
            current_sha256 = sha256_file(source)
            if current_sha256 != source_sha256:
                raise SourceObservationError(
                    "source STEP changed during timed-out observation",
                    source_sha256=source_sha256,
                    duration_seconds=duration,
                    diagnostic_sha256=_worker_diagnostic_sha256(
                        error.stdout, error.stderr
                    ),
                ) from error
            raise SourceObservationTimeout(
                "source STEP observation exceeded its wall-clock budget",
                source_sha256=source_sha256,
                duration_seconds=duration,
                timeout_seconds=timeout,
                diagnostic_sha256=_worker_diagnostic_sha256(
                    error.stdout, error.stderr
                ),
            ) from error

        duration = time.monotonic() - started
        diagnostic_sha256 = _worker_diagnostic_sha256(
            completed.stdout, completed.stderr
        )
        current_sha256 = sha256_file(source)
        if current_sha256 != source_sha256:
            raise SourceObservationError(
                "source STEP changed during observation",
                source_sha256=source_sha256,
                duration_seconds=duration,
                diagnostic_sha256=diagnostic_sha256,
                worker_return_code=completed.returncode,
            )
        if completed.returncode != 0:
            raise SourceObservationError(
                "source STEP observation worker failed",
                source_sha256=source_sha256,
                duration_seconds=duration,
                diagnostic_sha256=diagnostic_sha256,
                worker_return_code=completed.returncode,
            )
        if output_path.is_symlink() or not output_path.is_file():
            raise SourceObservationError(
                "source STEP observation worker produced no regular report",
                source_sha256=source_sha256,
                duration_seconds=duration,
                diagnostic_sha256=diagnostic_sha256,
                worker_return_code=completed.returncode,
            )
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("observation report is not an object")
            report = GeometryReport(**payload)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise SourceObservationError(
                "source STEP observation worker produced an invalid report",
                source_sha256=source_sha256,
                duration_seconds=duration,
                diagnostic_sha256=diagnostic_sha256,
                worker_return_code=completed.returncode,
            ) from error
        if report.source_sha256 != source_sha256:
            raise SourceObservationError(
                "source STEP observation report hash does not match its input",
                source_sha256=source_sha256,
                duration_seconds=duration,
                diagnostic_sha256=diagnostic_sha256,
                worker_return_code=completed.returncode,
            )
        if sha256_file(source) != source_sha256:
            raise SourceObservationError(
                "source STEP changed while validating its observation report",
                source_sha256=source_sha256,
                duration_seconds=time.monotonic() - started,
                diagnostic_sha256=diagnostic_sha256,
                worker_return_code=completed.returncode,
            )
        return report


def compact_prompt_report(
    report: GeometryReport,
    max_faces: int = 16,
    max_edges: int = 24,
    max_features: int = 12,
    feature_kinds: tuple[str, ...] | None = None,
    balance_feature_kinds: bool = False,
    selection_feature_kinds: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Return a deliberately small provider-facing projection."""

    filtered_features = [
        feature
        for feature in report.feature_candidates
        if feature_kinds is None or feature.get("kind") in feature_kinds
    ]
    selection_extrema: dict[str, dict[str, Any]] = {}
    if balance_feature_kinds:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for feature in filtered_features:
            grouped.setdefault(str(feature.get("kind", "unknown")), []).append(feature)
        for kind, values in grouped.items():
            values.sort(
                key=lambda feature: (
                    0
                    if kind == "edge_chain_datum"
                    and feature.get("chain_type") == "single_edge"
                    and feature.get("curve_types") == ["LINE"]
                    else 1,
                    -float(feature.get("length_mm", 0.0)),
                    str(feature.get("feature_id", "")),
                    str(feature.get("kind", "")),
                )
            )
        sampled_features: list[dict[str, Any]] = []
        selected_ids: set[str] = set()

        def retain(feature: dict[str, Any]) -> None:
            feature_id = str(feature.get("feature_id", ""))
            if feature_id in selected_ids or len(sampled_features) >= max_features:
                return
            sampled_features.append(feature)
            selected_ids.add(feature_id)

        # A request may name a geometric detector class that overlaps denser
        # catalogs.  Preserve strict extrema for those request-derived kinds
        # before general balancing.  Two tied extrema are sufficient to keep an
        # ambiguous superlative ambiguous without exhausting the prompt budget.
        for kind in sorted(set(selection_feature_kinds or ())):
            values = grouped.get(kind, [])
            metric: str | None = None
            numeric_values: tuple[float, ...] = ()
            for candidate_metric in (
                "diameter_mm",
                "radius_mm",
                "area_mm2",
                "length_mm",
                "axial_length_mm",
                "solid_volume_mm3",
                "volume_mm3",
            ):
                observed: list[float] = []
                for feature in values:
                    value = feature.get(candidate_metric)
                    if isinstance(value, bool) or not isinstance(
                        value, (int, float)
                    ):
                        break
                    numeric = float(value)
                    if not math.isfinite(numeric):
                        break
                    observed.append(numeric)
                else:
                    if observed:
                        metric = candidate_metric
                        numeric_values = tuple(observed)
                        break
            if metric is None:
                continue
            minimum = min(numeric_values)
            maximum = max(numeric_values)
            scale = max((abs(value) for value in numeric_values), default=1.0)
            tolerance = max(1e-9, scale * 1e-9)
            minimum_features = sorted(
                (
                    feature
                    for feature, value in zip(values, numeric_values, strict=True)
                    if abs(value - minimum) <= tolerance
                ),
                key=lambda feature: str(feature.get("feature_id", "")),
            )
            maximum_features = sorted(
                (
                    feature
                    for feature, value in zip(values, numeric_values, strict=True)
                    if abs(value - maximum) <= tolerance
                ),
                key=lambda feature: str(feature.get("feature_id", "")),
            )
            for feature in (*maximum_features[:2], *minimum_features[:2]):
                retain(feature)
            retained_minimum_ids = [
                str(feature.get("feature_id", ""))
                for feature in minimum_features[:2]
                if str(feature.get("feature_id", "")) in selected_ids
            ]
            retained_maximum_ids = [
                str(feature.get("feature_id", ""))
                for feature in maximum_features[:2]
                if str(feature.get("feature_id", "")) in selected_ids
            ]
            minimum_required = min(2, len(minimum_features))
            maximum_required = min(2, len(maximum_features))
            retention_complete = (
                len(retained_minimum_ids) >= minimum_required
                and len(retained_maximum_ids) >= maximum_required
            )
            if not retention_complete:
                raise ValueError(
                    "max_features cannot safely preserve the request-selected "
                    f"extrema for feature kind {kind!r}"
                )
            selection_extrema[kind] = {
                "metric": metric,
                "minimum": _round(minimum),
                "maximum": _round(maximum),
                "minimum_tie_count": len(minimum_features),
                "maximum_tie_count": len(maximum_features),
                "retained_minimum_feature_ids": retained_minimum_ids,
                "retained_maximum_feature_ids": retained_maximum_ids,
                "retention_complete": retention_complete,
                "tie_preservation_rule": "retain_two_when_tied",
            }

        # The source datum layer contains dense plane/rim/edge catalogs plus
        # rare center/repetition references.  Reserve one descriptor from each
        # canonical datum kind before filling with operational features so a
        # low-cardinality semantic prompt cannot silently lose a rare datum.
        for kind in CANONICAL_GEOMETRY_DATUM_KINDS:
            if len(sampled_features) >= max_features:
                break
            values = grouped.get(kind, [])
            if not values:
                continue
            retain(values[0])

        ordered_kinds = sorted(
            grouped,
            key=lambda kind: (
                kind in CANONICAL_GEOMETRY_DATUM_KINDS,
                len(grouped[kind]),
                kind,
            ),
        )
        depth = 0
        maximum_depth = max((len(values) for values in grouped.values()), default=0)
        while len(sampled_features) < max_features and depth < maximum_depth:
            for kind in ordered_kinds:
                values = grouped[kind]
                if depth < len(values) and str(
                    values[depth].get("feature_id", "")
                ) not in selected_ids:
                    retain(values[depth])
                    if len(sampled_features) == max_features:
                        break
            depth += 1
    else:
        sampled_features = filtered_features[:max_features]

    compact = {
        "schema_version": report.schema_version,
        "units": report.units,
        "valid": report.valid,
        "counts": report.counts,
        "bounding_box": report.bounding_box,
        "mass_properties": report.mass_properties,
        "surface_type_histogram": report.surface_type_histogram,
        "curve_type_histogram": report.curve_type_histogram,
        "ranked_faces": _balanced_entity_sample(
            report.faces,
            limit=max_faces,
            measure_key="area_mm2",
            priority_types=("CYLINDER", "PLANE", "CONE", "TORUS", "SPHERE"),
        ),
        "ranked_edges": _balanced_entity_sample(
            report.edges,
            limit=max_edges,
            measure_key="length_mm",
            priority_types=("CIRCLE", "ELLIPSE", "LINE", "BSPLINE"),
        ),
        "feature_candidates": sampled_features,
        "warnings": report.warnings,
        "id_scope": "These IDs are valid only for this source observation version.",
    }
    if selection_feature_kinds is not None:
        compact["selection_extrema"] = selection_extrema
    return compact
