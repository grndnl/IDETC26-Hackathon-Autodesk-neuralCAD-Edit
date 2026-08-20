"""CadQuery/OCP inspection and structural validation for STEP artifacts."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import cadquery as cq
from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_NoError
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp_Explorer

from .contracts import ShapeSummary, ValidationReport, WorkbenchFailure

MAX_STEP_BYTES = 512 * 1024 * 1024
MAX_SOLIDS = 10_000
MAX_TOPOLOGY_ENTITIES = 250_000


def _canonical_float(value: float) -> float:
    rounded = round(float(value), 12)
    return 0.0 if abs(rounded) < 1e-12 else rounded


def _import_step(step_path: Path) -> cq.Workplane:
    path = Path(step_path).resolve()
    if not path.is_file():
        raise WorkbenchFailure(
            "reimport_failure",
            "STEP artifact does not exist",
            details={"step_path": str(path)},
        )
    if path.stat().st_size > MAX_STEP_BYTES:
        raise WorkbenchFailure(
            "geometry_resource_limit",
            "STEP artifact exceeds the import size ceiling",
            details={"step_path": str(path), "max_step_bytes": MAX_STEP_BYTES},
        )
    try:
        header = path.read_bytes()[:64].lstrip().upper()
    except OSError as error:
        raise WorkbenchFailure(
            "reimport_failure",
            f"failed to read STEP artifact: {type(error).__name__}: {error}",
            details={"step_path": str(path)},
        ) from error
    if not header.startswith(b"ISO-10303-21;"):
        raise WorkbenchFailure(
            "reimport_failure",
            "artifact does not have an ISO-10303-21 STEP header",
            details={"step_path": str(path)},
        )
    try:
        imported = cq.importers.importStep(str(path))
        if not imported.objects:
            raise ValueError("STEP import produced no objects")
        for item in imported.objects:
            _ensure_topology_limit(item.wrapped, TopAbs_SOLID, MAX_SOLIDS, "solids")
    except Exception as error:
        raise WorkbenchFailure(
            "reimport_failure",
            f"failed to import STEP artifact: {type(error).__name__}: {error}",
            details={"step_path": str(path)},
        ) from error
    solids = imported.solids().vals()
    if not solids:
        raise WorkbenchFailure(
            "no_solid",
            "STEP artifact contains no solid geometry",
            details={"step_path": str(path)},
        )
    try:
        root = cq.Compound.makeCompound(solids)
        return cq.Workplane(obj=root)
    except Exception as error:
        raise WorkbenchFailure(
            "reimport_failure",
            f"failed to normalize STEP solids: {type(error).__name__}: {error}",
            details={"step_path": str(path)},
        ) from error


def load_step(step_path: Path) -> cq.Workplane:
    """Import a STEP artifact or raise a structured boundary failure."""

    return _import_step(step_path)


def verify_step_exportable(step_path: Path) -> None:
    """Verify that an imported start model can be emitted as STEP and tessellated STL."""

    imported = load_step(step_path)
    try:
        with tempfile.TemporaryDirectory(prefix="cad-start-export-probe-") as raw:
            root = Path(raw)
            cq.exporters.export(imported, str(root / "probe.step"))
            cq.exporters.export(imported, str(root / "probe.stl"))
            if not (root / "probe.step").is_file() or not (root / "probe.stl").is_file():
                raise RuntimeError("CAD exporters did not create both probe artifacts")
    except Exception as error:
        raise WorkbenchFailure(
            "geometry_export_failure",
            f"starting STEP could not be exported and tessellated: "
            f"{type(error).__name__}: {error}",
            details={"step_path": str(Path(step_path).resolve())},
        ) from error


def write_normalized_step(
    source_path: Path,
    destination_path: Path,
    *,
    baseline_validation: ValidationReport | None = None,
) -> None:
    """Write a solid-only STEP copy without empty assembly children."""

    destination = Path(destination_path).resolve()
    if destination.exists():
        raise WorkbenchFailure(
            "artifact_exists",
            "refusing to overwrite an existing normalized STEP",
            details={"destination_path": str(destination)},
        )
    source = Path(source_path).resolve()
    normalized = load_step(source)
    try:
        raw_root = cq.importers.importStep(str(source)).val()
        raw_root.Center()
        raw_root.Volume()
    except (StopIteration, ValueError):
        pass
    else:
        try:
            with source.open("rb") as source_stream, destination.open(
                "xb"
            ) as destination_stream:
                shutil.copyfileobj(source_stream, destination_stream)
            return
        except FileExistsError as error:
            raise WorkbenchFailure(
                "artifact_exists",
                "refusing to overwrite an existing normalized STEP",
                details={"destination_path": str(destination)},
            ) from error
        except OSError as error:
            destination.unlink(missing_ok=True)
            raise WorkbenchFailure(
                "reimport_failure",
                f"failed to copy validated STEP: {type(error).__name__}: {error}",
                details={"destination_path": str(destination)},
            ) from error
    temporary = destination.with_name(f".{destination.stem}.tmp.step")
    try:
        cq.exporters.export(normalized, str(temporary))
        _, validation = inspect_step(temporary)
        acceptable = (
            validation.is_valid
            if baseline_validation is None
            else is_structurally_acceptable(validation, baseline_validation)
        )
        if not acceptable:
            raise WorkbenchFailure(
                "invalid_brep",
                "normalized STEP failed structural validation",
                details={
                    "issues": list(validation.issues),
                    "structural_regressions": structural_regressions(
                        validation, baseline_validation
                    )
                    if baseline_validation is not None
                    else {},
                },
            )
        os.replace(temporary, destination)
    except WorkbenchFailure:
        temporary.unlink(missing_ok=True)
        raise
    except Exception as error:
        temporary.unlink(missing_ok=True)
        raise WorkbenchFailure(
            "reimport_failure",
            f"failed to write normalized STEP: {type(error).__name__}: {error}",
            details={"destination_path": str(destination)},
        ) from error


def inspect_step(step_path: Path) -> tuple[ShapeSummary, ValidationReport]:
    """Freshly import and inspect one STEP file with kernel-backed checks."""

    imported = _import_step(step_path)
    root_shape = imported.val()
    for shape_type, label in (
        (TopAbs_FACE, "faces"),
        (TopAbs_EDGE, "edges"),
        (TopAbs_VERTEX, "vertices"),
    ):
        _ensure_topology_limit(
            root_shape.wrapped, shape_type, MAX_TOPOLOGY_ENTITIES, label
        )
    solids = root_shape.Solids()
    faces = root_shape.Faces()
    edges = root_shape.Edges()
    vertices = root_shape.Vertices()
    bbox = root_shape.BoundingBox()
    center = root_shape.Center()
    volume = _canonical_float(root_shape.Volume())
    bounds = (
        _canonical_float(bbox.xmin),
        _canonical_float(bbox.ymin),
        _canonical_float(bbox.zmin),
        _canonical_float(bbox.xmax),
        _canonical_float(bbox.ymax),
        _canonical_float(bbox.zmax),
    )
    center_values = (
        _canonical_float(center.x),
        _canonical_float(center.y),
        _canonical_float(center.z),
    )
    finite = all(math.isfinite(value) for value in (*bounds, *center_values, volume))
    has_solid = len(solids) > 0
    analyzer = BRepCheck_Analyzer(root_shape.wrapped)
    kernel_valid = bool(analyzer.IsValid())
    brep_issue_counts = _brep_issue_counts(analyzer, root_shape.wrapped)
    if not kernel_valid and not brep_issue_counts:
        brep_issue_counts = (("shape:BRepCheck_Invalid", 1),)

    issues: list[str] = []
    if not kernel_valid:
        issues.append("BRepCheck_Analyzer reported invalid geometry")
    if not finite:
        issues.append("shape measurements contain non-finite values")
    if not has_solid:
        issues.append("STEP contains no solids")

    summary = ShapeSummary(
        body_count=len(solids),
        solid_count=len(solids),
        face_count=len(faces),
        edge_count=len(edges),
        vertex_count=len(vertices),
        volume=volume,
        center=center_values,
        bounds=bounds,
    )
    report = ValidationReport(
        is_valid=kernel_valid and finite and has_solid,
        can_import=True,
        has_finite_geometry=finite,
        has_solid=has_solid,
        issues=tuple(issues),
        brep_issue_counts=brep_issue_counts,
    )
    return summary, report


def structural_regressions(
    candidate: ValidationReport, baseline: ValidationReport
) -> dict[str, dict[str, int]]:
    """Return BRep warning categories whose counts exceed the starting model."""

    baseline_counts = dict(baseline.brep_issue_counts)
    candidate_counts = dict(candidate.brep_issue_counts)
    return {
        name: {
            "baseline": baseline_counts.get(name, 0),
            "candidate": count,
        }
        for name, count in sorted(candidate_counts.items())
        if count > baseline_counts.get(name, 0)
    }


def is_structurally_acceptable(
    candidate: ValidationReport,
    baseline: ValidationReport | None = None,
) -> bool:
    """Accept usable input geometry and reject candidate-only structural regressions."""

    if not (
        candidate.can_import
        and candidate.has_finite_geometry
        and candidate.has_solid
    ):
        return False
    if baseline is None:
        return True
    return not structural_regressions(candidate, baseline)


def _brep_issue_counts(
    analyzer: BRepCheck_Analyzer, wrapped
) -> tuple[tuple[str, int], ...]:
    counts: Counter[str] = Counter()
    for shape_type, label in (
        (TopAbs_SOLID, "solid"),
        (TopAbs_SHELL, "shell"),
        (TopAbs_FACE, "face"),
        (TopAbs_WIRE, "wire"),
        (TopAbs_EDGE, "edge"),
        (TopAbs_VERTEX, "vertex"),
    ):
        explorer = TopExp_Explorer(wrapped, shape_type)
        count = 0
        limit = MAX_SOLIDS if shape_type == TopAbs_SOLID else MAX_TOPOLOGY_ENTITIES
        while explorer.More():
            count += 1
            if count > limit:
                raise WorkbenchFailure(
                    "geometry_resource_limit",
                    f"imported geometry exceeds the {label} BRep-check ceiling",
                    details={"entity_kind": label, "limit": limit},
                )
            for status in analyzer.Result(explorer.Current()).Status():
                if status != BRepCheck_NoError:
                    name = str(status).rsplit(".", 1)[-1]
                    counts[f"{label}:{name}"] += 1
            explorer.Next()
    return tuple(sorted(counts.items()))


def _ensure_topology_limit(wrapped, shape_type, limit: int, label: str) -> None:
    explorer = TopExp_Explorer(wrapped, shape_type)
    count = 0
    while explorer.More():
        count += 1
        if count > limit:
            raise WorkbenchFailure(
                "geometry_resource_limit",
                f"imported geometry exceeds the {label} enumeration ceiling",
                details={"entity_kind": label, "limit": limit},
            )
        explorer.Next()
