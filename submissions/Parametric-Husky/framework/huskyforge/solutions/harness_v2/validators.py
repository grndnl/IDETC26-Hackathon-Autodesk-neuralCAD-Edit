from __future__ import annotations

import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import cadquery as cq

from .contracts import EquivalenceStatus, ExecutionResult, ValidationReport
from .hashing import sha256_file, sha256_json, sha256_text
from .observer import load_shape
from .request_parameters import (
    extract_request_parameters,
    extraction_payload,
    extraction_sha256,
)
from .primitives import (
    allowed_change_envelope,
    apply_axisymmetric_cylinder,
    apply_bounded_profile_sweep,
    apply_connecting_hole_and_grip_grooves,
    apply_hole_edge_chamfer,
    apply_mirror_plateau_and_emboss_text,
    apply_pin_heads,
    apply_support_rib,
    apply_single_edge_transition,
    apply_through_all,
    axisymmetric_cylinder_tool,
    bounded_profile_sweep_tool,
    embossed_text_tool,
    locate_component_solid,
    pin_head_tools,
    support_rib_tool,
    through_all_tool,
)


def _shape_volume(shape) -> float:
    return float(sum(max(0.0, float(solid.Volume())) for solid in shape.Solids()))


def _shape_area(shape) -> float:
    return float(sum(max(0.0, float(face.Area())) for face in shape.Faces()))


def _bbox(shape) -> dict[str, Any]:
    box = shape.BoundingBox()
    values = [box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax]
    return {
        "min": [float(box.xmin), float(box.ymin), float(box.zmin)],
        "max": [float(box.xmax), float(box.ymax), float(box.zmax)],
        "size": [float(box.xlen), float(box.ylen), float(box.zlen)],
        "diagonal": float(math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2)),
        "finite": all(math.isfinite(value) for value in values),
    }


def requested_resolution_mm(instruction: str) -> float | None:
    """Smallest explicit millimetre value, used only to tighten no-op tolerance."""

    values: list[float] = []
    pattern = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:mm|millimet(?:er|re)s?)\b", re.I)
    for match in pattern.finditer(instruction):
        value = float(match.group(1))
        if value > 0:
            values.append(value)
    return min(values) if values else None


def _edge_signature(shape) -> tuple[tuple[Any, ...], ...]:
    """Canonical, order-independent boundary ledger at STEP precision."""

    records: list[tuple[Any, ...]] = []
    for edge in shape.Edges():
        center = tuple(round(float(value), 6) for value in edge.Center().toTuple())
        radius: float | None = None
        if str(edge.geomType()) in {"CIRCLE", "ELLIPSE"}:
            try:
                radius = round(float(edge.radius()), 6)
            except Exception:
                radius = None
        records.append(
            (
                str(edge.geomType()),
                round(float(edge.Length()), 6),
                center,
                radius,
            )
        )
    return tuple(sorted(records))


def _face_type_histogram(shape) -> dict[str, int]:
    return dict(sorted(Counter(str(face.geomType()) for face in shape.Faces()).items()))


def _step_roundtrip_shape(shape: cq.Shape) -> cq.Shape:
    """Compare controller primitives in the same STEP representation as candidates."""

    with tempfile.TemporaryDirectory(prefix="typed-primitive-roundtrip-") as directory:
        path = Path(directory) / "expected.step"
        cq.exporters.export(shape, str(path), exportType="STEP")
        return load_shape(path)


def _bbox_delta(left: dict[str, Any], right: dict[str, Any]) -> float:
    return max(
        abs(a - b)
        for a, b in zip(
            left["min"] + left["max"],
            right["min"] + right["max"],
            strict=True,
        )
    )


def _surface_sample_points(shape, *, diagonal: float, max_points: int = 1536) -> list[cq.Vector]:
    """Return deterministic points that lie on every B-rep boundary.

    Topological vertices and edge quadrature points cover trims.  A small quota
    of tessellation vertices per face adds interior evidence for curved faces.
    The tessellation vertices lie on the underlying OCCT surface; triangle
    centroids are deliberately avoided because they need not lie on a curve.
    """

    points: list[cq.Vector] = [vertex.Center() for vertex in shape.Vertices()]
    for edge in shape.Edges():
        points.extend(edge.positionAt(parameter) for parameter in (0.25, 0.5, 0.75))

    deflection = max(1e-4, diagonal * 1e-5)
    for face in shape.Faces():
        vertices, _ = face.tessellate(deflection)
        if not vertices:
            continue
        indices = {
            0,
            len(vertices) // 4,
            len(vertices) // 2,
            (3 * len(vertices)) // 4,
            len(vertices) - 1,
        }
        points.extend(vertices[index] for index in sorted(indices))

    unique: list[cq.Vector] = []
    seen: set[tuple[float, float, float]] = set()
    for point in points:
        coordinates = tuple(float(value) for value in point.toTuple())
        key = tuple(round(value, 10) for value in coordinates)
        if key not in seen:
            seen.add(key)
            unique.append(cq.Vector(*coordinates))
    if len(unique) <= max_points:
        return unique
    # Evenly retain evidence across the deterministic entity traversal.
    return [unique[(index * (len(unique) - 1)) // (max_points - 1)] for index in range(max_points)]


def _directed_surface_distance(source, target, *, diagonal: float) -> tuple[float, int]:
    target_surface = cq.Compound.makeCompound(target.Faces())
    points = _surface_sample_points(source, diagonal=diagonal)
    if not points:
        raise ValueError("No B-rep surface samples were available")
    maximum = 0.0
    for point in points:
        probe = cq.Vertex.makeVertex(*point.toTuple())
        distance = float(target_surface.distance(probe))
        if not math.isfinite(distance):
            raise ValueError("OCCT returned a non-finite surface distance")
        maximum = max(maximum, distance)
    return maximum, len(points)


def _boolean_symmetric_difference(
    source,
    candidate,
    *,
    source_volume: float,
    candidate_volume: float,
    tolerance: float,
) -> tuple[bool, dict[str, Any]]:
    """Compute Boolean evidence and reject physically impossible OCCT results."""

    evidence: dict[str, Any] = {}
    try:
        removed = source.cut(candidate)
        added = candidate.cut(source)
        common = source.intersect(candidate)
        removed_volume = _shape_volume(removed)
        added_volume = _shape_volume(added)
        common_volume = _shape_volume(common)
        evidence.update(
            {
                "removed_volume_mm3": removed_volume,
                "added_volume_mm3": added_volume,
                "common_volume_mm3": common_volume,
                "symmetric_difference_volume_mm3": removed_volume + added_volume,
                "removed_valid": bool(removed.isValid()),
                "added_valid": bool(added.isValid()),
                "common_valid": bool(common.isValid()),
            }
        )
        identity_tolerance = max(tolerance * 10.0, max(source_volume, candidate_volume) * 1e-8)
        physically_consistent = (
            evidence["removed_valid"]
            and evidence["added_valid"]
            and evidence["common_valid"]
            and removed_volume <= source_volume + identity_tolerance
            and added_volume <= candidate_volume + identity_tolerance
            and common_volume <= min(source_volume, candidate_volume) + identity_tolerance
            and abs((removed_volume + common_volume) - source_volume) <= identity_tolerance
            and abs((added_volume + common_volume) - candidate_volume) <= identity_tolerance
        )
        evidence["physically_consistent"] = physically_consistent
        if not physically_consistent:
            evidence["rejection_reason"] = (
                "OCCT Boolean result was invalid or violated material-volume identities."
            )
        return physically_consistent, evidence
    except Exception as error:
        evidence.update(
            {
                "physically_consistent": False,
                "rejection_reason": "OCCT Boolean operation raised an exception.",
                "error_type": type(error).__name__,
                "error": str(error)[:1000],
            }
        )
        return False, evidence


def geometric_equivalence(
    source_step: str | Path,
    candidate_step: str | Path,
    *,
    roundtrip_reference_step: str | Path | None = None,
    request_resolution_mm: float | None = None,
    kernel_linear_tolerance_mm: float = 1e-6,
    relative_linear_tolerance: float = 1e-8,
) -> tuple[EquivalenceStatus, dict[str, Any]]:
    """Tolerance-aware B-rep no-op detector.

    It treats serialization/topology ordering changes as no-ops by comparing
    deterministic B-rep surface samples in both directions plus mass properties
    and bounds.  OCCT Boolean evidence is used only when it passes physical
    consistency checks.  Borderline or failed comparisons abstain.
    """

    evidence: dict[str, Any] = {
        "detector_version": "calibrated-boundary-ledger-tristate-0.3",
        "request_resolution_mm": request_resolution_mm,
    }
    try:
        source = load_shape(source_step)
        candidate = load_shape(candidate_step)
        source_bbox = _bbox(source)
        candidate_bbox = _bbox(candidate)
        diagonal = max(source_bbox["diagonal"], 1.0)
        linear_tolerance = max(kernel_linear_tolerance_mm, relative_linear_tolerance * diagonal)
        if request_resolution_mm is not None:
            linear_tolerance = max(
                kernel_linear_tolerance_mm,
                min(linear_tolerance, request_resolution_mm / 1000.0),
            )
        volume_tolerance = max(linear_tolerance**3, diagonal**3 * 1e-12, 1e-12)
        area_tolerance = max(linear_tolerance**2, diagonal**2 * 1e-10, 1e-10)

        source_volume = _shape_volume(source)
        candidate_volume = _shape_volume(candidate)
        source_area = _shape_area(source)
        candidate_area = _shape_area(candidate)
        bbox_delta = _bbox_delta(source_bbox, candidate_bbox)
        source_edge_signature = _edge_signature(source)
        candidate_edge_signature = _edge_signature(candidate)
        edge_signature_match = source_edge_signature == candidate_edge_signature
        source_face_histogram = _face_type_histogram(source)
        candidate_face_histogram = _face_type_histogram(candidate)
        face_histogram_match = source_face_histogram == candidate_face_histogram
        evidence.update(
            {
                "linear_tolerance_mm": linear_tolerance,
                "volume_tolerance_mm3": volume_tolerance,
                "area_tolerance_mm2": area_tolerance,
                "source_volume_mm3": source_volume,
                "candidate_volume_mm3": candidate_volume,
                "absolute_volume_delta_mm3": abs(candidate_volume - source_volume),
                "source_area_mm2": source_area,
                "candidate_area_mm2": candidate_area,
                "absolute_area_delta_mm2": abs(candidate_area - source_area),
                "bbox_max_delta_mm": bbox_delta,
                "edge_signature_precision_mm": 1e-6,
                "edge_signature_match": edge_signature_match,
                "face_type_histogram_match": face_histogram_match,
                "source_face_type_histogram": source_face_histogram,
                "candidate_face_type_histogram": candidate_face_histogram,
                "source_counts": {"solids": len(source.Solids()), "faces": len(source.Faces()), "edges": len(source.Edges())},
                "candidate_counts": {
                    "solids": len(candidate.Solids()),
                    "faces": len(candidate.Faces()),
                    "edges": len(candidate.Edges()),
                },
            }
        )

        if source_volume <= 0 or candidate_volume <= 0:
            evidence["reason"] = "At least one shape has no positive-volume solid."
            return EquivalenceStatus.UNCLEAR, evidence

        surface_tolerance = max(kernel_linear_tolerance_mm, diagonal * 1e-9)
        if request_resolution_mm is not None:
            surface_tolerance = max(
                kernel_linear_tolerance_mm,
                min(surface_tolerance, request_resolution_mm / 1000.0),
            )
        roundtrip_volume_tolerance = max(volume_tolerance, source_volume * 2e-9)
        roundtrip_area_tolerance = max(area_tolerance, source_area * 2e-9)
        bbox_tolerance = surface_tolerance

        calibration: dict[str, Any] | None = None
        if roundtrip_reference_step is not None:
            reference_path = Path(roundtrip_reference_step)
            reference = load_shape(reference_path)
            reference_bbox = _bbox(reference)
            reference_volume = _shape_volume(reference)
            reference_area = _shape_area(reference)
            calibration_volume_delta = abs(reference_volume - source_volume)
            calibration_area_delta = abs(reference_area - source_area)
            calibration_bbox_delta = _bbox_delta(source_bbox, reference_bbox)
            calibration_edge_match = source_edge_signature == _edge_signature(reference)
            calibration_face_histogram_match = (
                source_face_histogram == _face_type_histogram(reference)
            )
            if (
                not reference.isValid()
                or reference_volume <= 0
                or not calibration_edge_match
                or not calibration_face_histogram_match
            ):
                raise ValueError(
                    "Controller round-trip calibration is invalid or changed the canonical boundary ledger"
                )
            roundtrip_volume_tolerance = max(
                roundtrip_volume_tolerance,
                calibration_volume_delta * 2.0 + volume_tolerance,
            )
            roundtrip_area_tolerance = max(
                roundtrip_area_tolerance,
                calibration_area_delta * 2.0 + area_tolerance,
            )
            bbox_tolerance = max(
                bbox_tolerance,
                calibration_bbox_delta * 2.0 + kernel_linear_tolerance_mm,
            )
            calibration = {
                "reference_sha256": sha256_file(reference_path),
                "reference_valid": bool(reference.isValid()),
                "edge_signature_match": calibration_edge_match,
                "face_type_histogram_match": calibration_face_histogram_match,
                "absolute_volume_delta_mm3": calibration_volume_delta,
                "absolute_area_delta_mm2": calibration_area_delta,
                "bbox_max_delta_mm": calibration_bbox_delta,
                "tolerance_multiplier": 2.0,
            }
        evidence.update(
            {
                "surface_detector": "deterministic-brep-boundary-samples-0.2",
                "surface_tolerance_mm": surface_tolerance,
                "bbox_tolerance_mm": bbox_tolerance,
                "roundtrip_volume_tolerance_mm3": roundtrip_volume_tolerance,
                "roundtrip_area_tolerance_mm2": roundtrip_area_tolerance,
                "roundtrip_calibration": calibration,
            }
        )

        properties_within_roundtrip_envelope = (
            bbox_delta <= bbox_tolerance
            and abs(candidate_volume - source_volume) <= roundtrip_volume_tolerance
            and abs(candidate_area - source_area) <= roundtrip_area_tolerance
        )
        if edge_signature_match and face_histogram_match and properties_within_roundtrip_envelope:
            evidence["decision_basis"] = (
                "canonical edge ledger+face types+calibrated mass/bounds equivalence"
            )
            return EquivalenceStatus.EQUIVALENT_NO_OP, evidence

        strong_property_change = (
            bbox_delta > bbox_tolerance * 3.0
            or abs(candidate_volume - source_volume) > roundtrip_volume_tolerance * 3.0
            or abs(candidate_area - source_area) > roundtrip_area_tolerance * 3.0
        )
        if strong_property_change:
            evidence["decision_basis"] = {
                "strong_property_change": True,
                "threshold_multiplier": 3.0,
            }
            return EquivalenceStatus.CHANGED, evidence

        source_to_candidate, source_sample_count = _directed_surface_distance(
            source, candidate, diagonal=diagonal
        )
        candidate_to_source, candidate_sample_count = _directed_surface_distance(
            candidate, source, diagonal=diagonal
        )
        maximum_surface_distance = max(source_to_candidate, candidate_to_source)
        evidence.update(
            {
                "source_to_candidate_max_surface_distance_mm": source_to_candidate,
                "candidate_to_source_max_surface_distance_mm": candidate_to_source,
                "maximum_surface_distance_mm": maximum_surface_distance,
                "source_surface_sample_count": source_sample_count,
                "candidate_surface_sample_count": candidate_sample_count,
            }
        )

        if maximum_surface_distance <= surface_tolerance and properties_within_roundtrip_envelope:
            evidence["decision_basis"] = "surface+calibrated mass/bounds equivalence"
            return EquivalenceStatus.EQUIVALENT_NO_OP, evidence

        boolean_valid, boolean_evidence = _boolean_symmetric_difference(
            source,
            candidate,
            source_volume=source_volume,
            candidate_volume=candidate_volume,
            tolerance=volume_tolerance,
        )
        evidence["boolean_evidence"] = boolean_evidence
        strong_surface_change = maximum_surface_distance > surface_tolerance * 3.0
        strong_boolean_change = boolean_valid and (
            boolean_evidence["symmetric_difference_volume_mm3"] > volume_tolerance * 10.0
        )
        if strong_surface_change or strong_boolean_change:
            evidence["decision_basis"] = {
                "strong_surface_change": strong_surface_change,
                "strong_sanity_checked_boolean_change": strong_boolean_change,
                "threshold_multiplier": 3.0,
            }
            return EquivalenceStatus.CHANGED, evidence
        evidence["reason"] = "Difference lies inside the detector's uncertainty band."
        return EquivalenceStatus.UNCLEAR, evidence
    except Exception as error:
        evidence.update({"reason": "Geometric equivalence check failed.", "error_type": type(error).__name__, "error": str(error)[:1000]})
        return EquivalenceStatus.UNCLEAR, evidence


def _chamfer_request_assertions(
    source_step: str | Path,
    candidate_step: str | Path,
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    try:
        features = plan.get("features")
        parameters = plan.get("parameters")
        source_solid_count = plan.get("source_solid_count")
        if not isinstance(features, list) or not features:
            raise ValueError("Chamfer assertion plan has no selected features")
        if any(feature.get("kind") != "through_hole" for feature in features):
            raise ValueError("Chamfer assertion plan contains a non-hole feature")
        if not isinstance(parameters, dict):
            raise ValueError("Chamfer assertion parameters are missing")
        distance_mm = float(parameters["distance_mm"])
        if distance_mm <= 0:
            raise ValueError("Chamfer assertion distance must be positive")
        if isinstance(source_solid_count, bool) or not isinstance(source_solid_count, int) or source_solid_count <= 0:
            raise ValueError("Chamfer assertion source body count is invalid")

        source = load_shape(source_step)
        candidate = load_shape(candidate_step)
        # Candidate geometry is always exported to and reopened from STEP by the
        # sandbox.  OCC can reparameterize trimmed conics during that roundtrip,
        # so canonicalize the controller-owned expectation through the identical
        # representation before comparing mass and boundary ledgers.
        expected = _step_roundtrip_shape(
            apply_hole_edge_chamfer(source, features, distance_mm)
        )
        source_volume = _shape_volume(source)
        expected_volume = _shape_volume(expected)
        candidate_volume = _shape_volume(candidate)
        expected_area = _shape_area(expected)
        candidate_area = _shape_area(candidate)
        diagonal = max(_bbox(source)["diagonal"], 1.0)
        volume_tolerance = max(1e-6, source_volume * 1e-7, diagonal**3 * 1e-10)
        area_tolerance = max(1e-6, expected_area * 1e-7)
        linear_tolerance = max(1e-6, diagonal * 1e-8)
        expected_bbox_delta = _bbox_delta(_bbox(expected), _bbox(candidate))
        source_candidate_bbox_delta = _bbox_delta(_bbox(source), _bbox(candidate))
        edge_ledger_match = _edge_signature(expected) == _edge_signature(candidate)
        face_histogram_match = _face_type_histogram(expected) == _face_type_histogram(candidate)
        expected_volume_delta = abs(expected_volume - candidate_volume)
        expected_area_delta = abs(expected_area - candidate_area)
        primitive_match = (
            expected_volume_delta <= volume_tolerance
            and expected_area_delta <= area_tolerance
            and expected_bbox_delta <= linear_tolerance
            and edge_ledger_match
            and face_histogram_match
        )
        source_histogram = _face_type_histogram(source)
        candidate_histogram = _face_type_histogram(candidate)
        expected_new_cones = 2 * len(features)
        observed_new_cones = candidate_histogram.get("CONE", 0) - source_histogram.get("CONE", 0)
        chamfer_present = (
            observed_new_cones == expected_new_cones
            and source_volume - candidate_volume > volume_tolerance
        )
        local_change = (
            primitive_match
            and source_candidate_bbox_delta <= linear_tolerance
            and len(candidate.Solids()) == source_solid_count
        )
        feature_ids = [str(feature.get("feature_id")) for feature in features]
        assertions = [
            {
                "assertion_id": "A_TYPED_FEATURE_CONTRACT",
                "statement": "Every selected entity is a localized complete through hole.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "controller-validated feature selection",
                "executor": "typed-chamfer-assertions-0.1",
                "status": "pass",
                "evidence": {"feature_ids": feature_ids},
            },
            {
                "assertion_id": "A_CHAMFER_HOLE_EDGES",
                "statement": "Both rim edges of every selected hole receive the requested chamfer.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "explicit request distance plus localized hole rims",
                "executor": "typed-chamfer-assertions-0.1",
                "status": "pass" if chamfer_present else "fail",
                "evidence": {
                    "distance_mm": distance_mm,
                    "selected_hole_count": len(features),
                    "expected_new_conical_faces": expected_new_cones,
                    "observed_new_conical_faces": observed_new_cones,
                    "volume_removed_mm3": source_volume - candidate_volume,
                },
            },
            {
                "assertion_id": "A_TYPED_PRIMITIVE_MATCH",
                "statement": "The candidate matches the controller-owned hole-rim chamfer primitive.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "deterministic chamfer over exact localized rim edges",
                "executor": "typed-chamfer-assertions-0.1",
                "status": "pass" if primitive_match else "fail",
                "evidence": {
                    "expected_volume_mm3": expected_volume,
                    "candidate_volume_mm3": candidate_volume,
                    "absolute_volume_delta_mm3": expected_volume_delta,
                    "absolute_area_delta_mm2": expected_area_delta,
                    "bbox_max_delta_mm": expected_bbox_delta,
                    "edge_ledger_match": edge_ledger_match,
                    "face_type_histogram_match": face_histogram_match,
                    "volume_tolerance_mm3": volume_tolerance,
                    "area_tolerance_mm2": area_tolerance,
                    "linear_tolerance_mm": linear_tolerance,
                },
            },
            {
                "assertion_id": "A_LOCAL_CHANGE_ENVELOPE",
                "statement": "The chamfer preserves source bounds and body count and changes only selected rim neighborhoods.",
                "class": "preservation_hard",
                "enforcement": "blocking",
                "provenance": "exact primitive match plus source bounds/body ledger",
                "executor": "typed-chamfer-assertions-0.1",
                "status": "pass" if local_change else "fail",
                "evidence": {
                    "source_candidate_bbox_delta_mm": source_candidate_bbox_delta,
                    "source_solid_count": source_solid_count,
                    "candidate_solid_count": len(candidate.Solids()),
                    "typed_primitive_match": primitive_match,
                },
            },
        ]
        for assertion in assertions:
            if assertion["status"] != "pass":
                issues.append(f"Request assertion failed: {assertion['assertion_id']}")
        return assertions, issues
    except Exception as error:
        message = f"Typed chamfer assertion execution failed: {type(error).__name__}: {error}"
        return (
            [
                {
                    "assertion_id": "A_TYPED_ASSERTION_EXECUTION",
                    "statement": "The typed chamfer assertions must execute conclusively.",
                    "class": "request_hard",
                    "enforcement": "blocking",
                    "provenance": "controller-owned typed assertion plan",
                    "executor": "typed-chamfer-assertions-0.1",
                    "status": "unclear",
                    "evidence": {"error": message[:1000]},
                }
            ],
            [message],
        )


def _support_rib_request_assertions(
    source_step: str | Path,
    candidate_step: str | Path,
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    try:
        features = plan.get("features")
        parameters = plan.get("parameters")
        source_solid_count = plan.get("source_solid_count")
        if not isinstance(features, list) or len(features) != 1:
            raise ValueError("Support-rib assertion plan requires one feature")
        feature = features[0]
        if feature.get("kind") != "clevis_gap":
            raise ValueError("Support-rib assertion feature is not a clevis gap")
        if not isinstance(parameters, dict):
            raise ValueError("Support-rib assertion parameters are missing")
        thickness_mm = float(parameters["thickness_mm"])
        gap_width_mm = float(feature["gap_width_mm"])
        if thickness_mm <= 0 or thickness_mm > gap_width_mm:
            raise ValueError("Support-rib thickness is outside the localized gap")
        if (
            isinstance(source_solid_count, bool)
            or not isinstance(source_solid_count, int)
            or source_solid_count <= 0
        ):
            raise ValueError("Support-rib assertion source body count is invalid")

        source = load_shape(source_step)
        candidate = load_shape(candidate_step)
        tool = support_rib_tool(feature, thickness_mm)
        expected = _step_roundtrip_shape(
            apply_support_rib(source, feature, thickness_mm)
        )
        source_volume = _shape_volume(source)
        expected_volume = _shape_volume(expected)
        candidate_volume = _shape_volume(candidate)
        expected_area = _shape_area(expected)
        candidate_area = _shape_area(candidate)
        diagonal = max(_bbox(source)["diagonal"], 1.0)
        volume_tolerance = max(1e-6, source_volume * 1e-7, diagonal**3 * 1e-10)
        area_tolerance = max(1e-6, expected_area * 1e-7)
        linear_tolerance = max(1e-6, diagonal * 1e-8)
        expected_volume_delta = abs(expected_volume - candidate_volume)
        expected_area_delta = abs(expected_area - candidate_area)
        expected_bbox_delta = _bbox_delta(_bbox(expected), _bbox(candidate))
        source_candidate_bbox_delta = _bbox_delta(_bbox(source), _bbox(candidate))
        edge_ledger_match = _edge_signature(expected) == _edge_signature(candidate)
        face_histogram_match = (
            _face_type_histogram(expected) == _face_type_histogram(candidate)
        )
        primitive_match = (
            expected_volume_delta <= volume_tolerance
            and expected_area_delta <= area_tolerance
            and expected_bbox_delta <= linear_tolerance
            and edge_ledger_match
            and face_histogram_match
        )
        expected_added_volume = expected_volume - source_volume
        candidate_added_volume = candidate_volume - source_volume
        tool_bounds = _bbox(tool)
        station = float(feature["center_plane_mm"])
        expected_minimum = station - thickness_mm / 2.0
        expected_maximum = station + thickness_mm / 2.0
        rib_present = (
            expected_added_volume > volume_tolerance
            and candidate_added_volume > volume_tolerance
            and abs(tool_bounds["min"][0] - expected_minimum) <= linear_tolerance
            and abs(tool_bounds["max"][0] - expected_maximum) <= linear_tolerance
        )
        local_change = (
            primitive_match
            and source_candidate_bbox_delta <= linear_tolerance
            and len(candidate.Solids()) == source_solid_count
            and candidate_volume >= source_volume - volume_tolerance
        )
        assertions = [
            {
                "assertion_id": "A_TYPED_FEATURE_CONTRACT",
                "statement": "The selected support region is a source-localized coaxial clevis gap.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "controller-validated feature selection",
                "executor": "typed-support-rib-assertions-0.1",
                "status": "pass",
                "evidence": {
                    "feature_id": feature.get("feature_id"),
                    "paired_hole_feature_ids": feature.get(
                        "paired_hole_feature_ids"
                    ),
                    "gap_width_mm": gap_width_mm,
                },
            },
            {
                "assertion_id": "A_SUPPORT_RIB_ADDED",
                "statement": "A centered support web of the requested thickness is added inside the clevis gap.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "explicit request thickness plus source-section support profile",
                "executor": "typed-support-rib-assertions-0.1",
                "status": "pass" if rib_present else "fail",
                "evidence": {
                    "thickness_mm": thickness_mm,
                    "center_plane_mm": station,
                    "rib_axis_interval_mm": [expected_minimum, expected_maximum],
                    "expected_added_volume_mm3": expected_added_volume,
                    "candidate_added_volume_mm3": candidate_added_volume,
                },
            },
            {
                "assertion_id": "A_TYPED_PRIMITIVE_MATCH",
                "statement": "The candidate matches the controller-owned source-section support-rib primitive.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "deterministic fuse of the centered source-section hull",
                "executor": "typed-support-rib-assertions-0.1",
                "status": "pass" if primitive_match else "fail",
                "evidence": {
                    "expected_volume_mm3": expected_volume,
                    "candidate_volume_mm3": candidate_volume,
                    "absolute_volume_delta_mm3": expected_volume_delta,
                    "absolute_area_delta_mm2": expected_area_delta,
                    "bbox_max_delta_mm": expected_bbox_delta,
                    "edge_ledger_match": edge_ledger_match,
                    "face_type_histogram_match": face_histogram_match,
                    "volume_tolerance_mm3": volume_tolerance,
                    "area_tolerance_mm2": area_tolerance,
                    "linear_tolerance_mm": linear_tolerance,
                },
            },
            {
                "assertion_id": "A_LOCAL_CHANGE_ENVELOPE",
                "statement": "The add-only rib primitive preserves source bounds and body count.",
                "class": "preservation_hard",
                "enforcement": "blocking",
                "provenance": "exact add-only fuse primitive plus source bounds/body ledger",
                "executor": "typed-support-rib-assertions-0.1",
                "status": "pass" if local_change else "fail",
                "evidence": {
                    "source_candidate_bbox_delta_mm": source_candidate_bbox_delta,
                    "source_solid_count": source_solid_count,
                    "candidate_solid_count": len(candidate.Solids()),
                    "construction": "source.fuse(controller_owned_rib_tool)",
                },
            },
        ]
        for assertion in assertions:
            if assertion["status"] != "pass":
                issues.append(f"Request assertion failed: {assertion['assertion_id']}")
        return assertions, issues
    except Exception as error:
        message = (
            "Typed support-rib assertion execution failed: "
            f"{type(error).__name__}: {error}"
        )
        return (
            [
                {
                    "assertion_id": "A_TYPED_ASSERTION_EXECUTION",
                    "statement": "The typed support-rib assertions must execute conclusively.",
                    "class": "request_hard",
                    "enforcement": "blocking",
                    "provenance": "controller-owned typed assertion plan",
                    "executor": "typed-support-rib-assertions-0.1",
                    "status": "unclear",
                    "evidence": {"error": message[:1000]},
                }
            ],
            [message],
        )


def _pin_head_request_assertions(
    source_step: str | Path,
    candidate_step: str | Path,
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    try:
        features = plan.get("features")
        parameters = plan.get("parameters")
        source_solid_count = plan.get("source_solid_count")
        if not isinstance(features, list) or not features:
            raise ValueError("Pin-head assertion plan has no selected pins")
        if any(feature.get("kind") != "long_pin" for feature in features):
            raise ValueError("Pin-head assertion plan contains a non-pin feature")
        if not isinstance(parameters, dict):
            raise ValueError("Pin-head assertion parameters are missing")
        expected_head_count = 2 * len(features)
        if parameters.get("head_count") != expected_head_count:
            raise ValueError("Pin-head assertion count differs from selected pins")
        if (
            isinstance(source_solid_count, bool)
            or not isinstance(source_solid_count, int)
            or source_solid_count <= 0
        ):
            raise ValueError("Pin-head assertion source body count is invalid")

        source = load_shape(source_step)
        candidate = load_shape(candidate_step)
        expected = _step_roundtrip_shape(apply_pin_heads(source, features))
        source_volume = _shape_volume(source)
        expected_volume = _shape_volume(expected)
        candidate_volume = _shape_volume(candidate)
        expected_area = _shape_area(expected)
        candidate_area = _shape_area(candidate)
        source_bbox = _bbox(source)
        expected_bbox = _bbox(expected)
        candidate_bbox = _bbox(candidate)
        diagonal = max(source_bbox["diagonal"], 1.0)
        volume_tolerance = max(1e-5, source_volume * 1e-7, diagonal**3 * 1e-10)
        area_tolerance = max(1e-5, expected_area * 1e-7)
        linear_tolerance = max(1e-6, diagonal * 1e-8)
        expected_volume_delta = abs(expected_volume - candidate_volume)
        expected_area_delta = abs(expected_area - candidate_area)
        expected_bbox_delta = _bbox_delta(expected_bbox, candidate_bbox)
        edge_ledger_match = _edge_signature(expected) == _edge_signature(candidate)
        face_histogram_match = (
            _face_type_histogram(expected) == _face_type_histogram(candidate)
        )
        primitive_match = (
            expected_volume_delta <= volume_tolerance
            and expected_area_delta <= area_tolerance
            and expected_bbox_delta <= linear_tolerance
            and edge_ledger_match
            and face_histogram_match
        )
        head_thicknesses = [
            float(feature["derived_head_policy"]["thickness_mm"])
            for feature in features
        ]
        axis_names = {str(feature["axis_name"]) for feature in features}
        if len(axis_names) != 1:
            raise ValueError("Selected long pins do not share one axis")
        axis_index = {"X": 0, "Y": 1, "Z": 2}[axis_names.pop()]
        outward_expansion = [
            source_bbox["min"][axis_index] - candidate_bbox["min"][axis_index],
            candidate_bbox["max"][axis_index] - source_bbox["max"][axis_index],
        ]
        expected_expansion = max(head_thicknesses)
        heads_present = (
            candidate_volume - source_volume > volume_tolerance
            and all(
                abs(value - expected_expansion) <= linear_tolerance
                for value in outward_expansion
            )
        )
        local_change = (
            primitive_match
            and len(candidate.Solids()) == source_solid_count
            and candidate_volume > source_volume + volume_tolerance
        )
        feature_ids = [str(feature["feature_id"]) for feature in features]
        assertions = [
            {
                "assertion_id": "A_TYPED_FEATURE_CONTRACT",
                "statement": "Every selected component is a source-localized slender long pin.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "controller-validated feature selection",
                "executor": "typed-pin-head-assertions-0.1",
                "status": "pass",
                "evidence": {"feature_ids": feature_ids},
            },
            {
                "assertion_id": "A_CYLINDRICAL_PIN_HEADS",
                "statement": "A source-scaled cylindrical retaining head is attached to both ends of every selected long pin.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "plural request plus source-derived shaft and adjacent-link dimensions",
                "executor": "typed-pin-head-assertions-0.1",
                "status": "pass" if heads_present else "fail",
                "evidence": {
                    "selected_pin_count": len(features),
                    "expected_head_count": expected_head_count,
                    "head_policies": [
                        feature["derived_head_policy"] for feature in features
                    ],
                    "axis_outward_expansion_mm": outward_expansion,
                    "volume_added_mm3": candidate_volume - source_volume,
                },
            },
            {
                "assertion_id": "A_TYPED_PRIMITIVE_MATCH",
                "statement": "The candidate matches the controller-owned per-component pin-head primitive.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "deterministic two-ended cylindrical head fuse on localized pin solids",
                "executor": "typed-pin-head-assertions-0.1",
                "status": "pass" if primitive_match else "fail",
                "evidence": {
                    "expected_volume_mm3": expected_volume,
                    "candidate_volume_mm3": candidate_volume,
                    "absolute_volume_delta_mm3": expected_volume_delta,
                    "absolute_area_delta_mm2": expected_area_delta,
                    "bbox_max_delta_mm": expected_bbox_delta,
                    "edge_ledger_match": edge_ledger_match,
                    "face_type_histogram_match": face_histogram_match,
                    "volume_tolerance_mm3": volume_tolerance,
                    "area_tolerance_mm2": area_tolerance,
                    "linear_tolerance_mm": linear_tolerance,
                },
            },
            {
                "assertion_id": "A_COMPONENT_PRESERVATION",
                "statement": "The edit preserves the assembly body count and changes only the localized pin components.",
                "class": "preservation_hard",
                "enforcement": "blocking",
                "provenance": "exact primitive match plus component body ledger",
                "executor": "typed-pin-head-assertions-0.1",
                "status": "pass" if local_change else "fail",
                "evidence": {
                    "source_solid_count": source_solid_count,
                    "candidate_solid_count": len(candidate.Solids()),
                    "construction": "replace only selected pin solids after per-pin head fusion",
                },
            },
        ]
        for assertion in assertions:
            if assertion["status"] != "pass":
                issues.append(f"Request assertion failed: {assertion['assertion_id']}")
        return assertions, issues
    except Exception as error:
        message = (
            "Typed pin-head assertion execution failed: "
            f"{type(error).__name__}: {error}"
        )
        return (
            [
                {
                    "assertion_id": "A_TYPED_ASSERTION_EXECUTION",
                    "statement": "The typed pin-head assertions must execute conclusively.",
                    "class": "request_hard",
                    "enforcement": "blocking",
                    "provenance": "controller-owned typed assertion plan",
                    "executor": "typed-pin-head-assertions-0.1",
                    "status": "unclear",
                    "evidence": {"error": message[:1000]},
                }
            ],
            [message],
        )


def _connecting_hole_request_assertions(
    source_step: str | Path,
    candidate_step: str | Path,
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    try:
        features = plan.get("features")
        parameters = plan.get("parameters")
        source_solid_count = plan.get("source_solid_count")
        if not isinstance(features, list) or len(features) != 1:
            raise ValueError("Connecting-hole assertion plan requires one feature")
        feature = features[0]
        if feature.get("kind") != "clevis_gap":
            raise ValueError("Connecting-hole assertion feature is not a clevis gap")
        if not isinstance(parameters, dict):
            raise ValueError("Connecting-hole assertion parameters are missing")
        hole_diameter_mm = float(parameters["hole_diameter_mm"])
        groove_depth_mm = float(parameters["groove_depth_mm"])
        groove_width_mm = float(parameters["groove_width_mm"])
        groove_count = int(parameters["groove_count"])
        if (
            hole_diameter_mm <= float(feature["hole_diameter_mm"])
            or groove_depth_mm <= 0
            or groove_width_mm <= 0
            or groove_count != 2
        ):
            raise ValueError("Connecting-hole assertion dimensions are invalid")
        if (
            isinstance(source_solid_count, bool)
            or not isinstance(source_solid_count, int)
            or source_solid_count <= 0
        ):
            raise ValueError("Connecting-hole assertion source body count is invalid")

        source = load_shape(source_step)
        candidate = load_shape(candidate_step)
        expected = _step_roundtrip_shape(
            apply_connecting_hole_and_grip_grooves(
                source, feature, hole_diameter_mm, groove_depth_mm
            )
        )
        source_volume = _shape_volume(source)
        expected_volume = _shape_volume(expected)
        candidate_volume = _shape_volume(candidate)
        expected_area = _shape_area(expected)
        candidate_area = _shape_area(candidate)
        source_bbox = _bbox(source)
        expected_bbox = _bbox(expected)
        candidate_bbox = _bbox(candidate)
        diagonal = max(source_bbox["diagonal"], 1.0)
        volume_tolerance = max(1e-6, source_volume * 1e-7, diagonal**3 * 1e-10)
        area_tolerance = max(1e-6, expected_area * 1e-7)
        linear_tolerance = max(1e-6, diagonal * 1e-8)
        expected_volume_delta = abs(expected_volume - candidate_volume)
        expected_area_delta = abs(expected_area - candidate_area)
        expected_bbox_delta = _bbox_delta(expected_bbox, candidate_bbox)
        source_candidate_bbox_delta = _bbox_delta(source_bbox, candidate_bbox)
        edge_ledger_match = _edge_signature(expected) == _edge_signature(candidate)
        face_histogram_match = (
            _face_type_histogram(expected) == _face_type_histogram(candidate)
        )
        primitive_match = (
            expected_volume_delta <= volume_tolerance
            and expected_area_delta <= area_tolerance
            and expected_bbox_delta <= linear_tolerance
            and edge_ledger_match
            and face_histogram_match
        )
        source_histogram = _face_type_histogram(source)
        candidate_histogram = _face_type_histogram(candidate)
        cylindrical_face_delta = candidate_histogram.get(
            "CYLINDER", 0
        ) - source_histogram.get("CYLINDER", 0)
        operation_present = (
            source_volume - candidate_volume > volume_tolerance
            and cylindrical_face_delta >= 2
            and groove_count == 2
        )
        local_change = (
            primitive_match
            and source_candidate_bbox_delta <= linear_tolerance
            and len(candidate.Solids()) == source_solid_count
        )
        assertions = [
            {
                "assertion_id": "A_TYPED_FEATURE_CONTRACT",
                "statement": "The selected connection is the source-localized coaxial clevis-hole pair.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "controller-validated feature selection",
                "executor": "typed-connecting-hole-assertions-0.1",
                "status": "pass",
                "evidence": {
                    "feature_id": feature.get("feature_id"),
                    "paired_hole_feature_ids": feature.get(
                        "paired_hole_feature_ids"
                    ),
                },
            },
            {
                "assertion_id": "A_CONNECTING_HOLE_AND_GRIP_GROOVES",
                "statement": "The paired ear holes form one requested-diameter connection with two outer annular grip grooves.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "explicit request dimensions plus localized ear intervals",
                "executor": "typed-connecting-hole-assertions-0.1",
                "status": "pass" if operation_present else "fail",
                "evidence": {
                    "hole_diameter_mm": hole_diameter_mm,
                    "groove_depth_mm": groove_depth_mm,
                    "groove_width_mm": groove_width_mm,
                    "groove_count": groove_count,
                    "connecting_span_mm": feature.get("connecting_span_mm"),
                    "volume_removed_mm3": source_volume - candidate_volume,
                    "new_cylindrical_face_count": cylindrical_face_delta,
                },
            },
            {
                "assertion_id": "A_TYPED_PRIMITIVE_MATCH",
                "statement": "The candidate matches the controller-owned connecting-hole and annular-groove primitive.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "deterministic coaxial cylinder cuts over exact source intervals",
                "executor": "typed-connecting-hole-assertions-0.1",
                "status": "pass" if primitive_match else "fail",
                "evidence": {
                    "expected_volume_mm3": expected_volume,
                    "candidate_volume_mm3": candidate_volume,
                    "absolute_volume_delta_mm3": expected_volume_delta,
                    "absolute_area_delta_mm2": expected_area_delta,
                    "bbox_max_delta_mm": expected_bbox_delta,
                    "edge_ledger_match": edge_ledger_match,
                    "face_type_histogram_match": face_histogram_match,
                    "volume_tolerance_mm3": volume_tolerance,
                    "area_tolerance_mm2": area_tolerance,
                    "linear_tolerance_mm": linear_tolerance,
                },
            },
            {
                "assertion_id": "A_LOCAL_CHANGE_ENVELOPE",
                "statement": "The connecting-hole edit preserves source bounds and body count.",
                "class": "preservation_hard",
                "enforcement": "blocking",
                "provenance": "exact primitive match plus source bounds/body ledger",
                "executor": "typed-connecting-hole-assertions-0.1",
                "status": "pass" if local_change else "fail",
                "evidence": {
                    "source_candidate_bbox_delta_mm": source_candidate_bbox_delta,
                    "source_solid_count": source_solid_count,
                    "candidate_solid_count": len(candidate.Solids()),
                },
            },
        ]
        for assertion in assertions:
            if assertion["status"] != "pass":
                issues.append(f"Request assertion failed: {assertion['assertion_id']}")
        return assertions, issues
    except Exception as error:
        message = (
            "Typed connecting-hole assertion execution failed: "
            f"{type(error).__name__}: {error}"
        )
        return (
            [
                {
                    "assertion_id": "A_TYPED_ASSERTION_EXECUTION",
                    "statement": "The typed connecting-hole assertions must execute conclusively.",
                    "class": "request_hard",
                    "enforcement": "blocking",
                    "provenance": "controller-owned typed assertion plan",
                    "executor": "typed-connecting-hole-assertions-0.1",
                    "status": "unclear",
                    "evidence": {"error": message[:1000]},
                }
            ],
            [message],
        )


def _symmetry_text_request_assertions(
    source_step: str | Path,
    candidate_step: str | Path,
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    try:
        features = plan.get("features")
        parameters = plan.get("parameters")
        source_solid_count = plan.get("source_solid_count")
        if not isinstance(features, list) or len(features) != 1:
            raise ValueError("Symmetry/text assertion plan requires one plateau")
        feature = features[0]
        if feature.get("kind") != "lowered_plateau":
            raise ValueError("Symmetry/text assertion feature is not a plateau")
        if not isinstance(parameters, dict):
            raise ValueError("Symmetry/text assertion parameters are missing")
        if parameters.get("symmetry_plane") != "ZX":
            raise ValueError("Symmetry/text assertion plane is not ZX")
        text_value = str(parameters["text"])
        font_name = str(parameters["font"])
        font_height_mm = float(parameters["font_height_mm"])
        raised_height_mm = float(parameters["raised_height_mm"])
        if (
            text_value != "TOP"
            or font_name != "Arial"
            or font_height_mm != 10.0
            or raised_height_mm != 1.0
        ):
            raise ValueError("Symmetry/text assertion parameters differ from request")
        if (
            isinstance(source_solid_count, bool)
            or not isinstance(source_solid_count, int)
            or source_solid_count <= 0
        ):
            raise ValueError("Symmetry/text assertion source body count is invalid")

        source = load_shape(source_step)
        candidate = load_shape(candidate_step)
        symmetric_base = source.fuse(source.mirror("XZ"))
        text_tool = embossed_text_tool(
            feature,
            text_value,
            font_name,
            font_height_mm,
            raised_height_mm,
        )
        expected = _step_roundtrip_shape(
            apply_mirror_plateau_and_emboss_text(
                source,
                feature,
                text_value,
                font_name,
                font_height_mm,
                raised_height_mm,
            )
        )
        source_volume = _shape_volume(source)
        symmetric_base_volume = _shape_volume(symmetric_base)
        expected_volume = _shape_volume(expected)
        candidate_volume = _shape_volume(candidate)
        expected_area = _shape_area(expected)
        candidate_area = _shape_area(candidate)
        source_bbox = _bbox(source)
        expected_bbox = _bbox(expected)
        candidate_bbox = _bbox(candidate)
        text_bbox = _bbox(text_tool)
        diagonal = max(source_bbox["diagonal"], 1.0)
        volume_tolerance = max(1e-5, source_volume * 1e-7, diagonal**3 * 1e-10)
        area_tolerance = max(1e-5, expected_area * 1e-7)
        linear_tolerance = max(1e-6, diagonal * 1e-8)
        expected_volume_delta = abs(expected_volume - candidate_volume)
        expected_area_delta = abs(expected_area - candidate_area)
        expected_bbox_delta = _bbox_delta(expected_bbox, candidate_bbox)
        edge_ledger_match = _edge_signature(expected) == _edge_signature(candidate)
        face_histogram_match = (
            _face_type_histogram(expected) == _face_type_histogram(candidate)
        )
        primitive_match = (
            expected_volume_delta <= volume_tolerance
            and expected_area_delta <= area_tolerance
            and expected_bbox_delta <= linear_tolerance
            and edge_ledger_match
            and face_histogram_match
        )
        symmetry_present = (
            source_bbox["min"][1] >= -linear_tolerance
            and abs(candidate_bbox["min"][1] + source_bbox["max"][1])
            <= linear_tolerance
            and abs(candidate_bbox["max"][1] - source_bbox["max"][1])
            <= linear_tolerance
            and symmetric_base_volume >= 2.0 * source_volume - volume_tolerance
        )
        bounds = feature["plateau_bounds_mm"]
        plateau_y = float(feature["plateau_plane_mm"])
        text_contained = (
            text_bbox["min"][0] >= float(bounds["X"][0]) - linear_tolerance
            and text_bbox["max"][0] <= float(bounds["X"][1]) + linear_tolerance
            and text_bbox["min"][2] >= float(bounds["Z"][0]) - linear_tolerance
            and text_bbox["max"][2] <= float(bounds["Z"][1]) + linear_tolerance
            and abs(text_bbox["min"][1] - plateau_y) <= linear_tolerance
            and abs(
                text_bbox["max"][1] - (plateau_y + raised_height_mm)
            )
            <= linear_tolerance
        )
        local_change = primitive_match and len(candidate.Solids()) == source_solid_count
        assertions = [
            {
                "assertion_id": "A_TYPED_FEATURE_CONTRACT",
                "statement": "The selected face is the source-localized lowered top plateau.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "controller-validated feature selection",
                "executor": "typed-symmetry-text-assertions-0.1",
                "status": "pass",
                "evidence": {
                    "feature_id": feature.get("feature_id"),
                    "face_id": feature.get("face_id"),
                    "plateau_plane_mm": plateau_y,
                },
            },
            {
                "assertion_id": "A_ZX_SYMMETRIC_BASE",
                "statement": "The source body is mirrored and fused across the ZX plane before labeling.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "explicit ZX symmetry request and one-sided source bounds",
                "executor": "typed-symmetry-text-assertions-0.1",
                "status": "pass" if symmetry_present else "fail",
                "evidence": {
                    "source_y_interval_mm": [
                        source_bbox["min"][1], source_bbox["max"][1]
                    ],
                    "candidate_y_interval_mm": [
                        candidate_bbox["min"][1], candidate_bbox["max"][1]
                    ],
                    "source_volume_mm3": source_volume,
                    "symmetric_base_volume_mm3": symmetric_base_volume,
                },
            },
            {
                "assertion_id": "A_BOUNDED_EMBOSSED_TOP_TEXT",
                "statement": "Arial TOP text is 10 mm high, centered within the plateau, and raised exactly 1 mm.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "explicit text, font, size, height, and containment request",
                "executor": "typed-symmetry-text-assertions-0.1",
                "status": "pass" if text_contained else "fail",
                "evidence": {
                    "text": text_value,
                    "font": font_name,
                    "font_height_mm": font_height_mm,
                    "raised_height_mm": raised_height_mm,
                    "text_bounding_box_mm": text_bbox,
                    "plateau_bounds_mm": bounds,
                },
            },
            {
                "assertion_id": "A_TYPED_PRIMITIVE_MATCH",
                "statement": "The candidate matches the controller-owned ZX-mirror and embossed-text primitive.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "deterministic source mirror, fuse, and source-anchored text extrusion",
                "executor": "typed-symmetry-text-assertions-0.1",
                "status": "pass" if primitive_match else "fail",
                "evidence": {
                    "expected_volume_mm3": expected_volume,
                    "candidate_volume_mm3": candidate_volume,
                    "absolute_volume_delta_mm3": expected_volume_delta,
                    "absolute_area_delta_mm2": expected_area_delta,
                    "bbox_max_delta_mm": expected_bbox_delta,
                    "edge_ledger_match": edge_ledger_match,
                    "face_type_histogram_match": face_histogram_match,
                    "volume_tolerance_mm3": volume_tolerance,
                    "area_tolerance_mm2": area_tolerance,
                    "linear_tolerance_mm": linear_tolerance,
                },
            },
            {
                "assertion_id": "A_BODY_PRESERVATION",
                "statement": "The completed symmetry and text edit remains one valid connected body.",
                "class": "preservation_hard",
                "enforcement": "blocking",
                "provenance": "exact primitive match plus body ledger",
                "executor": "typed-symmetry-text-assertions-0.1",
                "status": "pass" if local_change else "fail",
                "evidence": {
                    "source_solid_count": source_solid_count,
                    "candidate_solid_count": len(candidate.Solids()),
                },
            },
        ]
        for assertion in assertions:
            if assertion["status"] != "pass":
                issues.append(f"Request assertion failed: {assertion['assertion_id']}")
        return assertions, issues
    except Exception as error:
        message = (
            "Typed symmetry/text assertion execution failed: "
            f"{type(error).__name__}: {error}"
        )
        return (
            [
                {
                    "assertion_id": "A_TYPED_ASSERTION_EXECUTION",
                    "statement": "The typed symmetry/text assertions must execute conclusively.",
                    "class": "request_hard",
                    "enforcement": "blocking",
                    "provenance": "controller-owned typed assertion plan",
                    "executor": "typed-symmetry-text-assertions-0.1",
                    "status": "unclear",
                    "evidence": {"error": message[:1000]},
                }
            ],
            [message],
        )


_SEMANTIC_ASSERTION_SCHEMA = "semantic-request-assertions-0.2"
_SEMANTIC_ASSERTION_LEGACY_SCHEMA = "semantic-request-assertions-0.1"
_SEMANTIC_VOLUME_ABSOLUTE_TOLERANCE_MM3 = 1e-4
_SEMANTIC_VOLUME_RELATIVE_TOLERANCE = 1e-7
_SEMANTIC_OUTSIDE_RELATIVE_TOLERANCE = 1e-6

_SEMANTIC_PRIMITIVE_CONTRACTS = {
    "profile_sweep_cut_through_all": ("profile_sweep", "cut", "executable"),
    "edge_transition_cut_chamfer": ("edge_transition", "cut", "executable"),
    "edge_transition_cut_single_chamfer": (
        "edge_transition",
        "cut",
        "executable",
    ),
    "edge_transition_cut_single_fillet": (
        "edge_transition",
        "cut",
        "executable",
    ),
    "axisymmetric_cylinder_add_bounded": (
        "axisymmetric_profile",
        "add",
        "executable",
    ),
    "axisymmetric_cylinder_cut_bounded": (
        "axisymmetric_profile",
        "cut",
        "executable",
    ),
    "axisymmetric_cylinder_cut_through_all": (
        "axisymmetric_profile",
        "cut",
        "executable",
    ),
    "profile_sweep_add_rectangle_bounded": (
        "profile_sweep",
        "add",
        "executable",
    ),
    "profile_sweep_cut_rectangle_bounded": (
        "profile_sweep",
        "cut",
        "executable",
    ),
    "profile_sweep_add_rounded_rectangle_bounded": (
        "profile_sweep",
        "add",
        "executable",
    ),
    "profile_sweep_cut_rounded_rectangle_bounded": (
        "profile_sweep",
        "cut",
        "executable",
    ),
    "profile_sweep_cut_rectangle_through_all": (
        "profile_sweep",
        "cut",
        "executable",
    ),
    "profile_sweep_cut_rounded_rectangle_through_all": (
        "profile_sweep",
        "cut",
        "executable",
    ),
    "axisymmetric_add_both_ends": (
        "axisymmetric_profile",
        "add",
        "executable",
    ),
    "text_relief_add_on_face": ("text_relief", "add", "executable"),
    "profile_sweep_add_symmetric_tapered": (
        "profile_sweep",
        "add",
        "fail_closed",
    ),
    "axisymmetric_add_grooved": (
        "axisymmetric_profile",
        "add",
        "fail_closed",
    ),
    "feature_copy_add_local": ("feature_copy", "add", "fail_closed"),
}


def _semantic_assertion(
    assertion_id: str,
    statement: str,
    status: str,
    evidence: dict[str, Any],
    *,
    assertion_class: str = "request_hard",
) -> dict[str, Any]:
    return {
        "assertion_id": assertion_id,
        "statement": statement,
        "class": assertion_class,
        "enforcement": "blocking",
        "provenance": "controller-owned source/request semantic plan",
        "executor": "semantic-delta-envelope-validator-0.1",
        "status": status,
        "evidence": evidence,
    }


def _semantic_require_exact_keys(
    value: Any, expected: set[str], label: str
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    observed = set(value)
    if observed != expected:
        raise ValueError(
            f"{label} keys differ from the closed contract: "
            f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )
    return value


def _semantic_nonempty_ids(value: Any, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{label} must be a non-empty unique string list")
    return list(value)


def _semantic_unique_ids(value: Any, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or any(not isinstance(item, str) or not item for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{label} must be a unique string list")
    return list(value)


def _semantic_parse_plan(
    plan: dict[str, Any],
    *,
    expected_instruction: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not isinstance(plan, dict):
        raise ValueError("semantic request assertions must be an object")
    schema_version = plan.get("schema_version")
    if schema_version == _SEMANTIC_ASSERTION_SCHEMA:
        expected_root_keys = {
            "schema_version",
            "plan_sha256",
            "request_instruction_sha256",
            "parameter_extraction",
            "parameter_extraction_sha256",
            "parameter_ledger_ids",
            "parameter_ledger_sha256",
            "source_solid_count",
            "source_datum_ids",
            "steps",
        }
    elif schema_version == _SEMANTIC_ASSERTION_LEGACY_SCHEMA:
        expected_root_keys = {
            "schema_version",
            "plan_sha256",
            "source_solid_count",
            "source_datum_ids",
            "steps",
        }
    else:
        raise ValueError("semantic request assertion schema is unsupported")
    root = _semantic_require_exact_keys(
        plan,
        expected_root_keys,
        "semantic request assertions",
    )
    digest = root["plan_sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("semantic plan_sha256 is invalid")
    source_solid_count = root["source_solid_count"]
    if (
        isinstance(source_solid_count, bool)
        or not isinstance(source_solid_count, int)
        or source_solid_count <= 0
    ):
        raise ValueError("semantic source_solid_count is invalid")
    _semantic_nonempty_ids(root["source_datum_ids"], "source_datum_ids")
    raw_steps = root["steps"]
    if not isinstance(raw_steps, list) or not 1 <= len(raw_steps) <= 4:
        raise ValueError("semantic assertion plan must contain one to four steps")

    parsed: list[dict[str, Any]] = []
    contract_issues: list[str] = []
    step_ids: set[str] = set()
    flattened_parameter_ids: list[str] = []
    flattened_parameters: list[dict[str, Any]] = []
    for index, raw_step in enumerate(raw_steps, start=1):
        label = f"semantic steps[{index - 1}]"
        step = _semantic_require_exact_keys(
            raw_step,
            {
                "step_id",
                "dispatch_key",
                "primitive",
                "runtime_support",
                "selection",
                "reference",
                "parameters",
                "containment",
            },
            label,
        )
        step_id = step["step_id"]
        if not isinstance(step_id, str) or not step_id or step_id in step_ids:
            raise ValueError("semantic step IDs must be non-empty and unique")
        step_ids.add(step_id)

        dispatch = step["dispatch_key"]
        if (
            not isinstance(dispatch, list)
            or len(dispatch) != 2
            or any(not isinstance(value, str) or not value for value in dispatch)
            or dispatch[1] not in {"add", "cut"}
        ):
            raise ValueError(f"{label}.dispatch_key is invalid")
        primitive = step["primitive"]
        runtime_support = step["runtime_support"]
        if not isinstance(primitive, str) or not primitive:
            raise ValueError(f"{label}.primitive is invalid")
        if runtime_support not in {"executable", "fail_closed"}:
            raise ValueError(f"{label}.runtime_support is invalid")

        selection = _semantic_require_exact_keys(
            step["selection"], {"feature_ids", "cardinality", "features"},
            f"{label}.selection",
        )
        feature_ids = _semantic_nonempty_ids(
            selection["feature_ids"], f"{label}.selection.feature_ids"
        )
        if not isinstance(selection["cardinality"], str):
            raise ValueError(f"{label}.selection.cardinality is invalid")
        features = selection["features"]
        if not isinstance(features, list) or len(features) != len(feature_ids):
            raise ValueError(f"{label}.selection.features is invalid")
        observed_feature_ids: list[str] = []
        for feature_index, feature in enumerate(features):
            if not isinstance(feature, dict):
                raise ValueError(
                    f"{label}.selection.features[{feature_index}] must be an object"
                )
            feature_id = feature.get("feature_id")
            if not isinstance(feature_id, str) or not feature_id:
                raise ValueError(
                    f"{label}.selection.features[{feature_index}] has no feature_id"
                )
            observed_feature_ids.append(feature_id)
        if observed_feature_ids != feature_ids:
            raise ValueError(f"{label} feature ledger order/IDs disagree")

        reference = _semantic_require_exact_keys(
            step["reference"], {"kind", "reference_ids", "placement"},
            f"{label}.reference",
        )
        if not isinstance(reference["kind"], str) or not isinstance(
            reference["placement"], str
        ):
            raise ValueError(f"{label}.reference is invalid")
        _semantic_nonempty_ids(reference["reference_ids"], f"{label}.reference_ids")

        parameters = step["parameters"]
        if not isinstance(parameters, list):
            raise ValueError(f"{label}.parameters must be a list")
        parameter_ids: set[str] = set()
        for parameter_index, parameter in enumerate(parameters):
            parameter_label = f"{label}.parameters[{parameter_index}]"
            item = _semantic_require_exact_keys(
                parameter,
                {
                    "parameter_id",
                    "role",
                    "value_kind",
                    "canonical_value",
                    "unit",
                    "source_span",
                    "source_text",
                },
                parameter_label,
            )
            parameter_id = item["parameter_id"]
            if (
                not isinstance(parameter_id, str)
                or not parameter_id
                or parameter_id in parameter_ids
                or not isinstance(item["role"], str)
                or not isinstance(item["value_kind"], str)
                or not isinstance(item["canonical_value"], str)
            ):
                raise ValueError(f"{parameter_label} is invalid")
            parameter_ids.add(parameter_id)
            flattened_parameter_ids.append(parameter_id)
            flattened_parameters.append(dict(item))

        containment = _semantic_require_exact_keys(
            step["containment"], {"mode", "reference_ids"},
            f"{label}.containment",
        )
        if containment["mode"] not in {
            "feature_envelope",
            "selected_components",
            "host_bbox",
        }:
            raise ValueError(f"{label}.containment.mode is invalid")
        containment_ids = _semantic_nonempty_ids(
            containment["reference_ids"], f"{label}.containment.reference_ids"
        )
        if containment["mode"] in {"feature_envelope", "selected_components"}:
            if containment_ids != feature_ids:
                raise ValueError(f"{label} containment does not match its selection")
        elif containment_ids != ["host_bbox"]:
            raise ValueError(f"{label} host containment must name host_bbox")

        expected = _SEMANTIC_PRIMITIVE_CONTRACTS.get(primitive)
        if expected is None:
            contract_issues.append(f"step {index} uses unknown primitive {primitive!r}")
        elif tuple(dispatch) + (runtime_support,) != expected:
            contract_issues.append(
                f"step {index} primitive/dispatch/runtime tuple is contradictory"
            )
        parsed.append(step)

    if schema_version == _SEMANTIC_ASSERTION_SCHEMA:
        ledger_ids = _semantic_unique_ids(
            root["parameter_ledger_ids"], "parameter_ledger_ids"
        )
        if ledger_ids != sorted(ledger_ids):
            raise ValueError("parameter_ledger_ids must use canonical sorted order")
        if len(flattened_parameter_ids) != len(set(flattened_parameter_ids)):
            raise ValueError(
                "semantic step parameters must consume each ledger ID exactly once"
            )
        if sorted(flattened_parameter_ids) != ledger_ids:
            raise ValueError(
                "semantic step parameter IDs must exactly equal parameter_ledger_ids"
            )
        ledger_digest = root["parameter_ledger_sha256"]
        if (
            not isinstance(ledger_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", ledger_digest) is None
        ):
            raise ValueError("semantic parameter_ledger_sha256 is invalid")
        reproduced_digest = sha256_json(
            {
                "parameter_ids": ledger_ids,
                "parameters": sorted(
                    flattened_parameters, key=lambda item: item["parameter_id"]
                ),
            }
        )
        if reproduced_digest != ledger_digest:
            raise ValueError(
                "semantic parameter ledger hash does not reproduce from step bindings"
            )
        instruction_digest = root["request_instruction_sha256"]
        if (
            not isinstance(instruction_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", instruction_digest) is None
        ):
            raise ValueError("semantic request_instruction_sha256 is invalid")
        if (
            expected_instruction is not None
            and instruction_digest != sha256_text(expected_instruction)
        ):
            raise ValueError(
                "semantic request instruction hash does not match the validated request"
            )
        extraction = _semantic_require_exact_keys(
            root["parameter_extraction"],
            {
                "schema_version",
                "instruction_sha256",
                "parameters",
                "unresolved_literals",
            },
            "semantic parameter_extraction",
        )
        if extraction["schema_version"] != "request-parameter-ledger-0.1":
            raise ValueError("semantic parameter extraction schema is unsupported")
        if extraction["instruction_sha256"] != instruction_digest:
            raise ValueError(
                "semantic parameter extraction instruction hash is contradictory"
            )
        if extraction["unresolved_literals"] != []:
            raise ValueError(
                "semantic executable plans cannot carry unresolved numeric literals"
            )
        extraction_parameters = extraction["parameters"]
        if not isinstance(extraction_parameters, list):
            raise ValueError("semantic parameter extraction parameters must be a list")
        extraction_ids: list[str] = []
        extraction_by_id: dict[str, dict[str, Any]] = {}
        for parameter_index, raw_parameter in enumerate(extraction_parameters):
            parameter = _semantic_require_exact_keys(
                raw_parameter,
                {
                    "parameter_id",
                    "role",
                    "value_kind",
                    "canonical_value",
                    "unit",
                    "source_span",
                    "source_text",
                },
                f"semantic parameter_extraction.parameters[{parameter_index}]",
            )
            parameter_id = parameter["parameter_id"]
            if not isinstance(parameter_id, str) or not parameter_id:
                raise ValueError("semantic parameter extraction contains an invalid ID")
            if parameter_id in extraction_by_id:
                raise ValueError("semantic parameter extraction IDs must be unique")
            extraction_ids.append(parameter_id)
            extraction_by_id[parameter_id] = dict(parameter)
        if sorted(extraction_ids) != ledger_ids:
            raise ValueError(
                "semantic parameter extraction IDs must exactly equal the ledger IDs"
            )
        flattened_by_id = {
            item["parameter_id"]: item for item in flattened_parameters
        }
        if extraction_by_id != flattened_by_id:
            raise ValueError(
                "semantic step parameter payloads must exactly match the extraction ledger"
            )
        extraction_digest = root["parameter_extraction_sha256"]
        if (
            not isinstance(extraction_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", extraction_digest) is None
        ):
            raise ValueError("semantic parameter_extraction_sha256 is invalid")
        if sha256_json(extraction) != extraction_digest:
            raise ValueError(
                "semantic parameter extraction hash does not reproduce from its payload"
            )
        if expected_instruction is not None:
            expected_extraction = extract_request_parameters(expected_instruction)
            expected_payload = extraction_payload(expected_extraction)
            if extraction != expected_payload:
                raise ValueError(
                    "semantic parameter extraction does not reproduce from the validated request"
                )
            if extraction_digest != extraction_sha256(expected_extraction):
                raise ValueError(
                    "semantic parameter extraction hash does not match the validated request"
                )
    return parsed, contract_issues


def _semantic_volume_tolerance(before: cq.Shape, after: cq.Shape) -> float:
    diagonal = max(_bbox(before)["diagonal"], _bbox(after)["diagonal"], 1.0)
    volume = max(_shape_volume(before), _shape_volume(after), 1.0)
    return max(
        _SEMANTIC_VOLUME_ABSOLUTE_TOLERANCE_MM3,
        volume * _SEMANTIC_VOLUME_RELATIVE_TOLERANCE,
        diagonal**3 * 1e-10,
    )


def _semantic_delta(
    before: cq.Shape, after: cq.Shape
) -> tuple[dict[str, Any], cq.Shape, cq.Shape]:
    tolerance = _semantic_volume_tolerance(before, after)
    removed = before.cut(after)
    added = after.cut(before)
    common = before.intersect(after)
    removed_volume = _shape_volume(removed)
    added_volume = _shape_volume(added)
    common_volume = _shape_volume(common)
    before_volume = _shape_volume(before)
    after_volume = _shape_volume(after)
    identity_tolerance = max(
        tolerance * 10.0, max(before_volume, after_volume, 1.0) * 1e-8
    )
    physically_consistent = (
        bool(removed.isValid())
        and bool(added.isValid())
        and bool(common.isValid())
        and removed_volume <= before_volume + identity_tolerance
        and added_volume <= after_volume + identity_tolerance
        and common_volume <= min(before_volume, after_volume) + identity_tolerance
        and abs(removed_volume + common_volume - before_volume)
        <= identity_tolerance
        and abs(added_volume + common_volume - after_volume)
        <= identity_tolerance
    )
    evidence = {
        "removed_volume_mm3": removed_volume,
        "added_volume_mm3": added_volume,
        "symmetric_difference_volume_mm3": removed_volume + added_volume,
        "before_volume_mm3": before_volume,
        "after_volume_mm3": after_volume,
        "volume_tolerance_mm3": tolerance,
        "boolean_identity_tolerance_mm3": identity_tolerance,
        "physically_consistent": physically_consistent,
    }
    if not physically_consistent:
        raise ValueError("OCCT Boolean deltas violated material-volume identities")
    return evidence, removed, added


def _semantic_parameter(step: dict[str, Any], role: str) -> dict[str, Any]:
    matches = [item for item in step["parameters"] if item["role"] == role]
    if len(matches) != 1:
        raise ValueError(f"semantic step requires exactly one {role!r} parameter")
    return matches[0]


def _semantic_length_parameter(step: dict[str, Any], role: str) -> float:
    parameter = _semantic_parameter(step, role)
    if parameter["value_kind"] != "length" or parameter["unit"] != "mm":
        raise ValueError(f"semantic {role!r} parameter must be a millimetre length")
    value = float(parameter["canonical_value"])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"semantic {role!r} parameter is invalid")
    return value


def _semantic_one_of_length_parameters(
    step: dict[str, Any], roles: set[str], label: str
) -> float:
    matches = [item for item in step["parameters"] if item["role"] in roles]
    if len(matches) != 1:
        raise ValueError(
            f"semantic step requires exactly one {label!r} parameter from {sorted(roles)}"
        )
    parameter = matches[0]
    if parameter["value_kind"] != "length" or parameter["unit"] != "mm":
        raise ValueError(f"semantic {label!r} parameter must be a millimetre length")
    value = float(parameter["canonical_value"])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"semantic {label!r} parameter is invalid")
    return value


def _semantic_text_parameter(step: dict[str, Any], role: str, kind: str) -> str:
    parameter = _semantic_parameter(step, role)
    value = parameter["canonical_value"]
    if parameter["value_kind"] != kind or not value:
        raise ValueError(f"semantic {role!r} parameter is invalid")
    return value


def _semantic_apply_step(before: cq.Shape, step: dict[str, Any]) -> cq.Shape:
    primitive = step["primitive"]
    features = step["selection"]["features"]
    if primitive == "profile_sweep_cut_through_all":
        if len(features) != 1 or step["parameters"]:
            raise ValueError("through-all semantic primitive has invalid operands")
        return apply_through_all(before, features[0])
    if primitive == "edge_transition_cut_chamfer":
        distance = _semantic_length_parameter(step, "chamfer_distance")
        return apply_hole_edge_chamfer(before, features, distance)
    if primitive in {
        "edge_transition_cut_single_chamfer",
        "edge_transition_cut_single_fillet",
    }:
        if len(features) != 1 or len(step["parameters"]) != 1:
            raise ValueError("single-edge semantic primitive has invalid operands")
        transition = "chamfer" if primitive.endswith("chamfer") else "fillet"
        roles = (
            {"chamfer_distance"}
            if transition == "chamfer"
            else {"fillet_radius", "radius"}
        )
        amount = _semantic_one_of_length_parameters(
            step, roles, "edge_transition_amount"
        )
        return apply_single_edge_transition(before, features[0], amount, transition)
    if primitive.startswith("axisymmetric_cylinder_"):
        if len(features) != 1:
            raise ValueError("axisymmetric cylinder requires one datum")
        through_all = primitive.endswith("through_all")
        expected_count = 1 if through_all else 2
        if len(step["parameters"]) != expected_count:
            raise ValueError("axisymmetric cylinder has invalid parameter count")
        diameter = _semantic_one_of_length_parameters(
            step, {"diameter"}, "diameter"
        )
        depth = (
            None
            if through_all
            else _semantic_one_of_length_parameters(
                step, {"profile_depth", "depth", "height"}, "depth"
            )
        )
        mode = "add" if "_add_" in primitive else "cut"
        return apply_axisymmetric_cylinder(
            before,
            features[0],
            diameter,
            depth,
            mode,
            through_all=through_all,
        )
    if primitive.startswith("profile_sweep_") and "rectangle_" in primitive:
        if len(features) != 1:
            raise ValueError("bounded profile sweep requires one planar datum")
        rounded = "rounded_rectangle" in primitive
        through_all = primitive.endswith("through_all")
        expected_count = (3 if rounded else 2) if through_all else (4 if rounded else 3)
        if len(step["parameters"]) != expected_count:
            raise ValueError("bounded profile sweep has invalid parameter count")
        width = _semantic_one_of_length_parameters(
            step, {"profile_width", "width"}, "profile_width"
        )
        height = _semantic_one_of_length_parameters(
            step, {"profile_height", "height"}, "profile_height"
        )
        depth = (
            None
            if through_all
            else _semantic_one_of_length_parameters(
                step,
                {"profile_depth", "depth", "raised_height"},
                "profile_depth",
            )
        )
        corner = (
            _semantic_one_of_length_parameters(
                step,
                {"corner_radius", "fillet_radius", "radius"},
                "corner_radius",
            )
            if rounded
            else None
        )
        mode = "add" if "_add_" in primitive else "cut"
        return apply_bounded_profile_sweep(
            before,
            features[0],
            width,
            height,
            depth,
            corner,
            mode,
            through_all=through_all,
        )
    if primitive == "axisymmetric_add_both_ends":
        if step["parameters"]:
            raise ValueError("pin-end semantic primitive has unexpected parameters")
        return apply_pin_heads(before, features)
    if primitive == "text_relief_add_on_face":
        if len(features) != 1:
            raise ValueError("text semantic primitive requires one feature")
        tool = embossed_text_tool(
            features[0],
            _semantic_text_parameter(step, "text_value", "text"),
            _semantic_text_parameter(step, "font_name", "font"),
            _semantic_length_parameter(step, "font_height"),
            _semantic_length_parameter(step, "raised_height"),
        )
        return before.fuse(tool)
    raise ValueError(f"semantic primitive {primitive!r} is not executable")


def _semantic_box(
    minimum: list[float], maximum: list[float], *, margin: float
) -> cq.Solid:
    if len(minimum) != 3 or len(maximum) != 3:
        raise ValueError("semantic envelope bounds must be 3-D")
    lower = [float(value) - margin for value in minimum]
    upper = [float(value) + margin for value in maximum]
    lengths = [right - left for left, right in zip(lower, upper, strict=True)]
    if any(not math.isfinite(value) or value <= 0 for value in lengths):
        raise ValueError("semantic envelope has invalid extents")
    return cq.Solid.makeBox(*lengths, cq.Vector(*lower))


def _semantic_feature_envelope(
    before: cq.Shape, step: dict[str, Any], feature: dict[str, Any]
) -> cq.Shape:
    linear_margin = 1e-5
    primitive = step["primitive"]
    if primitive in {
        "edge_transition_cut_single_chamfer",
        "edge_transition_cut_single_fillet",
    }:
        transition = "chamfer" if primitive.endswith("chamfer") else "fillet"
        roles = (
            {"chamfer_distance"}
            if transition == "chamfer"
            else {"fillet_radius", "radius"}
        )
        amount = _semantic_one_of_length_parameters(
            step, roles, "edge_transition_amount"
        )
        if feature.get("kind") == "analytic_rim_datum":
            center = [float(value) for value in feature["center_mm"]]
            radius = float(feature["radius_mm"])
            minimum = [value - radius for value in center]
            maximum = [value + radius for value in center]
        elif feature.get("kind") == "edge_chain_datum":
            endpoints = [
                [float(value) for value in point]
                for point in feature["endpoint_pair_mm"]
            ]
            minimum = [min(point[axis] for point in endpoints) for axis in range(3)]
            maximum = [max(point[axis] for point in endpoints) for axis in range(3)]
        else:
            raise ValueError("single-edge feature envelope is unsupported")
        return _semantic_box(
            minimum,
            maximum,
            margin=amount + linear_margin,
        )
    if primitive.startswith("axisymmetric_cylinder_"):
        through_all = primitive.endswith("through_all")
        diameter = _semantic_one_of_length_parameters(
            step, {"diameter"}, "diameter"
        )
        depth = (
            None
            if through_all
            else _semantic_one_of_length_parameters(
                step, {"profile_depth", "depth", "height"}, "depth"
            )
        )
        mode = "add" if "_add_" in primitive else "cut"
        tool = axisymmetric_cylinder_tool(
            before,
            feature,
            diameter,
            depth,
            mode,
            through_all=through_all,
        )
        bounds = _bbox(tool)
        return _semantic_box(bounds["min"], bounds["max"], margin=linear_margin)
    if primitive.startswith("profile_sweep_") and "rectangle_" in primitive:
        rounded = "rounded_rectangle" in primitive
        through_all = primitive.endswith("through_all")
        width = _semantic_one_of_length_parameters(
            step, {"profile_width", "width"}, "profile_width"
        )
        height = _semantic_one_of_length_parameters(
            step, {"profile_height", "height"}, "profile_height"
        )
        depth = (
            None
            if through_all
            else _semantic_one_of_length_parameters(
                step,
                {"profile_depth", "depth", "raised_height"},
                "profile_depth",
            )
        )
        corner = (
            _semantic_one_of_length_parameters(
                step,
                {"corner_radius", "fillet_radius", "radius"},
                "corner_radius",
            )
            if rounded
            else None
        )
        mode = "add" if "_add_" in primitive else "cut"
        tool = bounded_profile_sweep_tool(
            before,
            feature,
            width,
            height,
            depth,
            corner,
            mode,
            through_all=through_all,
        )
        bounds = _bbox(tool)
        return _semantic_box(bounds["min"], bounds["max"], margin=linear_margin)
    if "allowed_change_envelope_mm" in feature:
        # Exercise the existing source-feature contract before adding a small
        # Boolean robustness margin around the same controller-owned bounds.
        allowed_change_envelope(feature)
        bounds = feature["allowed_change_envelope_mm"]
        return _semantic_box(
            list(bounds["min_mm"]), list(bounds["max_mm"]), margin=linear_margin
        )
    if feature.get("kind") == "through_hole":
        bounds = feature.get("bounding_box_mm")
        if not isinstance(bounds, dict):
            raise ValueError("through-hole feature has no verifiable envelope")
        expansion = _semantic_length_parameter(step, "chamfer_distance")
        return _semantic_box(
            list(bounds["min_mm"]),
            list(bounds["max_mm"]),
            margin=expansion + linear_margin,
        )
    if feature.get("kind") == "lowered_plateau" and step["primitive"] == "text_relief_add_on_face":
        tool = embossed_text_tool(
            feature,
            _semantic_text_parameter(step, "text_value", "text"),
            _semantic_text_parameter(step, "font_name", "font"),
            _semantic_length_parameter(step, "font_height"),
            _semantic_length_parameter(step, "raised_height"),
        )
        bounds = _bbox(tool)
        return _semantic_box(bounds["min"], bounds["max"], margin=linear_margin)
    raise ValueError("selected feature has no independently verifiable envelope")


def _semantic_step_envelopes(
    initial_source: cq.Shape, before: cq.Shape, step: dict[str, Any]
) -> list[cq.Shape]:
    mode = step["containment"]["mode"]
    features = step["selection"]["features"]
    if mode == "host_bbox":
        bounds = _bbox(initial_source)
        return [_semantic_box(bounds["min"], bounds["max"], margin=1e-5)]
    if mode == "feature_envelope":
        return [
            _semantic_feature_envelope(before, step, feature) for feature in features
        ]
    if mode == "selected_components":
        envelopes: list[cq.Shape] = []
        for feature in features:
            if feature.get("kind") != "long_pin":
                raise ValueError(
                    "selected-component containment is unsupported for this feature"
                )
            # Exact-one resolution is the ambiguity guard.  The permitted
            # envelope includes only the selected source component and its two
            # source-derived head tools.
            component = locate_component_solid(before, feature)
            boxes = [_bbox(component), *[_bbox(tool) for tool in pin_head_tools(feature)]]
            minimum = [min(box["min"][axis] for box in boxes) for axis in range(3)]
            maximum = [max(box["max"][axis] for box in boxes) for axis in range(3)]
            envelopes.append(_semantic_box(minimum, maximum, margin=1e-5))
        return envelopes
    raise ValueError("semantic containment mode is unsupported")


def _semantic_outside_volume(
    removed: cq.Shape,
    added: cq.Shape,
    envelopes: list[cq.Shape],
) -> tuple[float, float]:
    if not envelopes:
        raise ValueError("semantic containment has no resolved envelopes")

    def residual_volume(change: cq.Shape) -> float:
        residual = change
        for envelope in envelopes:
            if _shape_volume(residual) <= 0:
                return 0.0
            residual = residual.cut(envelope)
        return _shape_volume(residual)

    return residual_volume(removed), residual_volume(added)


def _semantic_reproduction_equivalence(
    expected: cq.Shape, candidate_step: str | Path
) -> tuple[EquivalenceStatus, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="semantic-validator-reference-") as directory:
        expected_path = Path(directory) / "expected.step"
        cq.exporters.export(expected, str(expected_path), exportType="STEP")
        return geometric_equivalence(expected_path, candidate_step)


def validate_semantic_plan_assertions(
    source_step: str | Path,
    candidate_step: str | Path,
    plan: dict[str, Any],
    *,
    expected_instruction: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate semantic execution from B-rep deltas, envelopes, and order.

    The compiler's generated code is deliberately unavailable here.  Each
    executable step is reconstructed from its source/request ledger, then its
    add/cut delta, real change, containment, and component preservation are
    checked independently.  Matching the independently reconstructed final
    shape is supporting composition evidence, never a substitute for those
    semantic checks.
    """

    assertions: list[dict[str, Any]] = []
    issues: list[str] = []
    try:
        if not isinstance(plan, dict):
            raise ValueError("semantic request assertion plan must be an object")
        if expected_instruction is not None and not isinstance(expected_instruction, str):
            raise ValueError("expected semantic request instruction must be text")
        steps, contract_issues = _semantic_parse_plan(
            plan,
            expected_instruction=expected_instruction,
        )
        source = load_shape(source_step)
        candidate = load_shape(candidate_step)
    except Exception as error:
        message = (
            "Semantic assertion contract/execution failed closed: "
            f"{type(error).__name__}: {error}"
        )
        return (
            [
                _semantic_assertion(
                    "A_SEMANTIC_PLAN_CONTRACT",
                    "The semantic assertion plan and B-reps must be readable under the closed contract.",
                    "unclear",
                    {"error": message[:1000]},
                )
            ],
            [message],
        )

    source_solid_count = len(source.Solids())
    candidate_solid_count = len(candidate.Solids())
    declared_solid_count = plan["source_solid_count"]
    contract_passed = not contract_issues and declared_solid_count == source_solid_count
    contract_evidence = {
        "schema_version": plan["schema_version"],
        "plan_sha256": plan["plan_sha256"],
        "step_count": len(steps),
        "declared_source_solid_count": declared_solid_count,
        "observed_source_solid_count": source_solid_count,
        "contract_issues": contract_issues,
    }
    assertions.append(
        _semantic_assertion(
            "A_SEMANTIC_PLAN_CONTRACT",
            "The semantic plan is internally consistent with its source ledger.",
            "pass" if contract_passed else "fail",
            contract_evidence,
        )
    )

    try:
        actual_delta, actual_removed, actual_added = _semantic_delta(source, candidate)
        actual_change = actual_delta["symmetric_difference_volume_mm3"]
        actual_change_passed = actual_change > actual_delta["volume_tolerance_mm3"] * 10.0
        assertions.append(
            _semantic_assertion(
                "A_SEMANTIC_PLAN_REAL_CHANGE",
                "The final candidate has a non-trivial independently measured material delta.",
                "pass" if actual_change_passed else "fail",
                actual_delta,
            )
        )
    except Exception as error:
        actual_delta = None
        actual_removed = None
        actual_added = None
        assertions.append(
            _semantic_assertion(
                "A_SEMANTIC_PLAN_REAL_CHANGE",
                "The final candidate has a non-trivial independently measured material delta.",
                "unclear",
                {"error": f"{type(error).__name__}: {error}"[:1000]},
            )
        )

    expected = source
    # Contract contradictions are already blocking, but safe primitive replay
    # still provides useful independent delta diagnostics.  Only a failed
    # executable step blocks its successors.
    ordered_valid = True
    all_envelopes: list[cq.Shape] = []
    for index, step in enumerate(steps, start=1):
        prefix = f"A_SEMANTIC_STEP_{index:03d}"
        if not ordered_valid:
            assertions.append(
                _semantic_assertion(
                    f"{prefix}_ORDER",
                    "This step may execute only after every preceding semantic step passes.",
                    "unclear",
                    {"step_id": step["step_id"], "blocked_by_prior_failure": True},
                )
            )
            continue

        runtime_support = step["runtime_support"]
        if runtime_support != "executable":
            assertions.append(
                _semantic_assertion(
                    f"{prefix}_RUNTIME",
                    "The semantic step must have independently verifiable runtime support.",
                    "fail",
                    {
                        "step_id": step["step_id"],
                        "runtime_support": runtime_support,
                        "primitive": step["primitive"],
                    },
                )
            )
            ordered_valid = False
            continue

        assertions.append(
            _semantic_assertion(
                f"{prefix}_RUNTIME",
                "The semantic step must have independently verifiable runtime support.",
                "pass",
                {
                    "step_id": step["step_id"],
                    "runtime_support": runtime_support,
                    "primitive": step["primitive"],
                },
            )
        )
        try:
            after = _semantic_apply_step(expected, step)
            delta, removed, added = _semantic_delta(expected, after)
        except Exception as error:
            assertions.append(
                _semantic_assertion(
                    f"{prefix}_DELTA",
                    "The step must reconstruct to conclusive source/candidate material deltas.",
                    "unclear",
                    {"error": f"{type(error).__name__}: {error}"[:1000]},
                )
            )
            ordered_valid = False
            continue

        tolerance = delta["volume_tolerance_mm3"]
        leakage_tolerance = max(
            tolerance * 10.0,
            delta["symmetric_difference_volume_mm3"]
            * _SEMANTIC_OUTSIDE_RELATIVE_TOLERANCE,
        )
        real_change_passed = (
            delta["symmetric_difference_volume_mm3"] > tolerance * 10.0
        )
        material_mode = step["dispatch_key"][1]
        if material_mode == "add":
            material_passed = (
                delta["added_volume_mm3"] > tolerance * 10.0
                and delta["removed_volume_mm3"] <= leakage_tolerance
            )
        else:
            material_passed = (
                delta["removed_volume_mm3"] > tolerance * 10.0
                and delta["added_volume_mm3"] <= leakage_tolerance
            )
        assertions.extend(
            [
                _semantic_assertion(
                    f"{prefix}_REAL_CHANGE",
                    "The ordered semantic step must produce a non-trivial geometric change.",
                    "pass" if real_change_passed else "fail",
                    {"step_id": step["step_id"], **delta},
                ),
                _semantic_assertion(
                    f"{prefix}_MATERIAL_MODE",
                    "The independently measured delta must agree with the declared add/cut mode.",
                    "pass" if material_passed else "fail",
                    {
                        "step_id": step["step_id"],
                        "declared_material_mode": material_mode,
                        "opposite_mode_leakage_tolerance_mm3": leakage_tolerance,
                        **delta,
                    },
                ),
            ]
        )

        try:
            step_envelopes = _semantic_step_envelopes(source, expected, step)
            all_envelopes.extend(step_envelopes)
            outside_removed, outside_added = _semantic_outside_volume(
                removed, added, step_envelopes
            )
            outside_total = outside_removed + outside_added
            outside_tolerance = max(
                tolerance * 10.0,
                delta["symmetric_difference_volume_mm3"]
                * _SEMANTIC_OUTSIDE_RELATIVE_TOLERANCE,
            )
            containment_status = "pass" if outside_total <= outside_tolerance else "fail"
            containment_evidence = {
                "step_id": step["step_id"],
                "containment_mode": step["containment"]["mode"],
                "resolved_envelope_count": len(step_envelopes),
                "outside_removed_volume_mm3": outside_removed,
                "outside_added_volume_mm3": outside_added,
                "outside_change_volume_mm3": outside_total,
                "outside_change_tolerance_mm3": outside_tolerance,
                "outside_relative_tolerance": _SEMANTIC_OUTSIDE_RELATIVE_TOLERANCE,
            }
        except Exception as error:
            containment_status = "unclear"
            containment_evidence = {
                "step_id": step["step_id"],
                "containment_mode": step["containment"]["mode"],
                "error": f"{type(error).__name__}: {error}"[:1000],
            }
        assertions.append(
            _semantic_assertion(
                f"{prefix}_CONTAINMENT",
                "Material change outside the declared source-grounded envelope must stay within tolerance.",
                containment_status,
                containment_evidence,
                assertion_class="preservation_hard",
            )
        )

        component_passed = (
            len(expected.Solids()) == source_solid_count
            and len(after.Solids()) == source_solid_count
        )
        assertions.append(
            _semantic_assertion(
                f"{prefix}_COMPONENT_PRESERVATION",
                "The semantic step must preserve the source solid/component ledger.",
                "pass" if component_passed else "fail",
                {
                    "step_id": step["step_id"],
                    "source_solid_count": source_solid_count,
                    "before_solid_count": len(expected.Solids()),
                    "after_solid_count": len(after.Solids()),
                    "containment_mode": step["containment"]["mode"],
                },
                assertion_class="preservation_hard",
            )
        )
        step_passed = (
            real_change_passed
            and material_passed
            and containment_status == "pass"
            and component_passed
        )
        if step_passed:
            expected = after
        else:
            ordered_valid = False

    preservation_passed = (
        source_solid_count == declared_solid_count
        and candidate_solid_count == source_solid_count
    )
    assertions.append(
        _semantic_assertion(
            "A_SEMANTIC_PLAN_COMPONENT_PRESERVATION",
            "The final candidate preserves the source solid/component ledger.",
            "pass" if preservation_passed else "fail",
            {
                "declared_source_solid_count": declared_solid_count,
                "observed_source_solid_count": source_solid_count,
                "candidate_solid_count": candidate_solid_count,
            },
            assertion_class="preservation_hard",
        )
    )

    if actual_delta is not None and actual_removed is not None and actual_added is not None:
        try:
            if len(all_envelopes) != len(steps):
                # Multiple selected features can produce more than one envelope;
                # fewer envelopes than steps proves at least one unresolved scope.
                if len(all_envelopes) < len(steps):
                    raise ValueError("one or more step envelopes did not resolve")
            outside_removed, outside_added = _semantic_outside_volume(
                actual_removed, actual_added, all_envelopes
            )
            outside_total = outside_removed + outside_added
            outside_tolerance = max(
                actual_delta["volume_tolerance_mm3"] * 10.0,
                actual_delta["symmetric_difference_volume_mm3"]
                * _SEMANTIC_OUTSIDE_RELATIVE_TOLERANCE,
            )
            plan_containment_status = (
                "pass" if outside_total <= outside_tolerance else "fail"
            )
            plan_containment_evidence = {
                "resolved_envelope_count": len(all_envelopes),
                "outside_removed_volume_mm3": outside_removed,
                "outside_added_volume_mm3": outside_added,
                "outside_change_volume_mm3": outside_total,
                "outside_change_tolerance_mm3": outside_tolerance,
                "outside_relative_tolerance": _SEMANTIC_OUTSIDE_RELATIVE_TOLERANCE,
            }
        except Exception as error:
            plan_containment_status = "unclear"
            plan_containment_evidence = {
                "error": f"{type(error).__name__}: {error}"[:1000]
            }
    else:
        plan_containment_status = "unclear"
        plan_containment_evidence = {
            "error": "final candidate material delta was inconclusive"
        }
    assertions.append(
        _semantic_assertion(
            "A_SEMANTIC_PLAN_CONTAINMENT",
            "Every final material delta lies inside the union of declared step envelopes.",
            plan_containment_status,
            plan_containment_evidence,
            assertion_class="preservation_hard",
        )
    )

    if ordered_valid:
        try:
            reproduction, reproduction_evidence = _semantic_reproduction_equivalence(
                expected, candidate_step
            )
            reproduction_status = {
                EquivalenceStatus.EQUIVALENT_NO_OP: "pass",
                EquivalenceStatus.CHANGED: "fail",
                EquivalenceStatus.UNCLEAR: "unclear",
            }[reproduction]
            reproduction_evidence = {
                "comparison_status": reproduction.value,
                "role": "supporting_composition_evidence_not_intent_proof",
                **reproduction_evidence,
            }
        except Exception as error:
            reproduction_status = "unclear"
            reproduction_evidence = {
                "role": "supporting_composition_evidence_not_intent_proof",
                "error": f"{type(error).__name__}: {error}"[:1000],
            }
    else:
        reproduction_status = "unclear"
        reproduction_evidence = {
            "role": "supporting_composition_evidence_not_intent_proof",
            "blocked_by_ordered_step_failure": True,
        }
    assertions.append(
        _semantic_assertion(
            "A_SEMANTIC_ORDERED_COMPOSITION",
            "The final candidate matches the independently replayed ordered step composition.",
            reproduction_status,
            reproduction_evidence,
        )
    )

    for assertion in assertions:
        if assertion["status"] != "pass":
            issues.append(f"Request assertion failed: {assertion['assertion_id']}")
    return assertions, issues


def _typed_request_assertions(
    source_step: str | Path,
    candidate_step: str | Path,
    plan: dict[str, Any],
    instruction: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Execute controller-owned semantic assertions for a typed primitive."""

    issues: list[str] = []
    try:
        if not isinstance(plan, dict):
            raise ValueError("Request assertion plan must be an object")
        if plan.get("schema_version") in {
            _SEMANTIC_ASSERTION_SCHEMA,
            _SEMANTIC_ASSERTION_LEGACY_SCHEMA,
        }:
            return validate_semantic_plan_assertions(
                source_step,
                candidate_step,
                plan,
                expected_instruction=instruction,
            )
        if plan.get("schema_version") == "typed-request-assertions-0.2":
            if plan.get("operation") == "chamfer_hole_edges":
                return _chamfer_request_assertions(
                    source_step, candidate_step, plan
                )
            if plan.get("operation") == "add_support_rib":
                return _support_rib_request_assertions(
                    source_step, candidate_step, plan
                )
            if plan.get("operation") == "add_pin_heads":
                return _pin_head_request_assertions(
                    source_step, candidate_step, plan
                )
            if plan.get("operation") == "add_connecting_hole_and_grip_grooves":
                return _connecting_hole_request_assertions(
                    source_step, candidate_step, plan
                )
            if plan.get("operation") == "mirror_plateau_and_emboss_text":
                return _symmetry_text_request_assertions(
                    source_step, candidate_step, plan
                )
            raise ValueError("Typed feature-selection assertion operation is unsupported")
        if plan.get("schema_version") != "typed-request-assertions-0.1":
            raise ValueError("Request assertion plan schema is unsupported")
        if plan.get("operation") != "make_through_all":
            raise ValueError("Request assertion operation is unsupported")
        feature = plan.get("feature")
        if not isinstance(feature, dict):
            raise ValueError("Request assertion feature is missing")
        source_solid_count = plan.get("source_solid_count")
        if isinstance(source_solid_count, bool) or not isinstance(source_solid_count, int) or source_solid_count <= 0:
            raise ValueError("Request assertion source_solid_count is invalid")

        source = load_shape(source_step)
        candidate = load_shape(candidate_step)
        source_volume = _shape_volume(source)
        candidate_volume = _shape_volume(candidate)
        diagonal = max(_bbox(source)["diagonal"], 1.0)
        volume_tolerance = max(1e-4, source_volume * 1e-7, diagonal**3 * 1e-10)
        tool = through_all_tool(source, feature)
        expected = apply_through_all(source, feature)
        # Constructing the envelope also validates its controller-owned bounds.
        allowed_change_envelope(feature)

        source_feature_material = _shape_volume(source.intersect(tool))
        candidate_feature_material = _shape_volume(candidate.intersect(tool))
        expected_volume = _shape_volume(expected)
        expected_area = _shape_area(expected)
        candidate_area = _shape_area(candidate)
        expected_bbox = _bbox(expected)
        candidate_bbox = _bbox(candidate)
        source_bbox = _bbox(source)
        expected_volume_delta = abs(expected_volume - candidate_volume)
        expected_area_delta = abs(expected_area - candidate_area)
        expected_bbox_delta = _bbox_delta(expected_bbox, candidate_bbox)
        edge_ledger_match = _edge_signature(expected) == _edge_signature(candidate)
        face_histogram_match = _face_type_histogram(expected) == _face_type_histogram(candidate)
        area_tolerance = max(1e-4, expected_area * 1e-7)
        linear_tolerance = max(1e-6, diagonal * 1e-8)
        candidate_solid_count = len(candidate.Solids())

        feature_contract_passed = (
            feature.get("through_axis") in {"X", "Y", "Z"}
            and isinstance(feature.get("feature_id"), str)
            and bool(feature.get("feature_id"))
            and isinstance(feature.get("floor_faces"), list)
            and len(feature["floor_faces"]) == 2
        )
        through_open_passed = (
            source_feature_material > volume_tolerance
            and candidate_feature_material <= volume_tolerance
        )
        primitive_match_passed = (
            expected_volume_delta <= volume_tolerance
            and expected_area_delta <= area_tolerance
            and expected_bbox_delta <= linear_tolerance
            and edge_ledger_match
            and face_histogram_match
        )
        bbox_does_not_expand = all(
            candidate_minimum >= source_minimum - linear_tolerance
            and candidate_maximum <= source_maximum + linear_tolerance
            for candidate_minimum, candidate_maximum, source_minimum, source_maximum in zip(
                candidate_bbox["min"],
                candidate_bbox["max"],
                source_bbox["min"],
                source_bbox["max"],
                strict=True,
            )
        )
        local_change_passed = (
            primitive_match_passed
            and source_volume - candidate_volume > volume_tolerance
            and bbox_does_not_expand
            and candidate_solid_count == source_solid_count
        )

        assertions = [
            {
                "assertion_id": "A_TYPED_FEATURE_CONTRACT",
                "statement": "The selected feature and through axis resolve to the localized source B-rep contract.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "controller-validated typed edit blueprint",
                "executor": "typed-through-all-assertions-0.1",
                "status": "pass" if feature_contract_passed else "fail",
                "evidence": {
                    "feature_id": feature.get("feature_id"),
                    "through_axis": feature.get("through_axis"),
                    "floor_face_ids": [
                        floor.get("face_id") for floor in feature.get("floor_faces", [])
                    ],
                },
            },
            {
                "assertion_id": "A_THROUGH_AXIS_OPEN",
                "statement": "No positive-volume material remains in the selected profile along the declared through axis.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "localized paired floor profile and source bounds",
                "executor": "typed-through-all-assertions-0.1",
                "status": "pass" if through_open_passed else "fail",
                "evidence": {
                    "source_feature_material_mm3": source_feature_material,
                    "candidate_feature_material_mm3": candidate_feature_material,
                    "volume_tolerance_mm3": volume_tolerance,
                },
            },
            {
                "assertion_id": "A_TYPED_PRIMITIVE_MATCH",
                "statement": "The candidate matches the controller-owned through-all primitive.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "deterministic source.cut(localized_profile_extrusion)",
                "executor": "typed-through-all-assertions-0.1",
                "status": "pass" if primitive_match_passed else "fail",
                "evidence": {
                    "comparison": "canonical_boundary_ledger+mass+area+bounds",
                    "expected_volume_mm3": expected_volume,
                    "candidate_volume_mm3": candidate_volume,
                    "absolute_volume_delta_mm3": expected_volume_delta,
                    "absolute_area_delta_mm2": expected_area_delta,
                    "bbox_max_delta_mm": expected_bbox_delta,
                    "edge_ledger_match": edge_ledger_match,
                    "face_type_histogram_match": face_histogram_match,
                    "volume_tolerance_mm3": volume_tolerance,
                    "area_tolerance_mm2": area_tolerance,
                    "linear_tolerance_mm": linear_tolerance,
                },
            },
            {
                "assertion_id": "A_LOCAL_CHANGE_ENVELOPE",
                "statement": "The edit removes material only inside the selected feature envelope and preserves body count.",
                "class": "preservation_hard",
                "enforcement": "blocking",
                "provenance": "source feature profile bounds and source body count",
                "executor": "typed-through-all-assertions-0.1",
                "status": "pass" if local_change_passed else "fail",
                "evidence": {
                    "volume_removed_mm3": source_volume - candidate_volume,
                    "candidate_bbox_does_not_expand_source": bbox_does_not_expand,
                    "typed_primitive_match": primitive_match_passed,
                    "source_solid_count": source_solid_count,
                    "candidate_solid_count": candidate_solid_count,
                    "volume_tolerance_mm3": volume_tolerance,
                },
            },
        ]
        for assertion in assertions:
            if assertion["status"] != "pass":
                issues.append(
                    f"Request assertion failed: {assertion['assertion_id']}"
                )
        return assertions, issues
    except Exception as error:
        message = f"Typed request assertion execution failed: {type(error).__name__}: {error}"
        return (
            [
                {
                    "assertion_id": "A_TYPED_ASSERTION_EXECUTION",
                    "statement": "The typed request assertions must execute conclusively.",
                    "class": "request_hard",
                    "enforcement": "blocking",
                    "provenance": "controller-owned typed assertion plan",
                    "executor": "typed-through-all-assertions-0.1",
                    "status": "unclear",
                    "evidence": {"error": message[:1000]},
                }
            ],
            [message],
        )
def validate_candidate(
    *,
    source_step: str | Path,
    candidate_step: str | Path,
    execution: ExecutionResult,
    execution_started_epoch: float,
    expected_source_sha256: str,
    instruction: str,
    roundtrip_reference_step: str | Path | None = None,
    derived_artifacts: Iterable[str | Path] = (),
    request_assertions: dict[str, Any] | None = None,
) -> ValidationReport:
    candidate = Path(candidate_step)
    issues: list[str] = []
    source_immutable = execution.sandbox_report.get("source_immutable") is True
    gates: dict[str, bool] = {
        "execution_success": execution.succeeded,
        "source_immutable": source_immutable,
        "source_hash_matches_task": sha256_file(source_step) == expected_source_sha256,
        "fresh_step_exists": candidate.is_file() and not candidate.is_symlink(),
        "fresh_step_nonempty": candidate.is_file() and candidate.stat().st_size > 0,
        "fresh_step_mtime": candidate.is_file() and candidate.stat().st_mtime >= execution_started_epoch - 1.0,
    }

    geometry: dict[str, Any] = {}
    if candidate.is_file() and candidate.stat().st_size > 0:
        try:
            shape = load_shape(candidate)
            candidate_bbox = _bbox(shape)
            geometry = {
                "candidate_sha256": sha256_file(candidate),
                "valid": bool(shape.isValid()),
                "solids": len(shape.Solids()),
                "shells": len(shape.Shells()),
                "faces": len(shape.Faces()),
                "edges": len(shape.Edges()),
                "volume_mm3": _shape_volume(shape),
                "area_mm2": _shape_area(shape),
                "bounding_box": candidate_bbox,
            }
            gates.update(
                {
                    "step_reopens": True,
                    "nonempty_brep": bool(shape.Faces()) and bool(shape.Edges()),
                    "brep_valid": bool(shape.isValid()),
                    "finite_geometry": candidate_bbox["finite"]
                    and math.isfinite(geometry["volume_mm3"])
                    and math.isfinite(geometry["area_mm2"]),
                }
            )
        except Exception as error:
            gates.update({"step_reopens": False, "nonempty_brep": False, "brep_valid": False, "finite_geometry": False})
            issues.append(f"STEP reopen failed: {type(error).__name__}: {error}")
    else:
        gates.update({"step_reopens": False, "nonempty_brep": False, "brep_valid": False, "finite_geometry": False})

    artifact_paths = [Path(path) for path in derived_artifacts]
    gates["derived_artifacts_present"] = all(
        path.is_file() and not path.is_symlink() and path.stat().st_size > 0 for path in artifact_paths
    ) if artifact_paths else True

    if gates.get("step_reopens"):
        equivalence, equivalence_evidence = geometric_equivalence(
            source_step,
            candidate,
            roundtrip_reference_step=roundtrip_reference_step,
            request_resolution_mm=requested_resolution_mm(instruction),
        )
    else:
        equivalence = EquivalenceStatus.UNCLEAR
        equivalence_evidence = {"reason": "Candidate STEP did not reopen."}

    change_status = {
        EquivalenceStatus.CHANGED: "pass",
        EquivalenceStatus.EQUIVALENT_NO_OP: "fail",
        EquivalenceStatus.UNCLEAR: "unclear",
    }[equivalence]
    blocking = [
        {
            "assertion_id": "A_CONTROLLER_REAL_EDIT",
            "statement": "An edit request must produce a real geometric change above the frozen tolerance.",
            "class": "generic_hard",
            "enforcement": "blocking",
            "provenance": "controller task policy no_op_allowed=false",
            "executor": "calibrated-boundary-ledger-tristate-0.3",
            "status": change_status,
        },
    ]
    if request_assertions is None:
        blocking.append(
            {
                "assertion_id": "A_REQUEST_INTENT_PENDING",
                "statement": "The specific requested CAD change is complete.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "request text",
                "executor": "not implemented in vertical slice 0.1",
                "status": "unclear",
            }
        )
    elif gates.get("step_reopens"):
        typed_assertions, typed_issues = _typed_request_assertions(
            source_step, candidate, request_assertions, instruction
        )
        blocking.extend(typed_assertions)
        issues.extend(typed_issues)
    else:
        blocking.append(
            {
                "assertion_id": "A_TYPED_ASSERTION_EXECUTION",
                "statement": "The typed request assertions require a readable candidate B-rep.",
                "class": "request_hard",
                "enforcement": "blocking",
                "provenance": "controller-owned typed assertion plan",
                "executor": "typed-through-all-assertions-0.1",
                "status": "unclear",
            }
        )
    if equivalence == EquivalenceStatus.EQUIVALENT_NO_OP:
        issues.append("Candidate is geometrically equivalent to the source and cannot complete an edit task.")
    elif equivalence == EquivalenceStatus.UNCLEAR:
        issues.append("Geometric equivalence is unresolved; completion is blocked.")
    if request_assertions is None:
        issues.append("Request-specific assertion compiler is not implemented; candidate remains best-effort even if shape-valid.")
    for gate, passed in gates.items():
        if not passed:
            issues.append(f"Generic gate failed: {gate}")

    return ValidationReport(
        generic_gates=gates,
        equivalence=equivalence,
        equivalence_evidence=equivalence_evidence,
        blocking_assertions=blocking,
        advisory_assertions=[],
        issues=issues,
        geometry=geometry,
    )
