"""Frozen tolerance-aware geometric-equivalence contract.

The improvement proposal requires the no-op gate to be a versioned geometric
contract rather than a STEP-byte comparison, and requires the same contract to
be used online (candidate acceptance) and offline (audit of accepted no-ops).
This module is that single definition; both the generation runner and the
leaderboard auditor import it so the two can never drift apart.

A candidate counts as ``changed`` when topology counts move at all, or when
volume or extents move by more than the frozen relative tolerance.  The
thresholds are deliberately loose enough to catch a literal source copy and
tight enough to retain a genuine 0.1 mm groove.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from solutions.harness_v2.observer import load_shape

CONTRACT_VERSION = "geometric-equivalence-1.0"
REL_VOLUME_TOLERANCE = 1e-6
ABS_LENGTH_TOLERANCE_MM = 1e-6

# Envelope containment (experiment E35).  A declared radius bounds the intended
# feature, but a real edit legitimately trims adjacent faces, so the allowed
# region is widened before asking what fraction of the change fell inside it.
CONTAINMENT_MARGIN = 2.0
CONTAINMENT_THRESHOLD = 0.5


def measure_step(step_path: str | Path) -> dict[str, Any]:
    """Exact kernel measurements used by the hard gate.  Never asks a model."""

    try:
        shape = load_shape(Path(step_path))
    except Exception as error:  # noqa: BLE001 - reported, not raised
        return {"importable": False, "error": f"{type(error).__name__}: {error}"[:400]}

    try:
        bbox = shape.BoundingBox()
        volume = float(shape.Volume())
        area = float(shape.Area())
        extent = [float(bbox.xlen), float(bbox.ylen), float(bbox.zlen)]
        corner = [float(bbox.xmin), float(bbox.ymin), float(bbox.zmin)]
        finite = all(math.isfinite(value) for value in (*extent, *corner, volume, area))
        return {
            "importable": True,
            "valid": bool(shape.isValid()),
            "finite": finite,
            "solids": len(shape.Solids()),
            "faces": len(shape.Faces()),
            "edges": len(shape.Edges()),
            "volume_mm3": volume,
            "area_mm2": area,
            "bbox_min_mm": corner,
            "bbox_size_mm": extent,
        }
    except Exception as error:  # noqa: BLE001
        return {"importable": False, "error": f"{type(error).__name__}: {error}"[:400]}


def classify_candidate(
    candidate: dict[str, Any], source: dict[str, Any]
) -> dict[str, Any]:
    """Return the hard-gate verdict for one candidate against its source.

    Verdicts: ``valid_changed``, ``equivalent_no_op``, ``invalid_brep``,
    ``import_failed``.
    """

    if not candidate.get("importable"):
        return {
            "verdict": "import_failed",
            "reason": candidate.get("error", "STEP did not re-import"),
            "contract": CONTRACT_VERSION,
        }
    if not candidate.get("valid"):
        return {"verdict": "invalid_brep", "reason": "kernel reports an invalid shape", "contract": CONTRACT_VERSION}
    if not candidate.get("finite"):
        return {"verdict": "invalid_brep", "reason": "non-finite bounds or mass properties", "contract": CONTRACT_VERSION}
    if candidate.get("solids", 0) < 1:
        return {"verdict": "invalid_brep", "reason": "no solid present in the result", "contract": CONTRACT_VERSION}
    if candidate.get("volume_mm3", 0.0) <= 0.0:
        return {"verdict": "invalid_brep", "reason": "non-positive solid volume", "contract": CONTRACT_VERSION}

    source_volume = max(abs(source.get("volume_mm3", 0.0)), 1e-9)
    volume_delta = abs(candidate["volume_mm3"] - source.get("volume_mm3", 0.0))
    relative_volume_delta = volume_delta / source_volume
    extent_delta = max(
        abs(a - b)
        for a, b in zip(
            candidate.get("bbox_size_mm", [0.0, 0.0, 0.0]),
            source.get("bbox_size_mm", [0.0, 0.0, 0.0]),
        )
    )
    origin_delta = max(
        abs(a - b)
        for a, b in zip(
            candidate.get("bbox_min_mm", [0.0, 0.0, 0.0]),
            source.get("bbox_min_mm", [0.0, 0.0, 0.0]),
        )
    )
    topology_changed = (
        candidate.get("faces") != source.get("faces")
        or candidate.get("edges") != source.get("edges")
    )
    changed = (
        topology_changed
        or relative_volume_delta > REL_VOLUME_TOLERANCE
        or extent_delta > ABS_LENGTH_TOLERANCE_MM
        or origin_delta > ABS_LENGTH_TOLERANCE_MM
    )

    evidence = {
        "relative_volume_delta": relative_volume_delta,
        "volume_delta_mm3": volume_delta,
        "bbox_extent_delta_mm": extent_delta,
        "bbox_origin_delta_mm": origin_delta,
        "face_delta": candidate.get("faces", 0) - source.get("faces", 0),
        "edge_delta": candidate.get("edges", 0) - source.get("edges", 0),
        "solid_delta": candidate.get("solids", 0) - source.get("solids", 0),
        "volume_ratio": candidate["volume_mm3"] / source_volume,
    }
    if not changed:
        return {
            "verdict": "equivalent_no_op",
            "reason": "candidate is geometrically equivalent to the source",
            "evidence": evidence,
            "contract": CONTRACT_VERSION,
        }
    return {
        "verdict": "valid_changed",
        "reason": "measurable edit present",
        "evidence": evidence,
        "contract": CONTRACT_VERSION,
    }


def changed_region(
    source_step: str | Path, candidate_step: str | Path, *, max_points: int = 1536
) -> dict[str, Any]:
    """Locate *where* a candidate differs from its source.

    The equivalence gate answers whether anything changed; this answers where.
    It is the deterministic evidence needed to check that an edit landed on the
    entity the plan declared, rather than somewhere else entirely.

    Method: sample deterministic points on both B-rep boundaries, then keep the
    points of each shape that lie further than a scale-relative tolerance from
    the other shape's surface. Those are the points the edit added or removed.
    Boolean symmetric difference would be exact but frequently fails on imported
    B-reps, and a failed diagnostic is worse than an approximate one.

    Returns the centroid and axis-aligned bounds of the changed points, in
    millimetres, or ``located: False`` when nothing moved.
    """

    import cadquery as cq

    from solutions.harness_v2.validators import _surface_sample_points

    source = load_shape(Path(source_step))
    candidate = load_shape(Path(candidate_step))
    bbox = source.BoundingBox()
    diagonal = float(bbox.DiagonalLength) or 1.0
    tolerance = max(diagonal * 1e-4, 1e-6)

    def far_points(probe_shape, reference_shape) -> list[tuple[float, float, float]]:
        reference = cq.Compound.makeCompound(reference_shape.Faces())
        found: list[tuple[float, float, float]] = []
        for point in _surface_sample_points(probe_shape, diagonal=diagonal, max_points=max_points):
            vertex = cq.Vertex.makeVertex(*point.toTuple())
            try:
                distance = float(reference.distance(vertex))
            except Exception:  # noqa: BLE001 - a single bad probe must not kill the diagnostic
                continue
            if math.isfinite(distance) and distance > tolerance:
                found.append(tuple(float(v) for v in point.toTuple()))
        return found

    points = far_points(candidate, source) + far_points(source, candidate)
    if not points:
        return {"located": False, "reason": "no surface point moved beyond tolerance"}

    xs, ys, zs = zip(*points)
    return {
        "located": True,
        "points": points,
        "changed_points": len(points),
        "centroid_mm": [
            round(sum(xs) / len(xs), 4),
            round(sum(ys) / len(ys), 4),
            round(sum(zs) / len(zs), 4),
        ],
        "min_mm": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
        "max_mm": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
        "radius_mm": round(
            max(
                math.dist(
                    (x, y, z),
                    (sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)),
                )
                for x, y, z in points
            ),
            4,
        ),
        "tolerance_mm": round(tolerance, 6),
    }


def envelope_violation(
    region: dict[str, Any], envelope: dict[str, Any]
) -> dict[str, Any]:
    """Check a located change against the envelope the plan declared.

    This verifies self-consistency - that the code edited where the plan said it
    would - not correctness. A confidently mis-declared target passes. Its value
    is catching plan/code divergence and measuring how often that occurs.
    """

    if not region.get("located"):
        return {"checked": False, "reason": "change could not be located"}
    try:
        centre = [float(v) for v in envelope["center_mm"]]
        allowed = float(envelope["radius_mm"])
    except (KeyError, TypeError, ValueError):
        return {"checked": False, "reason": "declared envelope is malformed"}
    if allowed <= 0 or not math.isfinite(allowed):
        return {"checked": False, "reason": "declared envelope radius is not positive"}

    points = region.get("points") or []
    if not points:
        return {"checked": False, "reason": "changed points were not retained"}

    # Containment, not centroid proximity.  Adding the observed spread to the
    # allowed radius would let a diffuse edit excuse a mislocated centroid --
    # measured on a real candidate, a 38 mm miss passed a 7 mm envelope that
    # way.  The honest question is what fraction of the change landed inside
    # the region the plan declared.
    margin = allowed * CONTAINMENT_MARGIN
    inside_count = sum(1 for point in points if math.dist(point, centre) <= margin)
    fraction = inside_count / len(points)
    return {
        "checked": True,
        "inside": fraction >= CONTAINMENT_THRESHOLD,
        "contained_fraction": round(fraction, 4),
        "threshold": CONTAINMENT_THRESHOLD,
        "centroid_distance_mm": round(math.dist(region["centroid_mm"], centre), 4),
        "declared_radius_mm": round(allowed, 4),
        "allowed_radius_with_margin_mm": round(margin, 4),
        "observed_radius_mm": round(float(region.get("radius_mm", 0.0)), 4),
        "changed_points": len(points),
    }


def feedback_text(verdict: dict[str, Any]) -> str:
    """Turn a gate verdict into the new discriminating evidence for a repair."""

    kind = verdict["verdict"]
    if kind == "valid_changed":
        return "The candidate passed the geometric gate."
    if kind == "equivalent_no_op":
        return (
            "REJECTED - your function returned geometry identical to the source "
            "model. The edit was not applied at all. Do not return the imported "
            "shape unchanged; apply the requested modification."
        )
    if kind == "import_failed":
        return f"REJECTED - the exported STEP could not be re-imported: {verdict['reason']}"
    if kind == "invalid_brep":
        return f"REJECTED - the result is not a usable solid: {verdict['reason']}"
    return f"REJECTED - {verdict.get('reason', kind)}"
