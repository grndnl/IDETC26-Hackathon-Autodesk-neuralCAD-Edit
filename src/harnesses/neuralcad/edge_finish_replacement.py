"""Atomic, source-corresponding replacement of one simple edge finish.

This module deliberately has a narrow interface.  It accepts one already-bound
finish face and keeps topology correspondence, kernel defeaturing, successor
selection, replacement, and verification on the implementation side of that
interface.  The catalog/compiler adapter is intentionally elsewhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cylinder  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Torus  # ty: ignore[unresolved-import]

from .models import EditStep, Vector3
from .observer import _shape_records

if TYPE_CHECKING:
    from .semantic_operations import SemanticOperationExecution

_TOLERANCE = 1e-5


@dataclass(frozen=True)
class _ReplacementSpec:
    source_finish_kind: Literal["fillet"]
    replacement_kind: Literal["chamfer", "fillet"]
    amount_mm: float


@dataclass(frozen=True)
class _SupportWitness:
    geometry_type: Literal["PLANE", "CONE"]
    normal_xyz: Vector3 | None = None
    offset_mm: float | None = None
    axis_point_xyz: Vector3 | None = None
    axis_direction_xyz: Vector3 | None = None
    semi_angle_rad: float | None = None
    reference_radius_mm: float | None = None


def replace_edge_finish(
    root: cq.Shape,
    step: EditStep,
) -> SemanticOperationExecution:
    """Replace one fillet with one exact chamfer or fillet.

    The function is intentionally source-only.  It does not consult reference
    geometry and fails closed when source-to-output support correspondence is
    not unique.
    """

    # A function-local import keeps this new module independent while the
    # existing semantic-operation module is being wired by a catalog adapter.
    from .semantic_operations import SemanticOperationError, SemanticOperationExecution

    if len(step.target_handles) != 1:
        raise SemanticOperationError(
            "replace_edge_finish requires exactly one selected finish face"
        )
    spec = _parse_spec(step.parameters, SemanticOperationError)
    target, owner_index = _target_face_and_owner(
        root,
        step.target_handles[0],
        SemanticOperationError,
    )
    if target.geomType() not in {"CYLINDER", "TORUS"}:
        raise SemanticOperationError(
            "replace_edge_finish source_finish_kind=fillet requires a "
            "cylindrical or toroidal selected face"
        )

    source_solids = _solids(root)
    owner = source_solids[owner_index]
    source_supports = _exact_analytic_supports(owner, target, SemanticOperationError)
    support_case = _support_case(source_supports, SemanticOperationError)
    witnesses = (
        _support_witness(source_supports[0]),
        _support_witness(source_supports[1]),
    )

    healed = _defeature(owner, target, SemanticOperationError)
    healed_supports = _corresponding_supports(healed, witnesses, SemanticOperationError)
    successor = _unique_successor_edge(
        healed_supports,
        target,
        SemanticOperationError,
    )
    replaced = _apply_replacement(healed, successor, spec, SemanticOperationError)
    replacement_evidence = _verify_replacement(
        replaced,
        witnesses,
        successor,
        support_case,
        spec,
        SemanticOperationError,
    )

    rebuilt = list(source_solids)
    rebuilt[owner_index] = replaced
    candidate = _pack(rebuilt)
    if not candidate.isValid() or len(_solids(candidate)) != len(source_solids):
        raise SemanticOperationError(
            "replace_edge_finish changed unrelated solid connectivity"
        )

    source_volume = float(owner.Volume())
    healed_volume = float(healed.Volume())
    replacement_volume = float(replaced.Volume())
    applied: dict[str, Any] = {
        "source_finish_kind": spec.source_finish_kind,
        "replacement_kind": spec.replacement_kind,
        (
            "distance_mm" if spec.replacement_kind == "chamfer" else "radius_mm"
        ): spec.amount_mm,
        "selected_finish_handle": step.target_handles[0],
        "selected_finish_surface_type": target.geomType(),
        "owner_solid_index": owner_index,
        "support_case": support_case,
        "source_support_surface_types": [
            support.geomType() for support in source_supports
        ],
        "source_support_count": len(source_supports),
        "healed_valid": True,
        "healed_connected": True,
        "healed_volume_delta_mm3": round(healed_volume - source_volume, 6),
        "successor_edge": _edge_evidence(successor),
        "replacement_valid": True,
        "replacement_connected": True,
        "replacement_volume_delta_mm3": round(
            replacement_volume - healed_volume,
            6,
        ),
        "replacement_surface_verified": True,
        **replacement_evidence,
    }
    return SemanticOperationExecution(
        candidate=candidate,
        applied_parameters=applied,
        applied_target_handles=(step.target_handles[0],),
        expected_solids=len(source_solids),
    )


def _parse_spec(
    parameters: dict[str, Any],
    error: type[ValueError],
) -> _ReplacementSpec:
    source_kind = parameters.get("source_finish_kind")
    if source_kind != "fillet":
        raise error("replace_edge_finish only supports source_finish_kind='fillet'")
    replacement_kind = parameters.get("replacement_kind")
    if replacement_kind not in {"chamfer", "fillet"}:
        raise error("replacement_kind must be 'chamfer' or 'fillet'")
    amount_key = "distance_mm" if replacement_kind == "chamfer" else "radius_mm"
    if amount_key not in parameters:
        raise error(f"replace_edge_finish requires exact {amount_key}")
    if (
        "radius_mm" in parameters
        and replacement_kind == "chamfer"
        or "distance_mm" in parameters
        and replacement_kind == "fillet"
    ):
        raise error("replacement parameters must match replacement_kind exactly")
    amount = parameters[amount_key]
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise error(f"{amount_key} must be a finite positive number")
    value = float(amount)
    if not math.isfinite(value) or value <= 0.0:
        raise error(f"{amount_key} must be a finite positive number")
    return _ReplacementSpec(
        source_finish_kind="fillet",
        replacement_kind=cast(Literal["chamfer", "fillet"], replacement_kind),
        amount_mm=value,
    )


def _target_face_and_owner(
    root: cq.Shape,
    handle: str,
    error: type[ValueError],
) -> tuple[cq.Face, int]:
    records = _shape_records("face", list(root.Faces()))
    target = next(
        (cast(cq.Face, face) for candidate, _, face in records if candidate == handle),
        None,
    )
    if target is None:
        raise error(f"Unknown selected finish face {handle!r}")
    owners = [
        index
        for index, solid in enumerate(_solids(root))
        if _contains_faces(solid.Faces(), target)
    ]
    if len(owners) != 1:
        raise error(
            "Selected finish face must belong to exactly one owner solid; "
            f"found {len(owners)}"
        )
    return target, owners[0]


def _exact_analytic_supports(
    owner: cq.Shape,
    target: cq.Face,
    error: type[ValueError],
) -> tuple[cq.Face, cq.Face]:
    rail_geometry = "LINE" if target.geomType() == "CYLINDER" else "CIRCLE"
    supports = [
        face
        for face in owner.Faces()
        if not face.wrapped.IsSame(target.wrapped)
        and any(
            edge.geomType() == rail_geometry for edge in _shared_edges(target, face)
        )
    ]
    if len(supports) != 2:
        raise error(
            "Selected finish must expose exactly two analytic support faces; "
            f"found {len(supports)} tangent-rail supports"
        )
    if any(face.geomType() not in {"PLANE", "CONE"} for face in supports):
        raise error(
            "Selected finish has unsupported analytic supports: "
            + ", ".join(face.geomType() for face in supports)
        )
    return cast(tuple[cq.Face, cq.Face], tuple(supports))


def _support_case(
    supports: tuple[cq.Face, cq.Face],
    error: type[ValueError],
) -> Literal["plane_plane", "plane_cone"]:
    kinds = sorted(face.geomType() for face in supports)
    if kinds == ["PLANE", "PLANE"]:
        return "plane_plane"
    if kinds == ["CONE", "PLANE"]:
        return "plane_cone"
    raise error("replace_edge_finish supports only plane-plane or plane-cone pairs")


def _defeature(
    owner: cq.Shape,
    target: cq.Face,
    error: type[ValueError],
) -> cq.Shape:
    algorithm = BRepAlgoAPI_Defeaturing()
    algorithm.SetShape(owner.wrapped)
    algorithm.SetToFillHistory(True)
    algorithm.SetRunParallel(False)
    algorithm.AddFaceToRemove(target.wrapped)
    try:
        algorithm.Build()
    except Exception as exc:  # noqa: BLE001 - preserve kernel evidence at the seam
        raise error(f"replace_edge_finish defeaturing kernel failure: {exc}") from exc
    if not algorithm.IsDone():
        raise error("replace_edge_finish defeaturing kernel did not finish")
    healed = cq.Shape.cast(algorithm.Shape())
    solids = _solids(healed)
    if not healed.isValid() or len(solids) != 1:
        raise error(
            "replace_edge_finish defeaturing did not produce one valid connected owner"
        )
    return solids[0]


def _corresponding_supports(
    owner: cq.Shape,
    witnesses: tuple[_SupportWitness, _SupportWitness],
    error: type[ValueError],
) -> tuple[cq.Face, cq.Face]:
    resolved: list[cq.Face] = []
    for witness in witnesses:
        matches = [face for face in owner.Faces() if _matches_witness(face, witness)]
        if len(matches) != 1:
            raise error(
                "Source-corresponding output support is ambiguous or absent for "
                f"{witness.geometry_type}: found {len(matches)}"
            )
        resolved.append(matches[0])
    if resolved[0].wrapped.IsSame(resolved[1].wrapped):
        raise error("Source support correspondence collapsed to one output face")
    return resolved[0], resolved[1]


def _unique_successor_edge(
    supports: tuple[cq.Face, cq.Face],
    source_finish: cq.Face,
    error: type[ValueError],
) -> cq.Edge:
    shared = _shared_edges(supports[0], supports[1])
    neighborhood_center = source_finish.Center()
    box = source_finish.BoundingBox()
    neighborhood_radius = max(
        _TOLERANCE,
        math.dist(
            (box.xmin, box.ymin, box.zmin),
            (box.xmax, box.ymax, box.zmax),
        )
        * 0.75,
    )
    nearby = [
        edge
        for edge in shared
        if math.dist(edge.Center().toTuple(), neighborhood_center.toTuple())
        <= neighborhood_radius + _TOLERANCE
    ]
    if len(nearby) != 1:
        raise error(
            "Expected one successor edge shared by the source-corresponding "
            "supports inside the selected finish neighborhood; "
            f"found {len(nearby)}"
        )
    return nearby[0]


def _apply_replacement(
    owner: cq.Shape,
    successor: cq.Edge,
    spec: _ReplacementSpec,
    error: type[ValueError],
) -> cq.Shape:
    try:
        if spec.replacement_kind == "chamfer":
            candidate = cast(Any, owner).chamfer(spec.amount_mm, None, [successor])
        else:
            candidate = cast(Any, owner).fillet(spec.amount_mm, [successor])
    except Exception as exc:  # noqa: BLE001 - exact kernel refusal is evidence
        raise error(
            f"replace_edge_finish exact {spec.replacement_kind} kernel failure: {exc}"
        ) from exc
    solids = _solids(candidate)
    if not candidate.isValid() or len(solids) != 1:
        raise error(
            "replace_edge_finish replacement did not produce one valid connected owner"
        )
    return solids[0]


def _verify_replacement(
    owner: cq.Shape,
    witnesses: tuple[_SupportWitness, _SupportWitness],
    successor: cq.Edge,
    support_case: Literal["plane_plane", "plane_cone"],
    spec: _ReplacementSpec,
    error: type[ValueError],
) -> dict[str, Any]:
    supports = _corresponding_supports(owner, witnesses, error)
    replacement_faces = [
        face
        for face in owner.Faces()
        if not any(face.wrapped.IsSame(support.wrapped) for support in supports)
        and all(
            _touches_successor_neighborhood(
                _shared_edges(face, support),
                successor,
            )
            for support in supports
        )
    ]
    if len(replacement_faces) != 1:
        raise error(
            "Replacement surface is ambiguous or absent between source-corresponding "
            f"supports; found {len(replacement_faces)}"
        )
    replacement = replacement_faces[0]
    expected_types = _expected_surface_types(support_case, spec.replacement_kind)
    if replacement.geomType() not in expected_types:
        raise error(
            "Replacement surface type does not match the requested operation: "
            f"expected one of {sorted(expected_types)}, found {replacement.geomType()}"
        )

    evidence: dict[str, Any] = {
        "replacement_surface_type": replacement.geomType(),
        "replacement_surface_area_mm2": round(float(replacement.Area()), 6),
    }
    if spec.replacement_kind == "fillet":
        radius = _surface_radius(replacement)
        if radius is None or not math.isclose(
            radius,
            spec.amount_mm,
            rel_tol=0.0,
            abs_tol=_TOLERANCE,
        ):
            raise error(
                "Replacement fillet surface does not prove the requested exact radius"
            )
        evidence["replacement_surface_radius_mm"] = round(radius, 6)
        return evidence

    distances = _chamfer_distance_evidence(
        supports,
        replacement,
        successor,
        support_case,
        error,
    )
    if any(
        not math.isclose(distance, spec.amount_mm, rel_tol=0.0, abs_tol=_TOLERANCE)
        for distance in distances
    ):
        raise error(
            "Replacement chamfer surface does not prove the requested exact distance"
        )
    evidence["replacement_surface_distance_mm"] = [
        round(distance, 6) for distance in distances
    ]
    return evidence


def _expected_surface_types(
    support_case: Literal["plane_plane", "plane_cone"],
    replacement_kind: Literal["chamfer", "fillet"],
) -> frozenset[str]:
    if support_case == "plane_plane":
        return frozenset({"PLANE" if replacement_kind == "chamfer" else "CYLINDER"})
    if replacement_kind == "chamfer":
        # OpenCascade can preserve this analytic transition as a cone or emit
        # the same circular section as a BSPLINE after STEP import/healing.
        return frozenset({"CONE", "BSPLINE"})
    return frozenset({"TORUS"})


def _chamfer_distance_evidence(
    supports: tuple[cq.Face, cq.Face],
    replacement: cq.Face,
    successor: cq.Edge,
    support_case: Literal["plane_plane", "plane_cone"],
    error: type[ValueError],
) -> tuple[float, ...]:
    if support_case == "plane_plane":
        values: list[float] = []
        for support in supports:
            edges = _shared_edges(support, replacement)
            if len(edges) != 1 or edges[0].geomType() != "LINE":
                raise error(
                    "Chamfer plane must share one linear edge with each support"
                )
            values.append(_parallel_line_distance(successor, edges[0], error))
        return tuple(values)

    planar_support = next(
        (support for support in supports if support.geomType() == "PLANE"),
        None,
    )
    if planar_support is None:
        raise error("Plane-cone chamfer evidence requires one planar support")
    edges = _shared_edges(planar_support, replacement)
    if len(edges) != 1 or edges[0].geomType() not in {"CIRCLE", "BSPLINE"}:
        raise error(
            "Chamfer transition must share one circular-section edge with the "
            "planar support"
        )
    source_radius = _circle_radius(successor, error)
    replacement_radius = _circular_section_radius(
        edges[0],
        successor.Center(),
        planar_support.normalAt(),
        error,
    )
    return (abs(source_radius - replacement_radius),)


def _parallel_line_distance(
    left: cq.Edge,
    right: cq.Edge,
    error: type[ValueError],
) -> float:
    if left.geomType() != "LINE" or right.geomType() != "LINE":
        raise error("Chamfer distance proof requires linear successor edges")
    left_direction = _line_direction(left, error)
    right_direction = _line_direction(right, error)
    if abs(_dot(left_direction, right_direction)) < 1.0 - _TOLERANCE:
        raise error("Chamfer support edge is not parallel to the successor edge")
    delta = _subtract(_tuple(right.Center()), _tuple(left.Center()))
    return math.sqrt(max(0.0, _dot(delta, delta) - _dot(delta, left_direction) ** 2))


def _touches_successor_neighborhood(
    edges: list[cq.Edge],
    successor: cq.Edge,
) -> bool:
    """Reject end-cap faces that touch both supports away from the edit rail."""

    if successor.geomType() == "LINE":
        try:
            successor_direction = _line_direction(successor, ValueError)
            return any(
                edge.geomType() == "LINE"
                and abs(_dot(_line_direction(edge, ValueError), successor_direction))
                >= 1.0 - _TOLERANCE
                for edge in edges
            )
        except ValueError:
            return False
    if successor.geomType() == "CIRCLE":
        center = successor.Center().toTuple()
        try:
            radius = _circle_radius(successor, ValueError)
        except ValueError:
            return False
        return any(
            edge.geomType() in {"CIRCLE", "BSPLINE"}
            and math.dist(edge.Center().toTuple(), center)
            <= max(_TOLERANCE, radius * 0.5)
            for edge in edges
        )
    return False


def _circular_section_radius(
    edge: cq.Edge,
    center: cq.Vector,
    plane_normal: cq.Vector,
    error: type[ValueError],
) -> float:
    """Measure an analytic circle or a kernel-emitted BSPLINE circle section."""

    if edge.geomType() == "CIRCLE":
        return _circle_radius(edge, error)
    samples: list[float] = []
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        point = edge.positionAt(fraction)
        delta = point - center
        normal_distance = delta.dot(plane_normal)
        if abs(normal_distance) > _TOLERANCE:
            raise error("BSPLINE chamfer section leaves its planar support")
        radial_squared = delta.dot(delta) - normal_distance * normal_distance
        samples.append(math.sqrt(max(0.0, radial_squared)))
    radius = sum(samples) / len(samples)
    if max(samples) - min(samples) > _TOLERANCE:
        raise error("BSPLINE chamfer section is not one circular source-relative arc")
    return radius


def _support_witness(face: cq.Face) -> _SupportWitness:
    if face.geomType() == "PLANE":
        normal = _unit(_tuple(face.normalAt()))
        offset = _dot(normal, _tuple(face.Center()))
        if _first_nonzero(normal) < 0.0:
            normal = _scale(normal, -1.0)
            offset = -offset
        return _SupportWitness(
            geometry_type="PLANE",
            normal_xyz=normal,
            offset_mm=offset,
        )
    surface = BRepAdaptor_Surface(face.wrapped)
    cone = surface.Cone()
    axis = cone.Axis()
    return _SupportWitness(
        geometry_type="CONE",
        axis_point_xyz=_gp_point(axis.Location()),
        axis_direction_xyz=_unit(_gp_direction(axis.Direction())),
        semi_angle_rad=float(cone.SemiAngle()),
        reference_radius_mm=float(cone.RefRadius()),
    )


def _matches_witness(face: cq.Face, witness: _SupportWitness) -> bool:
    if face.geomType() != witness.geometry_type:
        return False
    if witness.geometry_type == "PLANE":
        assert witness.normal_xyz is not None and witness.offset_mm is not None
        normal = _unit(_tuple(face.normalAt()))
        offset = _dot(normal, _tuple(face.Center()))
        if _dot(normal, witness.normal_xyz) < 0.0:
            normal = _scale(normal, -1.0)
            offset = -offset
        return math.isclose(
            _dot(normal, witness.normal_xyz), 1.0, abs_tol=_TOLERANCE
        ) and math.isclose(offset, witness.offset_mm, abs_tol=_TOLERANCE)
    assert witness.axis_point_xyz is not None
    assert witness.axis_direction_xyz is not None
    assert witness.semi_angle_rad is not None
    assert witness.reference_radius_mm is not None
    cone = BRepAdaptor_Surface(face.wrapped).Cone()
    axis = _unit(_gp_direction(cone.Axis().Direction()))
    if abs(_dot(axis, witness.axis_direction_xyz)) < 1.0 - _TOLERANCE:
        return False
    point_delta = _subtract(_gp_point(cone.Axis().Location()), witness.axis_point_xyz)
    transverse = _subtract(point_delta, _scale(axis, _dot(point_delta, axis)))
    return (
        math.sqrt(_dot(transverse, transverse)) <= _TOLERANCE
        and math.isclose(
            abs(float(cone.SemiAngle())),
            abs(witness.semi_angle_rad),
            abs_tol=_TOLERANCE,
        )
        and math.isclose(
            float(cone.RefRadius()),
            witness.reference_radius_mm,
            abs_tol=_TOLERANCE,
        )
    )


def _surface_radius(face: cq.Face) -> float | None:
    surface = BRepAdaptor_Surface(face.wrapped)
    surface_type = surface.GetType()
    if surface_type == GeomAbs_Cylinder:
        return float(surface.Cylinder().Radius())
    if surface_type == GeomAbs_Torus:
        return float(surface.Torus().MinorRadius())
    return None


def _circle_radius(edge: cq.Edge, error: type[ValueError]) -> float:
    try:
        radius = float(edge.radius())
    except Exception as exc:  # noqa: BLE001 - expose missing exact evidence
        raise error(f"Could not inspect circular chamfer edge radius: {exc}") from exc
    if not math.isfinite(radius) or radius <= 0.0:
        raise error("Circular chamfer edge has no positive finite radius")
    return radius


def _edge_evidence(edge: cq.Edge) -> dict[str, Any]:
    return {
        "geometry_type": edge.geomType(),
        "length_mm": round(float(edge.Length()), 6),
        "center_xyz_mm": [round(value, 6) for value in edge.Center().toTuple()],
    }


def _shared_edges(left: cq.Face, right: cq.Face) -> list[cq.Edge]:
    return [
        left_edge
        for left_edge in left.Edges()
        if any(
            left_edge.wrapped.IsSame(right_edge.wrapped) for right_edge in right.Edges()
        )
    ]


def _contains_faces(faces: list[cq.Face], target: cq.Face) -> bool:
    return any(face.wrapped.IsSame(target.wrapped) for face in faces)


def _solids(shape: cq.Shape) -> list[cq.Shape]:
    return [cast(cq.Shape, solid) for solid in shape.Solids()]


def _pack(solids: list[cq.Shape]) -> cq.Shape:
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _tuple(vector: cq.Vector) -> Vector3:
    return float(vector.x), float(vector.y), float(vector.z)


def _gp_point(point: Any) -> Vector3:
    return float(point.X()), float(point.Y()), float(point.Z())


def _gp_direction(direction: Any) -> Vector3:
    return float(direction.X()), float(direction.Y()), float(direction.Z())


def _line_direction(edge: cq.Edge, error: type[ValueError]) -> Vector3:
    vertices = edge.Vertices()
    if len(vertices) != 2:
        raise error("Linear successor edge must have exactly two vertices")
    return _unit(_subtract(_tuple(vertices[1].Center()), _tuple(vertices[0].Center())))


def _first_nonzero(value: Vector3) -> float:
    return next((item for item in value if abs(item) > _TOLERANCE), 1.0)


def _unit(value: Vector3) -> Vector3:
    length = math.sqrt(_dot(value, value))
    if length <= _TOLERANCE:
        raise ValueError("Cannot normalize a zero-length geometry direction")
    return _scale(value, 1.0 / length)


def _add(left: Vector3, right: Vector3) -> Vector3:
    return left[0] + right[0], left[1] + right[1], left[2] + right[2]


def _subtract(left: Vector3, right: Vector3) -> Vector3:
    return left[0] - right[0], left[1] - right[1], left[2] - right[2]


def _scale(value: Vector3, factor: float) -> Vector3:
    return value[0] * factor, value[1] * factor, value[2] * factor


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))
