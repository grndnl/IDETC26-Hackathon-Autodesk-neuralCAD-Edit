"""Request-relative contracts for constructing geometry on an existing host.

This module separates construction intent from kernel recipes.  A planner declares
what must be built, where it belongs in a named human view, how far it extends, and
which semantic result must hold.  The resolver converts that small contract into the
existing profile/ring operation dialect without exposing request-specific handles or
coordinates in reusable code.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Literal, cast

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from pydantic import Field, JsonValue, ValidationError, model_validator

from .level_reconstruction import interior_face_witnesses
from .models import EditStep, StrictModel, Vector3
from .observer import _shape_records

ReferenceView = Literal["front", "back", "top", "bottom", "left", "right"]
FeatureKind = Literal[
    "opening",
    "boss",
    "rib",
    "slot",
    "groove",
    "flange",
    "attached_ring",
]
ProfileKind = Literal[
    "circle",
    "ring",
    "rectangle",
    "rounded_rectangle",
    "slot",
    "polygon",
    "text",
]

_HOST_ALIGNMENT_MIN_COSINE = 0.8
_GEOMETRY_TOLERANCE_MM = 1e-4


class FeatureConstructionError(ValueError):
    """A feature contract could not be grounded without inventing geometry."""


@dataclass(frozen=True)
class FeatureConstructionRefusal:
    """A grounded stop that reports the measured quantity beside its threshold.

    A refusal is returned, never raised, so the caller can demote the route to an
    empty candidate instead of terminating the request.  ``measurements`` always
    carries the numbers that produced the decision; an empty mapping is a defect.
    """

    code: str
    message: str
    measurements: dict[str, JsonValue]

    def describe(self) -> str:
        """Render one auditable line carrying the code and every measurement."""

        pairs = ", ".join(
            f"{name}={value!r}" for name, value in sorted(self.measurements.items())
        )
        return f"{self.message} [{self.code}] measured: {pairs}"


class ConstructionProfile(StrictModel):
    """One bounded 2D profile from the existing deterministic profile catalog."""

    kind: ProfileKind
    radius_mm: float | None = Field(default=None, gt=0.0)
    outer_radius_mm: float | None = Field(default=None, gt=0.0)
    inner_radius_mm: float | None = Field(default=None, gt=0.0)
    width_mm: float | None = Field(default=None, gt=0.0)
    height_mm: float | None = Field(default=None, gt=0.0)
    corner_radius_mm: float | None = Field(default=None, gt=0.0)
    length_mm: float | None = Field(default=None, gt=0.0)
    sides: int | None = Field(default=None, ge=3, le=64)
    diameter_mm: float | None = Field(default=None, gt=0.0)
    text: str | None = Field(default=None, min_length=1)
    text_height_mm: float | None = Field(default=None, gt=0.0)
    font: str | None = Field(default=None, min_length=1)
    thickness_mm: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def validate_dimensions(self) -> ConstructionProfile:
        required: dict[ProfileKind, tuple[str, ...]] = {
            "circle": ("radius_mm",),
            "ring": ("outer_radius_mm", "inner_radius_mm"),
            "rectangle": ("width_mm", "height_mm"),
            "rounded_rectangle": (
                "width_mm",
                "height_mm",
                "corner_radius_mm",
            ),
            "slot": ("length_mm", "width_mm"),
            "polygon": ("sides", "diameter_mm"),
            "text": ("text", "text_height_mm"),
        }
        missing = [name for name in required[self.kind] if getattr(self, name) is None]
        if missing:
            raise ValueError(f"Profile {self.kind!r} requires: {', '.join(missing)}")
        if self.kind == "ring":
            assert self.outer_radius_mm is not None
            assert self.inner_radius_mm is not None
            if self.inner_radius_mm >= self.outer_radius_mm:
                raise ValueError("Ring inner radius must be smaller than outer radius")
        if self.kind == "rounded_rectangle":
            assert self.width_mm is not None
            assert self.height_mm is not None
            assert self.corner_radius_mm is not None
            if self.corner_radius_mm * 2.0 >= min(self.width_mm, self.height_mm):
                raise ValueError(
                    "Rounded-rectangle corner radius must be smaller than half its "
                    "short side"
                )
        return self

    def executor_parameters(self) -> dict[str, JsonValue]:
        """Return the exact parameter subset consumed by ``extrude_profile``."""

        payload = self.model_dump(exclude_none=True, mode="json")
        payload["profile_kind"] = payload.pop("kind")
        payload.pop("thickness_mm", None)
        return cast(dict[str, JsonValue], payload)

    def half_extents_mm(self) -> tuple[float, float]:
        """Return a conservative request-frame bounding rectangle."""

        if self.kind == "circle":
            assert self.radius_mm is not None
            return self.radius_mm, self.radius_mm
        if self.kind == "ring":
            assert self.outer_radius_mm is not None
            return self.outer_radius_mm, self.outer_radius_mm
        if self.kind in {"rectangle", "rounded_rectangle"}:
            assert self.width_mm is not None
            assert self.height_mm is not None
            return self.width_mm / 2.0, self.height_mm / 2.0
        if self.kind == "slot":
            assert self.length_mm is not None
            assert self.width_mm is not None
            return self.length_mm / 2.0, self.width_mm / 2.0
        if self.kind == "polygon":
            assert self.diameter_mm is not None
            return self.diameter_mm / 2.0, self.diameter_mm / 2.0
        assert self.text is not None
        assert self.text_height_mm is not None
        return (
            max(1.0, len(self.text) * self.text_height_mm * 0.32),
            self.text_height_mm / 2.0,
        )


class RequestRelativePlacement(StrictModel):
    """Human-view placement without model-specific world coordinates."""

    reference_view: ReferenceView
    frame_policy: Literal["strict", "host_normal"] = "strict"
    horizontal: Literal["left", "center", "right"] = "center"
    vertical: Literal["lower", "center", "upper"] = "center"
    margin_policy: Literal["none", "fixed", "equal_side_and_vertical"] = "none"
    margin_mm: float | None = Field(default=None, ge=0.0)
    offset_horizontal_mm: float = 0.0
    offset_vertical_mm: float = 0.0
    attachment_axis: Literal["view_horizontal", "view_vertical"] = "view_horizontal"
    embed_depth_mm: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def validate_margin(self) -> RequestRelativePlacement:
        if self.margin_policy == "fixed" and self.margin_mm is None:
            raise ValueError("fixed placement requires margin_mm")
        if self.margin_policy != "fixed" and self.margin_mm is not None:
            raise ValueError("margin_mm is only valid with fixed margin_policy")
        if self.margin_policy == "equal_side_and_vertical" and (
            self.horizontal != "center" or self.vertical == "center"
        ):
            raise ValueError(
                "equal_side_and_vertical requires horizontal=center and a lower or "
                "upper placement"
            )
        return self


class FeatureExtent(StrictModel):
    """How a profile spans material and which assembly owners may change."""

    policy: Literal["blind", "through_host", "through_all"]
    affected_owner_scope: Literal["host", "intersecting"] = "host"
    depth_mm: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def validate_extent(self) -> FeatureExtent:
        if self.policy == "blind" and self.depth_mm is None:
            raise ValueError("blind extent requires depth_mm")
        if self.policy != "blind" and self.depth_mm is not None:
            raise ValueError("depth_mm is only valid with blind extent")
        if self.policy == "through_all" and self.affected_owner_scope != "intersecting":
            raise ValueError(
                "through_all extent requires affected_owner_scope=intersecting"
            )
        return self


class FeatureContract(StrictModel):
    """Planner-facing contract for one source-grounded constructed feature."""

    feature_kind: FeatureKind
    profile: ConstructionProfile
    placement: RequestRelativePlacement
    extent: FeatureExtent | None = None

    @model_validator(mode="after")
    def validate_feature(self) -> FeatureContract:
        allowed: dict[FeatureKind, set[ProfileKind]] = {
            "opening": {
                "circle",
                "rectangle",
                "rounded_rectangle",
                "slot",
                "polygon",
            },
            "boss": {"circle", "rectangle", "rounded_rectangle", "polygon"},
            "rib": {"rectangle", "rounded_rectangle", "polygon"},
            "slot": {"slot", "rectangle", "rounded_rectangle"},
            "groove": {"slot", "rectangle", "rounded_rectangle"},
            "flange": {"ring", "circle", "polygon"},
            "attached_ring": {"ring"},
        }
        if self.profile.kind not in allowed[self.feature_kind]:
            raise ValueError(
                f"Feature {self.feature_kind!r} does not accept profile "
                f"{self.profile.kind!r}"
            )
        if self.feature_kind == "attached_ring":
            if self.extent is not None:
                raise ValueError("attached_ring uses profile thickness, not extent")
            if self.profile.thickness_mm is None:
                raise ValueError("attached_ring requires profile.thickness_mm")
            if self.placement.embed_depth_mm is None:
                raise ValueError("attached_ring requires placement.embed_depth_mm")
        else:
            if self.extent is None:
                raise ValueError(f"Feature {self.feature_kind!r} requires extent")
            if self.placement.embed_depth_mm is not None:
                raise ValueError("embed_depth_mm is only valid for attached_ring")
        if self.feature_kind in {"boss", "rib", "flange"}:
            assert self.extent is not None
            if self.extent.policy != "blind":
                raise ValueError(
                    f"Additive feature {self.feature_kind!r} must be blind"
                )
            if self.extent.affected_owner_scope != "host":
                raise ValueError(
                    "Additive features may change only their selected host"
                )
        return self


@dataclass(frozen=True)
class ResolvedFeatureConstruction:
    """Immutable source-derived lowering evidence for one feature contract."""

    contract: FeatureContract
    owner_index: int
    owner_handle: str
    declared_reference_view: ReferenceView
    resolved_reference_view: ReferenceView
    host_frame_rebound: bool
    origin_xyz_mm: Vector3
    normal_xyz: Vector3
    x_direction_xyz: Vector3
    y_direction_xyz: Vector3
    host_alignment_cosine: float
    face_bounds_uv_mm: tuple[float, float, float, float]
    resolved_margin_mm: float
    lowered_operation: Literal["extrude_profile", "construct_and_attach"]
    lowered_parameters: dict[str, JsonValue]


@dataclass(frozen=True)
class SurfaceSample:
    """One verified bounded point on the request-facing part of a host surface."""

    u: float
    v: float
    point: Vector3
    normal: Vector3
    request_x_mm: float
    request_y_mm: float
    alignment_cosine: float


def resolve_feature_construction(
    root: cq.Shape,
    step: EditStep,
) -> ResolvedFeatureConstruction | FeatureConstructionRefusal:
    """Ground a construction contract to one visible bounded host and local frame.

    Host-orientation and profile-fit checks keep exactly their original geometric
    strictness but return a :class:`FeatureConstructionRefusal` instead of raising,
    so one unusable host demotes a route rather than terminating the request.
    """

    if len(step.target_handles) != 1:
        raise FeatureConstructionError(
            "construct_feature requires exactly one selected host face"
        )
    try:
        contract = FeatureContract.model_validate(
            step.parameters.get("feature_contract")
        )
    except ValidationError as exc:
        raise FeatureConstructionError(f"Invalid feature_contract: {exc}") from exc

    face, owner_index, owner_handle = _face_and_owner(root, step.target_handles[0])
    declared_view = contract.placement.reference_view
    resolved_view = declared_view
    eye, view_up, view_right = reference_view_frame(resolved_view)
    half_x, half_y = contract.profile.half_extents_mm()
    if face.geomType() == "PLANE":
        witness = interior_face_witnesses(face)[0]
        normal = _unit(_vector(face.normalAt(cq.Vector(*witness))))
        alignment = _dot(normal, eye)
        if (
            alignment < _HOST_ALIGNMENT_MIN_COSINE
            and contract.placement.frame_policy == "host_normal"
        ):
            resolved_view = _reference_view_nearest_normal(normal)
            eye, view_up, view_right = reference_view_frame(resolved_view)
            alignment = _dot(normal, eye)
        if alignment < _HOST_ALIGNMENT_MIN_COSINE:
            return _host_alignment_refusal(
                handle=step.target_handles[0],
                alignment=alignment,
                normal=normal,
                declared_view=declared_view,
                resolved_view=resolved_view,
                surface="plane",
            )
        x_direction = _project_to_plane(view_right, normal)
        y_direction = _unit(_cross(normal, x_direction))
        if _dot(y_direction, view_up) < 0.0:
            x_direction = _scale(x_direction, -1.0)
            y_direction = _scale(y_direction, -1.0)
        bounds = _face_bounds(face, x_direction, y_direction)
        placed = _placement_coordinates(
            contract.placement,
            bounds,
            half_x,
            half_y,
        )
        if isinstance(placed, FeatureConstructionRefusal):
            return placed
        target_x, target_y, margin = placed
        origin = _plane_point_at_request_coordinates(
            face,
            witness,
            x_direction,
            y_direction,
            target_x,
            target_y,
        )
        footprint_refusal = _verify_profile_footprint(
            face,
            origin,
            x_direction,
            y_direction,
            half_x,
            half_y,
        )
        if footprint_refusal is not None:
            return footprint_refusal
    else:
        samples = _surface_samples(face, eye, view_right, view_up)
        bounds = (
            min(sample.request_x_mm for sample in samples),
            max(sample.request_x_mm for sample in samples),
            min(sample.request_y_mm for sample in samples),
            max(sample.request_y_mm for sample in samples),
        )
        placed = _placement_coordinates(
            contract.placement,
            bounds,
            half_x,
            half_y,
        )
        if isinstance(placed, FeatureConstructionRefusal):
            return placed
        target_x, target_y, margin = placed
        selected = min(
            samples,
            key=lambda sample: (
                math.hypot(
                    sample.request_x_mm - target_x,
                    sample.request_y_mm - target_y,
                ),
                -sample.alignment_cosine,
                sample.u,
                sample.v,
            ),
        )
        origin = selected.point
        normal = selected.normal
        alignment = selected.alignment_cosine
        x_direction = _project_to_plane(view_right, normal)
        y_direction = _unit(_cross(normal, x_direction))
        if _dot(y_direction, view_up) < 0.0:
            x_direction = _scale(x_direction, -1.0)
            y_direction = _scale(y_direction, -1.0)
        projected_refusal = _verify_projected_footprint(
            origin,
            view_right,
            view_up,
            bounds,
            half_x,
            half_y,
        )
        if projected_refusal is not None:
            return projected_refusal
    if alignment < _HOST_ALIGNMENT_MIN_COSINE:
        return _host_alignment_refusal(
            handle=step.target_handles[0],
            alignment=alignment,
            normal=normal,
            declared_view=declared_view,
            resolved_view=resolved_view,
            surface=face.geomType(),
        )
    source_solids = _solids(root)
    owner = source_solids[owner_index]

    if contract.feature_kind == "attached_ring":
        assert contract.profile.outer_radius_mm is not None
        assert contract.profile.inner_radius_mm is not None
        assert contract.profile.thickness_mm is not None
        assert contract.placement.embed_depth_mm is not None
        axis = (
            x_direction
            if contract.placement.attachment_axis == "view_horizontal"
            else y_direction
        )
        lowered: dict[str, JsonValue] = {
            "feature": {
                "kind": "ring",
                "outer_diameter_mm": contract.profile.outer_radius_mm * 2.0,
                "inner_diameter_mm": contract.profile.inner_radius_mm * 2.0,
                "thickness_mm": contract.profile.thickness_mm,
            },
            "placement": {
                "anchor": "explicit_point",
                "anchor_xyz_mm": list(origin),
                "axis_xyz": list(axis),
                "side": "outward",
                "contact": "embedded",
                "embed_depth_mm": contract.placement.embed_depth_mm,
                "offset_uv_mm": [0.0, 0.0],
            },
        }
        operation: Literal["extrude_profile", "construct_and_attach"] = (
            "construct_and_attach"
        )
    else:
        assert contract.extent is not None
        depth = _resolved_depth(root, owner, normal, contract.extent)
        lowered = {
            **contract.profile.executor_parameters(),
            "mode": (
                "cut"
                if contract.feature_kind in {"opening", "slot", "groove"}
                else "add"
            ),
            "depth_mm": depth,
            "extent_policy": contract.extent.policy,
            "affected_owner_scope": contract.extent.affected_owner_scope,
            "profile_center_xyz_mm": list(origin),
            "x_direction_xyz": list(x_direction),
        }
        operation = "extrude_profile"

    return ResolvedFeatureConstruction(
        contract=contract,
        owner_index=owner_index,
        owner_handle=owner_handle,
        declared_reference_view=declared_view,
        resolved_reference_view=resolved_view,
        host_frame_rebound=resolved_view != declared_view,
        origin_xyz_mm=origin,
        normal_xyz=normal,
        x_direction_xyz=x_direction,
        y_direction_xyz=y_direction,
        host_alignment_cosine=alignment,
        face_bounds_uv_mm=bounds,
        resolved_margin_mm=margin,
        lowered_operation=operation,
        lowered_parameters=lowered,
    )


def reference_view_frame(view: ReferenceView) -> tuple[Vector3, Vector3, Vector3]:
    """Return eye, image-up, and image-right axes for a named human view."""

    frames: dict[ReferenceView, tuple[Vector3, Vector3]] = {
        "front": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
        "back": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        "top": ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        "bottom": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        "left": ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        "right": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    }
    eye, up = frames[view]
    view_direction = _scale(eye, -1.0)
    right = _unit(_cross(view_direction, up))
    return eye, up, right


def _reference_view_nearest_normal(normal: Vector3) -> ReferenceView:
    views: tuple[ReferenceView, ...] = (
        "front",
        "back",
        "top",
        "bottom",
        "left",
        "right",
    )
    return max(views, key=lambda view: _dot(normal, reference_view_frame(view)[0]))


def _face_and_owner(root: cq.Shape, handle: str) -> tuple[cq.Face, int, str]:
    face_records = _shape_records("face", list(root.Faces()))
    face = next(
        (cast(cq.Face, raw) for item, _, raw in face_records if item == handle),
        None,
    )
    if face is None:
        raise FeatureConstructionError(f"Unknown host face {handle!r}")
    solids = _solids(root)
    owners = [
        index
        for index, solid in enumerate(solids)
        if any(candidate.wrapped.IsSame(face.wrapped) for candidate in solid.Faces())
    ]
    if len(owners) != 1:
        raise FeatureConstructionError(
            f"Selected host face has {len(owners)} solid owners"
        )
    owner_records = _shape_records("solid", solids)
    owner_handle = owner_records[owners[0]][0]
    return face, owners[0], owner_handle


def _face_bounds(
    face: cq.Face,
    x_direction: Vector3,
    y_direction: Vector3,
) -> tuple[float, float, float, float]:
    vertices = list(face.Vertices())
    if not vertices:
        raise FeatureConstructionError("Selected host face has no bounded vertices")
    points = [_vector(vertex.Center()) for vertex in vertices]
    x_values = [_dot(point, x_direction) for point in points]
    y_values = [_dot(point, y_direction) for point in points]
    return min(x_values), max(x_values), min(y_values), max(y_values)


def _host_alignment_refusal(
    *,
    handle: str,
    alignment: float,
    normal: Vector3,
    declared_view: ReferenceView,
    resolved_view: ReferenceView,
    surface: str,
) -> FeatureConstructionRefusal:
    """Report the measured host alignment against the unchanged threshold."""

    return FeatureConstructionRefusal(
        code="host_face_not_outward_facing",
        message=(
            "Selected host face is not outward-facing in the declared reference_view"
        ),
        measurements={
            "host_face_handle": handle,
            "alignment_cosine": alignment,
            "minimum_alignment_cosine": _HOST_ALIGNMENT_MIN_COSINE,
            "alignment_deficit": _HOST_ALIGNMENT_MIN_COSINE - alignment,
            "declared_reference_view": declared_view,
            "resolved_reference_view": resolved_view,
            "host_outward_normal_xyz": list(normal),
            "host_surface_type": surface,
        },
    )


def _placement_coordinates(
    placement: RequestRelativePlacement,
    bounds: tuple[float, float, float, float],
    half_x: float,
    half_y: float,
) -> tuple[float, float, float] | FeatureConstructionRefusal:
    x_min, x_max, y_min, y_max = bounds
    available_x = x_max - x_min - 2.0 * half_x
    available_y = y_max - y_min - 2.0 * half_y
    if available_x < -_GEOMETRY_TOLERANCE_MM or available_y < -_GEOMETRY_TOLERANCE_MM:
        return FeatureConstructionRefusal(
            code="profile_does_not_fit_host_face",
            message="Declared profile does not fit on the host face",
            measurements={
                "profile_width_mm": 2.0 * half_x,
                "profile_height_mm": 2.0 * half_y,
                "face_span_x_mm": x_max - x_min,
                "face_span_y_mm": y_max - y_min,
                "available_x_mm": available_x,
                "available_y_mm": available_y,
                "tolerance_mm": _GEOMETRY_TOLERANCE_MM,
                "face_bounds_request_frame_mm": [x_min, x_max, y_min, y_max],
            },
        )

    if placement.margin_policy == "fixed":
        assert placement.margin_mm is not None
        margin = placement.margin_mm
    elif placement.margin_policy == "equal_side_and_vertical":
        margin = max(0.0, available_x / 2.0)
    else:
        margin = max(0.0, min(x_max - x_min, y_max - y_min) * 0.05)

    def coordinate(
        relation: str,
        low: float,
        high: float,
        half_extent: float,
    ) -> float:
        if relation in {"left", "lower"}:
            return low + half_extent + margin
        if relation in {"right", "upper"}:
            return high - half_extent - margin
        return (low + high) / 2.0

    x_coordinate = coordinate(placement.horizontal, x_min, x_max, half_x)
    y_coordinate = coordinate(placement.vertical, y_min, y_max, half_y)
    x_coordinate += placement.offset_horizontal_mm
    y_coordinate += placement.offset_vertical_mm
    return x_coordinate, y_coordinate, margin


def _plane_point_at_request_coordinates(
    face: cq.Face,
    base: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
    x_coordinate: float,
    y_coordinate: float,
) -> Vector3:
    base_x = _dot(base, x_direction)
    base_y = _dot(base, y_direction)
    origin = _add(
        base,
        _add(
            _scale(x_direction, x_coordinate - base_x),
            _scale(y_direction, y_coordinate - base_y),
        ),
    )
    if float(face.distance(cq.Vertex.makeVertex(*origin))) > _GEOMETRY_TOLERANCE_MM:
        raise FeatureConstructionError(
            "Request-relative placement resolves outside the bounded host face"
        )
    return origin


def _surface_samples(
    face: cq.Face,
    eye: Vector3,
    view_right: Vector3,
    view_up: Vector3,
) -> tuple[SurfaceSample, ...]:
    """Sample the bounded request-facing surface without assuming a planar host."""

    u_min, u_max, v_min, v_max = face.uvBounds()
    samples: list[SurfaceSample] = []
    divisions = 64
    for u_index in range(divisions + 1):
        u = u_min + (u_max - u_min) * u_index / divisions
        for v_index in range(divisions + 1):
            v = v_min + (v_max - v_min) * v_index / divisions
            point_raw = face.positionAt(u, v)
            point = _vector(point_raw)
            if (
                float(face.distance(cq.Vertex.makeVertex(*point)))
                > _GEOMETRY_TOLERANCE_MM
            ):
                continue
            normal = _unit(_vector(face.normalAt(cq.Vector(*point))))
            alignment = _dot(normal, eye)
            if alignment < 0.5:
                continue
            samples.append(
                SurfaceSample(
                    u=u,
                    v=v,
                    point=point,
                    normal=normal,
                    request_x_mm=_dot(point, view_right),
                    request_y_mm=_dot(point, view_up),
                    alignment_cosine=alignment,
                )
            )
    if not samples:
        raise FeatureConstructionError(
            "No bounded part of the selected surface faces the declared reference_view"
        )
    return tuple(samples)


def _verify_projected_footprint(
    origin: Vector3,
    view_right: Vector3,
    view_up: Vector3,
    bounds: tuple[float, float, float, float],
    half_x: float,
    half_y: float,
) -> FeatureConstructionRefusal | None:
    x_min, x_max, y_min, y_max = bounds
    origin_x = _dot(origin, view_right)
    origin_y = _dot(origin, view_up)
    if (
        origin_x - half_x < x_min - _GEOMETRY_TOLERANCE_MM
        or origin_x + half_x > x_max + _GEOMETRY_TOLERANCE_MM
        or origin_y - half_y < y_min - _GEOMETRY_TOLERANCE_MM
        or origin_y + half_y > y_max + _GEOMETRY_TOLERANCE_MM
    ):
        return FeatureConstructionRefusal(
            code="projected_footprint_crosses_host_region",
            message=(
                "The projected feature footprint crosses the request-facing host region"
            ),
            measurements={
                "footprint_bounds_request_frame_mm": [
                    origin_x - half_x,
                    origin_x + half_x,
                    origin_y - half_y,
                    origin_y + half_y,
                ],
                "face_bounds_request_frame_mm": [x_min, x_max, y_min, y_max],
                "left_overflow_mm": x_min - (origin_x - half_x),
                "right_overflow_mm": (origin_x + half_x) - x_max,
                "lower_overflow_mm": y_min - (origin_y - half_y),
                "upper_overflow_mm": (origin_y + half_y) - y_max,
                "tolerance_mm": _GEOMETRY_TOLERANCE_MM,
            },
        )
    return None


def _verify_profile_footprint(
    face: cq.Face,
    origin: Vector3,
    x_direction: Vector3,
    y_direction: Vector3,
    half_x: float,
    half_y: float,
) -> FeatureConstructionRefusal | None:
    samples = (
        (-half_x, -half_y),
        (-half_x, half_y),
        (half_x, -half_y),
        (half_x, half_y),
        (0.0, -half_y),
        (0.0, half_y),
        (-half_x, 0.0),
        (half_x, 0.0),
    )
    distances: list[float] = []
    outside: list[list[float]] = []
    for x_offset, y_offset in samples:
        point = _add(
            origin,
            _add(_scale(x_direction, x_offset), _scale(y_direction, y_offset)),
        )
        distance = float(face.distance(cq.Vertex.makeVertex(*point)))
        distances.append(distance)
        if distance > _GEOMETRY_TOLERANCE_MM:
            outside.append([x_offset, y_offset, distance])
    if outside:
        return FeatureConstructionRefusal(
            code="profile_footprint_crosses_host_face",
            message="The constructed profile footprint crosses the bounded host face",
            measurements={
                "profile_width_mm": 2.0 * half_x,
                "profile_height_mm": 2.0 * half_y,
                "sampled_point_count": len(samples),
                "off_face_point_count": len(outside),
                "max_off_face_distance_mm": max(distances),
                "off_face_offsets_and_distances_mm": cast(JsonValue, outside),
                "tolerance_mm": _GEOMETRY_TOLERANCE_MM,
            },
        )
    return None


def _resolved_depth(
    root: cq.Shape,
    owner: cq.Shape,
    normal: Vector3,
    extent: FeatureExtent,
) -> float:
    if extent.policy == "blind":
        assert extent.depth_mm is not None
        return extent.depth_mm
    shape = owner if extent.policy == "through_host" else root
    box = shape.BoundingBox()
    diagonal = math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2)
    projected_span = (
        abs(normal[0]) * box.xlen
        + abs(normal[1]) * box.ylen
        + abs(normal[2]) * box.zlen
    )
    return max(projected_span + diagonal * 0.05, diagonal * 0.1, 1.0)


def _project_to_plane(vector: Vector3, normal: Vector3) -> Vector3:
    projected = _add(vector, _scale(normal, -_dot(vector, normal)))
    try:
        return _unit(projected)
    except ValueError as exc:
        raise FeatureConstructionError(
            "Reference-view horizontal axis is degenerate on the selected host"
        ) from exc


def _solids(shape: cq.Shape) -> list[cq.Shape]:
    return [cast(cq.Shape, solid) for solid in shape.Solids()]


def _measurement_evidence(value: object) -> dict[str, JsonValue]:
    """Serialize a frozen measurement record into rounded JSON evidence."""

    assert is_dataclass(value) and not isinstance(value, type)
    return {
        field.name: _evidence_value(getattr(value, field.name))
        for field in fields(value)
    }


def _evidence_value(value: object) -> JsonValue:
    """Round one measurement, descending into tuples and nested records."""

    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, (tuple, list)):
        return [_evidence_value(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return cast(JsonValue, _measurement_evidence(value))
    return cast(JsonValue, value)


def _vector(value: object) -> Vector3:
    return (
        float(getattr(value, "x")),
        float(getattr(value, "y")),
        float(getattr(value, "z")),
    )


def _unit(vector: Vector3) -> Vector3:
    length = math.sqrt(_dot(vector, vector))
    if length <= 1e-12:
        raise ValueError("Vector must be non-zero")
    return vector[0] / length, vector[1] / length, vector[2] / length


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _add(left: Vector3, right: Vector3) -> Vector3:
    return left[0] + right[0], left[1] + right[1], left[2] + right[2]


def _scale(vector: Vector3, scale: float) -> Vector3:
    return vector[0] * scale, vector[1] * scale, vector[2] * scale


# ---------------------------------------------------------------------------
# Rotational-symmetry placement for an added copy of a repeated feature
# ---------------------------------------------------------------------------

_ROTATION_PAIR_MIN_CROSS_NORM = 0.05
_ROTATION_AXIS_PARALLEL_COSINE = 0.999
_ON_AXIS_CENTROID_FRACTION = 0.10
_ROTATION_SAMPLES_PER_EDGE = 8
_ROTATION_MIN_RADIUS_MM = 1e-6
_COINCIDENT_ANGLE_TOLERANCE_DEG = 1e-6
_AXIS_ORIGIN_PRIORITY: dict[str, int] = {
    "declared": 0,
    "instance_pair_normal": 1,
    "surface_axis": 2,
    "global_axis": 3,
}
_RANKED_AXIS_EVIDENCE_LIMIT = 4
_GLOBAL_AXES: tuple[Vector3, ...] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class RotationAxisCandidate:
    """One scored hypothesis for the part's dominant rotation axis."""

    direction_xyz: Vector3
    point_xyz_mm: Vector3
    origin: str
    support_area_mm2: float
    radial_extent_spread: float
    axial_center_spread: float
    score: float


@dataclass(frozen=True)
class InstanceAngle:
    """The measured angular position of one existing repeated instance."""

    handle: str
    angle_deg: float
    in_plane_direction_xyz: Vector3
    radial_extent_mm: float
    centroid_offset_mm: float
    centroid_offset_fraction: float
    half_turn_self_overlap_fraction: float


@dataclass(frozen=True)
class RotationalSymmetryPlacement:
    """Where new instances belong so the repeated feature stays evenly spread."""

    axis: RotationAxisCandidate
    ranked_axes: tuple[RotationAxisCandidate, ...]
    instances: tuple[InstanceAngle, ...]
    period_deg: float
    period_reason: str
    largest_gap_deg: float
    gap_start_angle_deg: float
    donor_handle: str
    placed_angles_deg: tuple[float, ...]
    donor_rotation_angles_deg: tuple[float, ...]
    ideal_spacing_deg: float
    residual_asymmetry_deg: float
    source_asymmetry_deg: float

    def evidence(self) -> dict[str, JsonValue]:
        """Return the auditable placement record for the applied parameters."""

        payload = _measurement_evidence(self)
        payload["placement_policy"] = "preserve_rotational_symmetry"
        payload["ranked_axes"] = cast(list[JsonValue], payload["ranked_axes"])[
            :_RANKED_AXIS_EVIDENCE_LIMIT
        ]
        payload["existing_angles_deg"] = [
            round(item.angle_deg, 6) for item in self.instances
        ]
        return payload


def solve_rotational_symmetry_placement(
    root: cq.Shape,
    instance_handles: Sequence[str],
    *,
    additional_count: int = 1,
    axis_direction_xyz: Vector3 | None = None,
    axis_point_xyz_mm: Vector3 | None = None,
) -> RotationalSymmetryPlacement | FeatureConstructionRefusal:
    """Place ``additional_count`` new instances so rotational symmetry improves.

    The solver measures where the existing instances sit around the part's
    dominant rotation axis and subdivides the widest gap between them into equal
    steps, so one addition bisects that gap and ``n`` additions split it into
    ``n + 1`` parts.  The caller names which solids are the repeated instances;
    every axis hypothesis, measured angle, chosen angle, and the residual
    asymmetry that remains afterwards comes back as evidence.
    """

    if additional_count < 1:
        raise FeatureConstructionError(
            "Rotational-symmetry placement requires at least one new instance"
        )
    if not instance_handles:
        raise FeatureConstructionError(
            "Rotational-symmetry placement requires at least one existing instance"
        )
    by_handle = {
        handle: solid for handle, _, solid in _shape_records("solid", _solids(root))
    }
    missing = [handle for handle in instance_handles if handle not in by_handle]
    if missing:
        raise FeatureConstructionError(
            "Unknown repeated-instance solid handles: " + ", ".join(missing)
        )
    instances = [by_handle[handle] for handle in instance_handles]
    samples = [_instance_sample_points(solid) for solid in instances]
    directions = [_principal_direction(points) for points in samples]
    ranked = _rank_rotation_axes(
        root=root,
        instances=instances,
        samples=samples,
        directions=directions,
        declared_direction=axis_direction_xyz,
        declared_point=axis_point_xyz_mm,
    )
    if not ranked:
        return FeatureConstructionRefusal(
            code="rotation_axis_not_grounded",
            message="No rotation axis is supported by the source geometry",
            measurements={
                "instance_handles": list(instance_handles),
                "instance_count": len(instances),
                "minimum_pair_cross_norm": _ROTATION_PAIR_MIN_CROSS_NORM,
            },
        )
    measured = _instance_angles(
        handles=tuple(instance_handles),
        instances=instances,
        samples=samples,
        directions=directions,
        axis=ranked[0],
    )
    if isinstance(measured, FeatureConstructionRefusal):
        return measured
    angles, period, reason = measured
    return _subdivide_largest_gap(
        axis=ranked[0],
        ranked=ranked,
        angles=angles,
        period=period,
        period_reason=reason,
        additional_count=additional_count,
    )


def _subdivide_largest_gap(
    *,
    axis: RotationAxisCandidate,
    ranked: tuple[RotationAxisCandidate, ...],
    angles: tuple[InstanceAngle, ...],
    period: float,
    period_reason: str,
    additional_count: int,
) -> RotationalSymmetryPlacement:
    """Split the widest existing angular gap into equal steps."""

    ordered = _distinct_angles(
        sorted(angles, key=lambda item: (item.angle_deg, item.handle)), period
    )
    if len(ordered) == 1:
        gap, donor = period, ordered[0]
    else:
        gaps = [
            (
                (ordered[(index + 1) % len(ordered)].angle_deg - item.angle_deg)
                % period,
                -index,
            )
            for index, item in enumerate(ordered)
        ]
        gap, negated = max(gaps)
        donor = ordered[-negated]
    step = gap / (additional_count + 1)
    placed = tuple(
        (donor.angle_deg + step * (offset + 1)) % period
        for offset in range(additional_count)
    )
    combined = [item.angle_deg for item in ordered] + list(placed)
    return RotationalSymmetryPlacement(
        axis=axis,
        ranked_axes=ranked,
        instances=angles,
        period_deg=period,
        period_reason=period_reason,
        largest_gap_deg=gap,
        gap_start_angle_deg=donor.angle_deg,
        donor_handle=donor.handle,
        placed_angles_deg=placed,
        donor_rotation_angles_deg=tuple(
            _signed_period_offset(angle - donor.angle_deg, period) for angle in placed
        ),
        ideal_spacing_deg=period / len(combined),
        residual_asymmetry_deg=_angular_asymmetry(combined, period),
        source_asymmetry_deg=_angular_asymmetry(
            [item.angle_deg for item in ordered], period
        ),
    )


def _distinct_angles(
    ordered: list[InstanceAngle],
    period: float,
) -> list[InstanceAngle]:
    """Collapse instances sharing one angular slot into a single occupant.

    A stack or a mirrored pair occupies one direction, not two, so counting both
    would invent a zero-width gap and distort the ideal spacing.
    """

    tolerance = _COINCIDENT_ANGLE_TOLERANCE_DEG
    distinct: list[InstanceAngle] = []
    for item in ordered:
        if distinct and abs(item.angle_deg - distinct[-1].angle_deg) < tolerance:
            continue
        distinct.append(item)
    wrapped = distinct[0].angle_deg + period - distinct[-1].angle_deg
    return distinct[:-1] if len(distinct) > 1 and wrapped < tolerance else distinct


def _angular_asymmetry(angles: list[float], period: float) -> float:
    """Return the largest deviation from perfectly equal spacing, in degrees."""

    if len(angles) < 2:
        return 0.0
    ordered = sorted(angles)
    ideal = period / len(ordered)
    gaps = [
        (ordered[(index + 1) % len(ordered)] - value) % period
        for index, value in enumerate(ordered)
    ]
    return max(abs(gap - ideal) for gap in gaps)


def _signed_period_offset(delta: float, period: float) -> float:
    """Fold ``delta`` into the shortest signed rotation within one period."""

    folded = delta % period
    return folded - period if folded > period / 2.0 else folded


def _instance_angles(
    *,
    handles: tuple[str, ...],
    instances: list[cq.Shape],
    samples: list[tuple[Vector3, ...]],
    directions: list[Vector3],
    axis: RotationAxisCandidate,
) -> tuple[tuple[InstanceAngle, ...], float, str] | FeatureConstructionRefusal:
    """Measure each instance angle about ``axis`` and the family angular period."""

    basis_x, basis_y = _axis_plane_basis(axis.direction_xyz)
    rows: list[tuple[str, float, Vector3, float, float, float]] = []
    for handle, solid, points, direction in zip(
        handles, instances, samples, directions, strict=True
    ):
        radius = max(
            _axis_radius(point, axis.direction_xyz, axis.point_xyz_mm)
            for point in points
        )
        offset_vector = _axis_offset(
            _vector(solid.Center()), axis.direction_xyz, axis.point_xyz_mm
        )
        offset = math.sqrt(_dot(offset_vector, offset_vector))
        in_plane = _project_axis_plane(direction, axis.direction_xyz)
        if in_plane is None and offset > _ROTATION_MIN_RADIUS_MM:
            in_plane = _unit(offset_vector)
        if in_plane is None or radius <= _ROTATION_MIN_RADIUS_MM:
            return FeatureConstructionRefusal(
                code="instance_angle_not_measurable",
                message=(
                    "A repeated instance has no measurable angular position about "
                    "the resolved rotation axis"
                ),
                measurements={
                    "instance_handle": handle,
                    "radial_extent_mm": radius,
                    "centroid_offset_mm": offset,
                    "rotation_axis_direction_xyz": list(axis.direction_xyz),
                    "rotation_axis_point_xyz_mm": list(axis.point_xyz_mm),
                    "minimum_radius_mm": _ROTATION_MIN_RADIUS_MM,
                },
            )
        if offset > _ROTATION_MIN_RADIUS_MM and _dot(in_plane, offset_vector) < 0.0:
            in_plane = _scale(in_plane, -1.0)
        angle = math.degrees(
            math.atan2(_dot(in_plane, basis_y), _dot(in_plane, basis_x))
        )
        rows.append((handle, angle, in_plane, radius, offset, offset / radius))

    if any(row[5] < _ON_AXIS_CENTROID_FRACTION for row in rows):
        period = 180.0
        reason = (
            "at least one instance centroid sits on the rotation axis, so its "
            "outward side is unresolvable and angles are defined modulo 180 deg"
        )
    else:
        period = 360.0
        reason = "every instance centroid is off-axis, so angles resolve modulo 360 deg"
    angles = tuple(
        InstanceAngle(
            handle=handle,
            angle_deg=angle % period,
            in_plane_direction_xyz=direction,
            radial_extent_mm=radius,
            centroid_offset_mm=offset,
            centroid_offset_fraction=fraction,
            half_turn_self_overlap_fraction=_half_turn_self_overlap(solid, axis),
        )
        for (handle, angle, direction, radius, offset, fraction), solid in zip(
            rows, instances, strict=True
        )
    )
    return angles, period, reason


def _half_turn_self_overlap(solid: cq.Shape, axis: RotationAxisCandidate) -> float:
    """Report how much of a solid a half turn about ``axis`` maps onto itself."""

    volume = float(solid.Volume())
    if volume <= 0.0:
        return 0.0
    try:
        rotated = solid.rotate(
            axis.point_xyz_mm, _add(axis.point_xyz_mm, axis.direction_xyz), 180.0
        )
        return float(solid.intersect(rotated).Volume()) / volume
    except Exception:  # noqa: BLE001 - corroborating evidence only
        return 0.0


def _rank_rotation_axes(
    *,
    root: cq.Shape,
    instances: list[cq.Shape],
    samples: list[tuple[Vector3, ...]],
    directions: list[Vector3],
    declared_direction: Vector3 | None,
    declared_point: Vector3 | None,
) -> tuple[RotationAxisCandidate, ...]:
    """Score every axis hypothesis against the instances' own arrangement.

    A rotationally repeated family reaches the same radius and sits at the same
    axial height around its true axis, so the spread of those two measurements
    ranks the hypotheses; turned-surface support only breaks the remaining ties.
    """

    surface_axes = _surface_axis_records(root)
    proposals: list[tuple[Vector3, str]] = []
    if declared_direction is not None:
        proposals.append((_unit(declared_direction), "declared"))
    for left in range(len(directions)):
        for right in range(left + 1, len(directions)):
            product = _cross(directions[left], directions[right])
            if math.sqrt(_dot(product, product)) >= _ROTATION_PAIR_MIN_CROSS_NORM:
                proposals.append((_unit(product), "instance_pair_normal"))
    proposals.extend((direction, "surface_axis") for _, direction, _ in surface_axes)
    proposals.extend((axis, "global_axis") for axis in _GLOBAL_AXES)
    origin_by_direction: dict[Vector3, str] = {}
    for direction, origin in proposals:
        origin_by_direction.setdefault(_canonical_direction(direction), origin)
    if declared_direction is not None:
        declared_key = _canonical_direction(declared_direction)
        origin_by_direction = {declared_key: "declared"}

    rows: list[tuple[Vector3, Vector3, str, float, float, float]] = []
    for direction, origin in origin_by_direction.items():
        if origin == "declared" and declared_point is not None:
            point, support = declared_point, 0.0
        else:
            resolved = _axis_point_for_direction(direction, surface_axes)
            point = resolved[0] if resolved else _vector(root.Center())
            support = resolved[1] if resolved else 0.0
        radial = [
            max(_axis_radius(sample, direction, point) for sample in points)
            for points in samples
        ]
        axial = [_dot(_vector(solid.Center()), direction) for solid in instances]
        scale = max(radial) or 1.0
        rows.append(
            (
                direction,
                point,
                origin,
                support,
                (max(radial) - min(radial)) / scale,
                min(1.0, (max(axial) - min(axial)) / scale),
            )
        )
    best_support = max((row[3] for row in rows), default=0.0)
    candidates = [
        RotationAxisCandidate(
            direction_xyz=direction,
            point_xyz_mm=point,
            origin=origin,
            support_area_mm2=support,
            radial_extent_spread=radial_spread,
            axial_center_spread=axial_spread,
            score=(
                0.5 * (1.0 - radial_spread)
                + 0.3 * (1.0 - axial_spread)
                + 0.2 * (support / best_support if best_support else 0.0)
            ),
        )
        for direction, point, origin, support, radial_spread, axial_spread in rows
    ]
    candidates.sort(
        key=lambda candidate: (
            -candidate.score,
            _AXIS_ORIGIN_PRIORITY.get(candidate.origin, 9),
            candidate.direction_xyz,
        )
    )
    return tuple(candidates)


def _axis_point_for_direction(
    direction: Vector3,
    surface_axes: tuple[tuple[float, Vector3, Vector3], ...],
) -> tuple[Vector3, float] | None:
    """Return the best-supported turned-surface axis line parallel to ``direction``."""

    grouped: dict[tuple[float, float, float], tuple[Vector3, float]] = {}
    for area, axis_direction, point in surface_axes:
        if abs(_dot(axis_direction, direction)) < _ROTATION_AXIS_PARALLEL_COSINE:
            continue
        foot = _add(point, _scale(direction, -_dot(point, direction)))
        key = (round(foot[0], 3), round(foot[1], 3), round(foot[2], 3))
        previous = grouped.get(key)
        grouped[key] = (foot, (previous[1] if previous else 0.0) + area)
    if not grouped:
        return None
    return max(grouped.values(), key=lambda entry: (entry[1], entry[0]))


def _surface_axis_records(
    root: cq.Shape,
) -> tuple[tuple[float, Vector3, Vector3], ...]:
    """Return (area, unit direction, point) for every turned face in ``root``."""

    records: list[tuple[float, Vector3, Vector3]] = []
    for face in root.Faces():
        kind = face.geomType()
        if kind not in {"CYLINDER", "CONE"}:
            continue
        surface = BRepAdaptor_Surface(face.wrapped)
        axis = (
            surface.Cylinder().Axis() if kind == "CYLINDER" else surface.Cone().Axis()
        )
        records.append(
            (
                float(face.Area()),
                _unit(_gp_xyz(axis.Direction())),
                _gp_xyz(axis.Location()),
            )
        )
    return tuple(records)


def _gp_xyz(value: object) -> Vector3:
    """Read an OCP direction or point as a plain coordinate triple."""

    return (
        float(getattr(value, "X")()),
        float(getattr(value, "Y")()),
        float(getattr(value, "Z")()),
    )


def _instance_sample_points(solid: cq.Shape) -> tuple[Vector3, ...]:
    """Sample one instance densely enough to fix its dominant direction."""

    points = [
        _vector(edge.positionAt(index / _ROTATION_SAMPLES_PER_EDGE))
        for edge in solid.Edges()
        for index in range(_ROTATION_SAMPLES_PER_EDGE + 1)
    ]
    if len(points) < 3:
        points.extend(_vector(vertex.Center()) for vertex in solid.Vertices())
    if len(points) < 3:
        raise FeatureConstructionError(
            "A repeated instance has too little geometry to orient"
        )
    return tuple(points)


def _principal_direction(points: tuple[Vector3, ...]) -> Vector3:
    """Return the dominant direction of a point cloud by power iteration.

    The answer is a line, not a ray: a covariance matrix is invariant under
    reflection, so the caller orients the sign from an independent measurement.
    """

    count = len(points)
    center = [sum(point[axis] for point in points) / count for axis in range(3)]
    covariance = [[0.0] * 3 for _ in range(3)]
    for point in points:
        delta = [point[axis] - center[axis] for axis in range(3)]
        for row in range(3):
            for column in range(3):
                covariance[row][column] += delta[row] * delta[column]
    vector: Vector3 = (0.7071, 0.5, 0.5)
    for _ in range(256):
        product: Vector3 = tuple(  # ty: ignore[invalid-assignment]
            sum(covariance[row][axis] * vector[axis] for axis in range(3))
            for row in range(3)
        )
        length = math.sqrt(_dot(product, product))
        if length <= 1e-12:
            break
        vector = _scale(product, 1.0 / length)
    return _canonical_direction(vector)


def _canonical_direction(direction: Vector3) -> Vector3:
    """Fix the sign of a direction so parallel hypotheses compare equal."""

    rounded = [round(value, 6) for value in _unit(direction)]
    sign = 1.0
    for value in rounded:
        if abs(value) > 1e-9:
            sign = 1.0 if value > 0.0 else -1.0
            break
    return (rounded[0] * sign, rounded[1] * sign, rounded[2] * sign)


def _axis_plane_basis(direction: Vector3) -> tuple[Vector3, Vector3]:
    """Return a deterministic orthonormal basis of the plane normal to an axis."""

    seed = _GLOBAL_AXES[min(range(3), key=lambda index: (abs(direction[index]), index))]
    basis_x = _unit(_add(seed, _scale(direction, -_dot(seed, direction))))
    return basis_x, _unit(_cross(direction, basis_x))


def _axis_offset(point: Vector3, direction: Vector3, origin: Vector3) -> Vector3:
    """Return the part of ``point - origin`` perpendicular to ``direction``."""

    delta = (point[0] - origin[0], point[1] - origin[1], point[2] - origin[2])
    return _add(delta, _scale(direction, -_dot(delta, direction)))


def _axis_radius(point: Vector3, direction: Vector3, origin: Vector3) -> float:
    """Return the perpendicular distance from ``point`` to an axis."""

    offset = _axis_offset(point, direction, origin)
    return math.sqrt(_dot(offset, offset))


def _project_axis_plane(direction: Vector3, axis: Vector3) -> Vector3 | None:
    """Project ``direction`` into the plane normal to ``axis``, or report none."""

    projected = _add(direction, _scale(axis, -_dot(direction, axis)))
    if math.sqrt(_dot(projected, projected)) <= 1e-6:
        return None
    return _unit(projected)


# ---------------------------------------------------------------------------
# Named-face disambiguation: which host face does "the back of the model" mean
# ---------------------------------------------------------------------------

_FACE_TERM_WEIGHTS = {
    "direction": 0.50,
    "extremity": 0.20,
    "area": 0.20,
    "exterior": 0.10,
}
_SECONDARY_TERM_WEIGHT = 0.35
_EXTERIOR_RAY_SAMPLES = 12
_EXTERIOR_PROBE_TOLERANCE_MM = 1e-6
_FACE_TERM_AXES: dict[str, tuple[str, float]] = {
    "front": ("front", 1.0),
    "forward": ("front", 1.0),
    "nose": ("front", 1.0),
    "back": ("front", -1.0),
    "rear": ("front", -1.0),
    "behind": ("front", -1.0),
    "tail": ("front", -1.0),
    "backside": ("front", -1.0),
    "top": ("up", 1.0),
    "upper": ("up", 1.0),
    "above": ("up", 1.0),
    "bottom": ("up", -1.0),
    "lower": ("up", -1.0),
    "under": ("up", -1.0),
    "underside": ("up", -1.0),
    "beneath": ("up", -1.0),
    "left": ("right", -1.0),
    "right": ("right", 1.0),
    "side": ("right", 0.0),
    "lateral": ("right", 0.0),
}


@dataclass(frozen=True)
class ObjectFrame:
    """The object-relative axes a request means by front, up, and right."""

    front_xyz: Vector3
    up_xyz: Vector3
    right_xyz: Vector3
    source: Literal["declared", "bounding_extent"]


@dataclass(frozen=True)
class NamedFaceScore:
    """One candidate host face scored against a requested face word."""

    handle: str
    area_mm2: float
    center_xyz_mm: Vector3
    outward_normal_xyz: Vector3
    direction_alignment: float
    extremity: float
    area_fraction: float
    exterior: bool
    score: float


@dataclass(frozen=True)
class NamedFaceRanking:
    """The ranked answer to one named-face question, with its reasoning."""

    term: str
    primary_word: str
    secondary_words: tuple[str, ...]
    term_direction_xyz: Vector3
    absolute_axis: bool
    frame: ObjectFrame
    ranked: tuple[NamedFaceScore, ...]
    winning_margin: float
    rationale: str

    @property
    def winner(self) -> NamedFaceScore:
        """Return the highest-scoring candidate face."""

        return self.ranked[0]

    def as_json(self) -> dict[str, JsonValue]:
        """Serialize the full ranking so a wrong pick stays auditable."""

        payload = _measurement_evidence(self)
        payload["component_weights"] = dict(_FACE_TERM_WEIGHTS)
        payload["selected_face_handle"] = self.winner.handle
        return payload


def derive_object_frame(
    root: cq.Shape,
    *,
    front_xyz: Vector3 | None = None,
    up_xyz: Vector3 | None = None,
) -> ObjectFrame:
    """Return the object frame a face word is measured against.

    A declared front and up are used as given.  Otherwise the longest bounding
    extent becomes fore-aft and the next longest becomes up, the weakest
    assumption that still lets "back" mean more than "the largest face".
    """

    if front_xyz is not None and up_xyz is not None:
        front = _unit(front_xyz)
        up = _unit(_add(up_xyz, _scale(front, -_dot(up_xyz, front))))
        return ObjectFrame(front, up, _unit(_cross(front, up)), "declared")
    box = root.BoundingBox()
    ordered = sorted(
        ((box.xlen, 0), (box.ylen, 1), (box.zlen, 2)),
        key=lambda entry: (-entry[0], entry[1]),
    )
    front = _GLOBAL_AXES[ordered[0][1]] if front_xyz is None else _unit(front_xyz)
    up_seed = _GLOBAL_AXES[ordered[1][1]] if up_xyz is None else _unit(up_xyz)
    up = _unit(_add(up_seed, _scale(front, -_dot(up_seed, front))))
    return ObjectFrame(front, up, _unit(_cross(front, up)), "bounding_extent")


def rank_named_faces(
    root: cq.Shape,
    term: str,
    *,
    frame: ObjectFrame | None = None,
    candidate_handles: Sequence[str] | None = None,
) -> NamedFaceRanking | FeatureConstructionRefusal:
    """Rank host faces against an object-relative face word such as "back".

    Each candidate is scored on four measured components: how far its outward
    normal points the way the word does, how far along that direction it sits,
    its area against the largest candidate, and whether its outward side opens to
    the outside.  The full ranking is returned instead of one pick, so a wrong
    choice can be read against its runner-up.
    """

    parsed = _parse_face_term(term)
    if parsed is None:
        return FeatureConstructionRefusal(
            code="face_term_not_recognized",
            message="The requested face term names no object-relative direction",
            measurements={
                "requested_face_term": term,
                "recognized_face_words": sorted(_FACE_TERM_AXES),
            },
        )
    primary, secondary = parsed
    resolved_frame = frame or derive_object_frame(root)
    direction, absolute = _face_term_direction(primary, secondary, resolved_frame)
    faces = _shape_records("face", list(root.Faces()))
    if candidate_handles is not None:
        wanted = set(candidate_handles)
        faces = [record for record in faces if record[0] in wanted]
    solids = _solids(root)
    box = root.BoundingBox()
    diagonal = math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2)
    measured: list[tuple[str, float, Vector3, Vector3, float, bool]] = []
    for handle, _, raw in faces:
        face = cast(cq.Face, raw)
        witness = interior_face_witnesses(face)[0]
        normal = _unit(_vector(face.normalAt(cq.Vector(*witness))))
        outward = _outward_normal(solids, witness, normal, diagonal)
        center = _vector(face.Center())
        alignment = _dot(outward, direction)
        measured.append(
            (
                handle,
                float(face.Area()),
                center,
                outward,
                abs(alignment) if absolute else alignment,
                _is_exterior_face(solids, witness, outward, diagonal),
            )
        )
    if not measured:
        return FeatureConstructionRefusal(
            code="no_candidate_faces_for_face_term",
            message="No candidate host face was available for the requested term",
            measurements={
                "requested_face_term": term,
                "candidate_handle_count": (
                    0 if candidate_handles is None else len(candidate_handles)
                ),
            },
        )
    projections = [_dot(row[2], direction) for row in measured]
    lowest = min(projections)
    span = max(projections) - lowest
    largest_area = max(row[1] for row in measured)
    scored: list[NamedFaceScore] = []
    for row, projection in zip(measured, projections, strict=True):
        extremity = (projection - lowest) / span if span > 0.0 else 1.0
        area_fraction = row[1] / largest_area if largest_area else 0.0
        scored.append(
            NamedFaceScore(
                handle=row[0],
                area_mm2=row[1],
                center_xyz_mm=row[2],
                outward_normal_xyz=row[3],
                direction_alignment=row[4],
                extremity=extremity,
                area_fraction=area_fraction,
                exterior=row[5],
                score=(
                    _FACE_TERM_WEIGHTS["direction"] * max(0.0, row[4])
                    + _FACE_TERM_WEIGHTS["extremity"] * extremity
                    + _FACE_TERM_WEIGHTS["area"] * area_fraction
                    + _FACE_TERM_WEIGHTS["exterior"] * (1.0 if row[5] else 0.0)
                ),
            )
        )
    ranked = sorted(scored, key=lambda candidate: (-candidate.score, candidate.handle))
    return NamedFaceRanking(
        term=term,
        primary_word=primary,
        secondary_words=secondary,
        term_direction_xyz=direction,
        absolute_axis=absolute,
        frame=resolved_frame,
        ranked=tuple(ranked),
        winning_margin=(
            ranked[0].score - ranked[1].score if len(ranked) > 1 else ranked[0].score
        ),
        rationale=_named_face_rationale(ranked),
    )


def _named_face_rationale(ranked: list[NamedFaceScore]) -> str:
    """State which component separated the winner from the runner-up."""

    winner = ranked[0]
    if len(ranked) < 2:
        return (
            f"{winner.handle} was the only candidate face "
            f"(alignment {winner.direction_alignment:.3f})."
        )
    runner = ranked[1]
    weights = _FACE_TERM_WEIGHTS
    deltas = {
        "direction": weights["direction"]
        * (max(0.0, winner.direction_alignment) - max(0.0, runner.direction_alignment)),
        "extremity": weights["extremity"] * (winner.extremity - runner.extremity),
        "area": weights["area"] * (winner.area_fraction - runner.area_fraction),
        "exterior": weights["exterior"] * (int(winner.exterior) - int(runner.exterior)),
    }
    decisive = max(deltas, key=lambda name: deltas[name])
    return (
        f"{winner.handle} beat {runner.handle} by {winner.score - runner.score:.4f}; "
        f"the decisive component was {decisive} ({deltas[decisive]:+.4f}). Normal "
        f"alignment {winner.direction_alignment:.3f} against "
        f"{runner.direction_alignment:.3f}; area {winner.area_mm2:.3f} mm2 against "
        f"{runner.area_mm2:.3f} mm2."
    )


def _parse_face_term(term: str) -> tuple[str, tuple[str, ...]] | None:
    """Split a face phrase into its primary word and its qualifying words."""

    words = [word for word in re.split(r"[^a-z]+", term.lower()) if word]
    recognized = [word for word in words if word in _FACE_TERM_AXES]
    if not recognized:
        return None
    return recognized[-1], tuple(recognized[:-1])


def _face_term_direction(
    primary: str,
    secondary: tuple[str, ...],
    frame: ObjectFrame,
) -> tuple[Vector3, bool]:
    """Turn a parsed face phrase into one direction in the object frame."""

    axes = {
        "front": frame.front_xyz,
        "up": frame.up_xyz,
        "right": frame.right_xyz,
    }
    axis_name, sign = _FACE_TERM_AXES[primary]
    if sign == 0.0:
        return axes[axis_name], True
    direction = _scale(axes[axis_name], sign)
    for word in secondary:
        other_axis, other_sign = _FACE_TERM_AXES[word]
        if other_sign == 0.0 or other_axis == axis_name:
            continue
        direction = _add(
            direction,
            _scale(axes[other_axis], other_sign * _SECONDARY_TERM_WEIGHT),
        )
    return _unit(direction), False


def _outward_normal(
    solids: list[cq.Shape],
    witness: Vector3,
    normal: Vector3,
    diagonal: float,
) -> Vector3:
    """Orient a face normal away from the material it bounds."""

    step = max(_GEOMETRY_TOLERANCE_MM * 10.0, diagonal * 1e-4)
    probe = _add(witness, _scale(normal, step))
    if _point_inside(solids, probe):
        return _scale(normal, -1.0)
    return normal


def _is_exterior_face(
    solids: list[cq.Shape],
    witness: Vector3,
    outward: Vector3,
    diagonal: float,
) -> bool:
    """Report whether the outward side of a face opens onto the outside.

    The ray walks outward and the face counts as interior when it re-enters
    material, which separates a bore wall from the outer skin.  A deeply concave
    skin can shadow itself, so this carries the smallest weight in the ranking.
    """

    step = max(_GEOMETRY_TOLERANCE_MM * 10.0, diagonal * 1e-4)
    for index in range(1, _EXTERIOR_RAY_SAMPLES + 1):
        distance = step + (diagonal - step) * index / _EXTERIOR_RAY_SAMPLES
        if _point_inside(solids, _add(witness, _scale(outward, distance))):
            return False
    return True


def _point_inside(solids: list[cq.Shape], point: Vector3) -> bool:
    """Return whether a world point lies inside any solid of the part."""

    probe = cq.Vector(*point)
    for solid in solids:
        if cast(cq.Solid, solid).isInside(probe, _EXTERIOR_PROBE_TOLERANCE_MM):
            return True
    return False


# ---------------------------------------------------------------------------
# Additive requests must not take material off the original body
# ---------------------------------------------------------------------------

_ADDITIVE_VERBS = frozenset(
    "add adds append attach attaches build create creates design fasten "
    "fit include insert install installs introduce join mount mounts "
    "place put".split()
)
_ADDED_PART_NOUNS = frozenset(
    "arm attachment bar beam blade bolt boss bracket buckle cap catch "
    "clamp clip column component connector cover dowel extension eyelet "
    "fin flange grip guard handle hinge hook housing knob latch leg lid "
    "lock loop lug mechanism nut part peg pin plate post protrusion rib "
    "ring rod screw shaft spacer stand stopper stud support tab washer".split()
)
_MATERIAL_CHANGING_CUES = frozenset(
    "adjust aperture bore bores carve cavities cavity chamfer chamfers "
    "change channel channels chamfered counterbore countersink cut cuts "
    "cutout "
    "cutouts deepen delete deleted deletes drill engraving enlarge extend "
    "fillet filleted fillets flatten groove grooves hole holes hollow "
    "hollowed level mirror modify "
    "move notch notches offset opening openings perforation perforations "
    "pocket pockets radii radius recess recesses reduce remove removes "
    "removed replace rescale resize round rounded rounding rounds scale "
    "shell shelled shorten shrink slot slots "
    "smooth smoothen split stretch subtract symmetric symmetrical symmetry "
    "taper thicken thin thread threads translate trim trimmed vent vents "
    "widen".split()
)
_ADDITIVE_REMOVAL_TOLERANCE_FRACTION = 1e-3
_ADDITIVE_REMOVAL_TOLERANCE_MM3 = 1e-6


@dataclass(frozen=True)
class AdditiveRequestClassification:
    """Whether a request only adds material, and the words that decided it."""

    verdict: Literal["adds_material", "not_determined"]
    matched_verbs: tuple[str, ...]
    matched_part_nouns: tuple[str, ...]
    blocking_cues: tuple[str, ...]

    @property
    def adds_material(self) -> bool:
        """Return whether the additive invariant may be enforced at all."""

        return self.verdict == "adds_material"

    def as_json(self) -> dict[str, JsonValue]:
        """Serialize the verdict beside every word that produced it."""

        return _measurement_evidence(self)


def classify_additive_request(instruction: str) -> AdditiveRequestClassification:
    """Decide whether a request only adds a part to an unchanged original body.

    The verdict is ``adds_material`` exactly when the text names an adding verb
    and a solid part to add, and names nothing that would take material out of
    the original body: a void such as a hole, slot, or bore, or an edit such as
    remove, trim, reduce, or level.  Everything else is ``not_determined`` on
    purpose, because an unclear request must not switch on a constraint that can
    refuse an otherwise usable candidate.  Matching is whole-word and
    case-insensitive over three request-independent vocabularies.
    """

    words = {word for word in re.split(r"[^a-z]+", instruction.lower()) if word}
    blocking = tuple(sorted(words & _MATERIAL_CHANGING_CUES))
    verbs = tuple(sorted(words & _ADDITIVE_VERBS))
    nouns = tuple(sorted(words & _ADDED_PART_NOUNS))
    determined = bool(verbs) and bool(nouns) and not blocking
    return AdditiveRequestClassification(
        verdict="adds_material" if determined else "not_determined",
        matched_verbs=verbs,
        matched_part_nouns=nouns,
        blocking_cues=blocking,
    )


@dataclass(frozen=True)
class SourceMaterialRemoval:
    """How much of the original body a candidate no longer occupies."""

    measured: bool
    source_volume_mm3: float
    removed_volume_mm3: float
    removed_fraction: float
    tolerance_mm3: float
    largest_loss_solid_index: int
    largest_loss_volume_mm3: float

    @property
    def violates(self) -> bool:
        """Return whether measured removal exceeds the scale-relative tolerance."""

        return self.measured and self.removed_volume_mm3 > self.tolerance_mm3

    def as_json(self) -> dict[str, JsonValue]:
        """Serialize the measured loss beside the threshold it is judged against."""

        return _measurement_evidence(self)


def measure_removed_source_material(
    source: cq.Shape,
    candidate: cq.Shape,
) -> SourceMaterialRemoval:
    """Measure the source material the candidate geometry no longer contains.

    The whole source is subtracted first because that is one boolean at any
    assembly size; the per-solid breakdown only runs once a real loss exists.
    """

    solids = _solids(source)
    volume = sum(float(solid.Volume()) for solid in solids)
    tolerance = max(
        _ADDITIVE_REMOVAL_TOLERANCE_MM3,
        volume * _ADDITIVE_REMOVAL_TOLERANCE_FRACTION,
    )
    try:
        removed = float(source.cut(candidate).Volume())
    except Exception:  # noqa: BLE001 - an unmeasurable invariant must not refuse
        return SourceMaterialRemoval(False, volume, 0.0, 0.0, tolerance, -1, 0.0)
    fraction = removed / volume if volume > 0.0 else 0.0
    if removed <= tolerance:
        return SourceMaterialRemoval(
            True, volume, removed, fraction, tolerance, -1, 0.0
        )
    losses: list[tuple[float, int]] = []
    for index, solid in enumerate(solids):
        try:
            losses.append((float(solid.cut(candidate).Volume()), index))
        except Exception:  # noqa: BLE001 - keep the total even if one body fails
            continue
    worst_volume, worst_index = max(losses, default=(0.0, -1))
    return SourceMaterialRemoval(
        True, volume, removed, fraction, tolerance, worst_index, worst_volume
    )
