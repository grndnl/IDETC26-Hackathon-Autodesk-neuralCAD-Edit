"""Deep semantic CAD operations backed by relation-aware kernel logic."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cone  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cylinder  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Sphere  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Torus  # ty: ignore[unresolved-import]
from pydantic import Field, JsonValue, ValidationError, model_validator

from .finish_reconstruction import (
    FinishReconstructionError,
    build_reference_rail_restoration,
)
from .finish_anchor_completion import complete_exterior_cylindrical_finish_seeds
from .models import EditStep, StrictModel, Vector3
from .observer import _shape_records


class SemanticOperationError(ValueError):
    """A semantic operation could not produce a controlled valid edit."""


class AttachedRing(StrictModel):
    """A ring whose placement is resolved from a selected host face."""

    kind: Literal["ring"]
    outer_diameter_mm: float = Field(gt=0.0)
    inner_diameter_mm: float = Field(gt=0.0)
    thickness_mm: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_wall(self) -> AttachedRing:
        if self.inner_diameter_mm >= self.outer_diameter_mm:
            raise ValueError("Ring inner diameter must be smaller than outer diameter")
        return self


class AttachedPlacement(StrictModel):
    """Face-relative attachment relationship for a constructed feature."""

    anchor: Literal["face_center", "explicit_point"]
    anchor_xyz_mm: Vector3 | None = None
    axis: (
        Literal[
            "face_u",
            "face_v",
            "global_x",
            "global_y",
            "global_z",
        ]
        | None
    ) = None
    axis_xyz: Vector3 | None = None
    side: Literal["outward", "inward"] = "outward"
    contact: Literal["embedded"]
    embed_depth_mm: float = Field(gt=0.0)
    offset_uv_mm: tuple[float, float] = (0.0, 0.0)

    @model_validator(mode="after")
    def validate_relations(self) -> AttachedPlacement:
        if self.anchor == "explicit_point" and self.anchor_xyz_mm is None:
            raise ValueError("explicit_point attachment requires anchor_xyz_mm")
        if self.anchor == "face_center" and self.anchor_xyz_mm is not None:
            raise ValueError("anchor_xyz_mm is only valid for explicit_point")
        if (self.axis is None) == (self.axis_xyz is None):
            raise ValueError("Specify exactly one of axis or axis_xyz")
        return self


class ConstructAndAttachSpec(StrictModel):
    """Small planner interface for constructing and joining one feature."""

    feature: AttachedRing
    placement: AttachedPlacement

    @model_validator(mode="after")
    def validate_embedding(self) -> ConstructAndAttachSpec:
        wall = (self.feature.outer_diameter_mm - self.feature.inner_diameter_mm) / 2.0
        if self.placement.embed_depth_mm >= wall:
            raise ValueError(
                "embed_depth_mm must be smaller than the ring wall thickness so "
                "the host cannot close the ring opening"
            )
        return self


class ReferenceRailRelation(StrictModel):
    """Compiled relation selecting which finish boundary rail must survive."""

    target_face_handle: str = Field(min_length=1)
    reference_support_handle: str = Field(min_length=1)
    overlap_mm: float = Field(default=0.5, gt=0.0)


class RemoveEdgeFinishSpec(StrictModel):
    """Safe face-group contract for inverse fillet and chamfer operations."""

    finish_kind: Literal["fillet", "chamfer", "mixed"]
    group_policy: Literal["exact", "same_radius_chain"] = "exact"
    radius_tolerance_mm: float = Field(default=0.05, gt=0.0)
    opposite_support_policy: Literal["require_relation", "chord"] = "require_relation"
    reference_rail_relations: tuple[ReferenceRailRelation, ...] = ()
    source_completion_mode: Literal["none", "exterior_cylindrical_finish_anchors"] = (
        "none"
    )

    @model_validator(mode="after")
    def validate_group_policy(self) -> RemoveEdgeFinishSpec:
        if self.finish_kind != "fillet" and self.group_policy != "exact":
            raise ValueError(
                "Chamfer or mixed-finish removal requires an exact selected face "
                "group; planar support faces cannot be expanded safely by radius"
            )
        relation_targets = [
            relation.target_face_handle for relation in self.reference_rail_relations
        ]
        if len(relation_targets) != len(set(relation_targets)):
            raise ValueError(
                "Each target finish face may declare at most one reference rail"
            )
        if self.opposite_support_policy == "chord" and self.reference_rail_relations:
            raise ValueError(
                "reference_rail_relations cannot be combined with chord policy"
            )
        return self


class FinishTargetRegion(StrictModel):
    """Axis-aligned region in which a copied finish may remove material."""

    min_xyz_mm: Vector3
    max_xyz_mm: Vector3

    @model_validator(mode="after")
    def validate_extents(self) -> FinishTargetRegion:
        if any(
            maximum <= minimum
            for minimum, maximum in zip(
                self.min_xyz_mm,
                self.max_xyz_mm,
                strict=True,
            )
        ):
            raise ValueError(
                "target_region max coordinates must exceed min coordinates"
            )
        return self


class CopyEdgeFinishSpec(StrictModel):
    """Copy subtractive finish geometry through an explicit symmetry relation."""

    plane: Literal["XY", "XZ", "YZ"]
    base_point_xyz_mm: Vector3
    reference_side: Literal["negative", "positive"]
    target_region: FinishTargetRegion

    @model_validator(mode="after")
    def validate_target_side(self) -> CopyEdgeFinishSpec:
        axis = {"YZ": 0, "XZ": 1, "XY": 2}[self.plane]
        plane_coordinate = self.base_point_xyz_mm[axis]
        target_min = self.target_region.min_xyz_mm[axis]
        target_max = self.target_region.max_xyz_mm[axis]
        if self.reference_side == "negative" and target_min < plane_coordinate - 1e-6:
            raise ValueError(
                "A negative reference side requires target_region on the positive side"
            )
        if self.reference_side == "positive" and target_max > plane_coordinate + 1e-6:
            raise ValueError(
                "A positive reference side requires target_region on the negative side"
            )
        return self


@dataclass(frozen=True)
class SemanticOperationExecution:
    """One validated semantic edit returned to the catalog executor."""

    candidate: cq.Shape
    applied_parameters: dict[str, JsonValue]
    applied_target_handles: tuple[str, ...]
    expected_solids: int


@dataclass(frozen=True)
class FinishFaceGroup:
    """Exact finish faces after conservative topology expansion."""

    seed_handles: tuple[str, ...]
    completion_added_handles: tuple[str, ...]
    handles: tuple[str, ...]
    faces: tuple[cq.Face, ...]
    owner_indices: tuple[int, ...]
    spec: RemoveEdgeFinishSpec


@dataclass(frozen=True)
class PlanarSupport:
    """A surviving support plane that defeaturing must not erase or move."""

    handle: str
    normal: Vector3
    offset: float


FinishTransitionKind = Literal[
    "corner_sharpen",
    "planar_bridge",
    "chain_member",
    "ambiguous",
]


@dataclass(frozen=True)
class FinishTransition:
    """Source-derived reconstruction policy for one selected finish face."""

    target_handle: str
    target_face: cq.Face
    owner_index: int
    kind: FinishTransitionKind
    support_handles: tuple[str, ...]
    reason: str
    separator_normal: Vector3 | None = None
    separator_offset: float | None = None
    bridge_delta: cq.Shape | None = None
    bridge_action: Literal["cut", "fuse"] | None = None
    reconstruction_relation: Literal["chord", "reference_rail_plane"] | None = None
    reference_support_handle: str | None = None
    preserved_opening_count: int = 0


def construct_and_attach(
    root: cq.Shape,
    step: EditStep,
) -> SemanticOperationExecution:
    """Construct a ring in a selected face frame and fuse it to its host."""

    if len(step.target_handles) != 1:
        raise SemanticOperationError(
            "construct_and_attach requires exactly one host face"
        )
    spec = _construct_spec(step)
    source_solids = _solids(root)
    face, owner_index = _face_and_owner(root, step.target_handles[0])
    if face.geomType() != "PLANE":
        raise SemanticOperationError(
            "construct_and_attach v1 requires a planar host face"
        )

    frame_anchor, normal, face_u, face_v = _planar_face_frame(face)
    if spec.placement.anchor == "explicit_point":
        assert spec.placement.anchor_xyz_mm is not None
        anchor = spec.placement.anchor_xyz_mm
        if float(face.distance(cq.Vertex.makeVertex(*anchor))) > 1e-4:
            raise SemanticOperationError(
                "Explicit ring anchor must lie inside the selected bounded face"
            )
    else:
        anchor = frame_anchor
    offset_u, offset_v = spec.placement.offset_uv_mm
    anchor = _add(
        anchor,
        _add(_scale(face_u, offset_u), _scale(face_v, offset_v)),
    )
    axis = _placement_axis(
        spec.placement.axis,
        spec.placement.axis_xyz,
        normal,
        face_u,
        face_v,
    )
    side_sign = 1.0 if spec.placement.side == "outward" else -1.0
    outer_radius = spec.feature.outer_diameter_mm / 2.0
    inner_radius = spec.feature.inner_diameter_mm / 2.0
    center = _add(
        anchor,
        _scale(
            normal,
            side_sign * (outer_radius - spec.placement.embed_depth_mm),
        ),
    )
    start = _add(center, _scale(axis, -spec.feature.thickness_mm / 2.0))
    outer = cq.Solid.makeCylinder(
        outer_radius,
        spec.feature.thickness_mm,
        cq.Vector(*start),
        cq.Vector(*axis),
    )
    inner = cq.Solid.makeCylinder(
        inner_radius,
        spec.feature.thickness_mm,
        cq.Vector(*start),
        cq.Vector(*axis),
    )
    ring = outer.cut(inner)
    if not ring.isValid() or len(ring.Solids()) != 1:
        raise SemanticOperationError("Ring construction produced invalid geometry")

    owner = source_solids[owner_index]
    overlap_by_solid = [
        float(solid.intersect(ring).Volume()) for solid in source_solids
    ]
    owner_overlap = overlap_by_solid[owner_index]
    if owner_overlap <= 1e-6:
        raise SemanticOperationError(
            "The face-relative ring does not overlap its selected host"
        )
    collateral = [
        overlap
        for index, overlap in enumerate(overlap_by_solid)
        if index != owner_index and overlap > 1e-6
    ]
    if collateral:
        raise SemanticOperationError(
            "The attached ring intersects a non-host source solid"
        )

    try:
        edited = owner.fuse(ring)
    except Exception as exc:  # noqa: BLE001 - kernel failure becomes trace evidence
        raise SemanticOperationError(f"Ring attachment kernel failure: {exc}") from exc
    edited_solids = _solids(edited)
    if not edited.isValid() or len(edited_solids) != 1:
        raise SemanticOperationError(
            "Ring attachment did not produce one valid connected host solid"
        )
    edited_host = edited_solids[0]
    volume_delta = float(edited_host.Volume()) - float(owner.Volume())
    if volume_delta <= 1e-6:
        raise SemanticOperationError("Ring attachment added no material")
    opening_obstruction = float(edited_host.intersect(inner).Volume())
    opening_preserved = opening_obstruction <= 1e-6
    if not opening_preserved:
        raise SemanticOperationError(
            "Ring attachment geometrically obstructed the declared opening"
        )

    rebuilt = list(source_solids)
    rebuilt[owner_index] = edited_host
    candidate = _pack(rebuilt)
    applied: dict[str, JsonValue] = {
        "feature": step.parameters["feature"],
        "placement": step.parameters["placement"],
        "resolved_anchor_xyz_mm": _rounded_vector(anchor),
        "resolved_feature_center_xyz_mm": _rounded_vector(center),
        "resolved_axis_xyz": _rounded_vector(axis),
        "resolved_face_normal_xyz": _rounded_vector(normal),
        "attachment_overlap_volume_mm3": round(owner_overlap, 6),
        "operation_volume_delta_mm3": round(volume_delta, 6),
        "connected_host_solid": True,
        "ring_opening_preserved_by_embedding_bound": True,
        "ring_opening_obstruction_volume_mm3": round(opening_obstruction, 9),
        "ring_opening_preserved_geometrically": opening_preserved,
    }
    return SemanticOperationExecution(
        candidate=candidate,
        applied_parameters=applied,
        applied_target_handles=step.target_handles,
        expected_solids=len(source_solids),
    )


def expand_edge_finish_targets(
    root: cq.Shape,
    seed_handles: tuple[str, ...],
    parameters: dict[str, JsonValue],
) -> FinishFaceGroup:
    """Resolve exact finish faces from explicit seeds and a conservative policy."""

    if not seed_handles:
        raise SemanticOperationError("remove_edge_finish requires face seeds")
    spec = _remove_spec(parameters)
    source_solids = _solids(root)
    records = _shape_records("face", list(root.Faces()))
    record_by_handle = {
        handle: (index, cast(cq.Face, face))
        for index, (handle, _, face) in enumerate(records)
    }
    try:
        seed_records = [record_by_handle[handle] for handle in seed_handles]
    except KeyError as exc:
        raise SemanticOperationError(
            f"Unknown edge-finish face seed {exc.args[0]!r}"
        ) from exc

    selected_indices = {index for index, _ in seed_records}
    if spec.finish_kind == "fillet":
        for _, face in seed_records:
            if _surface_radius(face) is None:
                raise SemanticOperationError(
                    "Fillet face seeds must expose a constant cylinder, sphere, "
                    "torus, or cone radius"
                )
    if spec.group_policy == "same_radius_chain":
        selected_indices = _expand_same_radius_chain(
            records,
            selected_indices,
            spec.radius_tolerance_mm,
        )
    completion_added_handles: tuple[str, ...] = ()
    if spec.source_completion_mode == "exterior_cylindrical_finish_anchors":
        completion_handles, completion_added_handles = (
            complete_exterior_cylindrical_finish_seeds(
                root,
                seed_handles,
                relation_target_handles=tuple(
                    relation.target_face_handle
                    for relation in spec.reference_rail_relations
                ),
            )
        )
        selected_indices.update(
            record_by_handle[handle][0] for handle in completion_handles
        )

    handles: list[str] = []
    faces: list[cq.Face] = []
    owner_indices: list[int] = []
    for index, (handle, _, raw_face) in enumerate(records):
        if index not in selected_indices:
            continue
        face = cast(cq.Face, raw_face)
        owners = [
            owner_index
            for owner_index, solid in enumerate(source_solids)
            if _contains(solid.Faces(), face)
        ]
        if len(owners) != 1:
            raise SemanticOperationError(
                f"Finish face {handle!r} has {len(owners)} solid owners"
            )
        handles.append(handle)
        faces.append(face)
        owner_indices.append(owners[0])
    return FinishFaceGroup(
        seed_handles=seed_handles,
        completion_added_handles=completion_added_handles,
        handles=tuple(handles),
        faces=tuple(faces),
        owner_indices=tuple(owner_indices),
        spec=spec,
    )


def remove_edge_finish(
    root: cq.Shape,
    step: EditStep,
) -> SemanticOperationExecution:
    """Remove selected fillet or chamfer faces and heal their support faces."""

    selection = expand_edge_finish_targets(
        root,
        step.target_handles,
        step.parameters,
    )
    source_solids = _solids(root)
    transitions = _analyze_finish_transitions(root, selection, source_solids)
    ambiguous = [item for item in transitions if item.kind == "ambiguous"]
    if ambiguous:
        details = "; ".join(
            f"{item.target_handle}: {item.reason}" for item in ambiguous
        )
        raise SemanticOperationError(
            f"Edge-finish transition classification is ambiguous: {details}"
        )
    rebuilt = list(source_solids)
    total_source_faces = 0
    total_output_faces = 0
    total_volume_delta = 0.0
    total_support_planes = 0
    transition_class_counts = {
        kind: sum(item.kind == kind for item in transitions)
        for kind in (
            "corner_sharpen",
            "planar_bridge",
            "chain_member",
            "ambiguous",
        )
    }
    bridge_actions: list[str] = []
    bridge_relations: list[str] = []
    bridge_volume_deltas: list[float] = []
    preserved_opening_count = 0
    owner_count = 0
    for owner_index in sorted(set(selection.owner_indices)):
        owner_count += 1
        owner = source_solids[owner_index]
        target_faces = [
            face
            for face, index in zip(
                selection.faces,
                selection.owner_indices,
                strict=True,
            )
            if index == owner_index
        ]
        owner_transitions = [
            item for item in transitions if item.owner_index == owner_index
        ]
        chord_bridge_faces = {
            item.target_handle
            for item in owner_transitions
            if item.kind == "planar_bridge" and item.reconstruction_relation == "chord"
        }
        kernel_faces = [
            face
            for handle, face, index in zip(
                selection.handles,
                selection.faces,
                selection.owner_indices,
                strict=True,
            )
            if index == owner_index and handle not in chord_bridge_faces
        ]
        support_planes = _planar_supports(root, selection, target_faces)
        edited = _defeature_owner(owner, kernel_faces)
        for transition in owner_transitions:
            if transition.kind != "planar_bridge":
                continue
            bridge_source_volume = float(edited.Volume())
            edited = _apply_planar_bridge(edited, transition)
            assert transition.bridge_action is not None
            bridge_actions.append(transition.bridge_action)
            assert transition.reconstruction_relation is not None
            bridge_relations.append(transition.reconstruction_relation)
            bridge_volume_deltas.append(
                round(float(edited.Volume()) - bridge_source_volume, 6)
            )
            preserved_opening_count += transition.preserved_opening_count
        missing_supports = _missing_planar_supports(edited, support_planes)
        if missing_supports:
            raise SemanticOperationError(
                "Edge-finish removal erased or moved surviving support planes: "
                + ", ".join(missing_supports)
            )
        source_face_count = len(owner.Faces())
        output_face_count = len(edited.Faces())
        if (
            kernel_faces
            and not chord_bridge_faces
            and not any(
                item.reconstruction_relation == "reference_rail_plane"
                for item in owner_transitions
            )
            and output_face_count >= source_face_count
        ):
            raise SemanticOperationError(
                "Edge-finish removal did not reduce the owner face count"
            )
        volume_delta = float(edited.Volume()) - float(owner.Volume())
        if abs(volume_delta) <= 1e-7:
            raise SemanticOperationError("Edge-finish removal produced a volume no-op")
        rebuilt[owner_index] = edited
        total_source_faces += source_face_count
        total_output_faces += output_face_count
        total_volume_delta += volume_delta
        total_support_planes += len(support_planes)

    candidate = _pack(rebuilt)
    transition_analysis: list[dict[str, JsonValue]] = []
    for transition in transitions:
        evidence: dict[str, JsonValue] = {
            "target_handle": transition.target_handle,
            "class": transition.kind,
            "support_handles": list(transition.support_handles),
            "reason": transition.reason,
        }
        if (
            transition.separator_normal is not None
            and transition.separator_offset is not None
        ):
            evidence["separator_plane"] = {
                "normal_xyz": _rounded_vector(transition.separator_normal),
                "offset_mm": round(transition.separator_offset, 6),
            }
        if transition.bridge_action is not None:
            evidence["bridge_action"] = transition.bridge_action
        if transition.reconstruction_relation is not None:
            evidence["reconstruction_relation"] = transition.reconstruction_relation
        if transition.reference_support_handle is not None:
            evidence["reference_support_handle"] = transition.reference_support_handle
            evidence["preserved_opening_count"] = transition.preserved_opening_count
        transition_analysis.append(evidence)
    applied: dict[str, JsonValue] = {
        "finish_kind": step.parameters["finish_kind"],
        "group_policy": selection.spec.group_policy,
        "radius_tolerance_mm": selection.spec.radius_tolerance_mm,
        "opposite_support_policy": selection.spec.opposite_support_policy,
        "declared_reference_rail_relation_count": len(
            selection.spec.reference_rail_relations
        ),
        "seed_face_handles": list(selection.seed_handles),
        "seed_face_count": len(selection.seed_handles),
        "source_completion_mode": selection.spec.source_completion_mode,
        "completion_added_face_handles": list(selection.completion_added_handles),
        "completion_added_face_count": len(selection.completion_added_handles),
        "removed_face_count": len(selection.handles),
        "owner_count": owner_count,
        "source_owner_face_count": total_source_faces,
        "output_owner_face_count": total_output_faces,
        "operation_volume_delta_mm3": round(total_volume_delta, 6),
        "healed_valid": True,
        "surviving_support_plane_count": total_support_planes,
        "support_planes_preserved": True,
        "transition_class_counts": transition_class_counts,
        "planar_bridge_actions": bridge_actions,
        "planar_bridge_relations": bridge_relations,
        "planar_bridge_volume_deltas_mm3": bridge_volume_deltas,
        "planar_bridge_planes_created": sum(
            abs(delta) > 1e-6 for delta in bridge_volume_deltas
        ),
        "planar_bridge_planes_verified": len(bridge_actions),
        "preserved_opening_count": preserved_opening_count,
        "transition_analysis": transition_analysis,
    }
    return SemanticOperationExecution(
        candidate=candidate,
        applied_parameters=applied,
        applied_target_handles=selection.handles,
        expected_solids=len(source_solids),
    )


def copy_edge_finish(
    root: cq.Shape,
    step: EditStep,
) -> SemanticOperationExecution:
    """Mirror a reference-side material removal into a bounded target region."""

    if len(step.target_handles) != 1:
        raise SemanticOperationError("copy_edge_finish requires exactly one host solid")
    spec = _copy_finish_spec(step.parameters)
    source_solids = _solids(root)
    owner, owner_index = _solid_and_index(root, step.target_handles[0])
    region = _region_box(spec.target_region)
    reference_region = _reference_half_box(owner, spec)
    reference_material = owner.intersect(reference_region)
    if float(reference_material.Volume()) <= 1e-6:
        raise SemanticOperationError(
            "The declared reference side contains no host material"
        )

    try:
        mirrored = owner.mirror(spec.plane, spec.base_point_xyz_mm)
        source_minus_mirror = owner.cut(mirrored)
        removal = source_minus_mirror.intersect(region)
    except Exception as exc:  # noqa: BLE001 - preserve kernel evidence
        raise SemanticOperationError(
            f"Finish-correspondence Boolean construction failed: {exc}"
        ) from exc
    removal_volume = float(removal.Volume())
    if removal_volume <= 1e-6:
        raise SemanticOperationError(
            "The mirrored reference produces no removable material in target_region"
        )
    reference_overlap = float(removal.intersect(reference_region).Volume())
    if reference_overlap > 1e-6:
        raise SemanticOperationError(
            "The target region would modify material on the declared reference side"
        )

    try:
        edited = owner.cut(removal)
    except Exception as exc:  # noqa: BLE001 - preserve kernel evidence
        raise SemanticOperationError(
            f"Finish-correspondence subtraction failed: {exc}"
        ) from exc
    edited_solids = _solids(edited)
    if not edited.isValid() or len(edited_solids) != 1:
        raise SemanticOperationError(
            "Copied edge finish did not produce one valid connected host solid"
        )
    edited_host = edited_solids[0]
    output_delta = float(edited_host.Volume()) - float(owner.Volume())
    if output_delta >= -1e-6:
        raise SemanticOperationError("Copied edge finish removed no host material")

    expected_target = owner.intersect(mirrored).intersect(region)
    actual_target = edited_host.intersect(region)
    mismatch_volume = float(actual_target.cut(expected_target).Volume()) + float(
        expected_target.cut(actual_target).Volume()
    )
    if mismatch_volume > 1e-5:
        raise SemanticOperationError(
            "Edited target region does not match the mirrored reference geometry"
        )

    rebuilt = list(source_solids)
    rebuilt[owner_index] = edited_host
    applied: dict[str, JsonValue] = {
        "plane": spec.plane,
        "base_point_xyz_mm": list(spec.base_point_xyz_mm),
        "reference_side": spec.reference_side,
        "target_region": {
            "min_xyz_mm": list(spec.target_region.min_xyz_mm),
            "max_xyz_mm": list(spec.target_region.max_xyz_mm),
        },
        "mirrored_reference_removal_volume_mm3": round(removal_volume, 6),
        "operation_volume_delta_mm3": round(output_delta, 6),
        "reference_side_preserved": True,
        "target_matches_mirrored_reference": True,
        "symmetry_mismatch_volume_mm3": round(mismatch_volume, 6),
    }
    return SemanticOperationExecution(
        candidate=_pack(rebuilt),
        applied_parameters=applied,
        applied_target_handles=step.target_handles,
        expected_solids=len(source_solids),
    )


def _analyze_finish_transitions(
    root: cq.Shape,
    selection: FinishFaceGroup,
    source_solids: list[cq.Shape],
) -> tuple[FinishTransition, ...]:
    """Classify simple two-support finishes from their local half-spaces."""

    records = _shape_records("face", list(root.Faces()))
    selected_handles = set(selection.handles)
    relation_by_target = {
        relation.target_face_handle: relation
        for relation in selection.spec.reference_rail_relations
    }
    unknown_relation_targets = set(relation_by_target) - selected_handles
    if unknown_relation_targets:
        raise SemanticOperationError(
            "Reference-rail relations target faces outside the selected finish "
            "group: " + ", ".join(sorted(unknown_relation_targets))
        )
    transitions: list[FinishTransition] = []
    for target_handle, target_face, owner_index in zip(
        selection.handles,
        selection.faces,
        selection.owner_indices,
        strict=True,
    ):
        selected_neighbors = tuple(
            handle
            for handle, _, raw_face in records
            if handle in selected_handles
            and handle != target_handle
            and _shared_edges(target_face, cast(cq.Face, raw_face))
        )
        supports = [
            (handle, cast(cq.Face, raw_face))
            for handle, metadata, raw_face in records
            if handle not in selected_handles
            and metadata.get("geometry_type") == "PLANE"
            and any(
                edge.geomType() == "LINE"
                for edge in _shared_edges(
                    target_face,
                    cast(cq.Face, raw_face),
                )
            )
        ]
        support_handles = tuple(handle for handle, _ in supports)
        if len(supports) != 2:
            kind: FinishTransitionKind = (
                "chain_member" if selected_neighbors else "ambiguous"
            )
            reason = (
                "The face is connected to another selected finish and is part of "
                "a larger finish chain."
                if selected_neighbors
                else (
                    "The isolated face does not expose exactly two planar supports; "
                    "the requested reconstruction is underdetermined."
                )
            )
            transitions.append(
                FinishTransition(
                    target_handle=target_handle,
                    target_face=target_face,
                    owner_index=owner_index,
                    kind=kind,
                    support_handles=support_handles,
                    reason=reason,
                )
            )
            continue

        separator = _finish_separator_plane(target_face, supports)
        if separator is None:
            kind = "chain_member" if selected_neighbors else "ambiguous"
            reason = (
                "The connected finish chain has no stable local two-rail separator "
                "plane for this member."
                if selected_neighbors
                else (
                    "The isolated face has no stable two-rail separator plane; the "
                    "requested reconstruction is underdetermined."
                )
            )
            transitions.append(
                FinishTransition(
                    target_handle=target_handle,
                    target_face=target_face,
                    owner_index=owner_index,
                    kind=kind,
                    support_handles=support_handles,
                    reason=reason,
                )
            )
            continue
        separator_normal, separator_offset, rails = separator
        support_sides = tuple(
            _support_half_space(
                face,
                rail,
                separator_normal,
                separator_offset,
            )
            for (_, face), rail in zip(supports, rails, strict=True)
        )
        if 0 in support_sides:
            transitions.append(
                FinishTransition(
                    target_handle=target_handle,
                    target_face=target_face,
                    owner_index=owner_index,
                    kind="ambiguous",
                    support_handles=support_handles,
                    reason=(
                        "At least one support crosses or lies on the source-derived "
                        "separator plane."
                    ),
                    separator_normal=separator_normal,
                    separator_offset=separator_offset,
                )
            )
            continue
        if support_sides[0] == support_sides[1]:
            transitions.append(
                FinishTransition(
                    target_handle=target_handle,
                    target_face=target_face,
                    owner_index=owner_index,
                    kind="corner_sharpen",
                    support_handles=support_handles,
                    reason=(
                        "Both support interiors occupy the same local half-space; "
                        "kernel healing may extend them to a sharp intersection."
                    ),
                    separator_normal=separator_normal,
                    separator_offset=separator_offset,
                )
            )
            continue

        relation = relation_by_target.get(target_handle)
        if relation is not None:
            if relation.reference_support_handle not in support_handles:
                transitions.append(
                    FinishTransition(
                        target_handle=target_handle,
                        target_face=target_face,
                        owner_index=owner_index,
                        kind="ambiguous",
                        support_handles=support_handles,
                        reason=(
                            "The declared reference support is not one of the two "
                            "surviving planar supports adjacent to this finish."
                        ),
                        separator_normal=separator_normal,
                        separator_offset=separator_offset,
                    )
                )
                continue
            try:
                restoration = build_reference_rail_restoration(
                    target_face,
                    (supports[0], supports[1]),
                    relation.reference_support_handle,
                    overlap_mm=relation.overlap_mm,
                )
            except FinishReconstructionError as exc:
                transitions.append(
                    FinishTransition(
                        target_handle=target_handle,
                        target_face=target_face,
                        owner_index=owner_index,
                        kind="ambiguous",
                        support_handles=support_handles,
                        reason=f"Reference-rail reconstruction failed: {exc}",
                        separator_normal=separator_normal,
                        separator_offset=separator_offset,
                    )
                )
                continue
            transitions.append(
                FinishTransition(
                    target_handle=target_handle,
                    target_face=target_face,
                    owner_index=owner_index,
                    kind="planar_bridge",
                    support_handles=support_handles,
                    reason=(
                        "The supports occupy opposite local half-spaces; remove the "
                        "legacy finish, preserve the declared tangent rail, and "
                        "restore the lost support material to its rail plane."
                    ),
                    separator_normal=restoration.plane_normal,
                    separator_offset=restoration.plane_offset,
                    bridge_delta=restoration.delta,
                    bridge_action="fuse",
                    reconstruction_relation="reference_rail_plane",
                    reference_support_handle=(restoration.reference_support_handle),
                    preserved_opening_count=restoration.opening_count,
                )
            )
            continue
        if selection.spec.opposite_support_policy != "chord":
            transitions.append(
                FinishTransition(
                    target_handle=target_handle,
                    target_face=target_face,
                    owner_index=owner_index,
                    kind="ambiguous",
                    support_handles=support_handles,
                    reason=(
                        "The supports occupy opposite local half-spaces. This is not "
                        "a corner fillet: select which adjacent support rail must be "
                        "preserved, or explicitly request the legacy chord policy."
                    ),
                    separator_normal=separator_normal,
                    separator_offset=separator_offset,
                )
            )
            continue
        bridge = _build_planar_bridge_delta(
            source_solids[owner_index],
            target_face,
            rails,
            records,
            selected_handles,
        )
        if bridge is None:
            transitions.append(
                FinishTransition(
                    target_handle=target_handle,
                    target_face=target_face,
                    owner_index=owner_index,
                    kind="ambiguous",
                    support_handles=support_handles,
                    reason=(
                        "The explicit chord policy was requested, but the finish "
                        "does not define one closed extrudable arc-chord volume."
                    ),
                    separator_normal=separator_normal,
                    separator_offset=separator_offset,
                )
            )
            continue
        bridge_delta, bridge_action = bridge
        transitions.append(
            FinishTransition(
                target_handle=target_handle,
                target_face=target_face,
                owner_index=owner_index,
                kind="planar_bridge",
                support_handles=support_handles,
                reason=(
                    "The support interiors occupy opposite local half-spaces; "
                    "replace the finish with its source-derived chord plane."
                ),
                separator_normal=separator_normal,
                separator_offset=separator_offset,
                bridge_delta=bridge_delta,
                bridge_action=bridge_action,
                reconstruction_relation="chord",
            )
        )
    unused_relations = set(relation_by_target) - {
        item.target_handle
        for item in transitions
        if item.reconstruction_relation == "reference_rail_plane"
    }
    if unused_relations:
        raise SemanticOperationError(
            "Reference-rail relations did not resolve an opposite-support finish: "
            + ", ".join(sorted(unused_relations))
        )
    return tuple(transitions)


def _finish_separator_plane(
    target_face: cq.Face,
    supports: list[tuple[str, cq.Face]],
) -> tuple[Vector3, float, tuple[cq.Edge, cq.Edge]] | None:
    rails_by_support = [
        [
            edge
            for edge in _shared_edges(target_face, support)
            if edge.geomType() == "LINE"
        ]
        for _, support in supports
    ]
    if any(len(rails) != 1 for rails in rails_by_support):
        return None
    left, right = rails_by_support[0][0], rails_by_support[1][0]
    left_vertices = left.Vertices()
    right_vertices = right.Vertices()
    if len(left_vertices) != 2 or len(right_vertices) != 2:
        return None
    left_direction = _unit(
        _subtract(
            _tuple(left_vertices[1].Center()),
            _tuple(left_vertices[0].Center()),
        )
    )
    right_direction = _unit(
        _subtract(
            _tuple(right_vertices[1].Center()),
            _tuple(right_vertices[0].Center()),
        )
    )
    if abs(_dot(left_direction, right_direction)) < 1.0 - 1e-6:
        return None
    connector = _subtract(_tuple(right.Center()), _tuple(left.Center()))
    connector = _subtract(
        connector,
        _scale(left_direction, _dot(connector, left_direction)),
    )
    if math.sqrt(_dot(connector, connector)) <= 1e-6:
        return None
    normal = _unit(_cross(left_direction, connector))
    offset = _dot(normal, _tuple(left.Center()))
    rail_points = [
        _tuple(vertex.Center()) for edge in (left, right) for vertex in edge.Vertices()
    ]
    if any(abs(_dot(normal, point) - offset) > 1e-4 for point in rail_points):
        return None
    return normal, offset, (left, right)


def _support_half_space(
    support: cq.Face,
    rail: cq.Edge,
    separator_normal: Vector3,
    separator_offset: float,
) -> int:
    vertices = rail.Vertices()
    if len(vertices) != 2:
        return 0
    rail_direction = _unit(
        _subtract(
            _tuple(vertices[1].Center()),
            _tuple(vertices[0].Center()),
        )
    )
    support_normal = _unit(_tuple(support.normalAt(rail.Center())))
    in_plane = _unit(_cross(support_normal, rail_direction))
    rail_center = _tuple(rail.Center())
    toward_center = _subtract(_tuple(support.Center()), rail_center)
    interior_projection = _dot(in_plane, toward_center)
    if abs(interior_projection) <= 1e-6:
        vertex_projections = [
            _dot(
                in_plane,
                _subtract(_tuple(vertex.Center()), rail_center),
            )
            for vertex in support.Vertices()
        ]
        interior_projection = max(vertex_projections, key=abs, default=0.0)
    if abs(interior_projection) <= 1e-6:
        return 0
    interior_direction = _scale(
        in_plane,
        1.0 if interior_projection > 0.0 else -1.0,
    )
    sample = _add(rail_center, interior_direction)
    distance = _dot(separator_normal, sample) - separator_offset
    if abs(distance) <= 1e-4:
        return 0
    return 1 if distance > 0.0 else -1


def _build_planar_bridge_delta(
    owner: cq.Shape,
    target_face: cq.Face,
    rails: tuple[cq.Edge, cq.Edge],
    records: list[tuple[str, dict[str, object], object]],
    selected_handles: set[str],
) -> tuple[cq.Shape, Literal["cut", "fuse"]] | None:
    if target_face.geomType() != "CYLINDER":
        return None
    surface = BRepAdaptor_Surface(target_face.wrapped)
    cylinder = surface.Cylinder()
    axis_direction = cylinder.Axis().Direction()
    axis: Vector3 = (
        float(axis_direction.X()),
        float(axis_direction.Y()),
        float(axis_direction.Z()),
    )
    axis_origin_point = cylinder.Location()
    axis_origin: Vector3 = (
        float(axis_origin_point.X()),
        float(axis_origin_point.Y()),
        float(axis_origin_point.Z()),
    )
    for rail in rails:
        rail_vertices = rail.Vertices()
        if len(rail_vertices) != 2:
            return None
        rail_direction = _unit(
            _subtract(
                _tuple(rail_vertices[1].Center()),
                _tuple(rail_vertices[0].Center()),
            )
        )
        if abs(_dot(rail_direction, axis)) < 1.0 - 1e-6:
            return None
    start_parameter, end_parameter = sorted(
        (float(surface.FirstVParameter()), float(surface.LastVParameter()))
    )
    if end_parameter - start_parameter <= 1e-6:
        return None

    def rail_point_at_parameter(rail: cq.Edge, parameter: float) -> cq.Vector:
        center = _tuple(rail.Center())
        center_parameter = _dot(_subtract(center, axis_origin), axis)
        return cq.Vector(
            *_add(
                center,
                _scale(axis, parameter - center_parameter),
            )
        )

    left = rail_point_at_parameter(rails[0], start_parameter)
    right = rail_point_at_parameter(rails[1], start_parameter)
    middle_parameter = (
        float(surface.FirstUParameter()) + float(surface.LastUParameter())
    ) / 2.0
    middle_point = surface.Value(middle_parameter, start_parameter)
    middle = cq.Vector(
        float(middle_point.X()),
        float(middle_point.Y()),
        float(middle_point.Z()),
    )
    if not _bridge_sweep_is_selection_closed(
        target_face,
        rails,
        records,
        selected_handles,
        axis,
        axis_origin,
        start_parameter,
        end_parameter,
    ):
        return None
    try:
        profile_curve = cq.Edge.makeThreePointArc(left, middle, right)
        chord = cq.Edge.makeLine(left, right)
        wire = cq.Wire.assembleEdges([profile_curve, chord])
        if not wire.IsClosed() or not wire.isValid():
            return None
        extrusion = cq.Vector(
            *_scale(axis, end_parameter - start_parameter),
        )
        delta = cq.Solid.extrudeLinear(wire, [], extrusion)
    except Exception:  # noqa: BLE001 - unsupported topology becomes ambiguity
        return None
    delta_volume = float(delta.Volume())
    if not delta.isValid() or len(delta.Solids()) != 1 or delta_volume <= 1e-6:
        return None
    overlap = float(owner.intersect(delta).Volume())
    tolerance = max(1e-5, delta_volume * 1e-6)
    if math.isclose(overlap, delta_volume, rel_tol=0.0, abs_tol=tolerance):
        return delta, "cut"
    if overlap <= tolerance:
        return delta, "fuse"
    occupancy = overlap / delta_volume
    if occupancy >= 0.9:
        return delta, "cut"
    if occupancy <= 0.1:
        return delta, "fuse"
    return None


def _bridge_sweep_is_selection_closed(
    target_face: cq.Face,
    rails: tuple[cq.Edge, cq.Edge],
    records: list[tuple[str, dict[str, object], object]],
    selected_handles: set[str],
    axis: Vector3,
    axis_origin: Vector3,
    start_parameter: float,
    end_parameter: float,
) -> bool:
    for edge in target_face.Edges():
        if any(edge.wrapped.IsSame(rail.wrapped) for rail in rails):
            continue
        edge_parameters = [
            _dot(
                _subtract(_tuple(vertex.Center()), axis_origin),
                axis,
            )
            for vertex in edge.Vertices()
        ]
        if edge_parameters and (
            all(abs(value - start_parameter) <= 1e-4 for value in edge_parameters)
            or all(abs(value - end_parameter) <= 1e-4 for value in edge_parameters)
        ):
            continue
        neighbors = {
            handle
            for handle, _, raw_face in records
            if not cast(cq.Face, raw_face).wrapped.IsSame(target_face.wrapped)
            and any(
                edge.wrapped.IsSame(candidate.wrapped)
                for candidate in cast(cq.Face, raw_face).Edges()
            )
        }
        if not neighbors.intersection(selected_handles):
            return False
    return True


def _defeature_owner(owner: cq.Shape, target_faces: list[cq.Face]) -> cq.Shape:
    if not target_faces:
        return owner
    algorithm = BRepAlgoAPI_Defeaturing()
    algorithm.SetShape(owner.wrapped)
    algorithm.SetToFillHistory(True)
    algorithm.SetRunParallel(False)
    for face in target_faces:
        algorithm.AddFaceToRemove(face.wrapped)
    try:
        algorithm.Build()
    except Exception as exc:  # noqa: BLE001 - kernel failure becomes trace evidence
        raise SemanticOperationError(
            f"Edge-finish removal kernel failure: {exc}"
        ) from exc
    if not algorithm.IsDone():
        raise SemanticOperationError("Edge-finish removal kernel did not finish")
    result = cq.Shape.cast(algorithm.Shape())
    output_solids = _solids(result)
    if not result.isValid() or len(output_solids) != 1:
        raise SemanticOperationError(
            "Edge-finish healing did not produce one valid owner solid"
        )
    return output_solids[0]


def _apply_planar_bridge(
    owner: cq.Shape,
    transition: FinishTransition,
) -> cq.Shape:
    delta = transition.bridge_delta
    action = transition.bridge_action
    normal = transition.separator_normal
    offset = transition.separator_offset
    if delta is None or action is None or normal is None or offset is None:
        raise SemanticOperationError(
            f"Planar bridge {transition.target_handle!r} has incomplete geometry"
        )
    if (
        action == "fuse"
        and transition.reconstruction_relation == "reference_rail_plane"
    ):
        delta_volume = float(delta.Volume())
        overlap = float(owner.intersect(delta).Volume())
        tolerance = max(1e-5, delta_volume * 1e-6)
        if math.isclose(overlap, delta_volume, rel_tol=0.0, abs_tol=tolerance):
            source_planes = [
                _plane_equation(face)
                for face in owner.Faces()
                if face.geomType() == "PLANE"
            ]
            if any(
                _planes_coincident(normal, offset, output_normal, output_offset)
                for output_normal, output_offset in source_planes
            ):
                return owner
    source_volume = float(owner.Volume())
    try:
        candidate = owner.cut(delta) if action == "cut" else owner.fuse(delta)
    except Exception as exc:  # noqa: BLE001 - kernel failure becomes trace evidence
        raise SemanticOperationError(
            f"Planar bridge reconstruction kernel failure: {exc}"
        ) from exc
    output_solids = _solids(candidate)
    if not candidate.isValid() or len(output_solids) != 1:
        raise SemanticOperationError(
            "Planar bridge reconstruction did not produce one valid owner solid"
        )
    edited = output_solids[0]
    volume_delta = float(edited.Volume()) - source_volume
    output_planes = [
        _plane_equation(face) for face in edited.Faces() if face.geomType() == "PLANE"
    ]
    relation_plane_verified = any(
        _planes_coincident(normal, offset, output_normal, output_offset)
        for output_normal, output_offset in output_planes
    )
    if not relation_plane_verified:
        raise SemanticOperationError(
            "Planar bridge reconstruction did not create the source-derived plane"
        )
    if action == "cut" and volume_delta >= -1e-7:
        raise SemanticOperationError("Planar bridge cut produced no material change")
    if action == "fuse" and volume_delta <= 1e-7:
        if transition.reconstruction_relation != "reference_rail_plane":
            raise SemanticOperationError(
                "Planar bridge fuse produced no material change"
            )
        assert delta is not None
        delta_volume = float(delta.Volume())
        overlap = float(owner.intersect(delta).Volume())
        tolerance = max(1e-5, delta_volume * 1e-6)
        if not math.isclose(overlap, delta_volume, rel_tol=0.0, abs_tol=tolerance):
            raise SemanticOperationError(
                "Reference-rail restoration produced no change without already "
                "being contained in the reconstructed owner"
            )
    return edited


def _shared_edges(left: cq.Face, right: cq.Face) -> list[cq.Edge]:
    return [
        left_edge
        for left_edge in left.Edges()
        if any(
            left_edge.wrapped.IsSame(right_edge.wrapped) for right_edge in right.Edges()
        )
    ]


def _planar_supports(
    root: cq.Shape,
    selection: FinishFaceGroup,
    target_faces: list[cq.Face],
) -> tuple[PlanarSupport, ...]:
    selected_handles = set(selection.handles)
    supports: list[PlanarSupport] = []
    for handle, metadata, raw_face in _shape_records("face", list(root.Faces())):
        if handle in selected_handles or metadata.get("geometry_type") != "PLANE":
            continue
        face = cast(cq.Face, raw_face)
        if not any(_share_edge(target, face) for target in target_faces):
            continue
        normal, offset = _plane_equation(face)
        supports.append(PlanarSupport(handle, normal, offset))
    return tuple(supports)


def _missing_planar_supports(
    edited: cq.Shape,
    supports: tuple[PlanarSupport, ...],
) -> tuple[str, ...]:
    output_planes = [
        _plane_equation(face) for face in edited.Faces() if face.geomType() == "PLANE"
    ]
    missing = [
        support.handle
        for support in supports
        if not any(
            _planes_coincident(
                support.normal,
                support.offset,
                output_normal,
                output_offset,
            )
            for output_normal, output_offset in output_planes
        )
    ]
    return tuple(missing)


def _planes_coincident(
    left_normal: Vector3,
    left_offset: float,
    right_normal: Vector3,
    right_offset: float,
) -> bool:
    alignment = _dot(left_normal, right_normal)
    if abs(alignment) < 1.0 - 1e-6:
        return False
    if alignment < 0.0:
        right_offset *= -1.0
    return math.isclose(left_offset, right_offset, rel_tol=0.0, abs_tol=1e-4)


def _construct_spec(step: EditStep) -> ConstructAndAttachSpec:
    try:
        return ConstructAndAttachSpec.model_validate(step.parameters)
    except ValidationError as exc:
        raise SemanticOperationError(
            f"Invalid construct_and_attach parameters: {exc}"
        ) from exc


def _remove_spec(parameters: dict[str, JsonValue]) -> RemoveEdgeFinishSpec:
    try:
        return RemoveEdgeFinishSpec.model_validate(parameters)
    except ValidationError as exc:
        raise SemanticOperationError(
            f"Invalid remove_edge_finish parameters: {exc}"
        ) from exc


def _copy_finish_spec(parameters: dict[str, JsonValue]) -> CopyEdgeFinishSpec:
    try:
        return CopyEdgeFinishSpec.model_validate(parameters)
    except ValidationError as exc:
        raise SemanticOperationError(
            f"Invalid copy_edge_finish parameters: {exc}"
        ) from exc


def _coincident_planar_faces(
    owner: cq.Shape,
    normal: Vector3,
    offset: float,
) -> tuple[cq.Face, ...]:
    """Find current owner faces that witness the immutable reference plane."""

    return tuple(
        face
        for raw_face in owner.Faces()
        if (face := raw_face).geomType() == "PLANE"
        and _planes_coincident(normal, offset, *_plane_equation(face))
    )


def _outside_swept_volume(material: cq.Shape, swept_region: cq.Shape) -> float:
    """Return material outside a local sweep without asking OCC to cut emptiness."""

    if not material.Solids():
        return 0.0
    return _solid_volume(material.cut(swept_region))


def _solid_volume(shape: cq.Shape) -> float:
    """Sum non-null solid volumes; empty Boolean results are zero material."""

    return sum(float(solid.Volume()) for solid in shape.Solids())


def _region_box(region: FinishTargetRegion) -> cq.Solid:
    size_x, size_y, size_z = tuple(
        maximum - minimum
        for minimum, maximum in zip(
            region.min_xyz_mm,
            region.max_xyz_mm,
            strict=True,
        )
    )
    return cq.Solid.makeBox(
        size_x,
        size_y,
        size_z,
        cq.Vector(*region.min_xyz_mm),
    )


def _reference_half_box(owner: cq.Shape, spec: CopyEdgeFinishSpec) -> cq.Solid:
    axis = {"YZ": 0, "XZ": 1, "XY": 2}[spec.plane]
    plane_coordinate = spec.base_point_xyz_mm[axis]
    bbox = owner.BoundingBox()
    minimum = [bbox.xmin - 1.0, bbox.ymin - 1.0, bbox.zmin - 1.0]
    maximum = [bbox.xmax + 1.0, bbox.ymax + 1.0, bbox.zmax + 1.0]
    if spec.reference_side == "negative":
        maximum[axis] = plane_coordinate
    else:
        minimum[axis] = plane_coordinate
    if maximum[axis] <= minimum[axis]:
        raise SemanticOperationError(
            "The symmetry plane leaves no volume on the declared reference side"
        )
    return _region_box(
        FinishTargetRegion(
            min_xyz_mm=tuple(minimum),
            max_xyz_mm=tuple(maximum),
        )
    )


def _expand_same_radius_chain(
    records: list[tuple[str, dict[str, object], object]],
    seeds: set[int],
    tolerance: float,
) -> set[int]:
    faces = [cast(cq.Face, raw_face) for _, _, raw_face in records]
    radii = [_surface_radius(face) for face in faces]
    selected = set(seeds)
    queue = [(index, cast(float, radii[index])) for index in sorted(seeds)]
    while queue:
        current_index, reference_radius = queue.pop(0)
        for candidate_index, candidate_radius in enumerate(radii):
            if candidate_index in selected or candidate_radius is None:
                continue
            if not math.isclose(
                candidate_radius,
                reference_radius,
                rel_tol=0.0,
                abs_tol=tolerance,
            ):
                continue
            if not _share_edge(faces[current_index], faces[candidate_index]):
                continue
            selected.add(candidate_index)
            queue.append((candidate_index, reference_radius))
    return selected


def _surface_radius(face: cq.Face) -> float | None:
    surface = BRepAdaptor_Surface(face.wrapped)
    surface_type = surface.GetType()
    if surface_type == GeomAbs_Cylinder:
        return float(surface.Cylinder().Radius())
    if surface_type == GeomAbs_Sphere:
        return float(surface.Sphere().Radius())
    if surface_type == GeomAbs_Torus:
        return float(surface.Torus().MinorRadius())
    if surface_type == GeomAbs_Cone:
        return float(surface.Cone().RefRadius())
    return None


def _share_edge(left: cq.Face, right: cq.Face) -> bool:
    return any(
        left_edge.wrapped.IsSame(right_edge.wrapped)
        for left_edge in left.Edges()
        for right_edge in right.Edges()
    )


def _planar_face_frame(face: cq.Face) -> tuple[Vector3, Vector3, Vector3, Vector3]:
    center = _tuple(face.Center())
    normal = _unit(_tuple(face.normalAt()))
    reference: Vector3 = (1.0, 0.0, 0.0)
    if abs(_dot(normal, reference)) > 0.9:
        reference = (0.0, 1.0, 0.0)
    face_u = _unit(_cross(normal, reference))
    face_v = _unit(_cross(normal, face_u))
    return center, normal, face_u, face_v


def _plane_equation(face: cq.Face) -> tuple[Vector3, float]:
    normal = _unit(_tuple(face.normalAt()))
    center = _tuple(face.Center())
    return normal, _dot(normal, center)


def _placement_axis(
    relation: str | None,
    explicit_axis: Vector3 | None,
    normal: Vector3,
    face_u: Vector3,
    face_v: Vector3,
) -> Vector3:
    axes: dict[str, Vector3] = {
        "face_u": face_u,
        "face_v": face_v,
        "global_x": (1.0, 0.0, 0.0),
        "global_y": (0.0, 1.0, 0.0),
        "global_z": (0.0, 0.0, 1.0),
    }
    axis = _unit(explicit_axis) if explicit_axis is not None else axes[str(relation)]
    if abs(_dot(axis, normal)) > 1e-6:
        raise SemanticOperationError(
            f"Placement axis {relation!r} is not parallel to the selected face"
        )
    return axis


def _face_and_owner(root: cq.Shape, handle: str) -> tuple[cq.Face, int]:
    records = _shape_records("face", list(root.Faces()))
    by_handle = {item_handle: cast(cq.Face, face) for item_handle, _, face in records}
    face = by_handle.get(handle)
    if face is None:
        raise SemanticOperationError(f"Unknown host face {handle!r}")
    owners = [
        index
        for index, solid in enumerate(_solids(root))
        if _contains(solid.Faces(), face)
    ]
    if len(owners) != 1:
        raise SemanticOperationError(f"Host face has {len(owners)} solid owners")
    return face, owners[0]


def _solid_and_index(root: cq.Shape, handle: str) -> tuple[cq.Shape, int]:
    solids = _solids(root)
    records = _shape_records("solid", list(root.Solids()))
    by_handle = {
        item_handle: cast(cq.Shape, solid) for item_handle, _, solid in records
    }
    solid = by_handle.get(handle)
    if solid is None:
        raise SemanticOperationError(f"Unknown host solid {handle!r}")
    indices = [
        index
        for index, candidate in enumerate(solids)
        if candidate.wrapped.IsSame(solid.wrapped)
    ]
    if len(indices) != 1:
        raise SemanticOperationError(f"Host solid has {len(indices)} owners")
    return solid, indices[0]


def _contains(items: list[cq.Face], target: cq.Face) -> bool:
    return any(item.wrapped.IsSame(target.wrapped) for item in items)


def _solids(shape: cq.Shape) -> list[cq.Shape]:
    return [cast(cq.Shape, solid) for solid in shape.Solids()]


def _pack(solids: list[cq.Shape]) -> cq.Shape:
    if not solids:
        raise SemanticOperationError("A semantic operation cannot remove every solid")
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _tuple(value: cq.Vector) -> Vector3:
    return (float(value.x), float(value.y), float(value.z))


def _rounded_vector(value: Vector3) -> list[float]:
    return [round(item, 6) for item in value]


def _add(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[0] + right[0],
        left[1] + right[1],
        left[2] + right[2],
    )


def _subtract(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[0] - right[0],
        left[1] - right[1],
        left[2] - right[2],
    )


def _scale(value: Vector3, factor: float) -> Vector3:
    return (value[0] * factor, value[1] * factor, value[2] * factor)


def _dot(left: Vector3, right: Vector3) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _unit(value: Vector3) -> Vector3:
    length = math.sqrt(_dot(value, value))
    if length <= 1e-12:
        raise SemanticOperationError("Cannot derive a stable face-relative axis")
    return _scale(value, 1.0 / length)
