"""Declarative geometric target selection with auditable cardinality."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import cadquery as cq

from pydantic import Field, JsonValue

from .candidate_groups import CandidateGroupError, selected_candidate_target_groups
from .feature_construction import (
    FeatureConstructionRefusal,
    NamedFaceRanking,
    rank_named_faces,
)
from .models import (
    EditTask,
    GeometricFeature,
    GroundedEditTask,
    Operation,
    SceneSnapshot,
    SelectorRank,
    SelectorScope,
    StrictModel,
    TargetSelector,
)
from .edge_semantics import LineEdgeSemantic, resolve_line_edge_semantics

NAMED_FACE_TIE_MARGIN = 1e-6
"""Below this score gap two named-face candidates are one measurement, not a pick.

A named-face score is a convex combination of four components each bounded to
``[0, 1]``, so the gap is dimensionless on that same scale.  Its dominant term is a
dot product of unit face normals, which the kernel resolves to roughly 1e-9, and the
remaining terms are area and extent ratios of comparable precision.  A mirror-symmetric
pair therefore separates only by float noise, several orders below this bound, while a
genuinely different face separates by a visible fraction of the scale — 0.157 on the
first real part measured.  The band between those two regimes is empty, so this bound
catches real ties without ever suppressing a real winner.
"""


class SelectorResolutionError(ValueError):
    """A target query did not resolve uniquely enough to execute."""


class SelectorResolution(StrictModel):
    """Exact current-snapshot handles selected by one target query."""

    handles: tuple[str, ...] = Field(min_length=1)
    candidate_count: int = Field(ge=1)
    rule: str = Field(min_length=1)
    named_face_ranking: dict[str, JsonValue] | None = None


def resolve_selector(
    task: EditTask,
    snapshot: SceneSnapshot,
    selector: TargetSelector,
    operation: Operation | None = None,
) -> SelectorResolution:
    """Resolve a model-authored selector against one current B-rep snapshot."""

    if selector.candidate_group_ids:
        try:
            groups = selected_candidate_target_groups(
                task,
                snapshot,
                selector,
                operation,
            )
        except CandidateGroupError as exc:
            raise SelectorResolutionError(str(exc)) from exc
        if selector.view_markers:
            marker_by_id = _marker_handles(task)
            missing = sorted(set(selector.view_markers) - set(marker_by_id))
            if missing:
                raise SelectorResolutionError(
                    "Unknown candidate-group view markers: " + ", ".join(missing)
                )
            allowed_markers = {
                handle
                for group in groups
                for handle in (
                    *group.marker_handles,
                    *group.context_marker_handles,
                    *group.reference_marker_handles,
                )
            }
            contradictory = [
                marker
                for marker in selector.view_markers
                if marker_by_id[marker] not in allowed_markers
            ]
            if contradictory:
                raise SelectorResolutionError(
                    "View markers contradict selected candidate groups: "
                    + ", ".join(contradictory)
                )
        effective_handles = [
            (
                group.operation_target_handles.get(operation.value)
                or group.member_handles
                if operation is not None
                else group.member_handles
            )
            for group in groups
        ]
        handles = tuple(
            dict.fromkeys(
                handle
                for group_handles in effective_handles
                for handle in group_handles
            )
        )
        if not handles:
            raise SelectorResolutionError(
                "Selected candidate groups contain no targets"
            )
        if selector.count is not None and selector.count != len(handles):
            raise SelectorResolutionError(
                f"Candidate-group selector declared {selector.count} targets but "
                f"the frozen groups contain {len(handles)} exact members."
            )
        if (
            "scope" in selector.model_fields_set
            and selector.scope == SelectorScope.SINGLE
            and len(handles) != 1
        ):
            raise SelectorResolutionError(
                "A single candidate-group selector must contain exactly one member; "
                f"the frozen groups contain {len(handles)}."
            )
        return SelectorResolution(
            handles=handles,
            candidate_count=len(handles),
            rule=(
                "source_frozen_candidate_groups="
                + ",".join(group.group_id for group in groups)
                + f"; exact_members={len(handles)}"
            ),
        )

    features = [
        feature for feature in snapshot.features if feature.kind == selector.kind
    ]
    source_ref_by_handle, handle_by_source_ref = _source_refs(snapshot)
    marker_by_id = _marker_handles(task)

    if (
        selector.corner_kind is not None
        or selector.exterior_only
        or selector.shared_support_rank_by is not None
    ):
        imported = _import_root_shape(snapshot, purpose="semantic edge selection")
        descriptors = list(
            resolve_line_edge_semantics(
                imported,
                dominant_axis=selector.axis_dimension,
                exterior_only=selector.exterior_only,
            )
        )
        if selector.corner_kind is not None:
            descriptors = [
                item for item in descriptors if item.corner_kind == selector.corner_kind
            ]
        if selector.shared_support_rank_by == "largest_area":
            descriptors = _largest_shared_support_group(descriptors, snapshot)
        semantic_handles = {item.handle for item in descriptors}
        features = [
            feature for feature in features if feature.handle in semantic_handles
        ]

    if selector.view_markers:
        allowed = {
            marker_by_id[marker]
            for marker in selector.view_markers
            if marker in marker_by_id
        }
        missing = sorted(set(selector.view_markers) - set(marker_by_id))
        if missing:
            raise SelectorResolutionError("Unknown view markers: " + ", ".join(missing))
        features = [feature for feature in features if feature.handle in allowed]

    if selector.source_refs:
        allowed = {
            handle_by_source_ref[source_ref]
            for source_ref in selector.source_refs
            if source_ref in handle_by_source_ref
        }
        missing = sorted(set(selector.source_refs) - set(handle_by_source_ref))
        if missing:
            raise SelectorResolutionError(
                "Unknown solid source refs: " + ", ".join(missing)
            )
        features = [feature for feature in features if feature.handle in allowed]

    if selector.owner_source_refs:
        owner_handles = {
            handle_by_source_ref[source_ref]
            for source_ref in selector.owner_source_refs
            if source_ref in handle_by_source_ref
        }
        missing = sorted(set(selector.owner_source_refs) - set(handle_by_source_ref))
        if missing:
            raise SelectorResolutionError(
                "Unknown owner source refs: " + ", ".join(missing)
            )
        if selector.kind == "solid":
            features = [
                feature for feature in features if feature.handle in owner_handles
            ]
        else:
            features = [
                feature
                for feature in features
                if owner_handles.intersection(feature.owner_solid_handles)
            ]

    excluded_handles = {
        marker_by_id[marker]
        for marker in selector.exclude_view_markers
        if marker in marker_by_id
    }
    excluded_handles.update(
        handle_by_source_ref[source_ref]
        for source_ref in selector.exclude_source_refs
        if source_ref in handle_by_source_ref
    )
    features = [
        feature for feature in features if feature.handle not in excluded_handles
    ]

    if selector.geometry_type is not None:
        expected = selector.geometry_type.upper()
        features = [
            feature for feature in features if feature.geometry_type.upper() == expected
        ]
    if selector.axis_dimension is not None:
        features = [
            feature
            for feature in features
            if _dominant_axis(feature) == selector.axis_dimension
        ]
    if selector.center_near_xyz_mm is not None:
        features = [
            feature
            for feature in features
            if _distance(feature.center_xyz_mm, selector.center_near_xyz_mm)
            <= selector.center_tolerance_mm
        ]
    if selector.bbox_size_near_xyz_mm is not None:
        features = [
            feature
            for feature in features
            if all(
                abs(actual - expected) <= selector.size_tolerance_mm
                for actual, expected in zip(
                    feature.bbox_size_xyz_mm,
                    selector.bbox_size_near_xyz_mm,
                    strict=True,
                )
            )
        ]
    if selector.radius_mm is not None:
        features = [
            feature
            for feature in features
            if feature.radius_mm is not None
            and math.isclose(
                feature.radius_mm,
                selector.radius_mm,
                rel_tol=0.0,
                abs_tol=selector.radius_tolerance_mm,
            )
        ]

    if not features:
        raise SelectorResolutionError(
            f"Selector found no {selector.kind} features in the current snapshot."
        )

    root = (
        _import_root_shape(snapshot, purpose="named-face ranking")
        if selector.named_face_term is not None
        else None
    )
    ranked, named_ranking = _rank(features, selector, root=root)
    candidate_count = len(ranked)
    if selector.scope == SelectorScope.SINGLE:
        if (
            selector.rank_by is None
            and selector.named_face_term is None
            and candidate_count != 1
        ):
            raise SelectorResolutionError(
                f"Single selector remained ambiguous across {candidate_count} features; "
                "add a marker, geometric filter, rank_by, or named_face_term."
            )
        selected = ranked[:1]
    elif selector.scope == SelectorScope.MULTIPLE:
        assert selector.count is not None
        if candidate_count < selector.count:
            raise SelectorResolutionError(
                f"Selector requested {selector.count} features but found {candidate_count}."
            )
        selected = ranked[: selector.count]
    else:
        selected = ranked

    if (
        named_ranking is not None
        and len(selected) == 1
        and candidate_count > 1
        and named_ranking.winning_margin < NAMED_FACE_TIE_MARGIN
    ):
        winner, runner = named_ranking.ranked[0], named_ranking.ranked[1]
        raise SelectorResolutionError(
            f"Named face term {selector.named_face_term!r} tied "
            f"{winner.handle} (score {winner.score:.9f}) with "
            f"{runner.handle} (score {runner.score:.9f}) within "
            f"{NAMED_FACE_TIE_MARGIN:g}; the term cannot separate them. "
            "Add a marker, geometric filter, or a more specific face term."
        )

    rule_parts = [f"kind={selector.kind}", f"scope={selector.scope.value}"]
    if selector.rank_by is not None:
        rule_parts.append(f"rank={selector.rank_by.value}")
    if named_ranking is not None:
        rule_parts.append(f"named_face_term={named_ranking.term}")
        rule_parts.append(f"named_face_margin={named_ranking.winning_margin:.6f}")
    if selector.corner_kind is not None:
        rule_parts.append(f"corner={selector.corner_kind}")
    if selector.exterior_only:
        rule_parts.append("exterior_only=true")
    if selector.shared_support_rank_by is not None:
        rule_parts.append(f"shared_support_rank={selector.shared_support_rank_by}")
    if selector.defer_to_runtime:
        rule_parts.append("deferred_runtime=true")
    selected_refs = [
        source_ref_by_handle[feature.handle]
        for feature in selected
        if feature.handle in source_ref_by_handle
    ]
    if selected_refs:
        rule_parts.append("refs=" + ",".join(selected_refs))
    return SelectorResolution(
        handles=tuple(feature.handle for feature in selected),
        candidate_count=candidate_count,
        rule="; ".join(rule_parts),
        named_face_ranking=(
            named_ranking.as_json() if named_ranking is not None else None
        ),
    )


def _import_root_shape(snapshot: SceneSnapshot, *, purpose: str) -> cq.Shape:
    """Load the snapshot's B-rep once, for the one filter that needs the kernel.

    Every caller is a path that cannot be answered from the recorded feature table
    alone; a selector that never reaches one of those paths must never reach this.
    """

    source_path = Path(snapshot.source_path)
    imported = cq.importers.importStep(str(source_path)).val()
    if not isinstance(imported, cq.Shape):
        raise SelectorResolutionError(
            f"Could not import the current B-rep for {purpose}."
        )
    return imported


def _largest_shared_support_group(
    descriptors: list[LineEdgeSemantic],
    snapshot: SceneSnapshot,
) -> list[LineEdgeSemantic]:
    """Return edges sharing the largest canonical planar support relation."""

    faces = {
        feature.handle: feature
        for feature in snapshot.features
        if feature.kind == "face"
        and feature.geometry_type == "PLANE"
        and feature.direction_xyz is not None
    }
    plane_by_handle: dict[str, tuple[float, float, float, float]] = {}
    for handle, feature in faces.items():
        assert feature.direction_xyz is not None
        plane_by_handle[handle] = _canonical_plane(
            feature.direction_xyz,
            feature.center_xyz_mm,
        )
    groups: dict[tuple[float, float, float, float], list[LineEdgeSemantic]] = {}
    for descriptor in descriptors:
        for support_handle in descriptor.support_face_handles:
            plane = plane_by_handle.get(support_handle)
            if plane is not None:
                groups.setdefault(plane, []).append(descriptor)
    if not groups:
        return []
    area_by_plane: dict[tuple[float, float, float, float], float] = {}
    for handle, feature in faces.items():
        plane = plane_by_handle[handle]
        area_by_plane[plane] = area_by_plane.get(plane, 0.0) + float(
            feature.area_mm2 or 0.0
        )
    eligible = [(plane, items) for plane, items in groups.items() if len(items) >= 2]
    if not eligible:
        return []
    _, selected = max(
        eligible,
        key=lambda item: (area_by_plane.get(item[0], 0.0), item[0]),
    )
    return sorted(selected, key=lambda item: item.handle)


def _canonical_plane(
    normal: tuple[float, float, float],
    point: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    length = math.sqrt(sum(value * value for value in normal))
    unit = tuple(value / length for value in normal)
    first = next((value for value in unit if abs(value) > 1e-8), 1.0)
    if first < 0.0:
        unit = tuple(-value for value in unit)
    offset = sum(
        axis * coordinate for axis, coordinate in zip(unit, point, strict=True)
    )
    return (
        round(unit[0], 6),
        round(unit[1], 6),
        round(unit[2], 6),
        round(offset, 4),
    )


def _source_refs(
    snapshot: SceneSnapshot,
) -> tuple[dict[str, str], dict[str, str]]:
    solids = [feature for feature in snapshot.features if feature.kind == "solid"]
    ref_by_handle = {
        feature.handle: f"S{index:03d}" for index, feature in enumerate(solids, start=1)
    }
    return ref_by_handle, {value: key for key, value in ref_by_handle.items()}


def _marker_handles(task: EditTask) -> dict[str, str]:
    raw = (
        task.grounding.planner_markers
        if isinstance(task, GroundedEditTask)
        else task.metadata.get("planner_markers")
    )
    if not isinstance(raw, (list, tuple)):
        return {}
    output: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        marker_id = item.get("marker_id")
        handle = item.get("handle")
        if isinstance(marker_id, str) and isinstance(handle, str):
            output[marker_id] = handle
    return output


def _rank(
    features: Iterable[GeometricFeature],
    selector: TargetSelector,
    *,
    root: cq.Shape | None = None,
) -> tuple[list[GeometricFeature], NamedFaceRanking | None]:
    """Order the surviving candidates, and return the evidence that ordered them.

    ``root`` is the loaded B-rep, and is required only by the named-face term; every
    other order is answered from the recorded feature table, so the caller passes
    ``None`` and no geometry is read.
    """

    items = list(features)
    if selector.named_face_term is not None:
        return _named_face_rank(items, selector, root)
    rank = selector.rank_by
    if rank is None:
        return sorted(items, key=lambda feature: feature.handle), None
    if rank == SelectorRank.LARGEST_VOLUME:
        return _numeric_rank(items, "volume_mm3", reverse=True), None
    if rank == SelectorRank.SMALLEST_VOLUME:
        return _numeric_rank(items, "volume_mm3"), None
    if rank == SelectorRank.LARGEST_AREA:
        return _numeric_rank(items, "area_mm2", reverse=True), None
    if rank == SelectorRank.SMALLEST_AREA:
        return _numeric_rank(items, "area_mm2"), None
    if rank == SelectorRank.LONGEST:
        return _numeric_rank(items, "length_mm", reverse=True), None
    if rank == SelectorRank.SHORTEST:
        return _numeric_rank(items, "length_mm"), None
    if rank == SelectorRank.NEAREST_CENTER:
        target_center = selector.center_near_xyz_mm
        if target_center is None:
            raise SelectorResolutionError(
                "rank_by=nearest_center requires center_near_xyz_mm."
            )
        return (
            sorted(
                items,
                key=lambda feature: (
                    _distance(feature.center_xyz_mm, target_center),
                    feature.handle,
                ),
            ),
            None,
        )
    axis_ranks = {
        SelectorRank.MIN_X: (0, False),
        SelectorRank.MAX_X: (0, True),
        SelectorRank.MIN_Y: (1, False),
        SelectorRank.MAX_Y: (1, True),
        SelectorRank.MIN_Z: (2, False),
        SelectorRank.MAX_Z: (2, True),
    }
    axis, reverse = axis_ranks[rank]
    return (
        sorted(
            items,
            key=lambda feature: (feature.center_xyz_mm[axis], feature.handle),
            reverse=reverse,
        ),
        None,
    )


def _named_face_rank(
    items: list[GeometricFeature],
    selector: TargetSelector,
    root: cq.Shape | None,
) -> tuple[list[GeometricFeature], NamedFaceRanking]:
    """Order the surviving faces by an object-relative face word such as "back".

    The already-filtered handles are the candidate set, so the ranking and the
    selector can never disagree about what was in contention.
    """

    term = selector.named_face_term
    assert term is not None
    if root is None:
        raise SelectorResolutionError(
            "Ranking by a named face term requires the current B-rep, which was "
            "not loaded for this selector."
        )
    handles = [feature.handle for feature in items]
    outcome = rank_named_faces(root, term, candidate_handles=handles)
    if isinstance(outcome, FeatureConstructionRefusal):
        raise SelectorResolutionError(outcome.describe())
    position = {score.handle: index for index, score in enumerate(outcome.ranked)}
    unranked = sorted(handle for handle in handles if handle not in position)
    if unranked:
        raise SelectorResolutionError(
            f"Named face term {term!r} scored no face for candidates "
            + ", ".join(unranked)
            + "; the snapshot and its source B-rep disagree."
        )
    return sorted(items, key=lambda feature: position[feature.handle]), outcome


def _numeric_rank(
    features: list[GeometricFeature],
    attribute: str,
    *,
    reverse: bool = False,
) -> list[GeometricFeature]:
    usable = [
        feature for feature in features if getattr(feature, attribute) is not None
    ]
    if not usable:
        raise SelectorResolutionError(f"No candidates expose {attribute} for ranking.")
    return sorted(
        usable,
        key=lambda feature: (float(getattr(feature, attribute)), feature.handle),
        reverse=reverse,
    )


def _dominant_axis(feature: GeometricFeature) -> str:
    vector = feature.direction_xyz or feature.bbox_size_xyz_mm
    index = max(range(3), key=lambda item: abs(vector[item]))
    return ("x", "y", "z")[index]


def _distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))
