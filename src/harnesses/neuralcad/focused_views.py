"""Deterministic, redacted target-focused source-view boards.

The public result deliberately contains opaque candidate-group and marker IDs only.
Exact source handles are used transiently to ask the existing grounded renderer for
overlays, but never appear in the returned packet or its JSON artifact.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from PIL import Image, ImageDraw
from pydantic import Field, model_validator

from .grounded_views import (
    MAX_MARKERS_PER_IMAGE,
    CameraSpec,
    GroundedView,
    ProjectedMarker,
    build_grounded_view_packet,
    canonical_camera_set,
)
from .level_reconstruction import interior_face_witnesses
from .active_perception import FocusGroundingError, FocusRender
from .models import (
    CandidateTargetGroup,
    EditTask,
    GeometricFeature,
    SceneSnapshot,
    StrictModel,
)
from .observer import _shape_records
from .trace import file_sha256

MAX_FOCUSED_VIEWS = 3
MAX_FOCUS_MARKERS = 14
FOCUS_RENDER_SIZE_PX = 512
FOCUS_BOARD_SIZE_PX = 768
CONTEXT_INSET_SIZE_PX = 180
CONTEXT_INSET_MARGIN_PX = 16
MIN_CROP_SIZE_PX = 160
CROP_MARGIN_PX = 48
MAX_CROP_FRACTION = 0.75
MarkerRole = Literal["target", "reference", "context"]
ROLE_PRIORITY: dict[MarkerRole, int] = {"target": 0, "reference": 1, "context": 2}
GROUP_COLOR_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.95, 0.38, 0.02),
    (0.02, 0.47, 0.95),
    (0.05, 0.65, 0.31),
    (0.58, 0.25, 0.88),
    (0.86, 0.18, 0.43),
    (0.04, 0.62, 0.70),
)


class PixelBounds(StrictModel):
    """An integer rectangle in pixels, with no source-geometry coordinates."""

    x_px: int = Field(ge=0)
    y_px: int = Field(ge=0)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)


class FocusMarkerVisibility(StrictModel):
    """One opaque marker's visibility in a focused board."""

    marker_id: str = Field(pattern=r"^C\d{2}$")
    group_ids: tuple[str, ...] = Field(min_length=1)
    roles: tuple[MarkerRole, ...] = Field(min_length=1)
    visible_in_parent: bool
    visible_in_crop: bool


class FocusedViewRecord(StrictModel):
    """One model-safe focus board derived from a canonical source view."""

    rank: int = Field(ge=1)
    ranking_score: float
    group_ids: tuple[str, ...] = Field(min_length=1)
    image_path: str
    image_sha256: str = Field(min_length=64, max_length=64)
    parent_camera: str = Field(min_length=1)
    crop_bounds: PixelBounds
    context_inset_bounds: PixelBounds
    marker_visibility: tuple[FocusMarkerVisibility, ...] = Field(
        min_length=1, max_length=MAX_MARKERS_PER_IMAGE
    )
    deferred_marker_ids: tuple[str, ...] = ()


class PrunedFocusGroup(StrictModel):
    """One requested group no rendered view could show, and why."""

    group_id: str = Field(min_length=1)
    reason_code: Literal["no_visible_focus_marker"] = "no_visible_focus_marker"
    reason: str = Field(min_length=1)
    inspected_view_count: int = Field(ge=0)


class FocusedViewPacket(StrictModel):
    """Bounded, redacted focused evidence for an active-perception round.

    ``group_ids`` names every group the batch was asked about; ``pruned_groups``
    names the ones with no visible marker in any rendered view.  Keeping both
    stops a partial board set from reading as a complete one.
    """

    request_id: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    group_ids: tuple[str, ...] = Field(min_length=1)
    max_views: int = Field(ge=1, le=MAX_FOCUSED_VIEWS)
    views: tuple[FocusedViewRecord, ...] = Field(
        min_length=1, max_length=MAX_FOCUSED_VIEWS
    )
    pruned_groups: tuple[PrunedFocusGroup, ...] = ()

    @model_validator(mode="after")
    def validate_pruned_groups(self) -> FocusedViewPacket:
        pruned = [item.group_id for item in self.pruned_groups]
        if len(pruned) != len(set(pruned)):
            raise ValueError("Pruned focus groups must be unique")
        if not set(pruned).issubset(self.group_ids):
            raise ValueError("Pruned focus groups must be requested groups")
        boarded = {group_id for view in self.views for group_id in view.group_ids}
        if boarded.intersection(pruned):
            raise ValueError("A pruned focus group cannot also hold a board")
        return self


class TargetFitFocusRenderer:
    """Adapt deterministic focus boards to the active-perception renderer seam."""

    name = "deterministic-target-fit-focus-renderer"

    def __init__(self, *, max_views: int = 3) -> None:
        if not 1 <= max_views <= MAX_FOCUSED_VIEWS:
            raise ValueError(f"max_views must be between 1 and {MAX_FOCUSED_VIEWS}")
        self._max_views = max_views

    def render(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        groups: tuple[CandidateTargetGroup, ...],
        output_dir: Path,
    ) -> tuple[FocusRender, ...]:
        packet = build_focused_view_packet(
            task,
            snapshot,
            groups,
            output_dir / "target_fit",
            max_views=self._max_views,
        )
        return tuple(
            FocusRender(
                name=f"focus_{view.rank:02d}_{view.parent_camera}",
                parent_view_name=view.parent_camera,
                image_path=view.image_path,
                group_ids=view.group_ids,
            )
            for view in packet.views
        )


def build_focused_view_packet(
    task: EditTask,
    snapshot: SceneSnapshot,
    selected_groups: Sequence[CandidateTargetGroup],
    output_dir: Path,
    *,
    max_views: int = MAX_FOCUSED_VIEWS,
) -> FocusedViewPacket:
    """Render bounded target crops with an inset of each parent canonical view.

    The renderer is intentionally source-only.  It validates the supplied snapshot
    and groups before creating any artifact, then delegates canonical rendering and
    marker projection to :func:`build_grounded_view_packet`.
    """

    groups, target_handles, marker_associations = _validate_request(
        task,
        snapshot,
        selected_groups,
        max_views,
    )
    resolved_output = output_dir.expanduser().resolve()
    if resolved_output.exists():
        raise FileExistsError(
            f"Focused-view output directory must be new: {resolved_output}"
        )
    resolved_output.mkdir(parents=True, exist_ok=False)
    group_colors = {
        group.group_id: GROUP_COLOR_PALETTE[index % len(GROUP_COLOR_PALETTE)]
        for index, group in enumerate(groups)
    }

    grounded = build_grounded_view_packet(
        task,
        target_camera_set(task, groups),
        resolved_output / "canonical",
        marker_mode="handles",
        candidate_handles=target_handles,
        candidate_colors_rgb=tuple(
            _association_color(marker_associations[handle], group_colors)
            for handle in target_handles
        ),
        candidate_anchor_xyz=_focus_anchor_points(task, target_handles),
        width=FOCUS_RENDER_SIZE_PX,
        height=FOCUS_RENDER_SIZE_PX,
        snapshot=snapshot,
    )
    if (
        grounded.source_sha256 != snapshot.source_sha256
        or file_sha256(task.step_path.expanduser().resolve()) != snapshot.source_sha256
    ):
        raise ValueError("Source STEP changed during focused-view rendering")
    marker_handle_by_id = {
        marker.marker_id: marker.handle for marker in grounded.candidates
    }
    selection = _focus_view_choices(
        grounded.views,
        groups,
        target_handles,
        marker_associations,
        max_views,
    )
    if selection.pruned:
        fallback = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            resolved_output / "canonical_fallback",
            marker_mode="handles",
            candidate_handles=target_handles,
            candidate_colors_rgb=tuple(
                _association_color(marker_associations[handle], group_colors)
                for handle in target_handles
            ),
            candidate_anchor_xyz=_focus_anchor_points(task, target_handles),
            width=FOCUS_RENDER_SIZE_PX,
            height=FOCUS_RENDER_SIZE_PX,
            snapshot=snapshot,
        )
        selection = _focus_view_choices(
            (*grounded.views, *fallback.views),
            groups,
            target_handles,
            marker_associations,
            max_views,
        )
    choices = selection.choices
    if not choices:
        pruned_ids = tuple(item.group_id for item in selection.pruned)
        raise FocusGroundingError(
            "No selected candidate group has a visible focus marker in any "
            "target or canonical source view: " + ", ".join(pruned_ids),
            group_ids=pruned_ids,
        )

    group_ids = tuple(group.group_id for group in groups)
    records: list[FocusedViewRecord] = []
    for rank, (score, view, view_group_ids, view_handles, slice_index) in enumerate(
        choices, start=1
    ):
        if view.grounded_path is None:
            raise RuntimeError("Focused views require grounded source overlays")
        target_path = Path(view.grounded_path).with_name(
            Path(view.grounded_path).name.replace("_handles.png", "_targets.png")
        )
        parent_path = target_path if target_path.is_file() else Path(view.plain_path)
        parent = Image.open(parent_path).convert("RGB")
        view_markers = tuple(
            marker for marker in view.projected_markers if marker.handle in view_handles
        )
        visible_groups = set(view_group_ids)
        associations_by_id = {
            marker.marker_id: tuple(
                (group_id, role)
                for group_id, role in marker_associations[
                    marker_handle_by_id[marker.marker_id]
                ]
                if group_id in visible_groups
            )
            for marker in view_markers
        }
        markers, deferred_marker_ids = _board_markers(
            view_markers,
            slice_index,
            associations_by_id,
        )
        view_associations = {
            marker.marker_id: associations_by_id[marker.marker_id] for marker in markers
        }
        marker_groups_by_id = {
            marker_id: tuple(sorted({group_id for group_id, _ in associations}))
            for marker_id, associations in view_associations.items()
        }
        marker_roles_by_id = {
            marker_id: tuple(sorted({role for _, role in associations}))
            for marker_id, associations in view_associations.items()
        }
        marker_labels_by_id = {
            marker_id: tuple(
                f"{group_id}/{_role_label(role)}" for group_id, role in associations
            )
            for marker_id, associations in view_associations.items()
        }
        crop_bounds = _crop_bounds(parent.width, parent.height, markers)
        filename = f"{rank:02d}_{view.camera.spec.name}_focus.png"
        destination = resolved_output / filename
        inset_bounds = _write_focus_board(
            parent,
            crop_bounds,
            destination,
            view_group_ids,
            markers,
            marker_groups_by_id,
            marker_labels_by_id,
            group_colors,
        )
        records.append(
            FocusedViewRecord(
                rank=rank,
                ranking_score=score,
                group_ids=view_group_ids,
                image_path=str(destination),
                image_sha256=file_sha256(destination),
                parent_camera=view.camera.spec.name,
                crop_bounds=crop_bounds,
                context_inset_bounds=inset_bounds,
                deferred_marker_ids=deferred_marker_ids,
                marker_visibility=tuple(
                    FocusMarkerVisibility(
                        marker_id=marker.marker_id,
                        group_ids=marker_groups_by_id[marker.marker_id],
                        roles=marker_roles_by_id[marker.marker_id],
                        visible_in_parent=marker.visible,
                        visible_in_crop=_contains(crop_bounds, marker.u_px, marker.v_px)
                        and marker.visible,
                    )
                    for marker in markers
                ),
            )
        )
    packet = FocusedViewPacket(
        request_id=task.request_id,
        source_sha256=snapshot.source_sha256,
        group_ids=group_ids,
        max_views=max_views,
        views=tuple(records),
        pruned_groups=selection.pruned,
    )
    (resolved_output / "packet.json").write_text(
        json.dumps(packet.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return packet


def _validate_request(
    task: EditTask,
    snapshot: SceneSnapshot,
    selected_groups: Sequence[CandidateTargetGroup],
    max_views: int,
) -> tuple[
    tuple[CandidateTargetGroup, ...],
    tuple[str, ...],
    dict[str, tuple[tuple[str, MarkerRole], ...]],
]:
    if isinstance(max_views, bool) or not isinstance(max_views, int):
        raise ValueError("max_views must be an integer")
    if not 1 <= max_views <= MAX_FOCUSED_VIEWS:
        raise ValueError(
            f"max_views must be between 1 and {MAX_FOCUSED_VIEWS}, got {max_views}"
        )
    source_path = task.step_path.expanduser().resolve()
    if file_sha256(source_path) != snapshot.source_sha256:
        raise ValueError("Scene snapshot is stale for the task source")
    if not selected_groups:
        raise ValueError("At least one selected candidate target group is required")

    groups = tuple(sorted(selected_groups, key=lambda group: group.group_id))
    group_ids = [group.group_id for group in groups]
    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Selected candidate target groups must have unique IDs")

    feature_by_handle = {feature.handle: feature for feature in snapshot.features}
    marker_associations: dict[
        str,
        set[tuple[str, MarkerRole]],
    ] = {}
    for group in groups:
        if not group.member_handles:
            raise ValueError(f"Candidate target group {group.group_id!r} is empty")
        if group.source_sha256 != snapshot.source_sha256:
            raise ValueError(
                f"Candidate target group {group.group_id!r} belongs to a stale source"
            )
        for handle in group.member_handles:
            feature = feature_by_handle.get(handle)
            if feature is None:
                raise ValueError(
                    f"Candidate target group {group.group_id!r} has unknown members"
                )
            if feature.kind != group.member_kind:
                raise ValueError(
                    f"Candidate target group {group.group_id!r} has wrong-kind members"
                )
        focus_handles = group.marker_handles or group.member_handles
        if any(handle not in feature_by_handle for handle in focus_handles):
            raise ValueError(
                f"Candidate target group {group.group_id!r} has unknown focus markers"
            )
        if any(handle not in group.member_handles for handle in group.marker_handles):
            raise ValueError(
                f"Candidate target group {group.group_id!r} has non-member focus markers"
            )
        for handle in focus_handles:
            marker_associations.setdefault(handle, set()).add(
                (group.group_id, "target")
            )
        if any(handle not in feature_by_handle for handle in group.context_handles):
            raise ValueError(
                f"Candidate target group {group.group_id!r} has unknown context"
            )
        context_focus_handles = (
            group.context_marker_handles or group.context_handles[:1]
        )
        for handle in context_focus_handles:
            marker_associations.setdefault(handle, set()).add(
                (group.group_id, "context")
            )
        if any(handle not in feature_by_handle for handle in group.reference_handles):
            raise ValueError(
                f"Candidate target group {group.group_id!r} has unknown references"
            )
        reference_focus_handles = (
            group.reference_marker_handles or group.reference_handles[:1]
        )
        for handle in reference_focus_handles:
            marker_associations.setdefault(handle, set()).add(
                (group.group_id, "reference")
            )

    extra_lists: list[
        tuple[
            str,
            MarkerRole,
            tuple[str, ...],
        ]
    ] = []
    for group in groups:
        if not group.reference_handles:
            continue
        extra_lists.extend(
            (
                (
                    group.group_id,
                    "target",
                    _diverse_focus_handles(
                        group.member_handles,
                        group.marker_handles,
                        feature_by_handle,
                    ),
                ),
                (
                    group.group_id,
                    "reference",
                    _diverse_focus_handles(
                        group.reference_handles,
                        group.reference_marker_handles,
                        feature_by_handle,
                    ),
                ),
            )
        )
    depth = 0
    while len(marker_associations) < MAX_FOCUS_MARKERS:
        progressed = False
        for group_id, role, handles in extra_lists:
            if depth >= len(handles):
                continue
            progressed = True
            handle = handles[depth]
            marker_associations.setdefault(handle, set()).add((group_id, role))
            if len(marker_associations) == MAX_FOCUS_MARKERS:
                break
        if not progressed:
            break
        depth += 1

    target_handles = tuple(
        feature.handle
        for feature in snapshot.features
        if feature.handle in marker_associations
    )
    if len(target_handles) > MAX_FOCUS_MARKERS:
        raise ValueError(
            "Selected candidate target groups exceed the 14-marker focus budget"
        )
    ordered_associations = {
        handle: tuple(sorted(associations))
        for handle, associations in marker_associations.items()
    }
    return groups, target_handles, ordered_associations


def _diverse_focus_handles(
    handles: tuple[str, ...],
    declared: tuple[str, ...],
    feature_by_handle: dict[str, GeometricFeature],
) -> tuple[str, ...]:
    """Order extra markers from the opposite spatial extreme inward."""

    if not handles:
        return ()
    anchor_handle = declared[0] if declared else handles[0]
    anchor = feature_by_handle[anchor_handle].center_xyz_mm
    return tuple(
        sorted(
            (handle for handle in handles if handle not in declared),
            key=lambda handle: (
                -math.dist(
                    anchor,
                    feature_by_handle[handle].center_xyz_mm,
                ),
                handle,
            ),
        )
    )


def _rank_views(
    views: Sequence[GroundedView],
    target_handles: Sequence[str],
    *,
    relational: bool = False,
) -> list[tuple[float, GroundedView]]:
    """Rank target-aligned views by coverage, legibility, and separation."""

    targets = set(target_handles)
    ranked: list[tuple[float, GroundedView]] = []
    for view in views:
        visible = [
            marker
            for marker in view.projected_markers
            if marker.handle in targets and marker.visible
        ]
        if not visible:
            continue
        spread = _projected_spread(visible)
        relation_bonus = (
            1_000_000.0
            if relational
            and view.camera.spec.name
            in {
                "relation_target_side",
                "relation_reference_side",
                "relation_oblique",
            }
            else 0.0
        )
        score = round(relation_bonus + len(visible) * 1000.0 + spread, 6)
        ranked.append((score, view))
    ranked.sort(key=lambda item: (-item[0], item[1].camera.spec.sequence_index))
    return ranked


_FocusChoice = tuple[float, GroundedView, tuple[str, ...], tuple[str, ...], int]


class _FocusSelection(NamedTuple):
    """The boards a focus batch can draw, and the groups it had to drop."""

    choices: list[_FocusChoice]
    pruned: tuple[PrunedFocusGroup, ...]


def _focus_view_choices(
    views: Sequence[GroundedView],
    groups: tuple[CandidateTargetGroup, ...],
    marker_handles: tuple[str, ...],
    marker_associations: dict[
        str,
        tuple[tuple[str, MarkerRole], ...],
    ],
    max_views: int,
) -> _FocusSelection:
    """Give each competing group a visible board instead of faking coverage.

    A group whose markers are invisible in every ranked view is dropped from the
    batch and recorded, rather than aborting groups that do have a board: one
    unreachable candidate used to cost the whole set, including the candidate the
    judge preferred.  Dropping is the only difference from an un-pruned pass:
    every group that ranks at all is scored over exactly the same views, in the
    same order, at the same batch position, so a prune cannot move a board that
    would have existed anyway.

    The last element of a choice is the marker slice each board shows.  Competing
    groups all take their own first slice; one group's ranked boards walk further
    slices so a capped board never hides a candidate that no other board shows.
    """

    inspected = len(views)
    if len(groups) > 1:
        if len(groups) > max_views:
            raise ValueError("Competing candidate groups require one focused view each")
        choices: list[_FocusChoice] = []
        pruned: list[PrunedFocusGroup] = []
        for index, group in enumerate(groups, start=1):
            handles = tuple(
                handle
                for handle in marker_handles
                if any(
                    group_id == group.group_id
                    for group_id, _ in marker_associations[handle]
                )
            )
            target_handles = tuple(
                handle
                for handle in handles
                if (group.group_id, "target") in marker_associations[handle]
            )
            ranked = _group_ranked_views(
                views,
                group,
                index,
                target_handles,
                marker_associations,
            )
            if not ranked:
                pruned.append(_pruned_group(group.group_id, inspected))
                continue
            score, view = ranked[0]
            choices.append((score, view, (group.group_id,), handles, 1))
        return _FocusSelection(choices, tuple(pruned))

    relational = bool(groups[0].reference_handles)
    ranked = _rank_views(views, marker_handles, relational=relational)
    if not ranked:
        return _FocusSelection([], (_pruned_group(groups[0].group_id, inspected),))
    return _FocusSelection(
        [
            (score, view, (groups[0].group_id,), marker_handles, slice_index)
            for slice_index, (score, view) in enumerate(ranked[:max_views], start=1)
        ],
        (),
    )


def _pruned_group(group_id: str, inspected_view_count: int) -> PrunedFocusGroup:
    return PrunedFocusGroup(
        group_id=group_id,
        reason_code="no_visible_focus_marker",
        reason=(
            "No rendered target or canonical view shows a visible focus marker "
            "for this candidate group."
        ),
        inspected_view_count=inspected_view_count,
    )


def _group_ranked_views(
    views: Sequence[GroundedView],
    group: CandidateTargetGroup,
    index: int,
    target_handles: tuple[str, ...],
    marker_associations: dict[
        str,
        tuple[tuple[str, MarkerRole], ...],
    ],
) -> list[tuple[float, GroundedView]]:
    """Rank one competing group's boards, preferring its own comparison cameras.

    ``index`` is the group's position in the batch that named the cameras, so it
    must stay tied to the original ordering even when an earlier group is pruned.
    """

    ranked = _rank_views(
        views,
        target_handles,
        relational=bool(group.reference_handles),
    )
    own_camera_prefix = f"candidate_{index:02d}_"
    own_camera_views = [
        item
        for item in ranked
        if item[1].camera.spec.name.startswith(own_camera_prefix)
    ]
    if own_camera_views:
        ranked = own_camera_views
    if group.reference_handles:
        joint_relation_views = [
            item
            for item in ranked
            if _visible_relation_roles(
                item[1],
                group.group_id,
                marker_associations,
            )
        ]
        if joint_relation_views:
            ranked = joint_relation_views
    return ranked


def _board_markers(
    markers: Sequence[ProjectedMarker],
    rank: int,
    associations_by_id: dict[str, tuple[tuple[str, MarkerRole], ...]],
) -> tuple[tuple[ProjectedMarker, ...], tuple[str, ...]]:
    """Give one board at most three markers and record the deferred remainder.

    Milestone 3B measured a -0.25 grounding main effect for dense overlays, so the
    surplus candidates move to a further board instead of crowding this one.  Board
    rank selects which slice is shown, which keeps every marker reachable across the
    ranked boards of a single-group focus.
    """

    ordered = [
        *_priority_order(
            [marker for marker in markers if marker.visible], associations_by_id
        ),
        *_priority_order(
            [marker for marker in markers if not marker.visible], associations_by_id
        ),
    ]
    chunks = [
        tuple(ordered[start : start + MAX_MARKERS_PER_IMAGE])
        for start in range(0, len(ordered), MAX_MARKERS_PER_IMAGE)
    ]
    if not chunks:
        return (), ()
    drawable = [
        chunk for chunk in chunks if any(marker.visible for marker in chunk)
    ] or chunks[:1]
    chosen = drawable[(max(rank, 1) - 1) % len(drawable)]
    shown = {marker.marker_id for marker in chosen}
    deferred = tuple(
        marker.marker_id for marker in ordered if marker.marker_id not in shown
    )
    return chosen, deferred


def _priority_order(
    markers: Sequence[ProjectedMarker],
    associations_by_id: dict[str, tuple[tuple[str, MarkerRole], ...]],
) -> list[ProjectedMarker]:
    """Round-robin target, reference, and context so one board stays legible."""

    buckets: dict[int, list[ProjectedMarker]] = {}
    for marker in markers:
        roles = [
            role for _group_id, role in associations_by_id.get(marker.marker_id, ())
        ]
        priority = min(
            (ROLE_PRIORITY[role] for role in roles),
            default=len(ROLE_PRIORITY),
        )
        buckets.setdefault(priority, []).append(marker)
    for bucket in buckets.values():
        bucket.sort(key=lambda marker: marker.marker_id)
    ordered: list[ProjectedMarker] = []
    depth = 0
    while len(ordered) < len(markers):
        progressed = False
        for priority in sorted(buckets):
            bucket = buckets[priority]
            if depth >= len(bucket):
                continue
            progressed = True
            ordered.append(bucket[depth])
        if not progressed:
            break
        depth += 1
    return ordered


def _projected_spread(markers: Sequence[ProjectedMarker]) -> float:
    if len(markers) < 2:
        return 0.0
    xs = [marker.u_px for marker in markers]
    ys = [marker.v_px for marker in markers]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys)) / 1000.0


def _visible_relation_roles(
    view: GroundedView,
    group_id: str,
    marker_associations: dict[str, tuple[tuple[str, MarkerRole], ...]],
) -> bool:
    roles = {
        role
        for marker in view.projected_markers
        if marker.visible
        for candidate_group_id, role in marker_associations.get(marker.handle, ())
        if candidate_group_id == group_id
    }
    return {"target", "reference"}.issubset(roles)


def _crop_bounds(
    width: int,
    height: int,
    markers: Sequence[ProjectedMarker],
) -> PixelBounds:
    visible = [marker for marker in markers if marker.visible]
    if not visible:
        raise ValueError("Cannot crop a view without a visible target marker")
    xs = [marker.u_px for marker in visible]
    ys = [marker.v_px for marker in visible]
    required_width = max(xs) - min(xs) + 2 * CROP_MARGIN_PX
    required_height = max(ys) - min(ys) + 2 * CROP_MARGIN_PX
    crop_width = min(
        max(MIN_CROP_SIZE_PX, round(width * MAX_CROP_FRACTION)),
        max(MIN_CROP_SIZE_PX, required_width),
        width,
    )
    crop_height = min(
        max(MIN_CROP_SIZE_PX, round(height * MAX_CROP_FRACTION)),
        max(MIN_CROP_SIZE_PX, required_height),
        height,
    )
    if required_width > crop_width or required_height > crop_height:
        return _densest_crop_window(width, height, crop_width, crop_height, visible)
    center_x = round(sum(xs) / len(xs))
    center_y = round(sum(ys) / len(ys))
    x, y = _crop_origin(width, height, crop_width, crop_height, center_x, center_y)
    return PixelBounds(
        x_px=x,
        y_px=y,
        width_px=crop_width,
        height_px=crop_height,
    )


def _densest_crop_window(
    width: int,
    height: int,
    crop_width: int,
    crop_height: int,
    markers: Sequence[ProjectedMarker],
) -> PixelBounds:
    """Choose the most populated bounded crop; marker ID resolves ties."""

    candidates: list[tuple[int, str, PixelBounds]] = []
    for marker in markers:
        x, y = _crop_origin(
            width,
            height,
            crop_width,
            crop_height,
            marker.u_px,
            marker.v_px,
        )
        bounds = PixelBounds(
            x_px=x,
            y_px=y,
            width_px=crop_width,
            height_px=crop_height,
        )
        coverage = sum(_contains(bounds, other.u_px, other.v_px) for other in markers)
        candidates.append((-coverage, marker.marker_id, bounds))
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


def _crop_origin(
    width: int,
    height: int,
    crop_width: int,
    crop_height: int,
    center_x: int,
    center_y: int,
) -> tuple[int, int]:
    return (
        max(0, min(width - crop_width, center_x - crop_width // 2)),
        max(0, min(height - crop_height, center_y - crop_height // 2)),
    )


def _write_focus_board(
    parent: Image.Image,
    crop_bounds: PixelBounds,
    destination: Path,
    group_ids: tuple[str, ...],
    markers: Sequence[ProjectedMarker],
    marker_groups_by_id: dict[str, tuple[str, ...]],
    marker_labels_by_id: dict[str, tuple[str, ...]],
    group_colors: dict[str, tuple[float, float, float]],
) -> PixelBounds:
    crop = parent.crop(
        (
            crop_bounds.x_px,
            crop_bounds.y_px,
            crop_bounds.x_px + crop_bounds.width_px,
            crop_bounds.y_px + crop_bounds.height_px,
        )
    )
    board = crop.resize(
        (FOCUS_BOARD_SIZE_PX, FOCUS_BOARD_SIZE_PX),
        Image.Resampling.LANCZOS,
    )
    inset = parent.copy()
    inset_draw = ImageDraw.Draw(inset)
    inset_draw.rectangle(
        (
            crop_bounds.x_px,
            crop_bounds.y_px,
            crop_bounds.x_px + crop_bounds.width_px,
            crop_bounds.y_px + crop_bounds.height_px,
        ),
        outline="#ef4444",
        width=max(2, parent.width // 160),
    )
    inset.thumbnail(
        (CONTEXT_INSET_SIZE_PX, CONTEXT_INSET_SIZE_PX),
        Image.Resampling.LANCZOS,
    )
    inset_x = FOCUS_BOARD_SIZE_PX - inset.width - CONTEXT_INSET_MARGIN_PX
    inset_y = FOCUS_BOARD_SIZE_PX - inset.height - CONTEXT_INSET_MARGIN_PX
    board_draw = ImageDraw.Draw(board)
    _draw_compact_group_markers(
        board_draw,
        crop_bounds,
        markers,
        marker_groups_by_id,
        marker_labels_by_id,
        group_colors,
    )
    board_draw.rectangle(
        (
            inset_x - 4,
            inset_y - 4,
            inset_x + inset.width + 4,
            inset_y + inset.height + 4,
        ),
        fill="white",
        outline="#0f172a",
        width=2,
    )
    board.paste(inset, (inset_x, inset_y))
    board_draw.rectangle((0, 0, FOCUS_BOARD_SIZE_PX, 30), fill="#0f172a")
    board_draw.text((10, 8), "Focus: " + ", ".join(group_ids), fill="white")
    board.save(destination)
    return PixelBounds(
        x_px=inset_x,
        y_px=inset_y,
        width_px=inset.width,
        height_px=inset.height,
    )


def _draw_compact_group_markers(
    draw: ImageDraw.ImageDraw,
    crop_bounds: PixelBounds,
    markers: Sequence[ProjectedMarker],
    marker_groups_by_id: dict[str, tuple[str, ...]],
    marker_labels_by_id: dict[str, tuple[str, ...]],
    group_colors: dict[str, tuple[float, float, float]],
) -> None:
    scale_x = FOCUS_BOARD_SIZE_PX / crop_bounds.width_px
    scale_y = FOCUS_BOARD_SIZE_PX / crop_bounds.height_px
    occupied: list[tuple[int, int]] = []
    for marker in markers:
        if not marker.visible or not _contains(
            crop_bounds,
            marker.u_px,
            marker.v_px,
        ):
            continue
        x = round((marker.u_px - crop_bounds.x_px) * scale_x)
        y = round((marker.v_px - crop_bounds.y_px) * scale_y)
        while any(
            abs(x - old_x) < 62 and abs(y - old_y) < 24 for old_x, old_y in occupied
        ):
            shifted_y = min(FOCUS_BOARD_SIZE_PX - 42, y + 26)
            if shifted_y == y:
                break
            y = shifted_y
        occupied.append((x, y))
        marker_group_ids = marker_groups_by_id[marker.marker_id]
        label = "/".join(marker_labels_by_id[marker.marker_id])
        fill = _color_hex(group_colors[marker_group_ids[0]])
        draw.ellipse(
            (x - 5, y - 5, x + 5, y + 5),
            fill="#f97316",
            outline="white",
            width=2,
        )
        draw.rounded_rectangle(
            (x + 8, y - 12, x + 20 + 8 * len(label), y + 12),
            radius=4,
            fill=fill,
            outline="white",
            width=1,
        )
        draw.text((x + 13, y - 7), label, fill="white")


def _color_hex(rgb: tuple[float, float, float]) -> str:
    channels = tuple(max(0, min(255, round(component * 255))) for component in rgb)
    return f"#{channels[0]:02x}{channels[1]:02x}{channels[2]:02x}"


def _association_color(
    associations: tuple[tuple[str, MarkerRole], ...],
    group_colors: dict[str, tuple[float, float, float]],
) -> tuple[float, float, float]:
    group_id, role = associations[0]
    color = group_colors[group_id]
    if role in {"target", "context"}:
        return color
    return (
        0.35 + 0.55 * color[0],
        0.35 + 0.55 * color[1],
        0.35 + 0.55 * color[2],
    )


def _role_label(role: MarkerRole) -> str:
    return {"target": "T", "reference": "R", "context": "C"}[role]


def target_camera_set(
    task: EditTask,
    groups: tuple[CandidateTargetGroup, ...],
) -> tuple[CameraSpec, ...]:
    """Return seven cameras derived from selected source-target geometry."""
    relation = _common_relation(groups)
    if relation is not None:
        axis_index, target_sign = relation
        primary = tuple(
            float(target_sign if index == axis_index else 0.0) for index in range(3)
        )
        primary = (float(primary[0]), float(primary[1]), float(primary[2]))
        u_axis, v_axis = _perpendicular_basis(primary)
        directions = (
            ("relation_target_side", primary),
            ("relation_reference_side", _scale(primary, -1.0)),
            (
                "relation_oblique",
                _normalize_vector(
                    (
                        0.35 * primary[0] + u_axis[0] + 0.45 * v_axis[0],
                        0.35 * primary[1] + u_axis[1] + 0.45 * v_axis[1],
                        0.35 * primary[2] + u_axis[2] + 0.45 * v_axis[2],
                    )
                ),
            ),
            ("relation_target_oblique", _vector_sum(primary, u_axis, 0.45)),
            (
                "relation_reference_oblique",
                _vector_sum(_scale(primary, -1.0), u_axis, 0.45),
            ),
            ("relation_transverse_plus", u_axis),
            ("relation_transverse_minus", _scale(u_axis, -1.0)),
        )
        return tuple(
            CameraSpec(
                name=name,
                family="target",
                sequence_index=index,
                eye_offset_direction_xyz=direction,
                up_xyz=v_axis if abs(_dot(direction, v_axis)) < 0.95 else u_axis,
            )
            for index, (name, direction) in enumerate(directions)
        )
    root = cq.importers.importStep(str(task.step_path.expanduser().resolve())).val()
    if not isinstance(root, cq.Shape):
        raise ValueError("Could not import the source STEP for target cameras")
    records: dict[str, dict[str, cq.Shape]] = {
        "face": {
            handle: shape
            for handle, _, shape in _shape_records("face", list(root.Faces()))
        },
        "edge": {
            handle: shape
            for handle, _, shape in _shape_records("edge", list(root.Edges()))
        },
        "solid": {
            handle: shape
            for handle, _, shape in _shape_records("solid", list(root.Solids()))
        },
    }
    axes: list[tuple[float, float, float]] = []
    group_axes: list[tuple[float, float, float]] = []
    for group in groups:
        relation_axis = group.source_evidence.get("relation_axis")
        if isinstance(relation_axis, str) and relation_axis in {"X", "Y", "Z"}:
            axis = (
                1.0 if relation_axis == "X" else 0.0,
                1.0 if relation_axis == "Y" else 0.0,
                1.0 if relation_axis == "Z" else 0.0,
            )
            group_axes.append(axis)
            axes.append(axis)
            continue
        handles = (
            group.context_marker_handles
            or group.marker_handles
            or group.member_handles[:1]
        )
        local_axes: list[tuple[float, float, float]] = []
        for handle in handles:
            handle_kind = handle.partition(":")[0]
            shape = records.get(handle_kind, {}).get(handle)
            if shape is None:
                continue
            axis = _shape_view_axis(handle_kind, shape)
            if axis is not None:
                axes.append(axis)
                local_axes.append(axis)
        if local_axes:
            group_axes.append(_consensus_axis(local_axes))
    if len(groups) > 1 and len(group_axes) == len(groups):
        directions: list[tuple[str, tuple[float, float, float]]] = []
        for index, (group, axis) in enumerate(
            zip(groups, group_axes, strict=True), start=1
        ):
            canonical = _canonical_sign(axis)
            if group.reference_handles:
                u_axis, v_axis = _perpendicular_basis(canonical)
                directions.extend(
                    (
                        (
                            f"candidate_{index:02d}_relation_oblique_plus",
                            _relation_oblique(u_axis, v_axis, 1.0),
                        ),
                        (
                            f"candidate_{index:02d}_relation_oblique_minus",
                            _relation_oblique(u_axis, v_axis, -1.0),
                        ),
                    )
                )
            else:
                directions.extend(
                    (
                        (f"candidate_{index:02d}_plus", canonical),
                        (
                            f"candidate_{index:02d}_minus",
                            _scale(canonical, -1.0),
                        ),
                    )
                )
        consensus = _consensus_axis(group_axes)
        u_axis, v_axis = _perpendicular_basis(consensus)
        directions.append(
            (
                "candidate_context_oblique",
                _normalize_vector(
                    (
                        consensus[0] + 0.4 * u_axis[0] + 0.4 * v_axis[0],
                        consensus[1] + 0.4 * u_axis[1] + 0.4 * v_axis[1],
                        consensus[2] + 0.4 * u_axis[2] + 0.4 * v_axis[2],
                    )
                ),
            )
        )
        while len(directions) < 7:
            index = len(directions)
            directions.append(
                (
                    f"candidate_context_{index:02d}",
                    _vector_sum(consensus, u_axis, 0.2 * (index - 4)),
                )
            )
        return tuple(
            CameraSpec(
                name=name,
                family="target",
                sequence_index=index,
                eye_offset_direction_xyz=direction,
                up_xyz=(0.0, 1.0, 0.0) if abs(direction[1]) < 0.95 else (0.0, 0.0, 1.0),
            )
            for index, (name, direction) in enumerate(directions[:7])
        )
    primary = _consensus_axis(axes)
    u_axis, v_axis = _perpendicular_basis(primary)
    directions = (
        ("target_axis_plus", primary),
        ("target_oblique_u_plus", _vector_sum(primary, u_axis, 0.35)),
        ("target_oblique_v_plus", _vector_sum(primary, v_axis, 0.35)),
        ("target_axis_minus", _scale(primary, -1.0)),
        ("target_oblique_u_minus", _vector_sum(primary, u_axis, -0.35)),
        ("target_oblique_v_minus", _vector_sum(primary, v_axis, -0.35)),
        (
            "target_oblique_uv",
            _normalize_vector(
                (
                    primary[0] + 0.28 * u_axis[0] + 0.28 * v_axis[0],
                    primary[1] + 0.28 * u_axis[1] + 0.28 * v_axis[1],
                    primary[2] + 0.28 * u_axis[2] + 0.28 * v_axis[2],
                )
            ),
        ),
    )
    return tuple(
        CameraSpec(
            name=name,
            family="target",
            sequence_index=index,
            eye_offset_direction_xyz=direction,
            up_xyz=v_axis if abs(_dot(direction, v_axis)) < 0.95 else u_axis,
        )
        for index, (name, direction) in enumerate(directions)
    )


def _common_relation(
    groups: tuple[CandidateTargetGroup, ...],
) -> tuple[int, int] | None:
    relations: set[tuple[int, int]] = set()
    for group in groups:
        axis = group.source_evidence.get("relation_axis")
        side = group.source_evidence.get("target_side")
        if not isinstance(axis, str) or not isinstance(side, str):
            return None
        axis_index = {"X": 0, "Y": 1, "Z": 2}.get(axis)
        if axis_index is None or side not in {"positive", "negative"}:
            return None
        relations.add(
            (
                axis_index,
                1 if side == "positive" else -1,
            )
        )
    return next(iter(relations)) if len(relations) == 1 else None


def _focus_anchor_points(
    task: EditTask,
    handles: tuple[str, ...],
) -> tuple[tuple[float, float, float], ...]:
    root = cq.importers.importStep(str(task.step_path.expanduser().resolve())).val()
    if not isinstance(root, cq.Shape):
        raise ValueError("Could not import the source STEP for focus anchors")
    shapes_by_handle: dict[str, cq.Shape] = {}
    for kind, shapes in (
        ("face", list(root.Faces())),
        ("edge", list(root.Edges())),
        ("solid", list(root.Solids())),
    ):
        shapes_by_handle.update(
            (handle, shape) for handle, _, shape in _shape_records(kind, shapes)
        )
    anchors: list[tuple[float, float, float]] = []
    for handle in handles:
        shape = shapes_by_handle[handle]
        try:
            if isinstance(shape, cq.Face):
                anchors.append(interior_face_witnesses(shape)[0])
                continue
            elif isinstance(shape, cq.Edge):
                point = shape.positionAt(0.5)
            else:
                point = shape.Center()
        except Exception:  # noqa: BLE001 - center is a deterministic safe fallback
            point = shape.Center()
        anchors.append((float(point.x), float(point.y), float(point.z)))
    return tuple(anchors)


def _shape_view_axis(
    kind: str,
    raw_shape: cq.Shape,
) -> tuple[float, float, float] | None:
    if kind == "face":
        if not isinstance(raw_shape, cq.Face):
            return None
        geometry = raw_shape.geomType()
        surface = BRepAdaptor_Surface(raw_shape.wrapped)
        if geometry == "PLANE":
            return _direction_tuple(surface.Plane().Axis().Direction())
        if geometry == "CYLINDER":
            return _direction_tuple(surface.Cylinder().Axis().Direction())
        if geometry == "CONE":
            return _direction_tuple(surface.Cone().Axis().Direction())
        if geometry == "TORUS":
            return _direction_tuple(surface.Torus().Axis().Direction())
        normal = raw_shape.normalAt()
        return _normalize_vector((normal.x, normal.y, normal.z))
    if kind == "edge":
        if not isinstance(raw_shape, cq.Edge):
            return None
        curve = BRepAdaptor_Curve(raw_shape.wrapped)
        if raw_shape.geomType() == "CIRCLE":
            return _direction_tuple(curve.Circle().Axis().Direction())
        tangent = raw_shape.tangentAt()
        tangent_axis = _normalize_vector((tangent.x, tangent.y, tangent.z))
        reference = (0.0, 1.0, 0.0)
        if abs(_dot(tangent_axis, reference)) > 0.8:
            reference = (0.0, 0.0, 1.0)
        return _normalize_vector(_cross(tangent_axis, reference))
    if kind == "solid":
        if not isinstance(raw_shape, cq.Solid):
            return None
        box = raw_shape.BoundingBox()
        sizes = (box.xlen, box.ylen, box.zlen)
        minor = min(range(3), key=sizes.__getitem__)
        return (
            1.0 if minor == 0 else 0.0,
            1.0 if minor == 1 else 0.0,
            1.0 if minor == 2 else 0.0,
        )
    return None


def _direction_tuple(direction: object) -> tuple[float, float, float]:
    x_method = getattr(direction, "X")
    y_method = getattr(direction, "Y")
    z_method = getattr(direction, "Z")
    return _normalize_vector((float(x_method()), float(y_method()), float(z_method())))


def _consensus_axis(
    axes: Sequence[tuple[float, float, float]],
) -> tuple[float, float, float]:
    if not axes:
        return _normalize_vector((1.0, -1.0, 1.0))
    reference = _canonical_sign(_normalize_vector(axes[0]))
    aligned = [
        _scale(axis, -1.0) if _dot(axis, reference) < 0.0 else axis for axis in axes
    ]
    summed = (
        sum(axis[0] for axis in aligned),
        sum(axis[1] for axis in aligned),
        sum(axis[2] for axis in aligned),
    )
    return _canonical_sign(_normalize_vector(summed))


def _canonical_sign(axis: tuple[float, float, float]) -> tuple[float, float, float]:
    dominant = max(range(3), key=lambda index: abs(axis[index]))
    return _scale(axis, -1.0) if axis[dominant] < 0.0 else axis


def _perpendicular_basis(
    axis: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    reference = (0.0, 1.0, 0.0)
    if abs(_dot(axis, reference)) > 0.8:
        reference = (0.0, 0.0, 1.0)
    u_axis = _normalize_vector(_cross(reference, axis))
    v_axis = _normalize_vector(_cross(axis, u_axis))
    return u_axis, v_axis


def _vector_sum(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
    scale: float,
) -> tuple[float, float, float]:
    return _normalize_vector(
        (
            left[0] + scale * right[0],
            left[1] + scale * right[1],
            left[2] + scale * right[2],
        )
    )


def _relation_oblique(
    u_axis: tuple[float, float, float],
    v_axis: tuple[float, float, float],
    transverse_sign: float,
) -> tuple[float, float, float]:
    """Look mostly across a relation axis so target and reference stay comparable."""

    return _normalize_vector(
        (
            transverse_sign * u_axis[0] + 0.55 * v_axis[0],
            transverse_sign * u_axis[1] + 0.55 * v_axis[1],
            transverse_sign * u_axis[2] + 0.55 * v_axis[2],
        )
    )


def _scale(
    vector: tuple[float, float, float],
    scale: float,
) -> tuple[float, float, float]:
    return (
        vector[0] * scale,
        vector[1] * scale,
        vector[2] * scale,
    )


def _dot(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _normalize_vector(
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    length = math.sqrt(sum(component * component for component in vector))
    if length < 1e-12:
        raise ValueError("Target camera axis is degenerate")
    return (
        vector[0] / length,
        vector[1] / length,
        vector[2] / length,
    )


def _contains(bounds: PixelBounds, x_px: int, y_px: int) -> bool:
    return (
        bounds.x_px <= x_px < bounds.x_px + bounds.width_px
        and bounds.y_px <= y_px < bounds.y_px + bounds.height_px
    )
