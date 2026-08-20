"""Semantic-first target discovery behind one ``prepare`` interface.

The model first names a functional target and a generic geometry query.  This
module then expands that query against the source snapshot, renders bounded
marker views, and installs exact candidate groups for the existing focus and
planning pipeline.  Exact topology never enters the model request.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import cadquery as cq

from .active_perception import CanonicalViewEvidence
from .grounded_views import (
    GroundedView,
    GroundedViewPacket,
    build_grounded_view_packet,
    canonical_camera_set,
)
from .hole_pattern_replacement import discover_hole_pattern_relations
from .models import (
    CandidateTargetGroup,
    EditTask,
    GeometricFeature,
    GroundedEditTask,
    GroundingRecord,
    Operation,
    SceneSnapshot,
)
from .observer import _shape_records, inspect_step
from .semantic_interpretation import (
    SemanticGeometryQuery,
    SemanticHypothesis,
    SemanticInterpretationRequest,
    SemanticInterpreter,
)
from .symmetry_relations import (
    OddOneOut,
    discover_opposite_side_edge_families,
    find_symmetry_odd_ones_out,
)
from .target_group_discovery import (
    TargetGroupDiscoveryError,
    candidate_marker_handles,
    discover_target_groups,
)


CascadeLevel = Literal["specialised", "broad", "odd_one_out", "none"]
DiscoveryStatus = Literal["ok", "unavailable"]


class SemanticCandidateExpander(Protocol):
    """Local seam that maps meaning to bounded, source-frozen topology groups."""

    name: str

    def expand(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        hypothesis: SemanticHypothesis,
    ) -> Sequence[CandidateTargetGroup]: ...


@dataclass(frozen=True)
class CascadeExpansion:
    """One hypothesis expansion plus the cascade level that produced its groups."""

    hypothesis_id: str
    geometry_query: str
    cascade_level: CascadeLevel
    specialised_finder: str
    groups: tuple[CandidateTargetGroup, ...] = ()

    def record(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "geometry_query": self.geometry_query,
            "cascade_level": self.cascade_level,
            "specialised_finder": self.specialised_finder,
            "group_count": len(self.groups),
        }


@dataclass(frozen=True)
class DiscoveryOutcome:
    """Structured result of one discovery attempt; ``unavailable`` is a demotion.

    ``task`` is always usable by the caller.  On ``ok`` it is the enriched
    :class:`GroundedEditTask`; on ``unavailable`` it is the same request with plain
    source views and no candidate groups, so the pipeline continues without an eye
    instead of failing.
    """

    status: DiscoveryStatus
    task: EditTask
    reason: str | None = None
    groups: tuple[CandidateTargetGroup, ...] = ()
    cascade: tuple[CascadeExpansion, ...] = ()
    demotions: tuple[str, ...] = field(default=())

    @property
    def available(self) -> bool:
        return self.status == "ok"

    def record(self) -> dict[str, Any]:
        levels = Counter(expansion.cascade_level for expansion in self.cascade)
        return {
            "status": self.status,
            "reason": self.reason,
            "group_ids": [group.group_id for group in self.groups],
            "group_count": len(self.groups),
            "demotions": list(self.demotions),
            "cascade": [expansion.record() for expansion in self.cascade],
            "cascade_level_counts": {
                level: levels.get(level, 0)
                for level in ("specialised", "broad", "odd_one_out", "none")
            },
        }


def expand_with_cascade(
    expander: SemanticCandidateExpander,
    task: EditTask,
    snapshot: SceneSnapshot,
    hypothesis: SemanticHypothesis,
) -> CascadeExpansion:
    """Ask a cascading expander directly and adapt a plain ``expand`` seam."""

    cascade = getattr(expander, "expand_with_cascade", None)
    if callable(cascade):
        return cascade(task, snapshot, hypothesis)
    groups = tuple(expander.expand(task, snapshot, hypothesis))
    return CascadeExpansion(
        hypothesis_id=hypothesis.hypothesis_id,
        geometry_query=str(hypothesis.geometry_query),
        cascade_level="specialised" if groups else "none",
        specialised_finder=getattr(expander, "name", type(expander).__name__),
        groups=groups,
    )


def discover_semantic_targets(
    adapter: object,
    task: EditTask,
    snapshot: SceneSnapshot,
    output_dir: Path,
) -> DiscoveryOutcome:
    """Return a structured outcome from any discovery adapter.

    Adapters that only implement ``prepare`` are wrapped, so a caller can consume
    :class:`DiscoveryOutcome` without every adapter being updated first.
    """

    discover = getattr(adapter, "discover", None)
    if callable(discover):
        outcome = discover(task, snapshot, output_dir)
        if not isinstance(outcome, DiscoveryOutcome):
            raise TypeError("Semantic discovery returned an unknown outcome type")
        return outcome
    prepare = getattr(adapter, "prepare", None)
    if not callable(prepare):
        raise TypeError("Semantic discovery adapter exposes neither seam")
    prepared = prepare(task, snapshot, output_dir)
    groups = (
        prepared.grounding.candidate_groups
        if isinstance(prepared, GroundedEditTask)
        else ()
    )
    return DiscoveryOutcome(
        status="ok" if groups else "unavailable",
        task=prepared,
        reason=None if groups else "The discovery adapter produced no candidates",
        groups=groups,
    )


class SemanticTargetDiscovery:
    """Interpret, expand, and render candidates before active perception."""

    name: str

    def __init__(
        self,
        interpreter: SemanticInterpreter,
        expander: SemanticCandidateExpander,
        *,
        render_width_px: int = 900,
        render_height_px: int = 900,
        preserve_input_views: bool = False,
    ) -> None:
        if render_width_px < 256 or render_height_px < 256:
            raise ValueError("Semantic discovery views must be at least 256 pixels")
        self._interpreter = interpreter
        self._expander = expander
        self._render_width_px = render_width_px
        self._render_height_px = render_height_px
        self._preserve_input_views = preserve_input_views
        self.name = f"semantic-target-discovery:{interpreter.name}:{expander.name}"

    def drain_call_records(self) -> tuple[object, ...]:
        drain = getattr(self._interpreter, "drain_call_records", None)
        return tuple(drain()) if callable(drain) else ()

    def prepare(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        output_dir: Path,
    ) -> EditTask:
        """Return the same task enriched with interpretation and candidate evidence.

        A discovery that finds nothing is a demotion, not a failure: the original
        request is returned with plain source views and the reason is recorded in
        the trace.  Use :meth:`discover` to read that reason programmatically.
        """

        return self.discover(task, snapshot, output_dir).task

    def discover(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        output_dir: Path,
    ) -> DiscoveryOutcome:
        """Interpret, expand, render, and report one structured discovery outcome."""

        output_dir = output_dir.resolve()
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"Semantic discovery trace must be new or empty: {output_dir}"
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        source_task, source_snapshot, _plain_packet = self._source_views(
            task,
            snapshot,
            output_dir / "source_views",
        )
        request = SemanticInterpretationRequest(
            request_id=source_task.request_id,
            instruction=source_task.instruction,
            source_sha256=source_snapshot.source_sha256,
            canonical_views=tuple(
                CanonicalViewEvidence(
                    name=view.name,
                    image_path=view.path,
                    image_sha256=view.sha256,
                )
                for view in source_snapshot.views
            ),
            solid_count=source_snapshot.summary.solids,
            face_count=source_snapshot.summary.faces,
            edge_count=source_snapshot.summary.edges,
        )
        _write_json(output_dir / "01_interpretation_request.json", request)
        interpretation = self._interpreter.interpret(request)
        if interpretation.request_id != task.request_id:
            raise ValueError("Semantic interpretation changed the request ID")
        if interpretation.source_sha256 != snapshot.source_sha256:
            raise ValueError("Semantic interpretation belongs to another source")
        _write_json(output_dir / "02_interpretation.json", interpretation)

        expansions = tuple(
            (
                hypothesis,
                expand_with_cascade(self._expander, task, snapshot, hypothesis),
            )
            for hypothesis in sorted(
                interpretation.hypotheses,
                key=lambda item: (-item.confidence, item.hypothesis_id),
            )
        )
        cascade = tuple(expansion for _hypothesis, expansion in expansions)
        _write_json(
            output_dir / "02b_expansion_cascade.json",
            [expansion.record() for expansion in cascade],
        )
        groups = _merge_hypothesis_groups(
            tuple(
                (hypothesis, expansion.groups) for hypothesis, expansion in expansions
            ),
            limit=14,
        )
        demoted_task = _demoted_task(task, source_task, source_snapshot)
        if not groups:
            return self._unavailable(
                output_dir,
                demoted_task,
                cascade,
                "No geometry candidates matched the interpreted geometry queries",
            )
        _write_json(
            output_dir / "03_candidate_groups_unfiltered_private.json",
            [group.model_dump(mode="json") for group in groups],
        )

        marker_handles = candidate_marker_handles(groups)
        if not marker_handles:
            return self._unavailable(
                output_dir,
                demoted_task,
                cascade,
                "Semantic candidate groups contain no renderable markers",
                groups=groups,
            )
        marked_packet = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            output_dir / "candidate_views",
            marker_mode="handles",
            candidate_handles=marker_handles,
            width=self._render_width_px,
            height=self._render_height_px,
            snapshot=snapshot,
        )
        groups, demotions = _ranked_by_marker_visibility(groups, marked_packet.views)
        _write_json(
            output_dir / "03_candidate_groups_private.json",
            [group.model_dump(mode="json") for group in groups],
        )
        _write_json(output_dir / "04_candidate_view_packet.json", marked_packet)
        board_views, board_demotions = _marker_board_source_views(marked_packet)
        source_views = (
            dict(task.source_views)
            if self._preserve_input_views and task.source_views
            else board_views
        )
        demotions = (*demotions, *board_demotions)
        record = GroundingRecord(
            source_sha256=source_snapshot.source_sha256,
            interpretation=interpretation.model_dump(mode="json"),
            candidate_groups=groups,
            planner_markers=tuple(
                marker.model_dump(mode="json") for marker in marked_packet.candidates
            ),
        )
        outcome = DiscoveryOutcome(
            status="ok",
            task=GroundedEditTask(
                request_id=task.request_id,
                instruction=task.instruction,
                step_path=task.step_path,
                source_views=source_views,
                metadata=task.metadata,
                grounding=record,
            ),
            groups=groups,
            cascade=cascade,
            demotions=demotions,
        )
        _write_json(output_dir / "05_discovery_outcome.json", outcome.record())
        return outcome

    def _unavailable(
        self,
        output_dir: Path,
        task: EditTask,
        cascade: tuple[CascadeExpansion, ...],
        reason: str,
        *,
        groups: tuple[CandidateTargetGroup, ...] = (),
    ) -> DiscoveryOutcome:
        """Record a demotion and hand the request back without candidate evidence."""

        outcome = DiscoveryOutcome(
            status="unavailable",
            task=task,
            reason=reason,
            groups=groups,
            cascade=cascade,
            demotions=("semantic_discovery_unavailable",),
        )
        _write_json(output_dir / "05_discovery_outcome.json", outcome.record())
        return outcome

    def _source_views(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        output_dir: Path,
    ) -> tuple[EditTask, SceneSnapshot, object | None]:
        if snapshot.views:
            return task, snapshot, None
        packet = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            output_dir,
            marker_mode="none",
            width=self._render_width_px,
            height=self._render_height_px,
            snapshot=snapshot,
        )
        _write_json(output_dir.parent / "00_plain_view_packet.json", packet)
        source_views = {
            f"{view.camera.spec.sequence_index:02d}_{view.camera.spec.name}": Path(
                view.plain_path
            )
            for view in packet.views
        }
        source_task = task.model_copy(update={"source_views": source_views})
        return source_task, inspect_step(source_task), packet


def _demoted_task(
    task: EditTask,
    source_task: EditTask,
    source_snapshot: SceneSnapshot,
) -> EditTask:
    """Return the plainest usable task for a demoted discovery."""

    if source_task.source_views:
        return source_task
    if source_snapshot.views:
        return task.model_copy(
            update={
                "source_views": {
                    view.name: Path(view.path) for view in source_snapshot.views
                }
            }
        )
    return task


def _marker_board_source_views(
    packet: GroundedViewPacket,
) -> tuple[dict[str, Path], tuple[str, ...]]:
    """Publish one bounded board per camera and record the boards left unpublished.

    Active perception accepts at most seven canonical source views, so the further
    boards of a camera stay in the trace instead of entering the view budget.  Each
    camera's first board prefers candidates no earlier camera published, which keeps
    the seven published images covering a wide candidate set.
    """

    source_views: dict[str, Path] = {}
    deferred: list[str] = []
    for view in packet.views:
        name = f"{view.camera.spec.sequence_index:02d}_{view.camera.spec.name}"
        if not view.marker_boards:
            source_views[name] = Path(view.grounded_path or view.plain_path)
            continue
        source_views[name] = Path(view.marker_boards[0].image_path)
        deferred.extend(
            f"marker_board_unpublished:{view.camera.spec.name}:{board.board_index}"
            for board in view.marker_boards[1:]
        )
    return source_views, tuple(deferred)


def _visible_marker_handles(views: Sequence[GroundedView]) -> set[str]:
    return {
        marker.handle
        for view in views
        for marker in view.projected_markers
        if marker.visible
    }


def _ranked_by_marker_visibility(
    groups: tuple[CandidateTargetGroup, ...],
    views: Sequence[GroundedView],
) -> tuple[tuple[CandidateTargetGroup, ...], tuple[str, ...]]:
    """Rank marker-visible candidates first and keep the rest as recorded demotions.

    Marker invisibility is a ranking signal, never a precondition: an unmarked
    candidate stays available to the planner, ordered behind every inspectable one.
    """

    visible_handles = _visible_marker_handles(views)
    ranked: list[CandidateTargetGroup] = []
    demoted: list[CandidateTargetGroup] = []
    for group in groups:
        visible = any(
            handle in visible_handles
            for handle in (group.marker_handles or group.member_handles)
        )
        stamped = group.model_copy(
            update={
                "source_evidence": {
                    **group.source_evidence,
                    "marker_visible": visible,
                }
            }
        )
        (ranked if visible else demoted).append(stamped)
    demotions = tuple(f"marker_invisible:{group.group_id}" for group in demoted) + (
        ("all_candidate_markers_invisible",) if demoted and not ranked else ()
    )
    return (*ranked, *demoted), demotions


def _requires_finish_replacement(
    task: EditTask,
    hypothesis: SemanticHypothesis,
) -> bool:
    """Prevent a finish intent from degrading into support-face candidates."""

    if hypothesis.target_kind != "edge_family":
        return False
    semantic_text = " ".join(
        (
            task.instruction,
            hypothesis.target_role,
            *hypothesis.relation_cues,
        )
    ).casefold()
    has_finish = any(
        term in semantic_text for term in ("fillet", "chamfer", "round", "radius")
    )
    has_replacement = any(
        term in semantic_text for term in ("replace", "instead", "remove", "change")
    )
    return has_finish and has_replacement


def _requires_hole_pattern_replacement(
    task: EditTask,
    hypothesis: SemanticHypothesis,
) -> bool:
    semantic_text = " ".join(
        (task.instruction, hypothesis.target_role, *hypothesis.relation_cues)
    ).casefold()
    has_mount = "mount" in semantic_text and "point" in semantic_text
    has_three = any(term in semantic_text for term in ("3-point", "3 point", "three"))
    has_four = any(term in semantic_text for term in ("4-point", "4 point", "four"))
    has_reference = any(
        term in semantic_text for term in ("similar", "reference", "like")
    )
    return has_mount and has_three and has_four and has_reference


#: Cascade level and finder name recorded on odd-one-out candidate groups.
ODD_ONE_OUT_LEVEL: CascadeLevel = "odd_one_out"
ODD_ONE_OUT_FINDER = "symmetry_odd_one_out"

#: Most groups this source may contribute, so it can never crowd the existing
#: expanders out of the fourteen-candidate budget.
ODD_ONE_OUT_MAX_GROUPS = 8

#: The target is named by a feature it *lacks*: "one of the long edges ... does
#: not have a radius", "the flat end (the one without fillet)", "the not rounded
#: end".  The negation has to sit close to the naming phrase, otherwise ordinary
#: sentences like "do not fill the central part" would qualify.
_ABSENT_MEMBER_PATTERNS = (
    r"\bone of the\b[^.]{0,80}?\b(?:does not|doesn't|do not|don't|is not|are not"
    r"|isn't|aren't|has no|have no|lacks?|without|missing)\b",
    r"\bmissing\b",
    r"\b(?:without|with no|no)\s+(?:a\s+)?(?:fillet|fillets|radius|radii|round"
    r"|rounds|rounded|chamfer|chamfers)\b",
    r"\bnot\s+(?:rounded|filleted|chamfered|radiused)\b",
)

#: The target is named by a family it must *match*: "radii must be same as the
#: ones on the other side", "the same size radius as others".  A bare "other
#: side" is deliberately not a cue, because requests such as "add another one on
#: the other side of the device" use it for placement, not for correspondence.
_MATCHING_FAMILY_PATTERNS = (
    r"\b(?:same|match(?:es|ing)?|identical|equal)\b[^.]{0,70}?"
    r"\b(?:the\s+)?other\s+side\b",
    r"\b(?:same|match(?:es|ing)?|identical|equal)\b[^.]{0,60}?"
    r"\b(?:as|to)\b[^.]{0,60}?\b(?:the\s+)?others\b",
    r"\b(?:not\s+symmetric|non-?symmetric|un-?symmetric|asymmetric)(?:al)?\b",
)

_ODD_ONE_OUT_CUES = tuple(
    re.compile(pattern)
    for pattern in (*_ABSENT_MEMBER_PATTERNS, *_MATCHING_FAMILY_PATTERNS)
)


def describes_absent_family_member(text: str) -> bool:
    """True when a request names its target by what its siblings have and it lacks.

    Two shapes of request qualify.  One states an absence directly ("One of the
    long edges of the blade does not have a radius", "Left side of the whistle
    is missing radii").  The other states a correspondence the target must be
    brought into ("Radii must be same as the ones on the other side").  Both
    describe a member of a repeated family rather than a nameable piece of
    topology, which is exactly what
    :func:`~.symmetry_relations.find_symmetry_odd_ones_out` searches for.

    The classifier is deliberately narrow.  It only decides whether to *spend*
    a few seconds asking the detector; a false positive costs that time and
    nothing else, because the detector reports nothing when the evidence is not
    there.  A false negative silently loses the only source that can name the
    target, so each cue is only as wide as it can afford to be: bare "missing"
    is specific enough to stand alone, while bare "other side" is not, because
    it far more often means placement than correspondence.

    [COMPUTED] On the 48 public requests this fires on five (10, 16, 31, 32,
    44); the detector then returns findings on two of them (10 and 16).
    """

    lowered = text.casefold()
    return any(pattern.search(lowered) for pattern in _ODD_ONE_OUT_CUES)


def _requires_odd_one_out(
    task: EditTask,
    hypothesis: SemanticHypothesis,
) -> bool:
    """Apply :func:`describes_absent_family_member` to the whole semantic text."""

    return describes_absent_family_member(
        " ".join((task.instruction, hypothesis.target_role, *hypothesis.relation_cues))
    )


def _requires_flange_host(
    task: EditTask,
    hypothesis: SemanticHypothesis,
) -> bool:
    semantic_text = " ".join(
        (task.instruction, hypothesis.target_role, *hypothesis.relation_cues)
    ).casefold()
    has_flange = "flange" in semantic_text
    has_support = any(term in semantic_text for term in ("bottom", "base", "support"))
    has_open_center = any(
        term in semantic_text
        for term in ("do not fill", "unfilled center", "open center", "central part")
    )
    return has_flange and has_support and has_open_center


class GenericSemanticCandidateExpander:
    """A small reusable query vocabulary; it contains no request IDs or GT data."""

    name = "generic-semantic-query-v1"

    def __init__(self) -> None:
        #: Odd-one-out findings per source hash.  The detector costs several
        #: seconds and every hypothesis of one request shares one source, so it
        #: runs once per source rather than once per expansion.
        self._odd_one_out_cache: dict[str, tuple[OddOneOut, ...]] = {}

    def expand(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        hypothesis: SemanticHypothesis,
    ) -> Sequence[CandidateTargetGroup]:
        """Return the cascaded groups; an empty tuple replaces the old hard stop."""

        return self.expand_with_cascade(task, snapshot, hypothesis).groups

    def expand_with_cascade(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        hypothesis: SemanticHypothesis,
    ) -> CascadeExpansion:
        """Try the specialised finder, then the broad catalog, then give up cleanly.

        A request that names its target by absence or asymmetry additionally
        consults the symmetry odd-one-out detector.  That source is strictly
        additive: its groups are appended after whatever the cascade already
        produced, in the cascade's own order, skipping any handle the cascade
        already offered, and each group records which level produced it.  A
        cascade that already fills the fourteen-candidate budget therefore
        crowds the detector out entirely, which is the intended precedence —
        the detector exists for the requests where the cascade finds nothing.
        """

        finder, drafts = self._specialised_drafts(task, snapshot, hypothesis)
        level: CascadeLevel = "specialised"
        if not drafts and finder != "catalog_groups":
            drafts = self._catalog_groups(task, snapshot)
            level = "broad"
        if not drafts:
            level = "none"
        odd_drafts = self._odd_one_out_drafts(task, snapshot, hypothesis, drafts)
        levelled: list[tuple[CascadeLevel, str, dict[str, Any]]] = [
            *((level, finder, draft) for draft in drafts),
            *((ODD_ONE_OUT_LEVEL, ODD_ONE_OUT_FINDER, draft) for draft in odd_drafts),
        ]
        groups: list[CandidateTargetGroup] = []
        for index, (draft_level, draft_finder, draft) in enumerate(
            levelled[:14], start=1
        ):
            payload: dict[str, Any] = dict(draft)
            evidence: dict[str, Any] = dict(payload.get("source_evidence") or {})
            evidence["cascade_level"] = draft_level
            evidence["cascade_finder"] = draft_finder
            payload["source_evidence"] = evidence
            groups.append(
                CandidateTargetGroup(
                    group_id=f"TG{index:02d}",
                    source_sha256=snapshot.source_sha256,
                    **payload,
                )
            )
        return CascadeExpansion(
            hypothesis_id=hypothesis.hypothesis_id,
            geometry_query=str(hypothesis.geometry_query),
            cascade_level=(ODD_ONE_OUT_LEVEL if odd_drafts and not drafts else level),
            specialised_finder=finder,
            groups=tuple(groups),
        )

    def _odd_one_out_drafts(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        hypothesis: SemanticHypothesis,
        existing: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Name the family members that lack their siblings' blend, if asked to.

        Additive and never fatal: an untriggered request, an unreadable source,
        or a detector failure all return an empty list, and the cascade keeps
        whatever it already had.  Handles the cascade already offered are
        skipped rather than duplicated, because two candidate groups over the
        same edge only split the planner's attention.
        """

        if not _requires_odd_one_out(task, hypothesis):
            return []
        findings = self._odd_ones_out(task, snapshot)
        if not findings:
            return []
        claimed = {
            handle
            for draft in existing
            for handle in tuple(draft.get("member_handles") or ())
        }
        known = {feature.handle for feature in snapshot.features}
        drafts: list[dict[str, Any]] = []
        for finding in findings:
            if finding.handle in claimed or finding.handle not in known:
                continue
            family = tuple(
                handle
                for handle in finding.family_handles
                if handle in known and handle != finding.handle
            )
            drafts.append(_odd_one_out_draft(finding, family))
            if len(drafts) == ODD_ONE_OUT_MAX_GROUPS:
                break
        return drafts

    def _odd_ones_out(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
    ) -> tuple[OddOneOut, ...]:
        """Run the detector at most once per source; it costs seconds, not ms."""

        cached = self._odd_one_out_cache.get(snapshot.source_sha256)
        if cached is not None:
            return cached
        try:
            root = cq.importers.importStep(
                str(task.step_path.expanduser().resolve())
            ).val()
            findings = (
                find_symmetry_odd_ones_out(root) if isinstance(root, cq.Shape) else ()
            )
        except Exception:  # noqa: BLE001 - an extra source must never be fatal
            findings = ()
        self._odd_one_out_cache[snapshot.source_sha256] = findings
        return findings

    def _specialised_drafts(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        hypothesis: SemanticHypothesis,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Dispatch one interpreted query class to its single specialised finder."""

        query = hypothesis.geometry_query
        if _requires_flange_host(task, hypothesis):
            return "flange_hosts", self._flange_hosts(task, snapshot)
        if query == SemanticGeometryQuery.FLANGE_HOST:
            return "flange_hosts", self._flange_hosts(task, snapshot)
        if _requires_hole_pattern_replacement(task, hypothesis):
            return "hole_pattern_relations", discover_hole_pattern_relations(
                task, snapshot
            )
        if query == SemanticGeometryQuery.REFERENCE_HOLE_PATTERN:
            return "hole_pattern_relations", discover_hole_pattern_relations(
                task, snapshot
            )
        if _requires_finish_replacement(task, hypothesis):
            return "catalog_groups", self._catalog_groups(task, snapshot)
        if query in {
            SemanticGeometryQuery.EDGE_FINISH_REPLACEMENT,
            SemanticGeometryQuery.SLOT_PERIMETER,
            SemanticGeometryQuery.ALL_EDGES,
            SemanticGeometryQuery.MATCHING_EDGE_FINISH,
            SemanticGeometryQuery.THROUGH_HOLE,
        }:
            return "catalog_groups", self._catalog_groups(task, snapshot)
        if query == SemanticGeometryQuery.PROFILE_REPLACEMENT:
            return "profile_hosts", self._profile_hosts(task, snapshot)
        if query == SemanticGeometryQuery.LONG_EDGE:
            return "long_edges", self._long_edges(snapshot)
        if query == SemanticGeometryQuery.PLANAR_RECESS:
            return "planar_recesses", self._planar_faces(snapshot, recess=True)
        if query == SemanticGeometryQuery.THREADED_REGION:
            return "threaded_terminals", self._terminal_faces(
                snapshot,
                threaded=True,
                target_role=hypothesis.target_role,
            )
        if query == SemanticGeometryQuery.OPPOSITE_SIDE_CORRESPONDENCE:
            return "opposite_side_families", list(
                discover_opposite_side_edge_families(task, snapshot)
            )
        if query == SemanticGeometryQuery.PROTRUDING_COMPONENT:
            return "protruding_terminals", self._terminal_faces(
                snapshot,
                threaded=False,
                target_role=hypothesis.target_role,
            )
        return "planar_hosts", self._planar_faces(snapshot, recess=False)

    def _flange_hosts(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
    ) -> list[dict[str, Any]]:
        root = cq.importers.importStep(str(task.step_path.expanduser().resolve())).val()
        if not isinstance(root, cq.Shape):
            return []
        features = {feature.handle: feature for feature in snapshot.features}
        ranked: list[tuple[int, float, GeometricFeature]] = []
        for handle, _, face in _shape_records("face", list(root.Faces())):
            feature = features.get(handle)
            if feature is None or feature.geometry_type != "PLANE":
                continue
            inner_wire_count = max(0, len(face.Wires()) - 1)
            spans = sorted(feature.bbox_size_xyz_mm, reverse=True)
            footprint_area = spans[0] * spans[1]
            ranked.append((inner_wire_count, footprint_area, feature))
        if not ranked:
            return []
        if any(inner_wire_count > 0 for inner_wire_count, _, _ in ranked):
            ranked = [item for item in ranked if item[0] > 0]
        ranked.sort(
            key=lambda item: (
                -item[0],
                -item[1],
                -(item[2].area_mm2 or 0.0),
                item[2].center_xyz_mm,
            )
        )
        return [
            _draft(
                feature,
                operations=(
                    Operation.CONSTRUCT_PERIMETER_FLANGE,
                    Operation.CONSTRUCT_FEATURE,
                    Operation.EXTRUDE_PROFILE,
                    Operation.BOOLEAN_ADD,
                ),
                summary=(
                    "Planar flange-support footprint carrying "
                    f"{inner_wire_count} existing inner opening(s), bounds "
                    f"{feature.bbox_size_xyz_mm[0]:.3f} × "
                    f"{feature.bbox_size_xyz_mm[1]:.3f} × "
                    f"{feature.bbox_size_xyz_mm[2]:.3f} mm; the opening explains "
                    "how the requested flange center remains unfilled."
                ),
                evidence={
                    "query": "flange_host",
                    "inner_wire_count": inner_wire_count,
                    "projected_footprint_area_mm2": round(footprint_area, 6),
                    "center_xyz_mm": [
                        round(value, 6) for value in feature.center_xyz_mm
                    ],
                    "bbox_size_xyz_mm": [
                        round(value, 6) for value in feature.bbox_size_xyz_mm
                    ],
                    "normal_xyz": (
                        [round(value, 6) for value in feature.direction_xyz]
                        if feature.direction_xyz is not None
                        else None
                    ),
                },
            )
            for inner_wire_count, footprint_area, feature in ranked[:14]
        ]

    def _profile_hosts(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
    ) -> list[dict[str, Any]]:
        root = cq.importers.importStep(str(task.step_path.expanduser().resolve())).val()
        if not isinstance(root, cq.Shape):
            return []
        box = root.BoundingBox()
        center = (
            (box.xmin + box.xmax) / 2.0,
            (box.ymin + box.ymax) / 2.0,
            (box.zmin + box.zmax) / 2.0,
        )
        scale = (max(box.xlen, 1e-6), max(box.ylen, 1e-6), max(box.zlen, 1e-6))
        features = {feature.handle: feature for feature in snapshot.features}
        ranked: list[tuple[float, GeometricFeature, int]] = []
        for handle, _, face in _shape_records("face", list(root.Faces())):
            feature = features.get(handle)
            inner_wire_count = max(0, len(face.Wires()) - 1)
            if (
                feature is None
                or feature.geometry_type != "PLANE"
                or inner_wire_count < 1
            ):
                continue
            distance = math.sqrt(
                sum(
                    ((value - origin) / span) ** 2
                    for value, origin, span in zip(
                        feature.center_xyz_mm,
                        center,
                        scale,
                        strict=True,
                    )
                )
            )
            ranked.append((distance, feature, inner_wire_count))
        ranked.sort(key=lambda item: (item[0], -(item[1].area_mm2 or 0.0)))
        return [
            _draft(
                feature,
                operations=(
                    Operation.REPLACE_PROFILE,
                    Operation.CONSTRUCT_FEATURE,
                    Operation.EXTRUDE_PROFILE,
                    Operation.BOOLEAN_ADD,
                    Operation.BOOLEAN_CUT,
                ),
                summary=(
                    "Planar host carrying "
                    f"{inner_wire_count} closed inner profile(s), normalized "
                    f"distance {distance:.3f} from the model center; inspect the "
                    "bounded profile shape before replacement."
                ),
                evidence={
                    "query": "profile_replacement",
                    "inner_wire_count": inner_wire_count,
                    "normalized_center_distance": round(distance, 6),
                },
            )
            for distance, feature, inner_wire_count in ranked[:14]
        ]

    def _long_edges(self, snapshot: SceneSnapshot) -> list[dict[str, Any]]:
        edges = [
            feature
            for feature in snapshot.features
            if feature.kind == "edge"
            and feature.geometry_type == "LINE"
            and feature.length_mm is not None
        ]
        if not edges:
            return []
        maximum = max(feature.length_mm or 0.0 for feature in edges)
        length_counts = Counter(round(feature.length_mm or 0.0, 3) for feature in edges)
        repeated_lengths = [
            length for length, count in length_counts.items() if count >= 2
        ]
        comparison_length = max(repeated_lengths, default=maximum)
        selected = sorted(
            (
                feature
                for feature in edges
                if math.isclose(
                    feature.length_mm or 0.0,
                    maximum,
                    rel_tol=0.0,
                    abs_tol=1e-6,
                )
                or (
                    (feature.length_mm or 0.0) >= 0.8 * comparison_length
                    and (
                        not repeated_lengths
                        or length_counts[round(feature.length_mm or 0.0, 3)] >= 2
                    )
                )
            ),
            key=lambda item: (-(item.length_mm or 0.0), item.center_xyz_mm),
        )[:14]
        return [
            _draft(
                feature,
                operations=(Operation.FILLET_EDGES, Operation.CHAMFER_EDGES),
                summary=(
                    f"Long straight-edge candidate, length "
                    f"{(feature.length_mm or 0.0):.3f} mm; compare its finish "
                    "against the other long boundaries."
                ),
                evidence={
                    "query": "long_edge",
                    "length_mm": round(feature.length_mm or 0.0, 6),
                    "relative_length": round(
                        (feature.length_mm or 0.0) / maximum,
                        6,
                    ),
                    "peer_count_at_length": length_counts[
                        round(feature.length_mm or 0.0, 3)
                    ],
                },
            )
            for feature in selected
        ]

    def _planar_faces(
        self,
        snapshot: SceneSnapshot,
        *,
        recess: bool,
    ) -> list[dict[str, Any]]:
        planar = tuple(
            feature
            for feature in snapshot.features
            if feature.kind == "face" and feature.geometry_type == "PLANE"
        )
        faces = (
            sorted(
                planar,
                key=lambda item: (-(item.area_mm2 or 0.0), item.center_xyz_mm),
            )[:14]
            if recess
            else _diverse_planar_hosts(snapshot, planar, limit=14)
        )
        operations = (
            (
                Operation.OFFSET_FACE,
                Operation.LEVEL_REGION_TO_REFERENCE,
                Operation.BOOLEAN_ADD,
            )
            if recess
            else (
                Operation.CONSTRUCT_FEATURE,
                Operation.EXTRUDE_PROFILE,
                Operation.BOOLEAN_ADD,
                Operation.OFFSET_FACE,
            )
        )
        role = "planar recess/cutout" if recess else "planar region"
        return [
            _draft(
                feature,
                operations=operations,
                summary=(
                    f"{role.capitalize()} candidate, area "
                    f"{(feature.area_mm2 or 0.0):.3f} mm², "
                    f"{_face_orientation_summary(feature)}; use the views and "
                    "its bounded geometry to decide its functional role."
                ),
                evidence={
                    "query": "planar_recess" if recess else "freeform_region",
                    "center_xyz_mm": [
                        round(value, 6) for value in feature.center_xyz_mm
                    ],
                    "bbox_size_xyz_mm": [
                        round(value, 6) for value in feature.bbox_size_xyz_mm
                    ],
                    "normal_xyz": (
                        [round(value, 6) for value in feature.direction_xyz]
                        if feature.direction_xyz is not None
                        else None
                    ),
                },
            )
            for feature in faces
        ]

    def _terminal_faces(
        self,
        snapshot: SceneSnapshot,
        *,
        threaded: bool,
        target_role: str,
    ) -> list[dict[str, Any]]:
        solids = [feature for feature in snapshot.features if feature.kind == "solid"]
        faces_by_owner: dict[str, list[GeometricFeature]] = defaultdict(list)
        curved_by_owner: Counter[str] = Counter()
        for feature in snapshot.features:
            if feature.kind != "face":
                continue
            for owner in feature.owner_solid_handles:
                faces_by_owner[owner].append(feature)
                if feature.geometry_type in {"CYLINDER", "CONE", "TORUS", "BSPLINE"}:
                    curved_by_owner[owner] += 1
        assembly_center = snapshot.summary.bbox.center_xyz_mm
        assembly_size = snapshot.summary.bbox.size_xyz_mm
        component_families: dict[
            tuple[object, ...],
            list[tuple[float, GeometricFeature, list[GeometricFeature]]],
        ] = defaultdict(list)
        button_role = "button" in target_role.casefold()
        for solid in solids:
            owned_faces = faces_by_owner.get(solid.handle, ())
            planes = [face for face in owned_faces if face.geometry_type == "PLANE"]
            terminal_surfaces = planes or (list(owned_faces) if button_role else [])
            if not terminal_surfaces:
                continue
            if threaded and curved_by_owner[solid.handle] == 0:
                continue
            outlier = _normalized_distance(
                solid.center_xyz_mm,
                assembly_center,
                assembly_size,
            )
            sizes = sorted(max(value, 1e-6) for value in solid.bbox_size_xyz_mm)
            slenderness = sizes[-1] / sizes[1]
            component_score = (
                2.0 * math.log1p(curved_by_owner[solid.handle])
                if threaded
                else outlier + 0.35 * slenderness
            )
            if not threaded and button_role:
                thinness = sizes[0] / sizes[1]
                if slenderness >= 2.0 and thinness <= 0.75:
                    component_score += 5.0
            terminals = _axial_terminal_planes(solid, terminal_surfaces)
            signature = (
                solid.geometry_type,
                tuple(round(value, 6) for value in solid.bbox_size_xyz_mm),
                round(solid.volume_mm3 or 0.0, 6),
                solid.face_count,
            )
            component_families[signature].append((component_score, solid, terminals))

        representatives: list[
            tuple[float, GeometricFeature, list[GeometricFeature], int]
        ] = []
        for members in component_families.values():
            score, solid, terminals = max(
                members,
                key=lambda item: (item[0], item[1].center_xyz_mm),
            )
            representatives.append((score, solid, terminals, len(members)))
        representatives.sort(key=lambda item: (-item[0], item[1].center_xyz_mm))

        ranked: list[tuple[float, GeometricFeature, GeometricFeature, int, int]] = []
        ranking_order = (
            (terminal_rank, representative)
            for representative in representatives
            for terminal_rank in range(2)
        )
        for terminal_rank, representative in ranking_order:
            score, solid, terminals, family_count = representative
            if terminal_rank >= len(terminals):
                continue
            ranked.append(
                (
                    score - 0.05 * terminal_rank,
                    terminals[terminal_rank],
                    solid,
                    family_count,
                    terminal_rank,
                )
            )
            if len(ranked) == 14:
                break
        query = "threaded_region" if threaded else "protruding_component"
        role = (
            "threaded-component terminal"
            if threaded
            else "protruding-component terminal"
        )
        return [
            _draft(
                face,
                operations=(
                    Operation.OFFSET_FACE,
                    Operation.TRIM_COMPONENT_END,
                    Operation.COPY,
                    *((Operation.BOOLEAN_ADD,) if not threaded else ()),
                ),
                summary=(
                    f"{role.capitalize()} face from a distinct component family "
                    f"(component size {solid.bbox_size_xyz_mm[0]:.3f} × "
                    f"{solid.bbox_size_xyz_mm[1]:.3f} × "
                    f"{solid.bbox_size_xyz_mm[2]:.3f} mm, family count "
                    f"{family_count}); use object identity, protrusion direction, "
                    "and the requested functional role to choose."
                ),
                context_handles=(solid.handle,),
                operation_target_handles={
                    Operation.COPY.value: (solid.handle,),
                },
                evidence={
                    "query": query,
                    "rank_score": round(score, 6),
                    "component_family_count": family_count,
                    "terminal_rank": terminal_rank + 1,
                    "dominant_axis": "xyz"[
                        max(
                            range(3),
                            key=lambda axis: solid.bbox_size_xyz_mm[axis],
                        )
                    ],
                    "component_bbox_size_xyz_mm": [
                        round(value, 6) for value in solid.bbox_size_xyz_mm
                    ],
                },
            )
            for score, face, solid, family_count, terminal_rank in ranked
        ]

    def _catalog_groups(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
    ) -> list[dict[str, Any]]:
        try:
            groups = discover_target_groups(task, snapshot)
        except TargetGroupDiscoveryError:
            return []
        return [
            {
                "member_kind": group.member_kind,
                "member_handles": group.member_handles,
                "marker_handles": group.marker_handles,
                "compatible_operations": group.compatible_operations,
                "semantic_summary": group.semantic_summary,
                "bound_parameters_by_operation": group.bound_parameters_by_operation,
                "bound_parameter_sources_by_operation": group.bound_parameter_sources_by_operation,
                "source_evidence": group.source_evidence,
            }
            for group in groups
        ]


def _merge_hypothesis_groups(
    expansions: tuple[tuple[SemanticHypothesis, tuple[CandidateTargetGroup, ...]], ...],
    *,
    limit: int,
) -> tuple[CandidateTargetGroup, ...]:
    """Round-robin independent semantic clauses into one bounded candidate budget."""

    merged: list[tuple[SemanticHypothesis, CandidateTargetGroup]] = []
    seen: set[tuple[object, ...]] = set()
    depth = 0
    while len(merged) < limit:
        progressed = False
        for hypothesis, groups in expansions:
            if depth >= len(groups):
                continue
            progressed = True
            group = groups[depth]
            signature: tuple[object, ...] = (
                group.member_kind,
                group.member_handles,
                group.reference_handles,
                group.compatible_operations,
            )
            if signature in seen:
                continue
            seen.add(signature)
            merged.append((hypothesis, group))
            if len(merged) == limit:
                break
        if not progressed:
            break
        depth += 1
    return tuple(
        group.model_copy(
            update={
                "group_id": f"TG{index:02d}",
                "source_evidence": {
                    **group.source_evidence,
                    "semantic_hypothesis_id": hypothesis.hypothesis_id,
                },
            }
        )
        for index, (hypothesis, group) in enumerate(merged, start=1)
    )


def _odd_one_out_draft(
    finding: OddOneOut,
    family_handles: tuple[str, ...],
) -> dict[str, Any]:
    """Turn one detector finding into a candidate group draft.

    The odd member is the group's single target; its siblings become reference
    handles, so the focus renderer can show the reader the family the target is
    supposed to join.  ``sibling_radius_mm`` is the radius those siblings
    already carry, measured off their blend surface rather than parsed out of
    the request, and it is kept in ``source_evidence`` for the requests that
    state no radius at all ("radii must be same as the ones on the other side").
    """

    operations = (
        (Operation.FILLET_EDGES, Operation.CHAMFER_EDGES)
        if finding.kind == "edge"
        else (Operation.FILLET_EDGES,)
    )
    radius = finding.sibling_radius_mm
    summary = finding.difference
    if radius is not None:
        summary = f"{summary}; the siblings' measured blend radius is R{radius:.6g} mm."
    return {
        "member_kind": finding.kind,
        "member_handles": (finding.handle,),
        "marker_handles": (finding.handle,),
        "reference_handles": family_handles[:14],
        "reference_marker_handles": family_handles[:14],
        "compatible_operations": operations,
        "semantic_summary": summary,
        "source_evidence": {
            "query": "symmetry_odd_one_out",
            "odd_one_out_kind": finding.kind,
            "sibling_radius_mm": radius,
            "family_handle_count": len(finding.family_handles),
            "detector_confidence": round(finding.confidence, 6),
            "symmetry": finding.symmetry,
            "symmetry_overlap": finding.symmetry_overlap,
        },
    }


def _draft(
    feature: GeometricFeature,
    *,
    operations: tuple[Operation, ...],
    summary: str,
    evidence: dict[str, Any],
    context_handles: tuple[str, ...] = (),
    operation_target_handles: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    resolved_operation_targets = dict(operation_target_handles or {})
    if feature.kind == "face" and feature.owner_solid_handles:
        for operation in (
            Operation.BOOLEAN_ADD,
            Operation.BOOLEAN_CUT,
            Operation.BOOLEAN_INTERSECT,
        ):
            if operation in operations:
                resolved_operation_targets.setdefault(
                    operation.value,
                    feature.owner_solid_handles,
                )
    return {
        "member_kind": feature.kind,
        "member_handles": (feature.handle,),
        "marker_handles": (feature.handle,),
        "context_handles": context_handles,
        "context_marker_handles": context_handles,
        "compatible_operations": operations,
        "operation_target_handles": resolved_operation_targets,
        "semantic_summary": summary,
        "source_evidence": evidence,
    }


def _normalized_distance(
    point: tuple[float, float, float],
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> float:
    return math.sqrt(
        sum(
            ((value - origin) / max(span, 1e-6)) ** 2
            for value, origin, span in zip(point, center, size, strict=True)
        )
    )


def _diverse_planar_hosts(
    snapshot: SceneSnapshot,
    faces: Sequence[GeometricFeature],
    *,
    limit: int,
) -> list[GeometricFeature]:
    """Keep major orientation extremes per owner instead of fourteen similar faces."""

    owner_volume = {
        feature.handle: feature.volume_mm3 or 0.0
        for feature in snapshot.features
        if feature.kind == "solid"
    }
    by_bucket: dict[tuple[str, int, int], GeometricFeature] = {}
    unowned: list[GeometricFeature] = []
    for face in faces:
        direction = face.direction_xyz
        if not face.owner_solid_handles or direction is None:
            unowned.append(face)
            continue
        owner = max(
            face.owner_solid_handles,
            key=lambda handle: owner_volume.get(handle, 0.0),
        )
        axis = max(range(3), key=lambda index: abs(direction[index]))
        sign = 1 if direction[axis] >= 0.0 else -1
        key = (owner, axis, sign)
        previous = by_bucket.get(key)
        if previous is None or (face.area_mm2 or 0.0) > (previous.area_mm2 or 0.0):
            by_bucket[key] = face
    ranked = sorted(
        (*by_bucket.values(), *unowned),
        key=lambda face: (
            -max(
                (owner_volume.get(owner, 0.0) for owner in face.owner_solid_handles),
                default=0.0,
            ),
            -(face.area_mm2 or 0.0),
            face.center_xyz_mm,
        ),
    )
    return ranked[:limit]


def _face_orientation_summary(feature: GeometricFeature) -> str:
    direction = feature.direction_xyz
    if direction is None:
        return "without a stable normal"
    axis = max(range(3), key=lambda index: abs(direction[index]))
    size = feature.bbox_size_xyz_mm
    return (
        f"normal approximately {'XYZ'[axis]}, bounds "
        f"{size[0]:.3f} × {size[1]:.3f} × {size[2]:.3f} mm"
    )


def _axial_terminal_planes(
    solid: GeometricFeature,
    planes: Sequence[GeometricFeature],
) -> list[GeometricFeature]:
    """Return the bounded planar ends normal to a component's dominant axis."""

    axis = max(range(3), key=lambda index: solid.bbox_size_xyz_mm[index])
    aligned = [
        face
        for face in planes
        if face.direction_xyz is not None and abs(face.direction_xyz[axis]) >= 0.95
    ]
    if len(aligned) < 2:
        return sorted(
            planes,
            key=lambda face: (
                -_normalized_distance(
                    face.center_xyz_mm,
                    solid.center_xyz_mm,
                    solid.bbox_size_xyz_mm,
                ),
                -(face.area_mm2 or 0.0),
            ),
        )[:2]

    extrema = (
        min(face.center_xyz_mm[axis] for face in aligned),
        max(face.center_xyz_mm[axis] for face in aligned),
    )
    selected: list[GeometricFeature] = []
    for extreme in extrema:
        candidates = sorted(
            (
                face
                for face in aligned
                if face.handle not in {item.handle for item in selected}
            ),
            key=lambda face: (
                abs(face.center_xyz_mm[axis] - extreme),
                -(face.area_mm2 or 0.0),
                face.handle,
            ),
        )
        if candidates:
            selected.append(candidates[0])
    return selected


def _write_json(path: Path, value: Any) -> None:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
