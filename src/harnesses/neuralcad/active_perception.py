"""Bounded, source-only active perception before semantic CAD planning.

This module deliberately exposes one deep interface: ``ActivePerception.perceive``.
It converts source-frozen candidate groups into redacted hypotheses for a visual
judge, delegates targeted rendering only after the judge selects group IDs, and
records an immutable evidence packet suitable for a later planner call.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import Field, model_validator

from .candidate_groups import CandidateGroupError, load_candidate_target_groups
from .models import (
    CandidateTargetGroup,
    EditTask,
    GroundedEditTask,
    SceneSnapshot,
    StrictModel,
)
from .step_appearance import ColorSource, source_color_source
from .trace import file_sha256

_PRIVATE_TOPOLOGY_TOKEN = re.compile(
    r"\b(?:solid|face|edge):\d{4}:[0-9a-f]{10}\b",
    re.IGNORECASE,
)


class FocusOutcome(StrEnum):
    """The source-only result of one bounded visual grounding pass."""

    FOCUSED = "focused"
    AMBIGUOUS = "ambiguous"
    UNAVAILABLE = "unavailable"


class FocusHypothesis(StrictModel):
    """One VLM-safe candidate summary; exact topology remains private."""

    group_id: str = Field(pattern=r"^TG\d{2}$")
    member_kind: str = Field(min_length=1)
    member_count: int = Field(ge=1)
    semantic_summary: str = Field(min_length=1)
    marker_ids: tuple[str, ...] = ()


class CanonicalViewEvidence(StrictModel):
    """One readable source image supplied to the visual focus adapter."""

    name: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    image_sha256: str = Field(min_length=64, max_length=64)


class FocusRequest(StrictModel):
    """Redacted evidence supplied to the model-facing focus adapter."""

    request_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    canonical_views: tuple[CanonicalViewEvidence, ...] = Field(default=(), max_length=7)
    hypotheses: tuple[FocusHypothesis, ...] = ()
    prior_rationale: str | None = None
    render_color_source: ColorSource = "none"
    """Whether the attached images carry the model's own colour, and from where.

    Carried on the request rather than assumed by the prompt because it is a
    fact about the input file.  A judge told that a grey render shows "the
    narrow black lever" is not reading the image, it is filling a gap the prompt
    left open, and this field is what closes it.
    """

    @model_validator(mode="after")
    def reject_private_topology(self) -> FocusRequest:
        model_text = "\n".join(
            (
                self.instruction,
                self.prior_rationale or "",
                *(item.semantic_summary for item in self.hypotheses),
            )
        )
        if _PRIVATE_TOPOLOGY_TOKEN.search(model_text):
            raise ValueError("Focus request retained private source topology")
        return self


class FocusDecision(StrictModel):
    """Model answer restricted to source-frozen candidate-group IDs.

    ``FOCUSED`` means the intended target set is resolved; its cardinality is
    independent and may be one, two, or three groups for a plural request.
    """

    source_sha256: str = Field(min_length=64, max_length=64)
    outcome: FocusOutcome
    group_ids: tuple[str, ...] = Field(default=(), max_length=3)
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_outcome(self) -> FocusDecision:
        if len(set(self.group_ids)) != len(self.group_ids):
            raise ValueError("Focus decision group IDs must be unique")
        if self.outcome == FocusOutcome.FOCUSED and not self.group_ids:
            raise ValueError("A focused decision must name at least one group")
        if self.outcome == FocusOutcome.AMBIGUOUS and len(self.group_ids) < 2:
            raise ValueError("An ambiguous decision must name at least two groups")
        if self.outcome == FocusOutcome.UNAVAILABLE and self.group_ids:
            raise ValueError("An unavailable decision cannot name candidate groups")
        return self


class FocusRender(StrictModel):
    """Renderer output before the module hashes and publishes the image."""

    name: str = Field(min_length=1)
    parent_view_name: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    group_ids: tuple[str, ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def validate_groups(self) -> FocusRender:
        if len(set(self.group_ids)) != len(self.group_ids):
            raise ValueError("Rendered focus-view group IDs must be unique")
        return self


class FocusView(StrictModel):
    """Published focused view with deterministic content evidence."""

    name: str = Field(min_length=1)
    parent_view_name: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    image_sha256: str = Field(min_length=64, max_length=64)
    group_ids: tuple[str, ...] = Field(min_length=1, max_length=3)


class PerceptionIssue(StrictModel):
    """A fail-closed reason that never includes an exact B-rep handle."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)


class PerceptionReport(StrictModel):
    """Small round report usable as structured planner feedback.

    ``pruned_group_ids`` names candidates the renderer could not show a board
    for.  They stay in the report because a decision taken over a reduced board
    set is weaker evidence than one taken over the full set, and a downstream
    consumer can only discount what it can see.
    """

    source_sha256: str = Field(min_length=64, max_length=64)
    outcome: FocusOutcome
    candidate_group_ids: tuple[str, ...] = ()
    selected_group_ids: tuple[str, ...] = ()
    pruned_group_ids: tuple[str, ...] = ()
    focus_view_count: int = Field(ge=0)
    judge_name: str = Field(min_length=1)
    renderer_name: str = Field(min_length=1)
    error_code: str | None = None
    error_message: str | None = None

    @model_validator(mode="after")
    def validate_error(self) -> PerceptionReport:
        if (self.error_code is None) != (self.error_message is None):
            raise ValueError("Perception report errors require code and message")
        return self


class PerceptionPacket(StrictModel):
    """The sole public result of active perception; it is handle-free."""

    request_id: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    outcome: FocusOutcome
    hypotheses: tuple[FocusHypothesis, ...] = ()
    selected_group_ids: tuple[str, ...] = ()
    pruned_group_ids: tuple[str, ...] = ()
    focus_views: tuple[FocusView, ...] = ()
    report: PerceptionReport

    @property
    def unconfirmed_selected_group_ids(self) -> tuple[str, ...]:
        """Selected groups no focus board ever showed the judge.

        A non-empty result means the target was chosen without the visual
        evidence this stage exists to supply, which is the sharpest signal a
        ranking consumer can use to discount the resulting candidate.
        """

        pruned = set(self.pruned_group_ids)
        return tuple(
            group_id for group_id in self.selected_group_ids if group_id in pruned
        )

    @model_validator(mode="after")
    def validate_packet(self) -> PerceptionPacket:
        if self.outcome != self.report.outcome:
            raise ValueError("Packet and report outcomes must agree")
        if len(set(self.pruned_group_ids)) != len(self.pruned_group_ids):
            raise ValueError("Pruned candidate group IDs must be unique")
        if self.pruned_group_ids != self.report.pruned_group_ids:
            raise ValueError("Packet and report pruned groups must agree")
        if self.outcome == FocusOutcome.FOCUSED:
            if not self.selected_group_ids or not self.focus_views:
                raise ValueError(
                    "A focused packet requires a resolved target set and a focus view"
                )
        elif self.outcome == FocusOutcome.AMBIGUOUS:
            if len(self.selected_group_ids) < 2 or not self.focus_views:
                raise ValueError("An ambiguous packet requires hypotheses and views")
        elif self.selected_group_ids or self.focus_views:
            raise ValueError("An unavailable packet cannot publish focus evidence")
        return self


class FocusJudge(Protocol):
    """True-external seam for a vision model that chooses redacted group IDs."""

    name: str

    def choose(self, request: FocusRequest) -> FocusDecision: ...


class FocusGroundingError(ValueError):
    """A renderer's report that no requested group can be shown at all.

    Part of the :class:`FocusRenderer` seam: a renderer raises this instead of a
    bare error when every requested candidate group lacks a visible marker, so
    perception can name the groups it failed on rather than emit one generic
    "no usable views" string for every possible rendering fault.
    """

    def __init__(self, message: str, *, group_ids: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.group_ids = tuple(group_ids)


class FocusRenderer(Protocol):
    """Local-substitutable seam for target-fit source-only rendering.

    A renderer may return boards for a subset of ``groups`` when the remainder
    have no visible marker; perception records the shortfall as pruned evidence.
    It raises :class:`FocusGroundingError` only when the subset would be empty.
    """

    name: str

    def render(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        groups: tuple[CandidateTargetGroup, ...],
        output_dir: Path,
    ) -> Sequence[FocusRender]: ...


class _EvidenceRecorder:
    """Append-only JSON recorder scoped to one active-perception invocation."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir.resolve()
        if self.output_dir.exists():
            if not self.output_dir.is_dir() or any(self.output_dir.iterdir()):
                raise FileExistsError(
                    f"Active-perception trace directory must be new or empty: "
                    f"{self.output_dir}"
                )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write(self, filename: str, value: StrictModel) -> Path:
        path = self.output_dir / filename
        if path.exists():
            raise FileExistsError(f"Active-perception evidence already exists: {path}")
        path.write_text(
            json.dumps(
                value.model_dump(mode="json"),
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return path


class ActivePerception:
    """Ground source-only target hypotheses before the main edit planner runs."""

    def __init__(
        self,
        judge: FocusJudge,
        renderer: FocusRenderer,
        *,
        confirmation_judge: FocusJudge | None = None,
        max_hypotheses: int = 3,
        max_focus_views: int = 3,
        scout_samples: int = 1,
        confirmation_samples: int = 1,
    ) -> None:
        if not 1 <= max_hypotheses <= 3:
            raise ValueError("max_hypotheses must be between 1 and 3")
        if not 1 <= max_focus_views <= 3:
            raise ValueError("max_focus_views must be between 1 and 3")
        if not 1 <= scout_samples <= 3:
            raise ValueError("scout_samples must be between 1 and 3")
        if not 1 <= confirmation_samples <= 3:
            raise ValueError("confirmation_samples must be between 1 and 3")
        self._judge = judge
        self._confirmation_judge = confirmation_judge
        self._renderer = renderer
        self._max_hypotheses = max_hypotheses
        self._max_focus_views = max_focus_views
        self._scout_samples = scout_samples
        self._confirmation_samples = confirmation_samples

    def drain_call_records(self) -> tuple[object, ...]:
        """Expose secret-free scout and confirmation evidence to the harness trace."""

        records: list[object] = []
        drained_judges: set[int] = set()
        for judge in (self._judge, self._confirmation_judge):
            if judge is None or id(judge) in drained_judges:
                continue
            drained_judges.add(id(judge))
            drain = getattr(judge, "drain_call_records", None)
            if callable(drain):
                records.extend(drain())
        return tuple(records)

    def perceive(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        output_dir: Path,
    ) -> PerceptionPacket:
        """Produce bounded visual evidence without exposing topology to the judge."""

        recorder = _EvidenceRecorder(output_dir)
        groups, group_issue = self._validated_groups(task, snapshot)
        hypotheses = _redacted_hypotheses(task, snapshot, groups)
        canonical_views, canonical_view_issue = _canonical_view_evidence(snapshot)
        request = FocusRequest(
            request_id=task.request_id,
            instruction=task.instruction,
            source_sha256=snapshot.source_sha256,
            canonical_views=canonical_views,
            hypotheses=hypotheses,
            render_color_source=source_color_source(
                snapshot.source_path,
                snapshot.source_sha256,
            ),
        )
        recorder.write("01_focus_request.json", request)

        if group_issue is not None:
            decision = _unavailable_decision(
                snapshot.source_sha256, group_issue.message
            )
            recorder.write("02_focus_decision.json", decision)
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                decision,
                (),
                (),
                group_issue,
            )
        if canonical_view_issue is not None:
            decision = _unavailable_decision(
                snapshot.source_sha256,
                canonical_view_issue.message,
            )
            recorder.write("02_focus_decision.json", decision)
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                decision,
                (),
                (),
                canonical_view_issue,
            )
        if not groups:
            issue = PerceptionIssue(
                code="no_candidate_groups",
                message="No source-frozen candidate target groups are available.",
            )
            decision = _unavailable_decision(snapshot.source_sha256, issue.message)
            recorder.write("02_focus_decision.json", decision)
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                decision,
                (),
                (),
                issue,
            )

        decision, judge_issue = self._judge_consensus(
            request,
            snapshot,
            groups,
            self._judge,
            self._scout_samples,
            recorder,
            sample_prefix="02_focus_sample",
            aggregate_filename="02_focus_decision.json",
        )
        if judge_issue is not None:
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                decision,
                (),
                (),
                judge_issue,
            )

        decision_issue = self._validate_decision(decision, groups, snapshot)
        if decision_issue is not None:
            unavailable = _unavailable_decision(
                snapshot.source_sha256, decision_issue.message
            )
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                unavailable,
                (),
                (),
                decision_issue,
            )
        if decision.outcome == FocusOutcome.UNAVAILABLE:
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                decision,
                (),
                (),
                None,
            )

        selected = tuple(groups[group_id] for group_id in decision.group_ids)
        focus_views, pruned_group_ids, render_issue = self._render_focus_views(
            task,
            snapshot,
            selected,
            recorder.output_dir / "focus_views",
        )
        if render_issue is not None:
            unavailable = _unavailable_decision(
                snapshot.source_sha256, render_issue.message
            )
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                unavailable,
                (),
                (),
                render_issue,
                pruned_group_ids,
            )
        if (
            decision.outcome == FocusOutcome.AMBIGUOUS
            and self._confirmation_judge is not None
        ):
            confirmation_request = _confirmation_request(
                task,
                snapshot,
                hypotheses,
                decision.group_ids,
                focus_views,
                decision.rationale,
            )
            recorder.write("03_confirmation_request.json", confirmation_request)
            shortlist = {group_id: groups[group_id] for group_id in decision.group_ids}
            confirmation, confirmation_issue = self._judge_consensus(
                confirmation_request,
                snapshot,
                shortlist,
                self._confirmation_judge,
                self._confirmation_samples,
                recorder,
                sample_prefix="04_confirmation_sample",
                aggregate_filename="04_confirmation_decision.json",
            )
            if confirmation_issue is not None:
                return self._finish(
                    recorder,
                    task,
                    snapshot,
                    hypotheses,
                    confirmation,
                    (),
                    (),
                    confirmation_issue,
                    pruned_group_ids,
                )
            confirmation_issue = self._validate_decision(
                confirmation,
                shortlist,
                snapshot,
            )
            if confirmation_issue is not None:
                unavailable = _unavailable_decision(
                    snapshot.source_sha256,
                    confirmation_issue.message,
                )
                return self._finish(
                    recorder,
                    task,
                    snapshot,
                    hypotheses,
                    unavailable,
                    (),
                    (),
                    confirmation_issue,
                    pruned_group_ids,
                )
            if confirmation.outcome == FocusOutcome.UNAVAILABLE:
                return self._finish(
                    recorder,
                    task,
                    snapshot,
                    hypotheses,
                    decision,
                    decision.group_ids,
                    focus_views,
                    None,
                    pruned_group_ids,
                )
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                confirmation,
                confirmation.group_ids,
                focus_views,
                None,
                pruned_group_ids,
            )
        return self._finish(
            recorder,
            task,
            snapshot,
            hypotheses,
            decision,
            decision.group_ids,
            focus_views,
            None,
            pruned_group_ids,
        )

    def reconsider(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        output_dir: Path,
        *,
        prior_rationale: str,
    ) -> PerceptionPacket:
        """Arbitrate an incumbent focus lock against a planner-grounded challenger."""

        recorder = _EvidenceRecorder(output_dir)
        groups, group_issue = self._validated_groups(task, snapshot)
        hypotheses = _redacted_hypotheses(task, snapshot, groups)
        if group_issue is not None or not 2 <= len(groups) <= self._max_hypotheses:
            issue = group_issue or PerceptionIssue(
                code="target_challenge_group_error",
                message="Target reconsideration requires two or three valid groups.",
            )
            decision = _unavailable_decision(snapshot.source_sha256, issue.message)
            recorder.write("02_focus_decision.json", decision)
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                decision,
                (),
                (),
                issue,
            )
        selected = tuple(groups.values())
        focus_views, pruned_group_ids, render_issue = self._render_focus_views(
            task,
            snapshot,
            selected,
            recorder.output_dir / "focus_views",
        )
        if render_issue is not None:
            decision = _unavailable_decision(
                snapshot.source_sha256,
                render_issue.message,
            )
            recorder.write("02_focus_decision.json", decision)
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                decision,
                (),
                (),
                render_issue,
                pruned_group_ids,
            )
        request = _confirmation_request(
            task,
            snapshot,
            hypotheses,
            tuple(groups),
            focus_views,
            prior_rationale,
        )
        recorder.write("01_focus_request.json", request)
        judge = self._confirmation_judge or self._judge
        sample_count = (
            self._confirmation_samples
            if self._confirmation_judge is not None
            else self._scout_samples
        )
        decision, judge_issue = self._judge_consensus(
            request,
            snapshot,
            groups,
            judge,
            sample_count,
            recorder,
            sample_prefix="02_focus_sample",
            aggregate_filename="02_focus_decision.json",
        )
        decision_issue = (
            self._validate_decision(decision, groups, snapshot)
            if judge_issue is None
            else judge_issue
        )
        if decision_issue is not None:
            unavailable = _unavailable_decision(
                snapshot.source_sha256,
                decision_issue.message,
            )
            return self._finish(
                recorder,
                task,
                snapshot,
                hypotheses,
                unavailable,
                (),
                (),
                decision_issue,
                pruned_group_ids,
            )
        return self._finish(
            recorder,
            task,
            snapshot,
            hypotheses,
            decision,
            decision.group_ids,
            focus_views,
            None,
            pruned_group_ids,
        )

    def _validated_groups(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
    ) -> tuple[dict[str, CandidateTargetGroup], PerceptionIssue | None]:
        try:
            source_sha256 = file_sha256(task.step_path)
        except OSError:
            return {}, PerceptionIssue(
                code="source_input_error",
                message="The source STEP input could not be read for validation.",
            )
        if snapshot.source_sha256 != source_sha256:
            return {}, PerceptionIssue(
                code="source_hash_mismatch",
                message="The task STEP input does not match the supplied snapshot.",
            )
        try:
            return load_candidate_target_groups(task, snapshot), None
        except CandidateGroupError:
            return {}, PerceptionIssue(
                code="candidate_group_error",
                message="Candidate target groups failed source validation.",
            )

    def _judge_decision(
        self,
        request: FocusRequest,
        snapshot: SceneSnapshot,
        judge: FocusJudge,
    ) -> tuple[FocusDecision, PerceptionIssue | None]:
        try:
            decision = judge.choose(request)
        except Exception:  # noqa: BLE001 - external adapter failures are evidence
            issue = PerceptionIssue(
                code="focus_judge_error",
                message="The focus judge did not return a usable decision.",
            )
            return _unavailable_decision(snapshot.source_sha256, issue.message), issue
        if not isinstance(decision, FocusDecision):
            issue = PerceptionIssue(
                code="focus_judge_schema_error",
                message="The focus judge returned an invalid decision object.",
            )
            return _unavailable_decision(snapshot.source_sha256, issue.message), issue
        return decision, None

    def _judge_consensus(
        self,
        request: FocusRequest,
        snapshot: SceneSnapshot,
        groups: dict[str, CandidateTargetGroup],
        judge: FocusJudge,
        sample_count: int,
        recorder: _EvidenceRecorder,
        *,
        sample_prefix: str,
        aggregate_filename: str,
    ) -> tuple[FocusDecision, PerceptionIssue | None]:
        """Sample one cached visual request and preserve every valid target choice."""

        decisions: list[FocusDecision] = []
        last_issue: PerceptionIssue | None = None
        for index in range(1, sample_count + 1):
            decision, issue = self._judge_decision(request, snapshot, judge)
            if sample_count > 1:
                recorder.write(f"{sample_prefix}_{index:02d}.json", decision)
            validation_issue = (
                self._validate_decision(decision, groups, snapshot)
                if issue is None
                else issue
            )
            if validation_issue is None:
                decisions.append(decision)
            else:
                last_issue = validation_issue
        if decisions:
            consensus = _merge_focus_decisions(
                snapshot.source_sha256,
                tuple(decisions),
                self._max_hypotheses,
            )
            recorder.write(aggregate_filename, consensus)
            return consensus, None
        unavailable = _unavailable_decision(
            snapshot.source_sha256,
            last_issue.message if last_issue else "No focus sample was usable.",
        )
        recorder.write(aggregate_filename, unavailable)
        return unavailable, last_issue or PerceptionIssue(
            code="focus_consensus_empty",
            message="No focus sample was usable.",
        )

    def _validate_decision(
        self,
        decision: FocusDecision,
        groups: dict[str, CandidateTargetGroup],
        snapshot: SceneSnapshot,
    ) -> PerceptionIssue | None:
        if decision.source_sha256 != snapshot.source_sha256:
            return PerceptionIssue(
                code="decision_source_mismatch",
                message="The focus decision belongs to a different source snapshot.",
            )
        if len(decision.group_ids) > self._max_hypotheses:
            return PerceptionIssue(
                code="hypothesis_budget_exhausted",
                message="The focus decision exceeded the configured hypothesis budget.",
            )
        unknown = set(decision.group_ids) - set(groups)
        if unknown:
            return PerceptionIssue(
                code="unknown_candidate_group",
                message="The focus decision named a candidate group not available here.",
            )
        return None

    def _render_focus_views(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        selected: tuple[CandidateTargetGroup, ...],
        output_dir: Path,
    ) -> tuple[tuple[FocusView, ...], tuple[str, ...], PerceptionIssue | None]:
        """Publish the boards a renderer produced and the candidates it dropped.

        The second element names selected groups with no board.  A partial batch
        is evidence, not a failure: only an empty one fails closed.
        """

        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            rendered = tuple(
                self._renderer.render(task, snapshot, selected, output_dir)
            )
        except FocusGroundingError as exc:
            return (
                (),
                tuple(exc.group_ids),
                PerceptionIssue(code="focus_markers_invisible", message=str(exc)),
            )
        except Exception:  # noqa: BLE001 - local rendering failures are evidence
            return _render_failure(
                "focus_renderer_error",
                "The focus renderer did not produce usable target views.",
            )
        if not rendered or len(rendered) > self._max_focus_views:
            return _render_failure(
                "focus_renderer_budget_error",
                "The focus renderer violated the configured view budget.",
            )
        selected_ids = {group.group_id for group in selected}
        focus_views: list[FocusView] = []
        rendered_names: set[str] = set()
        visible_ids: set[str] = set()
        for render in rendered:
            if not isinstance(render, FocusRender) or render.name in rendered_names:
                return _render_failure(
                    "focus_renderer_schema_error",
                    "The focus renderer returned invalid target-view evidence.",
                )
            rendered_names.add(render.name)
            if not set(render.group_ids).issubset(selected_ids):
                return _render_failure(
                    "focus_renderer_group_error",
                    "A focused view was not tied to the selected candidates.",
                )
            image_path = Path(render.image_path).resolve()
            if (
                not image_path.is_relative_to(output_dir.resolve())
                or not image_path.is_file()
            ):
                return _render_failure(
                    "focus_renderer_path_error",
                    "A focused view was not written inside the trace directory.",
                )
            visible_ids.update(render.group_ids)
            focus_views.append(
                FocusView(
                    name=render.name,
                    parent_view_name=render.parent_view_name,
                    image_path=str(image_path),
                    image_sha256=file_sha256(image_path),
                    group_ids=render.group_ids,
                )
            )
        if not visible_ids:
            return _render_failure(
                "focus_renderer_coverage_error",
                "Focused views did not cover any selected candidate.",
            )
        return tuple(focus_views), tuple(sorted(selected_ids - visible_ids)), None

    def _finish(
        self,
        recorder: _EvidenceRecorder,
        task: EditTask,
        snapshot: SceneSnapshot,
        hypotheses: tuple[FocusHypothesis, ...],
        decision: FocusDecision,
        selected_group_ids: tuple[str, ...],
        focus_views: tuple[FocusView, ...],
        issue: PerceptionIssue | None,
        pruned_group_ids: tuple[str, ...] = (),
    ) -> PerceptionPacket:
        report = PerceptionReport(
            source_sha256=snapshot.source_sha256,
            outcome=decision.outcome,
            candidate_group_ids=tuple(item.group_id for item in hypotheses),
            selected_group_ids=selected_group_ids,
            pruned_group_ids=pruned_group_ids,
            focus_view_count=len(focus_views),
            judge_name=_adapter_name(self._judge),
            renderer_name=_adapter_name(self._renderer),
            error_code=issue.code if issue is not None else None,
            error_message=issue.message if issue is not None else None,
        )
        packet = PerceptionPacket(
            request_id=task.request_id,
            source_sha256=snapshot.source_sha256,
            outcome=decision.outcome,
            hypotheses=hypotheses,
            selected_group_ids=selected_group_ids,
            pruned_group_ids=pruned_group_ids,
            focus_views=focus_views,
            report=report,
        )
        recorder.write("03_perception_report.json", report)
        recorder.write("04_perception_packet.json", packet)
        return packet


def _redacted_hypotheses(
    task: EditTask,
    snapshot: SceneSnapshot,
    groups: dict[str, CandidateTargetGroup],
) -> tuple[FocusHypothesis, ...]:
    marker_by_handle = _marker_by_handle(task)
    private_handles = tuple(
        sorted(
            (feature.handle for feature in snapshot.features),
            key=len,
            reverse=True,
        )
    )

    def redacted_summary(summary: str) -> str:
        for handle in private_handles:
            summary = summary.replace(handle, "<private-topology>")
        return summary

    return tuple(
        FocusHypothesis(
            group_id=group.group_id,
            member_kind=group.member_kind,
            member_count=len(group.member_handles),
            semantic_summary=redacted_summary(group.semantic_summary),
            marker_ids=tuple(
                marker_by_handle[handle]
                for handle in dict.fromkeys(
                    (
                        *group.marker_handles,
                        *group.context_marker_handles,
                        *group.reference_marker_handles,
                    )
                )
                if handle in marker_by_handle
            ),
        )
        for group in groups.values()
    )


def _merge_focus_decisions(
    source_sha256: str,
    decisions: tuple[FocusDecision, ...],
    max_hypotheses: int,
) -> FocusDecision:
    """Keep divergent valid samples as bounded hypotheses instead of hiding variance."""

    if len(decisions) == 1:
        return decisions[0]
    actionable = tuple(
        decision
        for decision in decisions
        if decision.outcome != FocusOutcome.UNAVAILABLE and decision.group_ids
    )
    if not actionable:
        return _unavailable_decision(
            source_sha256,
            "Every focus sample reported that the target was unavailable.",
        )
    tally = _tally_focus_samples(actionable)
    ranked = tuple(
        sorted(
            tally,
            key=lambda group_id: (
                -tally[group_id].named,
                -tally[group_id].rank_score,
                group_id,
            ),
        )
    )[:max_hypotheses]
    decision_sets = {frozenset(decision.group_ids) for decision in actionable}
    unanimous_focus = len(decision_sets) == 1 and all(
        decision.outcome == FocusOutcome.FOCUSED for decision in actionable
    )
    outcome = (
        FocusOutcome.FOCUSED
        if unanimous_focus or len(ranked) == 1
        else FocusOutcome.AMBIGUOUS
    )
    return FocusDecision(
        source_sha256=source_sha256,
        outcome=outcome,
        group_ids=ranked,
        rationale=_consensus_rationale(decisions, actionable, tally, ranked),
    )


@dataclass(frozen=True, slots=True)
class _GroupTally:
    """How many independent samples named one group, and how highly."""

    named: int
    led: int
    rank_score: float


def _tally_focus_samples(
    actionable: tuple[FocusDecision, ...],
) -> dict[str, _GroupTally]:
    """Score every named group by sample support, ignoring which sample came first.

    ``named`` counts the samples that retained the group at all and decides the
    shortlist, because membership survives the ``max_hypotheses`` truncation.
    ``rank_score`` sums the reciprocal of each in-sample position, so a group two
    samples led with outranks one three samples listed last. Ties fall through to
    the group ID: the tie-break must not be "whichever sample was drawn first",
    which is the very coin flip the sampling exists to average out.
    """

    named: dict[str, int] = {}
    led: dict[str, int] = {}
    rank_score: dict[str, float] = {}
    for decision in actionable:
        for position, group_id in enumerate(decision.group_ids):
            named[group_id] = named.get(group_id, 0) + 1
            rank_score[group_id] = rank_score.get(group_id, 0.0) + 1.0 / (position + 1)
            if position == 0:
                led[group_id] = led.get(group_id, 0) + 1
    return {
        group_id: _GroupTally(
            named=count,
            led=led.get(group_id, 0),
            rank_score=rank_score[group_id],
        )
        for group_id, count in named.items()
    }


def _consensus_rationale(
    decisions: tuple[FocusDecision, ...],
    actionable: tuple[FocusDecision, ...],
    tally: dict[str, _GroupTally],
    ranked: tuple[str, ...],
) -> str:
    """Hand the next stage a vote distribution instead of one sample's advocacy.

    Measured on 39 recorded public-48 cases, the confirmation stage returned the
    scout's first-listed group 35 times (89.7%), and the confirmation prompt is
    told not to reverse the scout "without stating the contradictory visual
    evidence". A single sample's narrative therefore decides the edit. When the
    samples disagree there is no single narrative to defer to, and saying so
    plainly is what keeps the better-evidenced stage free to arbitrate.
    """

    leaders = {decision.group_ids[0] for decision in actionable if decision.group_ids}
    retained = {frozenset(decision.group_ids) for decision in actionable}
    counts = ", ".join(
        f"{group_id} named by {tally[group_id].named}/{len(actionable)}"
        f" and led by {tally[group_id].led}"
        for group_id in ranked
    )
    samples = " | ".join(
        f"S{index}"
        + (f" (led with {decision.group_ids[0]})" if decision.group_ids else "")
        + f": {decision.rationale}"
        for index, decision in enumerate(decisions, start=1)
    )
    if len(retained) == 1:
        return (
            f"All {len(actionable)} independent samples over the identical cached "
            f"views agreed on {', '.join(ranked)} ({counts}). {samples}"
        )
    if len(leaders) == 1:
        return (
            f"All {len(actionable)} independent samples over the identical cached "
            f"views led with {next(iter(leaders))} but retained different "
            f"alternatives ({counts}). The alternatives below are unconfirmed, "
            f"not rejected. {samples}"
        )
    return (
        f"The samples did not agree: {len(actionable)} independent draws over the "
        f"identical cached views produced {len(leaders)} different first choices "
        f"({counts}). What follows is a disagreement, not a ranked recommendation; "
        "the retained IDs are competing readings of the same pixels and their "
        "order carries no preference. Decide between them from the focus views "
        f"rather than from any one sample below. {samples}"
    )


def _confirmation_request(
    task: EditTask,
    snapshot: SceneSnapshot,
    hypotheses: tuple[FocusHypothesis, ...],
    shortlist_group_ids: tuple[str, ...],
    focus_views: tuple[FocusView, ...],
    prior_rationale: str,
) -> FocusRequest:
    """Retain scout hypotheses, contrast boards, and bounded source context."""

    shortlisted = set(shortlist_group_ids)
    focus_evidence = tuple(
        CanonicalViewEvidence(
            name=view.name,
            image_path=view.image_path,
            image_sha256=view.image_sha256,
        )
        for view in focus_views
    )
    source_context, source_issue = _canonical_view_evidence(snapshot)
    if source_issue is not None:
        source_context = ()
    context_budget = max(0, 7 - len(focus_evidence))
    retained_context = tuple(
        view.model_copy(update={"name": f"context_{view.name}"})
        for view in source_context[:context_budget]
    )
    return FocusRequest(
        request_id=task.request_id,
        instruction=task.instruction,
        source_sha256=snapshot.source_sha256,
        prior_rationale=prior_rationale,
        canonical_views=focus_evidence + retained_context,
        hypotheses=tuple(
            hypothesis
            for hypothesis in hypotheses
            if hypothesis.group_id in shortlisted
        ),
        render_color_source=source_color_source(
            snapshot.source_path,
            snapshot.source_sha256,
        ),
    )


def _marker_by_handle(task: EditTask) -> dict[str, str]:
    raw_markers = (
        task.grounding.planner_markers
        if isinstance(task, GroundedEditTask)
        else task.metadata.get("planner_markers")
    )
    if not isinstance(raw_markers, (list, tuple)):
        return {}
    marker_by_handle: dict[str, str] = {}
    for marker in raw_markers:
        if not isinstance(marker, dict):
            continue
        handle = marker.get("handle")
        marker_id = marker.get("marker_id")
        if isinstance(handle, str) and isinstance(marker_id, str):
            marker_by_handle[handle] = marker_id
    return marker_by_handle


def _canonical_view_evidence(
    snapshot: SceneSnapshot,
) -> tuple[tuple[CanonicalViewEvidence, ...], PerceptionIssue | None]:
    if not snapshot.views:
        return (), PerceptionIssue(
            code="canonical_views_unavailable",
            message="No readable canonical source views are available for focus.",
        )
    if len(snapshot.views) > 7:
        return (), PerceptionIssue(
            code="canonical_view_budget_error",
            message="Active perception accepts at most seven canonical source views.",
        )
    evidence: list[CanonicalViewEvidence] = []
    for view in snapshot.views:
        image_path = Path(view.path).resolve()
        try:
            image_sha256 = file_sha256(image_path)
        except OSError:
            return (), PerceptionIssue(
                code="canonical_view_input_error",
                message="A canonical source view could not be read for focus.",
            )
        if image_sha256 != view.sha256:
            return (), PerceptionIssue(
                code="canonical_view_hash_mismatch",
                message="A canonical source view changed after source inspection.",
            )
        evidence.append(
            CanonicalViewEvidence(
                name=view.name,
                image_path=str(image_path),
                image_sha256=image_sha256,
            )
        )
    return tuple(evidence), None


def _render_failure(
    code: str,
    message: str,
) -> tuple[tuple[FocusView, ...], tuple[str, ...], PerceptionIssue]:
    """Return the empty focus-render result carrying one fail-closed reason."""

    return (), (), PerceptionIssue(code=code, message=message)


def _unavailable_decision(source_sha256: str, rationale: str) -> FocusDecision:
    return FocusDecision(
        source_sha256=source_sha256,
        outcome=FocusOutcome.UNAVAILABLE,
        rationale=rationale,
    )


def _adapter_name(adapter: object) -> str:
    name = getattr(adapter, "name", None)
    return name if isinstance(name, str) and name else type(adapter).__name__
