"""Public-interface tests for active source-only perception."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq
from PIL import Image

from src.harnesses.neuralcad.active_perception import (
    ActivePerception,
    FocusDecision,
    FocusGroundingError,
    FocusOutcome,
    FocusRender,
    _merge_focus_decisions,
)
from src.harnesses.neuralcad.models import (
    CandidateTargetGroup,
    EditTask,
    Operation,
)
from src.harnesses.neuralcad.observer import inspect_step


class DeterministicFocusJudge:
    """Test adapter for the model-facing, redacted focus seam."""

    name = "deterministic-focus-judge"

    def __init__(
        self,
        *,
        outcome: FocusOutcome = FocusOutcome.FOCUSED,
        group_ids: tuple[str, ...] = ("TG01",),
        source_sha256: str | None = None,
    ) -> None:
        self.outcome = outcome
        self.group_ids = group_ids
        self.source_sha256 = source_sha256
        self.requests = []

    def choose(self, request):
        self.requests.append(request)
        return FocusDecision(
            source_sha256=self.source_sha256 or request.source_sha256,
            outcome=self.outcome,
            group_ids=self.group_ids,
            rationale="The deterministic test fixture selected these candidates.",
        )


class SequenceFocusJudge:
    """Return a bounded sequence for consensus and variance controls."""

    name = "sequence-focus-judge"

    def __init__(
        self,
        decisions: tuple[tuple[FocusOutcome, tuple[str, ...]], ...],
    ) -> None:
        self.decisions = decisions
        self.requests = []

    def choose(self, request):
        self.requests.append(request)
        outcome, group_ids = self.decisions[len(self.requests) - 1]
        return FocusDecision(
            source_sha256=request.source_sha256,
            outcome=outcome,
            group_ids=group_ids,
            rationale=f"Deterministic sample {len(self.requests)}.",
        )


class DeterministicFocusRenderer:
    """Test adapter for the local geometry/rendering seam."""

    name = "deterministic-focus-renderer"

    def __init__(self) -> None:
        self.calls = []

    def render(self, task, snapshot, groups, output_dir):
        self.calls.append((task, snapshot, groups, output_dir))
        rendered = []
        for index, group in enumerate(groups, start=1):
            image_path = output_dir / f"focus_{index:02d}.png"
            image_path.write_bytes(f"focus:{group.group_id}".encode())
            rendered.append(
                FocusRender(
                    name=f"focus_{index:02d}",
                    parent_view_name="front",
                    image_path=str(image_path),
                    group_ids=(group.group_id,),
                )
            )
        return tuple(rendered)


class PartialFocusRenderer:
    """Draw a board for every group except the ones it cannot ground."""

    name = "partial-focus-renderer"

    def __init__(self, ungroundable: tuple[str, ...]) -> None:
        self.ungroundable = set(ungroundable)
        self.calls = []

    def render(self, task, snapshot, groups, output_dir):
        self.calls.append((task, snapshot, groups, output_dir))
        rendered = []
        for index, group in enumerate(groups, start=1):
            if group.group_id in self.ungroundable:
                continue
            image_path = output_dir / f"focus_{index:02d}.png"
            image_path.write_bytes(f"focus:{group.group_id}".encode())
            rendered.append(
                FocusRender(
                    name=f"focus_{index:02d}",
                    parent_view_name="front",
                    image_path=str(image_path),
                    group_ids=(group.group_id,),
                )
            )
        return tuple(rendered)


class UngroundableFocusRenderer:
    """Report, specifically, that no selected group has a visible marker."""

    name = "ungroundable-focus-renderer"

    def __init__(self) -> None:
        self.calls = []

    def render(self, task, snapshot, groups, output_dir):
        self.calls.append((task, snapshot, groups, output_dir))
        group_ids = tuple(group.group_id for group in groups)
        raise FocusGroundingError(
            "No selected candidate group has a visible focus marker in any "
            "target or canonical source view: " + ", ".join(group_ids),
            group_ids=group_ids,
        )


class BrokenFocusRenderer:
    """Fail the way an unexpected local rendering fault would."""

    name = "broken-focus-renderer"

    def render(self, task, snapshot, groups, output_dir):
        raise RuntimeError("offscreen buffer unavailable")


class ActivePerceptionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.step_path = self.root / "box.step"
        self.front_view_path = self.root / "front.png"
        Image.new("RGB", (4, 4), color=(32, 64, 96)).save(self.front_view_path)
        shape = cast(cq.Shape, cq.Workplane("XY").box(20, 12, 8).val())
        cq.exporters.export(shape, str(self.step_path))
        self.base_task = EditTask(
            request_id="active-perception-box",
            instruction="Add a 0.5 mm fillet to the selected edge.",
            step_path=self.step_path,
            source_views={"front": self.front_view_path},
        )
        self.snapshot = inspect_step(self.base_task)
        self.edge_handle = next(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge"
        )
        self.task = self._task_with_group()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _task_with_group(self, *, stale: bool = False) -> EditTask:
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=("0" * 64 if stale else self.snapshot.source_sha256),
            member_kind="edge",
            member_handles=(self.edge_handle,),
            marker_handles=(self.edge_handle,),
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="One front-facing candidate edge.",
        )
        return self.base_task.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [group.model_dump(mode="json")],
                    "planner_markers": [
                        {"marker_id": "C01", "handle": self.edge_handle}
                    ],
                }
            }
        )

    def _task_with_two_groups(self) -> EditTask:
        second_handle = next(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge" and feature.handle != self.edge_handle
        )
        second = CandidateTargetGroup(
            group_id="TG02",
            source_sha256=self.snapshot.source_sha256,
            member_kind="edge",
            member_handles=(second_handle,),
            marker_handles=(second_handle,),
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="A competing edge candidate.",
        )
        first = self.task.metadata["candidate_target_groups"]
        markers = self.task.metadata["planner_markers"]
        assert isinstance(first, list)
        assert isinstance(markers, list)
        return self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "candidate_target_groups": [
                        *first,
                        second.model_dump(mode="json"),
                    ],
                    "planner_markers": [
                        *markers,
                        {"marker_id": "C02", "handle": second_handle},
                    ],
                }
            }
        )

    def test_scout_consensus_preserves_divergent_cached_view_choices(self) -> None:
        judge = SequenceFocusJudge(
            (
                (FocusOutcome.FOCUSED, ("TG01",)),
                (FocusOutcome.FOCUSED, ("TG02",)),
                (FocusOutcome.FOCUSED, ("TG01",)),
            )
        )
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(
            judge,
            renderer,
            scout_samples=3,
            max_hypotheses=2,
        ).perceive(
            self._task_with_two_groups(),
            self.snapshot,
            self.root / "scout-consensus",
        )

        self.assertEqual(packet.outcome, FocusOutcome.AMBIGUOUS)
        self.assertEqual(packet.selected_group_ids, ("TG01", "TG02"))
        self.assertEqual(len(judge.requests), 3)
        self.assertTrue(all(request == judge.requests[0] for request in judge.requests))
        self.assertEqual(len(renderer.calls), 1)
        self.assertTrue(
            (self.root / "scout-consensus/02_focus_sample_03.json").is_file()
        )

    def test_confirmation_consensus_keeps_distinct_executable_variants(self) -> None:
        scout = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02"),
        )
        confirmation = SequenceFocusJudge(
            (
                (FocusOutcome.FOCUSED, ("TG01",)),
                (FocusOutcome.FOCUSED, ("TG02",)),
            )
        )
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(
            scout,
            renderer,
            confirmation_judge=confirmation,
            confirmation_samples=2,
            max_hypotheses=2,
        ).perceive(
            self._task_with_two_groups(),
            self.snapshot,
            self.root / "confirmation-consensus",
        )

        self.assertEqual(packet.outcome, FocusOutcome.AMBIGUOUS)
        self.assertEqual(packet.selected_group_ids, ("TG01", "TG02"))
        self.assertEqual(len(renderer.calls), 1)
        self.assertEqual(len(confirmation.requests), 2)
        self.assertTrue(
            all(
                request == confirmation.requests[0] for request in confirmation.requests
            )
        )
        self.assertTrue(
            (
                self.root / "confirmation-consensus/04_confirmation_sample_02.json"
            ).is_file()
        )

    def test_perceive_returns_redacted_focused_packet_and_trace(self) -> None:
        judge = DeterministicFocusJudge()
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(judge, renderer).perceive(
            self.task,
            self.snapshot,
            self.root / "perception",
        )

        self.assertEqual(packet.outcome, FocusOutcome.FOCUSED)
        self.assertEqual(packet.selected_group_ids, ("TG01",))
        self.assertEqual(len(packet.focus_views), 1)
        self.assertEqual(
            packet.focus_views[0].image_sha256,
            hashlib.sha256(b"focus:TG01").hexdigest(),
        )
        self.assertEqual(len(judge.requests), 1)
        self.assertEqual(judge.requests[0].hypotheses[0].marker_ids, ("C01",))
        self.assertEqual(judge.requests[0].canonical_views[0].name, "front")
        with Image.open(judge.requests[0].canonical_views[0].image_path) as image:
            self.assertEqual(image.size, (4, 4))
        self.assertEqual(
            judge.requests[0].canonical_views[0].image_sha256,
            hashlib.sha256(self.front_view_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(renderer.calls[0][2][0].member_handles, (self.edge_handle,))

        public_evidence = json.dumps(packet.model_dump(mode="json")) + json.dumps(
            judge.requests[0].model_dump(mode="json")
        )
        self.assertNotIn(self.edge_handle, public_evidence)
        trace_evidence = "".join(
            (self.root / "perception" / filename).read_text(encoding="utf-8")
            for filename in (
                "01_focus_request.json",
                "02_focus_decision.json",
                "03_perception_report.json",
                "04_perception_packet.json",
            )
        )
        self.assertNotIn(self.edge_handle, trace_evidence)
        for filename in (
            "01_focus_request.json",
            "02_focus_decision.json",
            "03_perception_report.json",
            "04_perception_packet.json",
        ):
            self.assertTrue((self.root / "perception" / filename).is_file())

    def test_semantic_summary_cannot_leak_private_topology_handle(self) -> None:
        groups = self.task.metadata["candidate_target_groups"]
        assert isinstance(groups, list)
        malicious_group = {
            **groups[0],
            "semantic_summary": (
                f"Candidate near private topology {self.edge_handle}."
            ),
        }
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "candidate_target_groups": [malicious_group],
                }
            }
        )
        judge = DeterministicFocusJudge()

        packet = ActivePerception(judge, DeterministicFocusRenderer()).perceive(
            task,
            self.snapshot,
            self.root / "redacted-summary",
        )

        public_evidence = json.dumps(packet.model_dump(mode="json")) + json.dumps(
            judge.requests[0].model_dump(mode="json")
        )
        self.assertNotIn(self.edge_handle, public_evidence)
        self.assertIn("<private-topology>", public_evidence)

    def test_perceive_keeps_bounded_ambiguous_hypotheses(self) -> None:
        second_group = CandidateTargetGroup(
            group_id="TG02",
            source_sha256=self.snapshot.source_sha256,
            member_kind="edge",
            member_handles=(
                next(
                    feature.handle
                    for feature in self.snapshot.features
                    if feature.kind == "edge" and feature.handle != self.edge_handle
                ),
            ),
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="A competing edge candidate.",
        )
        first_groups = self.task.metadata["candidate_target_groups"]
        assert isinstance(first_groups, list)
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "candidate_target_groups": [
                        *first_groups,
                        second_group.model_dump(mode="json"),
                    ],
                }
            }
        )
        judge = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02"),
        )
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(
            judge,
            renderer,
            max_hypotheses=2,
        ).perceive(task, self.snapshot, self.root / "ambiguous")

        self.assertEqual(packet.outcome, FocusOutcome.AMBIGUOUS)
        self.assertEqual(packet.selected_group_ids, ("TG01", "TG02"))
        self.assertEqual(len(packet.focus_views), 2)
        self.assertEqual(
            tuple(group.group_id for group in renderer.calls[0][2]), ("TG01", "TG02")
        )

    def test_ambiguous_scout_confirms_from_rendered_focus_views(self) -> None:
        second_handle = next(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge" and feature.handle != self.edge_handle
        )
        second_group = CandidateTargetGroup(
            group_id="TG02",
            source_sha256=self.snapshot.source_sha256,
            member_kind="edge",
            member_handles=(second_handle,),
            marker_handles=(second_handle,),
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="A competing edge candidate.",
        )
        first_groups = self.task.metadata["candidate_target_groups"]
        assert isinstance(first_groups, list)
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "candidate_target_groups": [
                        *first_groups,
                        second_group.model_dump(mode="json"),
                    ],
                }
            }
        )
        scout = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02"),
        )
        confirmation = DeterministicFocusJudge(
            outcome=FocusOutcome.FOCUSED,
            group_ids=("TG02",),
        )
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(
            scout,
            renderer,
            confirmation_judge=confirmation,
            max_hypotheses=2,
        ).perceive(task, self.snapshot, self.root / "confirmed")

        self.assertEqual(packet.outcome, FocusOutcome.FOCUSED)
        self.assertEqual(packet.selected_group_ids, ("TG02",))
        self.assertEqual(len(scout.requests), 1)
        self.assertEqual(len(confirmation.requests), 1)
        self.assertEqual(
            tuple(item.group_id for item in confirmation.requests[0].hypotheses),
            ("TG01", "TG02"),
        )
        self.assertEqual(
            tuple(
                Path(view.image_path).name
                for view in confirmation.requests[0].canonical_views
            ),
            ("focus_01.png", "focus_02.png", "front.png"),
        )
        self.assertEqual(
            tuple(view.name for view in confirmation.requests[0].canonical_views),
            ("focus_01", "focus_02", "context_front"),
        )
        self.assertTrue(
            (self.root / "confirmed" / "03_confirmation_request.json").is_file()
        )
        self.assertTrue(
            (self.root / "confirmed" / "04_confirmation_decision.json").is_file()
        )
        self.assertTrue(
            (self.root / "confirmed" / "04_perception_packet.json").is_file()
        )

    def test_unavailable_confirmation_preserves_rendered_scout_shortlist(self) -> None:
        second_handle = next(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge" and feature.handle != self.edge_handle
        )
        second_group = CandidateTargetGroup(
            group_id="TG02",
            source_sha256=self.snapshot.source_sha256,
            member_kind="edge",
            member_handles=(second_handle,),
            marker_handles=(second_handle,),
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="A competing edge candidate.",
        )
        first_groups = self.task.metadata["candidate_target_groups"]
        assert isinstance(first_groups, list)
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "candidate_target_groups": [
                        *first_groups,
                        second_group.model_dump(mode="json"),
                    ],
                }
            }
        )
        scout = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02"),
        )
        confirmation = DeterministicFocusJudge(
            outcome=FocusOutcome.UNAVAILABLE,
            group_ids=(),
        )

        packet = ActivePerception(
            scout,
            DeterministicFocusRenderer(),
            confirmation_judge=confirmation,
            max_hypotheses=2,
        ).perceive(task, self.snapshot, self.root / "confirmation-fallback")

        self.assertEqual(packet.outcome, FocusOutcome.AMBIGUOUS)
        self.assertEqual(packet.selected_group_ids, ("TG01", "TG02"))
        self.assertEqual(len(packet.focus_views), 2)
        self.assertIsNone(packet.report.error_code)

    def test_stale_group_returns_structured_unavailable_without_model_call(
        self,
    ) -> None:
        judge = DeterministicFocusJudge()
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(judge, renderer).perceive(
            self._task_with_group(stale=True),
            self.snapshot,
            self.root / "stale",
        )

        self.assertEqual(packet.outcome, FocusOutcome.UNAVAILABLE)
        self.assertEqual(packet.report.error_code, "candidate_group_error")
        self.assertEqual(judge.requests, [])
        self.assertEqual(renderer.calls, [])
        self.assertTrue((self.root / "stale" / "03_perception_report.json").is_file())

    def test_over_budget_hypotheses_fail_closed_before_rendering(self) -> None:
        judge = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02", "TG03"),
        )
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(
            judge,
            renderer,
            max_hypotheses=2,
        ).perceive(self.task, self.snapshot, self.root / "over-budget")

        self.assertEqual(packet.outcome, FocusOutcome.UNAVAILABLE)
        self.assertEqual(packet.report.error_code, "hypothesis_budget_exhausted")
        self.assertEqual(renderer.calls, [])

    def test_changed_step_after_snapshot_returns_structured_unavailable(self) -> None:
        self.step_path.write_bytes(self.step_path.read_bytes() + b"\n")
        judge = DeterministicFocusJudge()
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(judge, renderer).perceive(
            self.task,
            self.snapshot,
            self.root / "changed-source",
        )

        self.assertEqual(packet.outcome, FocusOutcome.UNAVAILABLE)
        self.assertEqual(packet.report.error_code, "source_hash_mismatch")
        self.assertEqual(judge.requests, [])
        self.assertEqual(renderer.calls, [])

    def test_more_than_seven_global_views_fail_before_model_call(self) -> None:
        task = self.task.model_copy(
            update={
                "source_views": {
                    f"view_{index:02d}": self.front_view_path for index in range(8)
                }
            }
        )
        snapshot = inspect_step(task)
        judge = DeterministicFocusJudge()
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(judge, renderer).perceive(
            task,
            snapshot,
            self.root / "too-many-global-views",
        )

        self.assertEqual(packet.outcome, FocusOutcome.UNAVAILABLE)
        self.assertEqual(packet.report.error_code, "canonical_view_budget_error")
        self.assertEqual(judge.requests, [])
        self.assertEqual(renderer.calls, [])

    def test_missing_step_after_snapshot_returns_structured_unavailable(self) -> None:
        self.step_path.unlink()
        judge = DeterministicFocusJudge()
        renderer = DeterministicFocusRenderer()

        packet = ActivePerception(judge, renderer).perceive(
            self.task,
            self.snapshot,
            self.root / "missing-source",
        )

        self.assertEqual(packet.outcome, FocusOutcome.UNAVAILABLE)
        self.assertEqual(packet.report.error_code, "source_input_error")
        self.assertEqual(judge.requests, [])
        self.assertEqual(renderer.calls, [])

    def test_nonempty_trace_directory_is_rejected_without_overwrite(self) -> None:
        output_dir = self.root / "immutable"
        output_dir.mkdir()
        sentinel = output_dir / "sentinel.json"
        sentinel.write_text("preserve", encoding="utf-8")

        with self.assertRaisesRegex(FileExistsError, "new or empty"):
            ActivePerception(
                DeterministicFocusJudge(),
                DeterministicFocusRenderer(),
            ).perceive(self.task, self.snapshot, output_dir)

        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")

    def test_partial_focus_boards_record_the_pruned_group(self) -> None:
        scout = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02"),
        )
        confirmation = DeterministicFocusJudge(
            outcome=FocusOutcome.FOCUSED,
            group_ids=("TG01",),
        )
        renderer = PartialFocusRenderer(("TG02",))

        packet = ActivePerception(
            scout,
            renderer,
            confirmation_judge=confirmation,
            max_hypotheses=2,
        ).perceive(
            self._task_with_two_groups(),
            self.snapshot,
            self.root / "pruned-board",
        )

        self.assertEqual(packet.outcome, FocusOutcome.FOCUSED)
        self.assertEqual(packet.selected_group_ids, ("TG01",))
        self.assertEqual(packet.pruned_group_ids, ("TG02",))
        self.assertEqual(packet.report.pruned_group_ids, ("TG02",))
        self.assertEqual(packet.unconfirmed_selected_group_ids, ())
        self.assertIsNone(packet.report.error_code)
        recorded = json.loads(
            (self.root / "pruned-board" / "04_perception_packet.json").read_text()
        )
        self.assertEqual(recorded["pruned_group_ids"], ["TG02"])

    def test_a_selected_group_without_a_board_is_flagged_unconfirmed(self) -> None:
        scout = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02"),
        )
        confirmation = DeterministicFocusJudge(
            outcome=FocusOutcome.FOCUSED,
            group_ids=("TG02",),
        )
        renderer = PartialFocusRenderer(("TG02",))

        packet = ActivePerception(
            scout,
            renderer,
            confirmation_judge=confirmation,
            max_hypotheses=2,
        ).perceive(
            self._task_with_two_groups(),
            self.snapshot,
            self.root / "unconfirmed-selection",
        )

        self.assertEqual(packet.selected_group_ids, ("TG02",))
        self.assertEqual(packet.pruned_group_ids, ("TG02",))
        self.assertEqual(packet.unconfirmed_selected_group_ids, ("TG02",))

    def test_pruned_groups_stay_in_the_confirmation_shortlist(self) -> None:
        scout = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02"),
        )
        confirmation = DeterministicFocusJudge(
            outcome=FocusOutcome.FOCUSED,
            group_ids=("TG01",),
        )
        renderer = PartialFocusRenderer(("TG02",))

        ActivePerception(
            scout,
            renderer,
            confirmation_judge=confirmation,
            max_hypotheses=2,
        ).perceive(
            self._task_with_two_groups(),
            self.snapshot,
            self.root / "shortlist",
        )

        self.assertEqual(
            tuple(item.group_id for item in confirmation.requests[0].hypotheses),
            ("TG01", "TG02"),
        )

    def test_ungroundable_batch_reports_a_specific_perception_issue(self) -> None:
        judge = DeterministicFocusJudge(
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=("TG01", "TG02"),
        )
        renderer = UngroundableFocusRenderer()

        packet = ActivePerception(judge, renderer, max_hypotheses=2).perceive(
            self._task_with_two_groups(),
            self.snapshot,
            self.root / "ungroundable",
        )

        self.assertEqual(packet.outcome, FocusOutcome.UNAVAILABLE)
        self.assertEqual(packet.report.error_code, "focus_markers_invisible")
        self.assertEqual(packet.pruned_group_ids, ("TG01", "TG02"))
        self.assertEqual(packet.report.pruned_group_ids, ("TG01", "TG02"))
        message = packet.report.error_message or ""
        self.assertIn("TG01", message)
        self.assertIn("TG02", message)
        self.assertNotIn("did not produce usable target views", message)

    def test_unexpected_renderer_faults_stay_generic(self) -> None:
        judge = DeterministicFocusJudge()
        renderer = BrokenFocusRenderer()

        packet = ActivePerception(judge, renderer).perceive(
            self.task,
            self.snapshot,
            self.root / "broken-renderer",
        )

        self.assertEqual(packet.outcome, FocusOutcome.UNAVAILABLE)
        self.assertEqual(packet.report.error_code, "focus_renderer_error")
        self.assertEqual(packet.pruned_group_ids, ())


SOURCE_SHA256 = "a" * 64

# The four scout answers this harness actually recorded for public-48 request 22
# ("prolong the black lever"), replayed verbatim from
# experiments/public48/artifacts/{smoke_full_v1,argus5_r1,smoke_reviewed_v1,
# final48_s0a}/cases/22-B7A2N74ZJBF9MZHU-1770174133-012106/run_01/routes/
# typed_focused/active_perception/02_focus_decision.json.
#
# Two of them were drawn from a byte-identical request (the same recorded
# request_sha256) and led with opposite groups; the run that led with TG10
# scored Diff F1 0.7979 and the run that led with TG08 scored 0.0000. Nothing
# distinguishes the four inputs, so any rule that lets one draw decide is a coin
# flip, and any rule whose answer depends on which draw arrived first is the
# same coin flip wearing a consensus badge.
RECORDED_REQUEST_22_SCOUT_SAMPLES = (
    (
        ("TG08", "TG10", "TG11"),
        "TG08 most closely matches the slim front-panel lever. TG10 is another "
        "prominent forward-projecting handle, while TG11 is an external side "
        "component and is less likely.",
    ),
    (
        ("TG08", "TG07", "TG10"),
        "TG08/TG07 are the opposing terminal faces of the small front-panel "
        "lever-like protrusion. TG10 is the terminal face of the other prominent "
        "projecting handle, but appears less consistent with the requested black "
        "lever.",
    ),
    (
        ("TG10", "TG08", "TG11"),
        "TG10 is the long, front-projecting horizontal lever/handle beneath the "
        "control panel. TG08 is a smaller front-panel control lever, while TG11 "
        "is a protruding wand/attachment near the dispensing area.",
    ),
    (
        ("TG10", "TG08", "TG11"),
        "TG10 is the prominent forward-projecting horizontal handle/lever at the "
        "brew head. TG08 is a smaller front-panel lever-like control, while TG11 "
        "is the adjacent projecting wand/handle and is a weaker visual "
        "alternative.",
    ),
)


def _recorded_samples(*indices: int) -> tuple[FocusDecision, ...]:
    return tuple(
        FocusDecision(
            source_sha256=SOURCE_SHA256,
            outcome=FocusOutcome.AMBIGUOUS,
            group_ids=RECORDED_REQUEST_22_SCOUT_SAMPLES[index][0],
            rationale=RECORDED_REQUEST_22_SCOUT_SAMPLES[index][1],
        )
        for index in indices
    )


class FocusConsensusTests(unittest.TestCase):
    """The scout consensus rule, exercised on recorded public-48 answers."""

    def test_consensus_over_recorded_samples_does_not_depend_on_sample_order(
        self,
    ) -> None:
        orders = ((0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1), (1, 3, 0, 2))
        merged = [
            _merge_focus_decisions(SOURCE_SHA256, _recorded_samples(*order), 3)
            for order in orders
        ]

        self.assertEqual(
            {decision.group_ids for decision in merged}, {merged[0].group_ids}
        )
        self.assertEqual({decision.outcome for decision in merged}, {merged[0].outcome})

    def test_consensus_retains_both_contested_readings_for_the_next_stage(
        self,
    ) -> None:
        merged = _merge_focus_decisions(
            SOURCE_SHA256,
            _recorded_samples(0, 1, 2),
            3,
        )

        # TG08 and TG10 split the four recorded draws two-two; the shortlist has
        # to carry both into the confirmation stage rather than pick one, and the
        # outcome has to stay ambiguous or that stage is never reached at all.
        self.assertEqual(merged.outcome, FocusOutcome.AMBIGUOUS)
        self.assertIn("TG08", merged.group_ids)
        self.assertIn("TG10", merged.group_ids)

    def test_contested_consensus_hands_on_a_tally_instead_of_one_advocacy(
        self,
    ) -> None:
        merged = _merge_focus_decisions(
            SOURCE_SHA256,
            _recorded_samples(0, 1, 2),
            3,
        )

        self.assertIn("The samples did not agree", merged.rationale)
        self.assertIn("named by 3/3", merged.rationale)
        self.assertIn("their order carries no preference", merged.rationale)
        self.assertIn("Decide between them from the focus views", merged.rationale)
        # Every sample's own words survive, attributed to what it argued for.
        for group_ids, rationale in RECORDED_REQUEST_22_SCOUT_SAMPLES[:3]:
            self.assertIn(f"led with {group_ids[0]}", merged.rationale)
            self.assertIn(rationale, merged.rationale)

    def test_agreeing_samples_are_reported_as_agreement(self) -> None:
        merged = _merge_focus_decisions(
            SOURCE_SHA256,
            _recorded_samples(2, 3),
            3,
        )

        self.assertIn(
            "independent samples over the identical cached views agreed",
            merged.rationale,
        )
        self.assertNotIn("did not agree", merged.rationale)
        self.assertEqual(merged.group_ids, ("TG10", "TG08", "TG11"))

    def test_a_unanimous_plural_target_stays_focused_whatever_order_it_arrives_in(
        self,
    ) -> None:
        samples = tuple(
            FocusDecision(
                source_sha256=SOURCE_SHA256,
                outcome=FocusOutcome.FOCUSED,
                group_ids=group_ids,
                rationale="Both flanges take the new hole.",
            )
            for group_ids in (("TG01", "TG02"), ("TG02", "TG01"), ("TG01", "TG02"))
        )

        merged = _merge_focus_decisions(SOURCE_SHA256, samples, 3)

        # "Focused, two groups" means the request needs both; "ambiguous, two
        # groups" means one of them is wrong. Re-listing the same pair in a
        # different order must not silently convert the first into the second.
        self.assertEqual(merged.outcome, FocusOutcome.FOCUSED)
        self.assertEqual(set(merged.group_ids), {"TG01", "TG02"})

    def test_a_group_more_samples_lead_with_outranks_a_widely_listed_afterthought(
        self,
    ) -> None:
        samples = tuple(
            FocusDecision(
                source_sha256=SOURCE_SHA256,
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=group_ids,
                rationale="sample",
            )
            for group_ids in (
                ("TG01", "TG03", "TG02"),
                ("TG01", "TG03", "TG02"),
                ("TG02", "TG03", "TG01"),
            )
        )

        merged = _merge_focus_decisions(SOURCE_SHA256, samples, 3)

        self.assertEqual(merged.group_ids, ("TG01", "TG02", "TG03"))

    def test_every_sample_reporting_unavailable_stays_unavailable(self) -> None:
        samples = tuple(
            FocusDecision(
                source_sha256=SOURCE_SHA256,
                outcome=FocusOutcome.UNAVAILABLE,
                rationale="No candidate matches the request.",
            )
            for _ in range(3)
        )

        merged = _merge_focus_decisions(SOURCE_SHA256, samples, 3)

        self.assertEqual(merged.outcome, FocusOutcome.UNAVAILABLE)
        self.assertEqual(merged.group_ids, ())


if __name__ == "__main__":
    unittest.main()
