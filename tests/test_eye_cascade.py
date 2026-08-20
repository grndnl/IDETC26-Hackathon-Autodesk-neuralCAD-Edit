"""Phase 5a contracts: expander cascade, non-fatal discovery, and marker caps."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import cadquery as cq

from src.harnesses.neuralcad.focused_views import build_focused_view_packet
from src.harnesses.neuralcad.grounded_views import (
    MAX_MARKERS_PER_IMAGE,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import (
    CandidateTargetGroup,
    EditTask,
    GroundedEditTask,
    HarnessStatus,
    Operation,
    SceneSnapshot,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
    SemanticTargetDiscovery,
)
from src.harnesses.neuralcad.semantic_interpretation import (
    SemanticDecisionClass,
    SemanticGeometryQuery,
    SemanticHypothesis,
    SemanticInterpretation,
    SemanticInterpretationRequest,
)

ALL_EDGE_REQUEST = "Add rounds to all edges of the part. R=0.2mm"


def _hypothesis(query: SemanticGeometryQuery) -> SemanticHypothesis:
    return SemanticHypothesis(
        hypothesis_id="SH01",
        target_kind="face_region",
        target_role="the request-relative mechanical target",
        geometry_query=query,
        visual_cues=("compare the marked candidates",),
        relation_cues=(),
        focus_instruction="Inspect the marked candidate, not only its context.",
        confidence=1.0,
    )


class _Interpreter:
    """Deterministic stand-in for the multimodal semantic interpreter."""

    name = "eye-cascade-test-interpreter"

    def __init__(
        self,
        query: SemanticGeometryQuery = SemanticGeometryQuery.PROFILE_REPLACEMENT,
    ) -> None:
        self._query = query

    def interpret(
        self,
        request: SemanticInterpretationRequest,
    ) -> SemanticInterpretation:
        return SemanticInterpretation(
            request_id=request.request_id,
            source_sha256=request.source_sha256,
            decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
            hypotheses=(_hypothesis(self._query),),
            rationale="The request names one bounded geometric target.",
        )


class _EmptyExpander:
    """An expander whose finders return nothing for this source."""

    name = "eye-cascade-empty-expander"

    def expand(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        hypothesis: SemanticHypothesis,
    ) -> Sequence[CandidateTargetGroup]:
        return ()


class _FixedExpander:
    """Return exactly the supplied source-frozen groups."""

    name = "eye-cascade-fixed-expander"

    def __init__(self, handles: Sequence[str]) -> None:
        self._handles = tuple(handles)

    def expand(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        hypothesis: SemanticHypothesis,
    ) -> Sequence[CandidateTargetGroup]:
        return tuple(
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=snapshot.source_sha256,
                member_kind="face",
                member_handles=(handle,),
                marker_handles=(handle,),
                compatible_operations=(Operation.OFFSET_FACE,),
                semantic_summary=f"Planar candidate region {index}.",
            )
            for index, handle in enumerate(self._handles, start=1)
        )


class ExpanderCascadeTests(unittest.TestCase):
    """The expander must degrade through levels instead of returning nothing."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-cascade-")
        self.root = Path(self.temporary.name)
        self.step_path = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(30, 20, 10), str(self.step_path))
        self.expander = GenericSemanticCandidateExpander()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _snapshot(self, instruction: str) -> tuple[EditTask, SceneSnapshot]:
        task = EditTask(
            request_id="cascade-box",
            instruction=instruction,
            step_path=self.step_path,
        )
        return task, inspect_step(task)

    def test_specialised_finder_hit_is_recorded_as_specialised(self) -> None:
        task, snapshot = self._snapshot(ALL_EDGE_REQUEST)

        expansion = self.expander.expand_with_cascade(
            task,
            snapshot,
            _hypothesis(SemanticGeometryQuery.ALL_EDGES),
        )

        self.assertEqual(expansion.cascade_level, "specialised")
        self.assertTrue(expansion.groups)
        self.assertTrue(
            all(
                group.source_evidence["cascade_level"] == "specialised"
                for group in expansion.groups
            )
        )

    def test_empty_specialised_finder_cascades_to_the_broad_catalog(self) -> None:
        task, snapshot = self._snapshot(ALL_EDGE_REQUEST)

        expansion = self.expander.expand_with_cascade(
            task,
            snapshot,
            _hypothesis(SemanticGeometryQuery.PROFILE_REPLACEMENT),
        )

        self.assertEqual(expansion.specialised_finder, "profile_hosts")
        self.assertEqual(expansion.cascade_level, "broad")
        self.assertTrue(expansion.groups)
        self.assertTrue(
            all(
                group.source_evidence["cascade_level"] == "broad"
                for group in expansion.groups
            )
        )
        self.assertEqual(
            tuple(
                self.expander.expand(
                    task,
                    snapshot,
                    _hypothesis(SemanticGeometryQuery.PROFILE_REPLACEMENT),
                )
            ),
            expansion.groups,
        )

    def test_exhausted_cascade_returns_no_groups_instead_of_raising(self) -> None:
        task, snapshot = self._snapshot("Replace the center profile with a hexagon.")

        expansion = self.expander.expand_with_cascade(
            task,
            snapshot,
            _hypothesis(SemanticGeometryQuery.PROFILE_REPLACEMENT),
        )

        self.assertEqual(expansion.cascade_level, "none")
        self.assertEqual(expansion.groups, ())


class DiscoveryOutcomeTests(unittest.TestCase):
    """A failed discovery is a recorded demotion, never a fatal exception."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-outcome-")
        self.root = Path(self.temporary.name)
        self.step_path = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(30, 20, 10), str(self.step_path))
        self.task = EditTask(
            request_id="outcome-box",
            instruction="Round the front edge.",
            step_path=self.step_path,
        )
        self.snapshot = inspect_step(self.task)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_expander_that_finds_nothing_yields_an_unavailable_outcome(self) -> None:
        discovery = SemanticTargetDiscovery(
            _Interpreter(),
            _EmptyExpander(),
            render_width_px=256,
            render_height_px=256,
        )

        outcome = discovery.discover(
            self.task,
            self.snapshot,
            self.root / "discovery",
        )

        self.assertEqual(outcome.status, "unavailable")
        self.assertFalse(outcome.available)
        self.assertEqual(
            outcome.reason,
            "No geometry candidates matched the interpreted geometry queries",
        )
        self.assertEqual(outcome.groups, ())
        self.assertNotIsInstance(outcome.task, GroundedEditTask)
        self.assertEqual(outcome.task.request_id, self.task.request_id)
        self.assertEqual(outcome.task.instruction, self.task.instruction)
        self.assertEqual(len(outcome.task.source_views), 7)
        recorded = json.loads(
            (self.root / "discovery/05_discovery_outcome.json").read_text()
        )
        self.assertEqual(recorded["status"], "unavailable")
        self.assertEqual(recorded["demotions"], ["semantic_discovery_unavailable"])
        self.assertEqual(recorded["cascade"][0]["cascade_level"], "none")
        self.assertEqual(recorded["cascade_level_counts"]["none"], 1)

    def test_prepare_demotes_instead_of_raising_for_an_empty_expander(self) -> None:
        discovery = SemanticTargetDiscovery(
            _Interpreter(),
            _EmptyExpander(),
            render_width_px=256,
            render_height_px=256,
        )

        prepared = discovery.prepare(
            self.task,
            self.snapshot,
            self.root / "prepare",
        )

        self.assertNotIsInstance(prepared, GroundedEditTask)
        self.assertEqual(prepared.instruction, self.task.instruction)

    def test_harness_run_survives_an_unavailable_discovery(self) -> None:
        result = Harness(
            semantic_discovery=SemanticTargetDiscovery(
                _Interpreter(),
                _EmptyExpander(),
                render_width_px=256,
                render_height_px=256,
            )
        ).run(self.task, self.root / "run")

        self.assertEqual(result.status, HarnessStatus.OBSERVED, result.error)
        self.assertIsNone(result.failure_stage)

    def test_cascade_level_is_recorded_in_the_discovery_trace(self) -> None:
        task = self.task.model_copy(update={"instruction": ALL_EDGE_REQUEST})
        discovery = SemanticTargetDiscovery(
            _Interpreter(),
            GenericSemanticCandidateExpander(),
            render_width_px=256,
            render_height_px=256,
        )

        outcome = discovery.discover(task, inspect_step(task), self.root / "cascade")

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.cascade[0].cascade_level, "broad")
        cascade = json.loads(
            (self.root / "cascade/02b_expansion_cascade.json").read_text()
        )
        self.assertEqual(cascade[0]["cascade_level"], "broad")
        self.assertEqual(cascade[0]["specialised_finder"], "profile_hosts")
        recorded = json.loads(
            (self.root / "cascade/05_discovery_outcome.json").read_text()
        )
        self.assertEqual(recorded["cascade_level_counts"]["broad"], 1)


class MarkerVisibilityRankingTests(unittest.TestCase):
    """Marker invisibility ranks a candidate down; it never removes it."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-ranking-")
        self.root = Path(self.temporary.name)
        self.step_path = self.root / "nested.step"
        outer = cq.Workplane("XY").box(40, 30, 20).val()
        inner = cq.Workplane("XY").box(6, 6, 6).val()
        cq.exporters.export(
            cq.Compound.makeCompound([outer, inner]),
            str(self.step_path),
        )
        self.task = EditTask(
            request_id="ranking-nested",
            instruction="Offset the requested planar region outward by 2 mm.",
            step_path=self.step_path,
        )
        self.snapshot = inspect_step(self.task)
        faces = [
            feature for feature in self.snapshot.features if feature.kind == "face"
        ]
        self.visible_handle = max(
            faces, key=lambda feature: feature.area_mm2 or 0.0
        ).handle
        self.hidden_handle = min(
            faces, key=lambda feature: feature.area_mm2 or 0.0
        ).handle

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_unmarked_candidate_is_ranked_last_and_recorded(self) -> None:
        discovery = SemanticTargetDiscovery(
            _Interpreter(SemanticGeometryQuery.FREEFORM_REGION),
            _FixedExpander((self.hidden_handle, self.visible_handle)),
            render_width_px=320,
            render_height_px=320,
        )

        outcome = discovery.discover(
            self.task,
            self.snapshot,
            self.root / "discovery",
        )

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(len(outcome.groups), 2)
        self.assertEqual(outcome.groups[0].member_handles, (self.visible_handle,))
        self.assertEqual(outcome.groups[1].member_handles, (self.hidden_handle,))
        self.assertIs(outcome.groups[0].source_evidence["marker_visible"], True)
        self.assertIs(outcome.groups[1].source_evidence["marker_visible"], False)
        self.assertEqual(
            outcome.demotions,
            (f"marker_invisible:{outcome.groups[1].group_id}",),
        )
        recorded = json.loads(
            (self.root / "discovery/05_discovery_outcome.json").read_text()
        )
        self.assertEqual(
            recorded["demotions"],
            [f"marker_invisible:{outcome.groups[1].group_id}"],
        )

    def test_fully_unmarked_candidates_stay_available_and_recorded(self) -> None:
        discovery = SemanticTargetDiscovery(
            _Interpreter(SemanticGeometryQuery.FREEFORM_REGION),
            _FixedExpander((self.hidden_handle,)),
            render_width_px=320,
            render_height_px=320,
        )

        outcome = discovery.discover(
            self.task,
            self.snapshot,
            self.root / "all-hidden",
        )

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(len(outcome.groups), 1)
        self.assertIn("marker_invisible:TG01", outcome.demotions)
        self.assertIn("all_candidate_markers_invisible", outcome.demotions)
        self.assertIsInstance(outcome.task, GroundedEditTask)


class MarkerCapTests(unittest.TestCase):
    """At most three markers may be drawn on any single image."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-marker-cap-")
        self.root = Path(self.temporary.name)
        self.step_path = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(30, 20, 10), str(self.step_path))
        self.task = EditTask(
            request_id="marker-cap-box",
            instruction="Round the front edges.",
            step_path=self.step_path,
        )
        self.snapshot = inspect_step(self.task)
        self.edges = tuple(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge"
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_grounded_boards_cap_three_markers_and_keep_every_candidate(self) -> None:
        packet = build_grounded_view_packet(
            self.task,
            canonical_camera_set(),
            self.root / "views",
            marker_mode="handles",
            candidate_handles=self.edges[:12],
            width=384,
            height=384,
            snapshot=self.snapshot,
        )

        self.assertEqual(MAX_MARKERS_PER_IMAGE, 3)
        board_counts = []
        for view in packet.views:
            self.assertTrue(view.marker_boards)
            board_counts.append(len(view.marker_boards))
            for board in view.marker_boards:
                self.assertLessEqual(
                    len(board.projected_markers), MAX_MARKERS_PER_IMAGE
                )
                self.assertTrue(Path(board.image_path).is_file())
            self.assertEqual(view.grounded_path, view.marker_boards[0].image_path)
            drawn = [
                marker.handle
                for board in view.marker_boards
                for marker in board.projected_markers
            ]
            visible = [
                marker.handle for marker in view.projected_markers if marker.visible
            ]
            self.assertEqual(sorted(drawn), sorted(visible))
            self.assertEqual(len(drawn), len(set(drawn)))
        self.assertGreater(max(board_counts), 1)

    def test_focus_boards_cap_three_markers_and_record_the_remainder(self) -> None:
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=self.snapshot.source_sha256,
            member_kind="edge",
            member_handles=self.edges,
            marker_handles=self.edges[:12],
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="Every source edge of the box.",
        )

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            (group,),
            self.root / "focus",
            max_views=3,
        )

        shown: set[str] = set()
        for record in packet.views:
            self.assertLessEqual(len(record.marker_visibility), MAX_MARKERS_PER_IMAGE)
            self.assertTrue(record.deferred_marker_ids)
            shown.update(marker.marker_id for marker in record.marker_visibility)
        self.assertGreater(len(shown), MAX_MARKERS_PER_IMAGE)


if __name__ == "__main__":
    unittest.main()
