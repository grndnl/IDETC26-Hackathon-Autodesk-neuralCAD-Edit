"""Deterministic regressions for the Blade, Bracket, and Nozzle eye failures."""

from __future__ import annotations

import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from src.harnesses.neuralcad.focused_views import build_focused_view_packet
from src.harnesses.neuralcad.grounded_views import (
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.models import CandidateTargetGroup, EditTask, Operation
from src.harnesses.neuralcad.models import EditPlan, EditStep
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.executor import execute_plan
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
    _merge_hypothesis_groups,
)
from src.harnesses.neuralcad.semantic_interpretation import (
    SemanticGeometryQuery,
    SemanticHypothesis,
)
from src.harnesses.neuralcad.target_group_discovery import candidate_marker_handles

DATA = Path("data/edit_192_external/breps")
BLADE = DATA / "F332D3FXML85WLR2_1770204569.6643417.step"
BRACKET = DATA / "ZK22J6VYRKQ2RTFD_1758875194.249227.step"
NOZZLE = DATA / "B7A2N74ZJBF9MZHU_1770169768.2317266.step"
HEATBREAK = DATA / "B7A2N74ZJBF9MZHU_1770169581.2959814.step"
COFFEE = DATA / "B7A2N74ZJBF9MZHU_1770174682.209837.step"
MIRROR = DATA / "3YH2WFSRM22W7DKT_1769174995.910249.step"
WHEEL = DATA / "4S7JQK6ZQMAD25GL_1758863189.5437753.step"
SWITCH = DATA / "4S7JQK6ZQMAD25GL_1758863449.911907.step"
ALL_EDGES = DATA / "F332D3FXML85WLR2_1769424114.3880424.step"
PROFILE = DATA / "SUJ2G2UMJQR7PMBX_1759210102.574659.step"


def _hypothesis(query: SemanticGeometryQuery) -> SemanticHypothesis:
    return SemanticHypothesis(
        hypothesis_id="SH01",
        target_kind="feature_family",
        target_role="the request-relative mechanical target",
        geometry_query=query,
        visual_cues=("compare marked candidates",),
        relation_cues=(),
        focus_instruction="Inspect the target marker, not only its component context.",
        confidence=1.0,
    )


@unittest.skipUnless(
    BLADE.is_file()
    and BRACKET.is_file()
    and NOZZLE.is_file()
    and HEATBREAK.is_file()
    and COFFEE.is_file()
    and MIRROR.is_file()
    and WHEEL.is_file()
    and SWITCH.is_file()
    and ALL_EDGES.is_file()
    and PROFILE.is_file(),
    "external CAD dataset unavailable",
)
class FocusRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="neuralcad-focus-regression-"
        )
        self.root = Path(self.temporary.name)
        self.expander = GenericSemanticCandidateExpander()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_blade_competing_edges_fall_back_to_target_visible_cameras(self) -> None:
        task = EditTask(
            request_id="blade-focus-regression",
            instruction="Add R6.35 mm to the long edge that lacks a radius.",
            step_path=BLADE,
        )
        snapshot = inspect_step(task)
        groups = tuple(
            self.expander.expand(
                task,
                snapshot,
                _hypothesis(SemanticGeometryQuery.LONG_EDGE),
            )
        )
        selected = tuple(groups[index] for index in (0, 1, 6))

        packet = build_focused_view_packet(
            task,
            snapshot,
            selected,
            self.root / "blade",
            max_views=3,
        )

        self.assertEqual(len(packet.views), 3)
        for view in packet.views:
            self.assertTrue(
                any(
                    marker.visible_in_crop and "target" in marker.roles
                    for marker in view.marker_visibility
                )
            )
        self.assertTrue((self.root / "blade/canonical_fallback").is_dir())

    def test_bracket_marker_budget_keeps_visible_rims_from_each_hole_family(
        self,
    ) -> None:
        task = EditTask(
            request_id="bracket-marker-regression",
            instruction="Add 0.2 mm chamfer to the hole edges to improve fitting.",
            step_path=BRACKET,
        )
        snapshot = inspect_step(task)
        groups = tuple(
            self.expander.expand(
                task,
                snapshot,
                _hypothesis(SemanticGeometryQuery.THROUGH_HOLE),
            )
        )
        handles = candidate_marker_handles(groups)

        packet = build_grounded_view_packet(
            task,
            canonical_camera_set(),
            self.root / "bracket",
            marker_mode="handles",
            candidate_handles=handles,
            width=320,
            height=320,
        )
        visible = {
            marker.handle
            for view in packet.views
            for marker in view.projected_markers
            if marker.visible
        }

        self.assertEqual(len(groups), 2)
        self.assertEqual(len(handles), 12)
        self.assertTrue(
            all(set(group.marker_handles).intersection(visible) for group in groups)
        )

    def test_nozzle_terminal_pair_focuses_distinct_target_faces(self) -> None:
        task = EditTask(
            request_id="nozzle-terminal-regression",
            instruction="Reduce the Volcano nozzle threaded height by 1 mm.",
            step_path=NOZZLE,
        )
        snapshot = inspect_step(task)
        groups = tuple(
            self.expander.expand(
                task,
                snapshot,
                _hypothesis(SemanticGeometryQuery.THREADED_REGION),
            )
        )
        by_context: dict[tuple[str, ...], list] = defaultdict(list)
        for group in groups:
            by_context[group.context_handles].append(group)
        pair = next(
            tuple(items)
            for items in by_context.values()
            if len(items) == 2
            and items[0].source_evidence.get("component_bbox_size_xyz_mm")
            == [7.0, 8.082904, 21.0]
        )

        packet = build_focused_view_packet(
            task,
            snapshot,
            pair,
            self.root / "nozzle",
            max_views=2,
        )

        self.assertEqual(len(packet.views), 2)
        self.assertNotEqual(packet.views[0].image_sha256, packet.views[1].image_sha256)
        for view in packet.views:
            self.assertTrue(
                any(
                    marker.visible_in_crop and "target" in marker.roles
                    for marker in view.marker_visibility
                )
            )

    def test_heatbreak_matching_finish_query_binds_existing_chamfer_size(self) -> None:
        task = EditTask(
            request_id="heatbreak-matching-finish",
            instruction=(
                "Add chamfer to the lower edge of the biggest cylindrical section, "
                "the same size as the chamfer present on top."
            ),
            step_path=HEATBREAK,
        )
        snapshot = inspect_step(task)

        groups = tuple(
            self.expander.expand(
                task,
                snapshot,
                _hypothesis(SemanticGeometryQuery.MATCHING_EDGE_FINISH),
            )
        )

        self.assertGreaterEqual(len(groups), 1)
        self.assertTrue(
            all(
                Operation.CHAMFER_EDGES in group.compatible_operations
                for group in groups
            )
        )
        self.assertTrue(
            all(
                "distance_mm"
                in group.bound_parameters_by_operation[Operation.CHAMFER_EDGES.value]
                for group in groups
            )
        )

    def test_multi_clause_candidate_budget_round_robins_hypotheses(self) -> None:
        source_sha = "a" * 64
        first = _hypothesis(SemanticGeometryQuery.FREEFORM_REGION)
        second = first.model_copy(
            update={
                "hypothesis_id": "SH02",
                "geometry_query": SemanticGeometryQuery.LONG_EDGE,
            }
        )
        first_groups = tuple(
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=source_sha,
                member_kind="face",
                member_handles=(f"face:{index:04d}:aaaaaaaaaa",),
                compatible_operations=(Operation.CONSTRUCT_FEATURE,),
                semantic_summary=f"Host face {index}.",
            )
            for index in range(1, 4)
        )
        second_groups = tuple(
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=source_sha,
                member_kind="edge",
                member_handles=(f"edge:{index:04d}:bbbbbbbbbb",),
                compatible_operations=(Operation.FILLET_EDGES,),
                semantic_summary=f"Edge family {index}.",
            )
            for index in range(1, 4)
        )

        merged = _merge_hypothesis_groups(
            ((first, first_groups), (second, second_groups)),
            limit=4,
        )

        self.assertEqual(
            [group.member_kind for group in merged],
            ["face", "edge", "face", "edge"],
        )
        self.assertEqual(
            [group.group_id for group in merged],
            ["TG01", "TG02", "TG03", "TG04"],
        )
        self.assertEqual(
            [group.source_evidence["semantic_hypothesis_id"] for group in merged],
            ["SH01", "SH02", "SH01", "SH02"],
        )

    def test_freeform_hosts_cover_orientation_extremes_of_dominant_owner(self) -> None:
        task = EditTask(
            request_id="coffee-freeform-hosts",
            instruction="Create a rounded rectangular opening on the lower back panel.",
            step_path=COFFEE,
        )
        snapshot = inspect_step(task)
        groups = tuple(
            self.expander.expand(
                task,
                snapshot,
                _hypothesis(SemanticGeometryQuery.FREEFORM_REGION),
            )
        )
        features = {feature.handle: feature for feature in snapshot.features}
        buckets_by_owner: dict[str, set[tuple[int, int]]] = defaultdict(set)
        for group in groups:
            face = features[group.member_handles[0]]
            direction = face.direction_xyz
            if direction is None:
                continue
            axis = max(range(3), key=lambda index: abs(direction[index]))
            for owner in face.owner_solid_handles:
                buckets_by_owner[owner].add((axis, 1 if direction[axis] >= 0.0 else -1))

        self.assertGreaterEqual(max(map(len, buckets_by_owner.values())), 3)
        self.assertTrue(
            all(
                group.operation_target_handles[Operation.BOOLEAN_ADD.value]
                == features[group.member_handles[0]].owner_solid_handles
                for group in groups
                if Operation.BOOLEAN_ADD in group.compatible_operations
            )
        )

    def test_button_role_keeps_thin_horizontal_copy_source_in_candidate_budget(
        self,
    ) -> None:
        task = EditTask(
            request_id="button-component-recall",
            instruction=(
                "Add two horizontal button copies, one above and one below the "
                "existing front-panel button."
            ),
            step_path=COFFEE,
        )
        snapshot = inspect_step(task)
        solids = [feature for feature in snapshot.features if feature.kind == "solid"]
        expected_button = solids[42].handle
        hypothesis = SemanticHypothesis(
            hypothesis_id="SH01",
            target_kind="component",
            target_role="the existing thin horizontal front-panel button to copy",
            geometry_query=SemanticGeometryQuery.PROTRUDING_COMPONENT,
            visual_cues=("thin horizontal rounded control",),
            relation_cues=("copy above and below",),
            focus_instruction="Compare button-like component families.",
            confidence=1.0,
        )

        groups = tuple(self.expander.expand(task, snapshot, hypothesis))

        self.assertTrue(
            any(
                group.operation_target_handles.get(Operation.COPY.value)
                == (expected_button,)
                for group in groups
            )
        )

    def test_mirror_relation_focus_board_terminates_with_overlapping_labels(
        self,
    ) -> None:
        task = EditTask(
            request_id="mirror-focus-termination",
            instruction=(
                "Mirror the part across the plane on its non-rounded end and merge "
                "the result into one body."
            ),
            step_path=MIRROR,
        )
        snapshot = inspect_step(task)
        groups = tuple(
            self.expander.expand(
                task,
                snapshot,
                _hypothesis(SemanticGeometryQuery.OPPOSITE_SIDE_CORRESPONDENCE),
            )
        )
        selected = tuple(groups[index] for index in (1, 6, 8))

        packet = build_focused_view_packet(
            task,
            snapshot,
            selected,
            self.root / "mirror",
            max_views=3,
        )

        self.assertEqual(len(packet.views), 3)
        self.assertTrue(all(Path(view.image_path).is_file() for view in packet.views))

    def test_wheel_slot_empty_target_ranking_uses_canonical_fallback(self) -> None:
        task = EditTask(
            request_id="wheel-slot-focus-fallback",
            instruction="Add a 2 mm fillet to the scrolling-wheel slot edges.",
            step_path=WHEEL,
        )
        snapshot = inspect_step(task)
        groups = tuple(
            self.expander.expand(
                task,
                snapshot,
                _hypothesis(SemanticGeometryQuery.PLANAR_RECESS),
            )
        )

        packet = build_focused_view_packet(
            task,
            snapshot,
            (groups[5],),
            self.root / "wheel",
            max_views=3,
        )

        self.assertGreaterEqual(len(packet.views), 1)
        self.assertTrue((self.root / "wheel/canonical_fallback").is_dir())

    def test_slot_perimeter_query_uses_complete_catalog_group(self) -> None:
        task = EditTask(
            request_id="wheel-slot-perimeter-scope",
            instruction=(
                "Add a 2 millimetre fillet to the edges of the scrolling wheel slot."
            ),
            step_path=WHEEL,
        )
        snapshot = inspect_step(task)
        hypothesis = _hypothesis(SemanticGeometryQuery("slot_perimeter"))

        groups = tuple(self.expander.expand(task, snapshot, hypothesis))

        self.assertEqual(len(groups), 1)
        self.assertGreaterEqual(len(groups[0].member_handles), 4)
        self.assertEqual(
            groups[0].bound_parameters_by_operation[Operation.FILLET_EDGES.value][
                "radius_mm"
            ],
            2.0,
        )

    def test_all_edge_query_preserves_complete_request_scope(self) -> None:
        task = EditTask(
            request_id="all-edge-scope",
            instruction="Add rounds to all edges of the part. R=0.2mm",
            step_path=ALL_EDGES,
        )
        snapshot = inspect_step(task)
        hypothesis = _hypothesis(SemanticGeometryQuery("all_edges"))

        groups = tuple(self.expander.expand(task, snapshot, hypothesis))

        self.assertEqual(len(groups), 1)
        self.assertEqual(
            len(groups[0].member_handles),
            snapshot.summary.edges,
        )
        self.assertEqual(
            groups[0].bound_parameters_by_operation[Operation.FILLET_EDGES.value][
                "radius_mm"
            ],
            0.2,
        )

    def test_all_edge_rounding_records_bounded_kernel_tolerance_repair(self) -> None:
        task = EditTask(
            request_id="all-edge-tolerance-repair",
            instruction="Add rounds to all edges of the part. R=0.2mm",
            step_path=ALL_EDGES,
        )
        snapshot = inspect_step(task)
        targets = tuple(
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        )
        plan = EditPlan(
            source_sha256=snapshot.source_sha256,
            summary="Round every source edge with bounded kernel repair.",
            steps=(
                EditStep(
                    step_id="round-all",
                    operation=Operation.FILLET_EDGES,
                    target_handles=targets,
                    parameters={
                        "radius_mm": 0.2,
                        "execution_policy": "exact_topology_complete",
                        "completion_postcondition": "no_exterior_sharp_planar_edges",
                        "allow_tolerance_repair": True,
                    },
                ),
            ),
            success_criteria=("No eligible exterior sharp edge remains.",),
        )

        result = execute_plan(task, snapshot, plan, self.root / "all-edge-repair")

        self.assertTrue(result.complete)
        self.assertTrue(result.steps[0].repair_applied)
        self.assertEqual(
            result.steps[0].applied_parameters["tolerance_repair_radius_mm"],
            0.199998,
        )
        self.assertEqual(
            result.steps[0].applied_parameters["remaining_eligible_edge_count"],
            0,
        )

    def test_profile_replacement_query_finds_centered_inner_profile_hosts(
        self,
    ) -> None:
        task = EditTask(
            request_id="center-profile-replacement",
            instruction="Replace the center flower profile with a hexagonal profile.",
            step_path=PROFILE,
        )
        snapshot = inspect_step(task)
        hypothesis = _hypothesis(SemanticGeometryQuery("profile_replacement"))

        groups = tuple(self.expander.expand(task, snapshot, hypothesis))

        self.assertGreaterEqual(len(groups), 1)
        inner_wire_counts = [
            group.source_evidence["inner_wire_count"] for group in groups
        ]
        self.assertTrue(all(isinstance(value, int) for value in inner_wire_counts))
        self.assertTrue(
            all(value >= 1 for value in inner_wire_counts if isinstance(value, int))
        )
        self.assertTrue(
            all(
                Operation.CONSTRUCT_FEATURE in group.compatible_operations
                for group in groups
            )
        )
