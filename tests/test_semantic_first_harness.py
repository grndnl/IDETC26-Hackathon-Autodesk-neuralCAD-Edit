"""Public-seam tests for semantic-first target discovery through ``Harness.run``."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import cadquery as cq
from PIL import Image

from src.harnesses.neuralcad.active_perception import (
    ActivePerception,
    FocusDecision,
    FocusOutcome,
    FocusRender,
)
from src.harnesses.neuralcad.compiler import CompilationError, compile_semantic_plan
from src.harnesses.neuralcad.models import (
    CandidateTargetGroup,
    EditTask,
    GroundedEditTask,
    GroundingRecord,
    HarnessStatus,
    Operation,
    PlanDraft,
    PlanDraftStep,
    PlannerMetadata,
    TargetSelector,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import build_planner_prompt_evidence
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
    SemanticTargetDiscovery,
    _ranked_by_marker_visibility,
)
from src.harnesses.neuralcad.semantic_interpretation import (
    SemanticDecisionClass,
    SemanticGeometryQuery,
    SemanticHypothesis,
    SemanticInterpretation,
)


class _SemanticDiscovery:
    name = "semantic-discovery-test"

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def prepare(self, task, snapshot, output_dir):
        self.events.append("semantic")
        edge = next(feature for feature in snapshot.features if feature.kind == "edge")
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=snapshot.source_sha256,
            member_kind="edge",
            member_handles=(edge.handle,),
            marker_handles=(edge.handle,),
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="The long unmatched blade edge identified semantically.",
        )
        interpretation = SemanticInterpretation(
            request_id=task.request_id,
            source_sha256=snapshot.source_sha256,
            decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
            hypotheses=(
                SemanticHypothesis(
                    hypothesis_id="SH01",
                    target_kind="edge_family",
                    target_role="the long blade edge lacking the peer radius",
                    geometry_query=SemanticGeometryQuery.LONG_EDGE,
                    visual_cues=("long blade boundary", "unrounded peer"),
                    relation_cues=("compare against the rounded long edges",),
                    focus_instruction="Compare all long blade boundaries.",
                    confidence=0.9,
                ),
            ),
            rationale="The request defines the target by its relation to rounded peers.",
        )
        return GroundedEditTask(
            request_id=task.request_id,
            instruction=task.instruction,
            step_path=task.step_path,
            source_views=task.source_views,
            metadata=task.metadata,
            grounding=GroundingRecord(
                source_sha256=snapshot.source_sha256,
                interpretation=interpretation.model_dump(mode="json"),
                candidate_groups=(group,),
                planner_markers=({"marker_id": "C01", "handle": edge.handle},),
            ),
        )


class _FocusJudge:
    name = "semantic-first-focus-test"

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def choose(self, request):
        self.events.append("focus")
        return FocusDecision(
            source_sha256=request.source_sha256,
            outcome=FocusOutcome.FOCUSED,
            group_ids=("TG01",),
            rationale="The marked long edge matches the semantic hypothesis.",
        )


class _TrimComponentEndPlanner:
    name = "trim-component-end-test"
    metadata = PlannerMetadata(model="deterministic-trim-component-end-test")

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("No repair expected")
        return {
            "task_summary": "Trim one component end by an exact distance.",
            "steps": [
                {
                    "step_id": "trim-end",
                    "operation": "trim_component_end",
                    "target_description": "selected axial terminal face",
                    "target_selector": {
                        "kind": "face",
                        "candidate_group_ids": ["TG01"],
                    },
                    "parameters": {"distance_mm": 1.0},
                    "rationale": "The trim distance is explicit.",
                }
            ],
            "constraints": ["Preserve the other component end."],
            "success_criteria": ["The selected end moves inward by 1 mm."],
        }


class _FocusRenderer:
    name = "semantic-first-renderer-test"

    def render(self, task, snapshot, groups, output_dir):
        path = output_dir / "focus.png"
        Image.new("RGB", (32, 32), "white").save(path)
        return (
            FocusRender(
                name="focus_target",
                parent_view_name="front",
                image_path=str(path),
                group_ids=("TG01",),
            ),
        )


class _Planner:
    name = "semantic-first-planner-test"
    metadata = PlannerMetadata(model="semantic-first-planner-test")

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.tasks = []

    def propose(self, task, snapshot, feedback):
        self.events.append("planner")
        self.tasks.append(task)
        return {
            "task_summary": "Round the semantically identified blade edge.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "fillet_edges",
                    "target_description": "The unmatched long blade edge.",
                    "target_selector": {
                        "kind": "edge",
                        "candidate_group_ids": ["TG01"],
                    },
                    "parameters": {
                        "radius_mm": 6.35,
                        "execution_policy": "exact",
                    },
                    "rationale": "Match the existing rounded peers.",
                }
            ],
            "constraints": ["Preserve the other blade edges."],
            "success_criteria": ["The selected long edge is rounded."],
        }


class _SelectedLeverPlanner:
    name = "selected-lever-planner-test"
    metadata = PlannerMetadata(model="selected-lever-planner-test")

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("No repair expected")
        return {
            "task_summary": "Extend the visually selected lever by 50 mm.",
            "steps": [
                {
                    "step_id": "extend-selected-lever",
                    "operation": "boolean_add",
                    "target_description": "VLM-selected outward lever terminal",
                    "target_selector": {
                        "kind": "face",
                        "candidate_group_ids": ["TG01"],
                    },
                    "parameters": {
                        "primitive": "face_extrusion",
                        "target_scope": "axial_lever_away_from_body",
                        "extension_mm": 50.0,
                    },
                    "rationale": "The selected terminal is the semantic target lock.",
                }
            ],
            "constraints": ["Preserve every non-selected component."],
            "success_criteria": ["The selected lever is exactly 50 mm longer."],
        }


class SemanticFirstHarnessTests(unittest.TestCase):
    def test_mounting_reference_semantics_produce_target_reference_groups(self) -> None:
        class _Interpreter:
            name = "mounting-reference-query-regression"

            def interpret(self, request):
                return SemanticInterpretation(
                    request_id=request.request_id,
                    source_sha256=request.source_sha256,
                    decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
                    hypotheses=(
                        SemanticHypothesis(
                            hypothesis_id="SH01",
                            target_kind="face_region",
                            target_role="three-point rear mounting face",
                            geometry_query=SemanticGeometryQuery.FREEFORM_REGION,
                            visual_cues=("three holes on the finned block",),
                            relation_cues=(
                                "replace it with the four-point pattern on the "
                                "reference block",
                            ),
                            focus_instruction=(
                                "Compare the three-hole target with the four-hole "
                                "reference face."
                            ),
                            confidence=0.95,
                        ),
                    ),
                    rationale="The request transfers an in-scene mounting relation.",
                )

        source = (
            Path(__file__).resolve().parents[1] / "data/edit_192_external/breps/"
            "B7A2N74ZJBF9MZHU_1770170092.2686632.step"
        )
        with tempfile.TemporaryDirectory(prefix="neuralcad-mount-relation-") as raw:
            root = Path(raw)
            task = EditTask(
                request_id="real-cyclops-mount-relation",
                instruction=(
                    "Change the rear mounting system from 3-point to 4-points, "
                    "similar to the reference block."
                ),
                step_path=source,
            )

            result = Harness(
                semantic_discovery=SemanticTargetDiscovery(
                    _Interpreter(),
                    GenericSemanticCandidateExpander(),
                    render_width_px=320,
                    render_height_px=320,
                )
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.OBSERVED, result.error)
            prepared = GroundedEditTask.model_validate_json(
                (root / "run/semantic_discovery_task.json").read_text()
            )
            relations = [
                group
                for group in prepared.grounding.candidate_groups
                if Operation.REPLACE_HOLE_PATTERN in group.compatible_operations
            ]
            self.assertGreaterEqual(len(relations), 1)
            self.assertTrue(all(group.reference_handles for group in relations))
            self.assertTrue(
                any(
                    group.source_evidence.get("target_hole_count") == 3
                    and group.source_evidence.get("reference_hole_count") == 4
                    for group in relations
                )
            )

    def test_finish_semantics_cannot_degrade_to_planar_recess_candidates(self) -> None:
        class _Interpreter:
            name = "finish-query-mismatch-regression"

            def interpret(self, request):
                return SemanticInterpretation(
                    request_id=request.request_id,
                    source_sha256=request.source_sha256,
                    decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
                    hypotheses=(
                        SemanticHypothesis(
                            hypothesis_id="SH01",
                            target_kind="edge_family",
                            target_role="front-center annular hub fillet",
                            geometry_query=SemanticGeometryQuery.PLANAR_RECESS,
                            visual_cues=("rounded central transition",),
                            relation_cues=("replace this fillet with a chamfer",),
                            focus_instruction="Inspect the central finish surface.",
                            confidence=0.9,
                        ),
                    ),
                    rationale="The target is an existing analytic edge finish.",
                )

        source = (
            Path(__file__).resolve().parents[1] / "data/edit_192_external/breps/"
            "SUJ2G2UMJQR7PMBX_1759209969.3178794.step"
        )
        with tempfile.TemporaryDirectory(prefix="neuralcad-finish-query-") as raw:
            root = Path(raw)
            task = EditTask(
                request_id="real-front-center-finish",
                instruction=(
                    "Please remove the fillet at the front center and add a "
                    "1 millimeter chamfer instead."
                ),
                step_path=source,
            )

            result = Harness(
                semantic_discovery=SemanticTargetDiscovery(
                    _Interpreter(),
                    GenericSemanticCandidateExpander(),
                    render_width_px=320,
                    render_height_px=320,
                )
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.OBSERVED, result.error)
            prepared = GroundedEditTask.model_validate_json(
                (root / "run/semantic_discovery_task.json").read_text()
            )
            replacement_groups = [
                group
                for group in prepared.grounding.candidate_groups
                if Operation.REPLACE_EDGE_FINISH in group.compatible_operations
            ]
            self.assertGreaterEqual(len(replacement_groups), 1)
            self.assertTrue(
                any(
                    group.source_evidence.get("surface_type") == "TORUS"
                    for group in replacement_groups
                )
            )

    def test_real_flange_bottom_host_survives_visibility_filtering(self) -> None:
        class _Interpreter:
            name = "flange-bottom-visibility-regression"

            def interpret(self, request):
                return SemanticInterpretation(
                    request_id=request.request_id,
                    source_sha256=request.source_sha256,
                    decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
                    hypotheses=(
                        SemanticHypothesis(
                            hypothesis_id="SH01",
                            target_kind="face_region",
                            target_role="flat bottom flange host",
                            geometry_query=SemanticGeometryQuery.FREEFORM_REGION,
                            visual_cues=("broad flat support surface",),
                            relation_cues=("the flange starts on this surface",),
                            focus_instruction="Inspect every major planar host.",
                            confidence=0.98,
                        ),
                    ),
                    rationale="The request creates a flange from a planar host.",
                )

        source = (
            Path(__file__).resolve().parents[1] / "data/edit_192_external/breps/"
            "F332D3FXML85WLR2_1770205919.6615195.step"
        )
        with tempfile.TemporaryDirectory(prefix="neuralcad-flange-visibility-") as raw:
            root = Path(raw)
            task = EditTask(
                request_id="real-flange-bottom-host",
                instruction=(
                    "Add a 0.5 mm flange that starts on the flat bottom surface. "
                    "Do not fill the central part and add four mounting holes."
                ),
                step_path=source,
            )

            result = Harness(
                semantic_discovery=SemanticTargetDiscovery(
                    _Interpreter(),
                    GenericSemanticCandidateExpander(),
                    render_width_px=320,
                    render_height_px=320,
                )
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.OBSERVED, result.error)
            prepared = GroundedEditTask.model_validate_json(
                (root / "run/semantic_discovery_task.json").read_text()
            )
            bottom = [
                group
                for group in prepared.grounding.candidate_groups
                if group.source_evidence.get("bbox_size_xyz_mm") == [2.0, 6.0, 0.0]
                and group.source_evidence.get("center_xyz_mm") == [0.0, -0.0, -0.75]
            ]
            self.assertEqual(len(bottom), 1)
            self.assertEqual(
                prepared.grounding.candidate_groups[0].source_evidence.get(
                    "bbox_size_xyz_mm"
                ),
                [2.0, 6.0, 0.0],
            )
            self.assertEqual(
                prepared.grounding.candidate_groups[0].source_evidence.get(
                    "inner_wire_count"
                ),
                1,
            )

    def test_semantic_discovery_ranks_candidates_with_no_visible_marker(self) -> None:
        visible = CandidateTargetGroup(
            group_id="TG01",
            source_sha256="1" * 64,
            member_kind="face",
            member_handles=("face:visible",),
            marker_handles=("face:visible",),
            compatible_operations=(Operation.OFFSET_FACE,),
            semantic_summary="Visible candidate.",
        )
        hidden = visible.model_copy(
            update={
                "group_id": "TG02",
                "member_handles": ("face:hidden",),
                "marker_handles": ("face:hidden",),
            }
        )
        views = (
            SimpleNamespace(
                projected_markers=(
                    SimpleNamespace(handle="face:visible", visible=True),
                    SimpleNamespace(handle="face:hidden", visible=False),
                )
            ),
        )

        ranked, demotions = _ranked_by_marker_visibility(
            (hidden, visible),
            cast(Any, views),
        )

        self.assertEqual(
            [group.member_handles for group in ranked],
            [("face:visible",), ("face:hidden",)],
        )
        self.assertIs(ranked[0].source_evidence["marker_visible"], True)
        self.assertIs(ranked[1].source_evidence["marker_visible"], False)
        self.assertEqual(demotions, ("marker_invisible:TG02",))

    @unittest.skipUnless(
        Path(
            "data/edit_192_external/breps/F332D3FXML85WLR2_1770204569.6643417.step"
        ).is_file(),
        "external blade STEP is unavailable",
    )
    def test_long_edge_query_retains_the_blade_peer_family(self) -> None:
        task = EditTask(
            request_id="blade-peer-family",
            instruction=(
                "One of the long edges of the blade does not have a radius. "
                "Add radius to that long edge R=0,635cm"
            ),
            step_path=Path(
                "data/edit_192_external/breps/F332D3FXML85WLR2_1770204569.6643417.step"
            ),
        )
        snapshot = inspect_step(task)
        hypothesis = SemanticHypothesis(
            hypothesis_id="SH01",
            target_kind="edge_family",
            target_role="the unmatched long blade edge",
            geometry_query=SemanticGeometryQuery.LONG_EDGE,
            visual_cues=("long blade boundaries",),
            relation_cues=("compare the peer family",),
            focus_instruction="Inspect all long blade edges together.",
            confidence=0.9,
        )

        groups = GenericSemanticCandidateExpander().expand(
            task,
            snapshot,
            hypothesis,
        )

        repeated_long_lengths = []
        for group in groups:
            value = group.source_evidence.get("length_mm")
            if isinstance(value, (int, float)):
                repeated_long_lengths.append(round(float(value), 3))
        self.assertGreaterEqual(len(groups), 4)
        self.assertGreaterEqual(
            max(repeated_long_lengths.count(v) for v in set(repeated_long_lengths)), 4
        )
        longest_source_line = max(
            feature.length_mm or 0.0
            for feature in snapshot.features
            if feature.kind == "edge" and feature.geometry_type == "LINE"
        )
        self.assertIn(round(longest_source_line, 3), repeated_long_lengths)

    @unittest.skipUnless(
        Path(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174182.8249135.step"
        ).is_file(),
        "external lever STEP is unavailable",
    )
    def test_protruding_component_query_retains_the_lever_after_repeated_rods(
        self,
    ) -> None:
        task = EditTask(
            request_id="lever-component-diversity",
            instruction=(
                "Prolong black lever sticking out to the front by 5cm for better "
                "manipulation."
            ),
            step_path=Path(
                "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174182.8249135.step"
            ),
        )
        snapshot = inspect_step(task)
        hypothesis = SemanticHypothesis(
            hypothesis_id="SH01",
            target_kind="component",
            target_role="the front-projecting manual control lever",
            geometry_query=SemanticGeometryQuery.PROTRUDING_COMPONENT,
            visual_cues=("moderate-aspect protruding control",),
            relation_cues=("projects away from the appliance body",),
            focus_instruction="Compare distinct component families before terminal faces.",
            confidence=0.9,
        )

        groups = GenericSemanticCandidateExpander().expand(task, snapshot, hypothesis)
        feature_by_handle = {feature.handle: feature for feature in snapshot.features}
        self.assertIn(
            "face:0391:92d7755a43",
            {handle for group in groups for handle in group.member_handles},
            "The candidate budget omitted the exposed end of the black lever.",
        )
        self.assertTrue(
            all(
                len(group.context_marker_handles) == 1
                and feature_by_handle[group.context_marker_handles[0]].kind == "solid"
                and Operation.BOOLEAN_ADD in group.compatible_operations
                and Operation.COPY in group.compatible_operations
                and group.operation_target_handles[Operation.COPY.value]
                == group.context_marker_handles
                for group in groups
            )
        )
        owner_handles = {
            owner
            for group in groups
            for handle in group.member_handles
            for owner in feature_by_handle[handle].owner_solid_handles
        }
        owner_sizes = [
            sorted(feature_by_handle[handle].bbox_size_xyz_mm)
            for handle in owner_handles
        ]

        self.assertTrue(
            any(
                abs(size[0] - size[1]) <= 1.0
                and 4.0 <= size[2] / max(size[1], 1e-6) <= 6.0
                and size[0] >= 20.0
                for size in owner_sizes
            ),
            "The diverse candidate budget omitted the moderate-aspect control lever.",
        )

    @unittest.skipUnless(
        Path(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174182.8249135.step"
        ).is_file(),
        "external lever STEP is unavailable",
    )
    def test_real_lever_exposed_terminal_outranks_the_occluded_terminal(self) -> None:
        class _Interpreter:
            name = "lever-component-visibility-regression"

            def interpret(self, request):
                return SemanticInterpretation(
                    request_id=request.request_id,
                    source_sha256=request.source_sha256,
                    decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
                    hypotheses=(
                        SemanticHypothesis(
                            hypothesis_id="SH01",
                            target_kind="component",
                            target_role="tall black cylindrical operating lever",
                            geometry_query=SemanticGeometryQuery.PROTRUDING_COMPONENT,
                            visual_cues=("black grip above the brew group",),
                            relation_cues=("extend along its existing axis",),
                            focus_instruction="Inspect the complete lever component.",
                            confidence=0.99,
                        ),
                    ),
                    rationale="Appearance identifies one tall black control lever.",
                )

        source = Path(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174182.8249135.step"
        )
        with tempfile.TemporaryDirectory(prefix="neuralcad-lever-visible-") as raw:
            root = Path(raw)
            result = Harness(
                semantic_discovery=SemanticTargetDiscovery(
                    _Interpreter(),
                    GenericSemanticCandidateExpander(),
                    render_width_px=320,
                    render_height_px=320,
                )
            ).run(
                EditTask(
                    request_id="real-lever-component-visibility",
                    instruction=(
                        "Prolong black lever sticking out to the front by 5cm for "
                        "better manipulation."
                    ),
                    step_path=source,
                ),
                root / "run",
            )

            self.assertEqual(result.status, HarnessStatus.OBSERVED, result.error)
            prepared = GroundedEditTask.model_validate_json(
                (root / "run/semantic_discovery_task.json").read_text()
            )
            lever_groups = [
                group
                for group in prepared.grounding.candidate_groups
                if group.source_evidence.get("component_bbox_size_xyz_mm")
                == [29.24, 29.24, 140.0]
            ]
            self.assertEqual(len(lever_groups), 2)
            lever_group = lever_groups[0]
            self.assertEqual(lever_group.member_kind, "face")
            self.assertEqual(
                lever_group.member_handles,
                ("face:0391:92d7755a43",),
            )
            self.assertIs(lever_group.source_evidence["marker_visible"], True)
            self.assertIs(lever_groups[1].source_evidence["marker_visible"], False)
            published_marker_handles = {
                marker.get("handle") for marker in prepared.grounding.planner_markers
            }
            self.assertIn(
                lever_group.member_handles[0],
                published_marker_handles,
            )

    def test_selected_lever_terminal_drives_the_typed_extension(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-selected-lever-") as raw:
            root = Path(raw)
            step_path = root / "lever.step"
            body = cq.Solid.makeBox(100.0, 80.0, 60.0)
            lever = cq.Solid.makeBox(
                16.0,
                16.0,
                64.0,
                cq.Vector(42.0, 32.0, 60.0),
            ).fuse(
                cq.Solid.makeBox(
                    4.0,
                    16.0,
                    74.0,
                    cq.Vector(56.0, 32.0, 60.0),
                )
            )
            decoy = cq.Solid.makeCylinder(
                8.0,
                64.0,
                cq.Vector(20.0, 20.0, 60.0),
                cq.Vector(0.0, 0.0, 1.0),
            )
            cq.exporters.export(
                cq.Compound.makeCompound([body, lever, decoy]),
                str(step_path),
            )
            base_task = EditTask(
                request_id="selected-lever-extension",
                instruction="Prolong the selected lever by 5 cm.",
                step_path=step_path,
            )
            snapshot = inspect_step(base_task)
            lever_solid = next(
                feature
                for feature in snapshot.features
                if feature.kind == "solid"
                and math.isclose(feature.bbox_size_xyz_mm[2], 74.0, abs_tol=1e-5)
                and feature.center_xyz_mm[0] > 40.0
            )
            target = max(
                (
                    feature
                    for feature in snapshot.features
                    if feature.kind == "face"
                    and feature.geometry_type == "PLANE"
                    and lever_solid.handle in feature.owner_solid_handles
                    and feature.direction_xyz is not None
                    and feature.direction_xyz[2] > 0.99
                ),
                key=lambda feature: feature.area_mm2 or 0.0,
            )
            group = CandidateTargetGroup(
                group_id="TG01",
                source_sha256=snapshot.source_sha256,
                member_kind="face",
                member_handles=(target.handle,),
                marker_handles=(target.handle,),
                compatible_operations=(Operation.BOOLEAN_ADD,),
                semantic_summary="The VLM-selected outward terminal of the lever.",
                source_evidence={
                    "query": "protruding_component",
                    "dominant_axis": "z",
                    "terminal_rank": 2,
                },
            )
            task = base_task.model_copy(
                update={
                    "metadata": {
                        "candidate_target_groups": [group.model_dump(mode="json")]
                    }
                }
            )

            result = Harness(
                planner=_SelectedLeverPlanner(),
                max_attempts=1,
                execute=True,
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.EXECUTED)
            if result.plan is None or result.execution is None:
                self.fail("Selected lever execution must preserve plan and trace")
            self.assertEqual(result.plan.steps[0].target_handles, (target.handle,))
            applied = result.execution.steps[0].applied_parameters
            self.assertEqual(applied["extension_mm"], 50.0)
            self.assertEqual(applied["profile_to_owner_extreme_mm"], 10.0)
            self.assertEqual(applied["extrusion_distance_mm"], 60.0)
            self.assertEqual(applied["axis_extent_delta_mm"], 50.0)
            self.assertEqual(result.execution.output_solids, 3)

    @unittest.skipUnless(
        Path(
            "data/edit_192_external/breps/F332D3FXML85WLR2_1770208308.4968238.step"
        ).is_file(),
        "external whistle STEP is unavailable",
    )
    def test_opposite_side_query_emits_connected_relation_families(self) -> None:
        task = EditTask(
            request_id="whistle-relation-families",
            instruction=(
                "Left side of the whistle is missing radii. Add radii to the edges "
                "of the bigger part of the whistle. Radii must be same as the ones "
                "on the other side"
            ),
            step_path=Path(
                "data/edit_192_external/breps/F332D3FXML85WLR2_1770208308.4968238.step"
            ),
        )
        snapshot = inspect_step(task)
        hypothesis = SemanticHypothesis(
            hypothesis_id="SH01",
            target_kind="edge_family",
            target_role="sharp large-body edges opposite rounded peers",
            geometry_query=SemanticGeometryQuery.OPPOSITE_SIDE_CORRESPONDENCE,
            visual_cues=("large body", "one rounded side", "one sharp side"),
            relation_cues=("reflect across the most plausible source symmetry plane",),
            focus_instruction="Compare connected edge families with reflected peers.",
            confidence=0.9,
        )

        groups = GenericSemanticCandidateExpander().expand(task, snapshot, hypothesis)

        self.assertGreaterEqual(len(groups), 3)
        self.assertLessEqual(len(groups), 14)
        self.assertTrue(all(len(group.marker_handles) == 1 for group in groups))
        self.assertTrue(
            all(len(group.reference_marker_handles) == 1 for group in groups)
        )
        self.assertTrue(all(group.reference_handles for group in groups))
        self.assertTrue(
            all(
                set(group.member_handles).isdisjoint(group.reference_handles)
                for group in groups
            )
        )
        self.assertEqual(
            {group.source_evidence.get("relation_axis") for group in groups},
            {"Y", "Z"},
        )
        for axis in ("Y", "Z"):
            self.assertEqual(
                {
                    group.source_evidence.get("target_side")
                    for group in groups
                    if group.source_evidence.get("relation_axis") == axis
                },
                {"positive", "negative"},
            )
        self.assertTrue(
            all(
                group.source_evidence.get("semantic_region_axis") == "X"
                and group.source_evidence.get("semantic_region_max_mm") == 100.0
                for group in groups
            )
        )
        self.assertTrue(
            all(
                isinstance(
                    group.source_evidence.get("connected_edge_count"),
                    int,
                )
                and 1 <= cast(int, group.source_evidence["connected_edge_count"]) <= 14
                for group in groups
            )
        )

    @unittest.skipUnless(
        Path(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770169768.2317266.step"
        ).is_file(),
        "external nozzle STEP is unavailable",
    )
    def test_threaded_component_query_marks_axial_terminal_faces(self) -> None:
        task = EditTask(
            request_id="volcano-axial-terminals",
            instruction=(
                "Reduce overall height of Nozzle Volcano part by 1mm, reduction "
                "should be made in threaded area."
            ),
            step_path=Path(
                "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770169768.2317266.step"
            ),
        )
        snapshot = inspect_step(task)
        hypothesis = SemanticHypothesis(
            hypothesis_id="SH01",
            target_kind="component",
            target_role="the Volcano nozzle threaded terminal",
            geometry_query=SemanticGeometryQuery.THREADED_REGION,
            visual_cues=("long threaded shank", "nozzle tip", "wrench flats"),
            relation_cues=("shorten along the component's dominant axis",),
            focus_instruction="Compare axial terminal faces of nozzle-like components.",
            confidence=0.9,
        )

        groups = GenericSemanticCandidateExpander().expand(task, snapshot, hypothesis)
        feature_by_handle = {feature.handle: feature for feature in snapshot.features}
        volcano_faces = []
        for group in groups:
            face = feature_by_handle[group.member_handles[0]]
            owner = feature_by_handle[face.owner_solid_handles[0]]
            if all(
                abs(actual - expected) <= 1e-3
                for actual, expected in zip(
                    owner.bbox_size_xyz_mm,
                    (7.0, 8.082904, 21.0),
                    strict=True,
                )
            ):
                volcano_faces.append(face)

        self.assertEqual(len(volcano_faces), 2)
        self.assertTrue(
            all(
                face.direction_xyz is not None and abs(face.direction_xyz[2]) >= 0.999
                for face in volcano_faces
            )
        )
        self.assertEqual(
            sorted(round(face.center_xyz_mm[2], 3) for face in volcano_faces),
            [0.0, 21.0],
        )

    @unittest.skipUnless(
        Path(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770166417.8141372.step"
        ).is_file(),
        "external spanner STEP is unavailable",
    )
    def test_spanner_macro_requires_the_semantically_selected_slot_terminal(
        self,
    ) -> None:
        base_task = EditTask(
            request_id="spanner-semantic-terminal",
            instruction=(
                "Make the main cutout shallower by 10mm while keeping the parallel "
                "surfaces 20mm apart."
            ),
            step_path=Path(
                "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770166417.8141372.step"
            ),
        )
        snapshot = inspect_step(base_task)
        slot_terminal = min(
            (
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and feature.geometry_type == "PLANE"
                and feature.direction_xyz is not None
                and abs(feature.direction_xyz[2]) >= 0.999
            ),
            key=lambda feature: abs(feature.center_xyz_mm[2] + 110.0),
        )
        jaw_wall = min(
            (
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and feature.geometry_type == "PLANE"
                and feature.direction_xyz is not None
                and abs(feature.direction_xyz[0]) >= 0.999
            ),
            key=lambda feature: abs(abs(feature.center_xyz_mm[0]) - 10.0),
        )

        def with_group(group_id: str, handle: str) -> EditTask:
            group = CandidateTargetGroup(
                group_id=group_id,
                source_sha256=snapshot.source_sha256,
                member_kind="face",
                member_handles=(handle,),
                marker_handles=(handle,),
                compatible_operations=(Operation.BOOLEAN_ADD,),
                semantic_summary="Candidate terminal of the main open-jaw cutout.",
            )
            return base_task.model_copy(
                update={
                    "metadata": {
                        "candidate_target_groups": [group.model_dump(mode="json")]
                    }
                }
            )

        def draft(group_id: str) -> PlanDraft:
            return PlanDraft(
                task_summary="Shallow the open-jaw cutout by filling its terminal.",
                steps=(
                    PlanDraftStep(
                        step_id="fill-slot-terminal",
                        operation=Operation.BOOLEAN_ADD,
                        target_description="terminal face of the main open-jaw cutout",
                        target_selector=TargetSelector(
                            kind="face",
                            candidate_group_ids=(group_id,),
                        ),
                        parameters={
                            "primitive": "slot_depth_fill",
                            "depth_reduction_mm": 10.0,
                            "preserve_parallel_gap_mm": 20.0,
                        },
                        rationale="Use the selected cutout terminal as the semantic lock.",
                    ),
                ),
                constraints=("Keep the parallel jaw faces 20 mm apart.",),
                success_criteria=("The selected cutout is 10 mm shallower.",),
            )

        correct_task = with_group("TG01", slot_terminal.handle)
        compilation, _ = compile_semantic_plan(
            correct_task,
            snapshot,
            draft("TG01"),
        )
        self.assertEqual(
            compilation.plan.steps[0].target_handles,
            (slot_terminal.handle,),
        )
        self.assertEqual(
            compilation.plan.steps[0].target_selector,
            TargetSelector(kind="face", candidate_group_ids=("TG01",)),
        )

        wrong_task = with_group("TG02", jaw_wall.handle)
        with self.assertRaises(CompilationError) as caught:
            compile_semantic_plan(wrong_task, snapshot, draft("TG02"))
        self.assertEqual(
            caught.exception.issues[0].code, "spanner_semantic_target_mismatch"
        )

    def test_trim_component_end_reduces_the_owner_extent_not_only_its_cap(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-trim-end-") as raw:
            root = Path(raw)
            step_path = root / "source.step"
            base = cast(
                cq.Shape,
                cq.Workplane("XY").box(20, 20, 5).translate((0, 0, 2.5)).val(),
            )
            stem = cast(cq.Shape, cq.Workplane("XY").circle(4).extrude(15).val())
            shape = base.fuse(stem)
            cq.exporters.export(shape, str(step_path))
            base_task = EditTask(
                request_id="trim-component-end",
                instruction="Reduce the component height by 1 mm at this end.",
                step_path=step_path,
            )
            snapshot = inspect_step(base_task)
            target = max(
                (
                    feature
                    for feature in snapshot.features
                    if feature.kind == "face"
                    and feature.geometry_type == "PLANE"
                    and feature.direction_xyz is not None
                    and abs(feature.direction_xyz[2]) >= 0.999
                ),
                key=lambda feature: feature.center_xyz_mm[2],
            )
            task = base_task.model_copy(
                update={
                    "metadata": {
                        "candidate_target_groups": [
                            {
                                "group_id": "TG01",
                                "source_sha256": snapshot.source_sha256,
                                "member_kind": "face",
                                "member_handles": [target.handle],
                                "marker_handles": [target.handle],
                                "compatible_operations": ["trim_component_end"],
                                "semantic_summary": "Axial terminal to trim.",
                            }
                        ]
                    }
                }
            )

            result = Harness(
                planner=_TrimComponentEndPlanner(),
                max_attempts=1,
                execute=True,
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
            self.assertIsNotNone(result.execution)
            assert result.execution is not None
            output = cq.importers.importStep(result.execution.output_step_path)
            output_solid = cast(cq.Shape, output.solids().vals()[0])
            self.assertAlmostEqual(shape.BoundingBox().zmax, 15.0, places=6)
            self.assertAlmostEqual(output_solid.BoundingBox().zmax, 14.0, places=6)
            self.assertAlmostEqual(output_solid.BoundingBox().zmin, 0.0, places=6)

    def test_planner_prompt_receives_the_handle_free_semantic_interpretation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-semantic-prompt-") as raw:
            root = Path(raw)
            step_path = root / "source.step"
            shape = cast(cq.Shape, cq.Workplane("XY").box(30, 10, 3).val())
            cq.exporters.export(shape, str(step_path))
            base_task = EditTask(
                request_id="semantic-prompt",
                instruction="Round the unmatched long blade edge.",
                step_path=step_path,
            )
            snapshot = inspect_step(base_task)
            interpretation = SemanticInterpretation(
                request_id=base_task.request_id,
                source_sha256=snapshot.source_sha256,
                decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
                hypotheses=(
                    SemanticHypothesis(
                        hypothesis_id="SH01",
                        target_kind="edge_family",
                        target_role="the unmatched long blade edge",
                        geometry_query=SemanticGeometryQuery.LONG_EDGE,
                        visual_cues=("long boundary",),
                        relation_cues=("compare rounded peers",),
                        focus_instruction="Inspect all long boundaries.",
                        confidence=0.9,
                    ),
                ),
                rationale="The target is defined through its peer relation.",
            )
            task = base_task.model_copy(
                update={
                    "metadata": {
                        "semantic_interpretation": interpretation.model_dump(
                            mode="json"
                        )
                    }
                }
            )

            evidence = build_planner_prompt_evidence(
                task,
                snapshot,
                (),
                {"type": "object"},
                inventory_mode="compact",
            )

            self.assertIn("SEMANTIC SCENE INTERPRETATION", evidence.user_prompt)
            self.assertIn("the unmatched long blade edge", evidence.user_prompt)
            self.assertNotIn("edge:000", evidence.user_prompt)

    def test_real_discovery_module_renders_views_and_expands_long_edges(self) -> None:
        class _Interpreter:
            name = "semantic-interpreter-test"

            def __init__(self) -> None:
                self.requests = []

            def interpret(self, request):
                self.requests.append(request)
                return SemanticInterpretation(
                    request_id=request.request_id,
                    source_sha256=request.source_sha256,
                    decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
                    hypotheses=(
                        SemanticHypothesis(
                            hypothesis_id="SH01",
                            target_kind="edge_family",
                            target_role="the unmatched long blade edge",
                            geometry_query=SemanticGeometryQuery.LONG_EDGE,
                            visual_cues=("long outer blade boundary",),
                            relation_cues=("compare all long edges",),
                            focus_instruction="Show every long edge together.",
                            confidence=0.9,
                        ),
                    ),
                    rationale="The target is a long edge defined against its peers.",
                )

        with tempfile.TemporaryDirectory(prefix="neuralcad-semantic-module-") as raw:
            root = Path(raw)
            step_path = root / "source.step"
            shape = cast(cq.Shape, cq.Workplane("XY").box(50, 12, 4).val())
            cq.exporters.export(shape, str(step_path))
            task = EditTask(
                request_id="semantic-module-long-edge",
                instruction="Round the long edge that is missing a radius.",
                step_path=step_path,
            )
            interpreter = _Interpreter()

            result = Harness(
                semantic_discovery=SemanticTargetDiscovery(
                    interpreter,
                    GenericSemanticCandidateExpander(),
                    render_width_px=320,
                    render_height_px=320,
                )
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.OBSERVED, result.error)
            self.assertEqual(len(interpreter.requests), 1)
            self.assertEqual(len(interpreter.requests[0].canonical_views), 7)
            prepared = GroundedEditTask.model_validate_json(
                (root / "run" / "semantic_discovery_task.json").read_text()
            )
            groups = prepared.grounding.candidate_groups
            self.assertGreaterEqual(len(groups), 4)
            self.assertEqual(len(prepared.source_views), 7)

    def test_real_discovery_can_preserve_supplied_appearance_views(self) -> None:
        class _Interpreter:
            name = "appearance-preservation-test"

            def interpret(self, request):
                return SemanticInterpretation(
                    request_id=request.request_id,
                    source_sha256=request.source_sha256,
                    decision_class=SemanticDecisionClass.SEMANTIC_RESOLUTION,
                    hypotheses=(
                        SemanticHypothesis(
                            hypothesis_id="SH01",
                            target_kind="face_region",
                            target_role="broad colored platform face",
                            geometry_query=SemanticGeometryQuery.FREEFORM_REGION,
                            visual_cues=("colored broad face",),
                            focus_instruction="Inspect the broad host face.",
                            confidence=0.9,
                        ),
                    ),
                    rationale="Appearance identifies the platform host.",
                )

        with tempfile.TemporaryDirectory(prefix="neuralcad-appearance-views-") as raw:
            root = Path(raw)
            step_path = root / "source.step"
            shape = cast(cq.Shape, cq.Workplane("XY").box(50, 30, 4).val())
            cq.exporters.export(shape, str(step_path))
            appearance_views = {}
            for index, name in enumerate(
                ("toprightiso", "front", "back", "top", "bottom", "left", "right")
            ):
                path = root / f"{index:02d}_{name}.png"
                Image.new("RGB", (64, 64), color=(180, 30 + index, 20)).save(path)
                appearance_views[f"{index:02d}_{name}"] = path
            task = EditTask(
                request_id="appearance-preservation",
                instruction="Add holes to the colored broad platform face.",
                step_path=step_path,
                source_views=appearance_views,
            )

            result = Harness(
                semantic_discovery=SemanticTargetDiscovery(
                    _Interpreter(),
                    GenericSemanticCandidateExpander(),
                    render_width_px=320,
                    render_height_px=320,
                    preserve_input_views=True,
                )
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.OBSERVED, result.error)
            prepared = GroundedEditTask.model_validate_json(
                (root / "run/semantic_discovery_task.json").read_text()
            )
            self.assertEqual(prepared.source_views, appearance_views)
            self.assertTrue(
                (
                    root / "run/semantic_discovery/04_candidate_view_packet.json"
                ).is_file()
            )

    def test_semantic_discovery_precedes_candidate_focus_and_planning(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-semantic-first-") as raw:
            root = Path(raw)
            step_path = root / "blade.step"
            view_path = root / "front.png"
            shape = cast(cq.Shape, cq.Workplane("XY").box(40, 12, 4).val())
            cq.exporters.export(shape, str(step_path))
            Image.new("RGB", (64, 64), "white").save(view_path)
            task = EditTask(
                request_id="semantic-first-blade",
                instruction="Round the long blade edge that is missing a radius.",
                step_path=step_path,
                source_views={"front": view_path},
            )
            events: list[str] = []
            planner = _Planner(events)

            result = Harness(
                planner=planner,
                semantic_discovery=_SemanticDiscovery(events),
                perception=ActivePerception(
                    _FocusJudge(events),
                    _FocusRenderer(),
                ),
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
            self.assertEqual(events, ["semantic", "focus", "planner"])
            self.assertIsInstance(planner.tasks[0], GroundedEditTask)
            assert isinstance(planner.tasks[0], GroundedEditTask)
            self.assertIsNotNone(planner.tasks[0].grounding.interpretation)
            self.assertEqual(
                [
                    group.group_id
                    for group in planner.tasks[0].grounding.candidate_groups
                ],
                ["TG01"],
            )
            self.assertTrue((root / "run" / "semantic_discovery_task.json").is_file())
            self.assertTrue(
                (root / "run" / "semantic_discovery_snapshot.json").is_file()
            )

    def test_semantic_discovery_cannot_replace_the_source_or_instruction(self) -> None:
        class _ReplacingDiscovery:
            name = "replacing-discovery-test"

            def prepare(self, task, snapshot, output_dir):
                return task.model_copy(update={"instruction": "Do something else."})

        with tempfile.TemporaryDirectory(prefix="neuralcad-semantic-guard-") as raw:
            root = Path(raw)
            step_path = root / "source.step"
            shape = cast(cq.Shape, cq.Workplane("XY").box(10, 10, 10).val())
            cq.exporters.export(shape, str(step_path))
            task = EditTask(
                request_id="semantic-guard",
                instruction="Round one edge.",
                step_path=step_path,
            )

            result = Harness(
                semantic_discovery=_ReplacingDiscovery(),
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.FAILED)
            self.assertEqual(result.failure_stage, "semantic_discovery")
            self.assertIn("instruction", result.error or "")


if __name__ == "__main__":
    unittest.main()
