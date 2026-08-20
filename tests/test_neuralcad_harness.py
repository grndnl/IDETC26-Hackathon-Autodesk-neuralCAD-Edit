"""Focused tests through the targeted harness's public interface."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.harnesses.neuralcad import (
    CandidateReview,
    ClarificationRequired,
    CheckIssue,
    EditPlan,
    EditTask,
    Harness,
    HarnessStatus,
    InteractionPolicy,
    IntentRoute,
    PlannerMetadata,
    ReviewDecision,
    build_grounded_view_packet,
    canonical_camera_set,
    orbit_camera_set,
    verify_execution_contract,
)
from src.harnesses.neuralcad.executor import (
    _EXACT_FILLET_RELATIVE_BAND,
    _EXACT_FILLET_REPAIR_FACTORS,
)


class SnapshotPlanner:
    name = "snapshot-planner"
    metadata = PlannerMetadata(model="deterministic-snapshot-planner")

    def __init__(self, fail_first: bool = False, return_model: bool = False) -> None:
        self.calls = 0
        self.fail_first = fail_first
        self.return_model = return_model
        self.feedback_seen = []

    def propose(self, task, snapshot, feedback):
        self.calls += 1
        self.feedback_seen.append(feedback)
        target = next(
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        )
        if self.fail_first and self.calls == 1:
            target = "edge:missing"
        payload = {
            "source_sha256": snapshot.source_sha256,
            "summary": f"Round one edge for {task.request_id}",
            "steps": [
                {
                    "step_id": "fillet-1",
                    "operation": "fillet_edges",
                    "target_handles": [target],
                    "parameters": {"radius_mm": 1.0},
                }
            ],
            "invariants": ["Preserve the bounding box"],
            "success_criteria": ["Selected edge has a 1 mm fillet"],
        }
        return EditPlan.model_validate(payload) if self.return_model else payload


class CandidateRepairPlanner(SnapshotPlanner):
    name = "candidate-repair-planner"
    metadata = PlannerMetadata(model="deterministic-candidate-repair-planner")

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        if feedback:
            payload["summary"] = "Use the reviewer-requested smaller radius."
            payload["steps"][0]["parameters"]["radius_mm"] = 0.5
            payload["success_criteria"] = ["Selected edge has a 0.5 mm fillet"]
        return payload


class RejectFirstCandidateReviewer:
    name = "deterministic-reject-first-reviewer"

    def __init__(self) -> None:
        self.packets = []

    def review(self, packet):
        self.packets.append(packet)
        if len(self.packets) == 1:
            return CandidateReview(
                decision=ReviewDecision.RETRY,
                summary="The first candidate over-rounds the selected edge.",
                issues=(
                    CheckIssue(
                        code="candidate_radius_too_large",
                        message="Retry with a 0.5 mm radius.",
                    ),
                ),
            )
        return CandidateReview(
            decision=ReviewDecision.ACCEPT,
            summary="The repaired candidate satisfies the visible edit contract.",
        )


class AcceptCandidateReviewer:
    name = "deterministic-accept-reviewer"

    def __init__(self) -> None:
        self.packets = []

    def review(self, packet):
        self.packets.append(packet)
        return CandidateReview(
            decision=ReviewDecision.ACCEPT,
            summary="The candidate satisfies the visible edit contract.",
        )


class OpposingVariantReviewer:
    name = "opposing-variant-reviewer"

    def review(self, packet):
        if packet.execution.output_solids == 2:
            return CandidateReview(
                decision=ReviewDecision.ACCEPT,
                summary="Prefer the visually smaller edit.",
            )
        return CandidateReview(
            decision=ReviewDecision.REJECT,
            summary="The larger edit looks excessive.",
            issues=(
                CheckIssue(
                    code="visual_size_concern",
                    message="The larger candidate appears excessive.",
                ),
            ),
        )


class ExecutionRepairPlanner(SnapshotPlanner):
    name = "execution-repair-planner"
    metadata = PlannerMetadata(model="deterministic-execution-repair-planner")

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        payload["steps"][0]["parameters"]["radius_mm"] = 1.0 if feedback else 1000.0
        return payload


class MalformedJsonPlanner:
    name = "malformed-json-planner"
    metadata = PlannerMetadata(model="deterministic-malformed-json-planner")

    def propose(self, task, snapshot, feedback):
        return "{'source_sha256': 'not-json'}"


class CoaxialPinPlanner:
    name = "coaxial-pin-planner"
    metadata = PlannerMetadata(model="deterministic-coaxial-pin-planner")

    def propose(self, task, snapshot, feedback):
        cylinders = [
            feature
            for feature in snapshot.features
            if feature.kind == "face"
            and feature.geometry_type == "CYLINDER"
            and feature.area_mm2 is not None
        ]
        inner_area = min(feature.area_mm2 for feature in cylinders)
        inner = [feature for feature in cylinders if feature.area_mm2 == inner_area]
        coaxial: dict[tuple[float, ...], list] = {}
        for feature in inner:
            axis = min(
                range(3),
                key=lambda index: feature.bbox_size_xyz_mm[index],
            )
            anchor = (
                float(axis),
                *(feature.center_xyz_mm[index] for index in range(3) if index != axis),
            )
            coaxial.setdefault(anchor, []).append(feature)
        targets = max(coaxial.values(), key=len)
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Add a clearance pin through the paired bearing bores.",
            "steps": [
                {
                    "step_id": "pin-1",
                    "operation": "add_coaxial_pin",
                    "target_handles": [feature.handle for feature in targets],
                    "parameters": {
                        "clearance_mm": 0.1,
                        "axial_extension_mm": 1.0,
                    },
                }
            ],
            "invariants": ["Keep the pin as a separate solid."],
            "success_criteria": ["The pin is coaxial with both selected bores."],
        }


class HolePatternPlanner:
    name = "hole-pattern-planner"
    metadata = PlannerMetadata(model="deterministic-hole-pattern-planner")

    def propose(self, task, snapshot, feedback):
        targets = [
            feature.handle for feature in snapshot.features if feature.kind == "solid"
        ]
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Cut a two-by-two grid through both plates.",
            "steps": [
                {
                    "step_id": "pattern-1",
                    "operation": "pattern",
                    "target_handles": targets,
                    "parameters": {
                        "pattern_kind": "through_hole_grid",
                        "radius_mm": 1.0,
                        "grid_shape": [2, 2],
                        "margin_fraction": [0.25, 0.25],
                        "axis_dimension": "y",
                        "overshoot_mm": 1.0,
                    },
                    "parameter_provenance": {
                        "pattern_kind": "explicit",
                        "radius_mm": "design_policy",
                        "grid_shape": "design_policy",
                        "margin_fraction": "design_policy",
                        "axis_dimension": "geometry_derived",
                        "overshoot_mm": "design_policy",
                    },
                }
            ],
            "invariants": ["Keep both plates as connected solids."],
            "success_criteria": ["Both plates contain four through-holes."],
        }


class BoxAddPlanner:
    name = "box-add-planner"
    metadata = PlannerMetadata(model="deterministic-box-add-planner")

    def propose(self, task, snapshot, feedback):
        target = next(
            feature.handle for feature in snapshot.features if feature.kind == "solid"
        )
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Join one box to the source solid.",
            "steps": [
                {
                    "step_id": "box-add-1",
                    "operation": "boolean_add",
                    "target_handles": [target],
                    "parameters": {
                        "primitive": "box",
                        "min_xyz_mm": [4.0, -2.0, -2.0],
                        "size_xyz_mm": [3.0, 4.0, 4.0],
                        "join_to_target": True,
                    },
                }
            ],
            "invariants": ["Keep one connected source solid."],
            "success_criteria": ["The joined box adds volume."],
        }


class FaceCoverPlanner:
    name = "face-cover-planner"
    metadata = PlannerMetadata(model="deterministic-face-cover-planner")

    def propose(self, task, snapshot, feedback):
        target = max(
            (
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and feature.geometry_type == "PLANE"
                and feature.bbox_size_xyz_mm == (10.0, 0.0, 30.0)
            ),
            key=lambda feature: feature.center_xyz_mm[1],
        )
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Add a separate cover from one outer face.",
            "steps": [
                {
                    "step_id": "cover-1",
                    "operation": "boolean_add",
                    "target_handles": [target.handle],
                    "parameters": {
                        "primitive": "face_cover",
                        "thickness_mm": 2.0,
                        "outer_wire_only": True,
                        "separate_from_source": True,
                    },
                }
            ],
            "invariants": ["Keep the cover separate from the source."],
            "success_criteria": ["One cover is added without overlap."],
        }


class ImpossibleAllEdgeFilletPlanner:
    name = "impossible-all-edge-fillet-planner"
    metadata = PlannerMetadata(model="deterministic-impossible-fillet-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Attempt an infeasible radius on every source edge.",
            "steps": [
                {
                    "step_id": "fillet-all",
                    "operation": "fillet_edges",
                    "target_handles": [
                        feature.handle
                        for feature in snapshot.features
                        if feature.kind == "edge"
                    ],
                    "parameters": {"radius_mm": 1000.0},
                }
            ],
            "invariants": ["Preserve one source solid."],
            "success_criteria": ["Every edge has the requested radius."],
        }


class ExactTopologyFilletPlanner:
    name = "exact-topology-fillet-planner"
    metadata = PlannerMetadata(model="deterministic-exact-topology-fillet-planner")

    def __init__(self, *, all_edges: bool) -> None:
        self.all_edges = all_edges

    def propose(self, task, snapshot, feedback):
        targets = [
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        ]
        if not self.all_edges:
            targets = targets[:1]
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Round a frozen edge set with a fresh topology gate.",
            "steps": [
                {
                    "step_id": "topology-fillet",
                    "operation": "fillet_edges",
                    "target_handles": targets,
                    "parameters": {
                        "radius_mm": 1.0,
                        "execution_policy": "exact_topology_complete",
                        "completion_postcondition": ("no_exterior_sharp_planar_edges"),
                    },
                }
            ],
            "invariants": ["Leave no exterior sharp planar-line edge."],
            "success_criteria": ["Fresh STEP topology resolves every target."],
        }


class SemanticAllEdgeFilletPlanner:
    name = "semantic-all-edge-fillet-planner"
    metadata = PlannerMetadata(model="deterministic-semantic-fillet-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "contract": {
                "objective": "Round every source edge by 1 mm.",
                "hard_constraints": ["Use a constant 1 mm radius on every edge."],
                "invariants": ["Keep one valid source solid."],
                "parameters": [
                    {
                        "name": "fillet_radius",
                        "source": "explicit",
                        "value": 1.0,
                        "units": "millimeters",
                        "rationale": "The instruction states 1 mm.",
                    },
                    {
                        "name": "edge_scope",
                        "source": "explicit",
                        "value": "all_edges",
                        "units": None,
                        "rationale": "The instruction states every edge.",
                    },
                ],
                "free_parameters": [],
                "missing_decisions": [],
                "assumptions": [],
                "route": "direct",
            },
            "variants": [
                {
                    "variant_id": "direct-all-edges",
                    "assumptions": [],
                    "varied_parameters": {},
                    "plan": {
                        "task_summary": "Round every edge of the source solid.",
                        "steps": [
                            {
                                "step_id": "fillet-all",
                                "operation": "fillet_edges",
                                "target_description": "Every edge of the source solid.",
                                "parameters": {
                                    "radius_mm": 1.0,
                                    "edge_scope": "all_edges",
                                    "constant_radius": True,
                                },
                                "rationale": "The instruction explicitly selects all edges.",
                            }
                        ],
                        "constraints": ["Keep one valid source solid."],
                        "success_criteria": ["Every source edge has a 1 mm round."],
                        "assumptions": [],
                        "uncertainties": [],
                    },
                }
            ],
        }


class SemanticWheelSlotFilletPlanner:
    name = "semantic-wheel-slot-fillet-planner"
    metadata = PlannerMetadata(model="deterministic-semantic-slot-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "contract": {
                "objective": "Apply a 1 mm fillet to the wheel-slot edges.",
                "hard_constraints": [
                    "Use a constant 1 mm radius.",
                    "Exclude every edge of the wheel solid.",
                ],
                "invariants": ["Keep the wheel as a separate unchanged solid."],
                "parameters": [
                    {
                        "name": "fillet_radius",
                        "source": "explicit",
                        "value": 1.0,
                        "units": "millimeters",
                        "rationale": "The instruction states 1 mm.",
                    },
                    {
                        "name": "slot_edge_set",
                        "source": "geometry_derived",
                        "value": "complete_body_side_perimeter_of_wheel_slot",
                        "units": None,
                        "rationale": "The source geometry defines the slot boundary.",
                    },
                ],
                "free_parameters": [],
                "missing_decisions": [],
                "assumptions": [],
                "route": "geometry_grounded",
            },
            "variants": [
                {
                    "variant_id": "wheel-slot-perimeter",
                    "assumptions": [],
                    "varied_parameters": {},
                    "plan": {
                        "task_summary": "Round the host-side wheel-slot perimeter.",
                        "steps": [
                            {
                                "step_id": "fillet-wheel-slot",
                                "operation": "fillet_edges",
                                "target_description": (
                                    "All host-body edges forming the complete wheel-slot "
                                    "perimeter, excluding the wheel solid."
                                ),
                                "parameters": {
                                    "radius_mm": 1.0,
                                    "edge_scope": "complete_slot_perimeter",
                                    "exclude_scrolling_wheel_edges": True,
                                    "constant_radius": True,
                                },
                                "rationale": "The wheel is surrounded by one through-slot.",
                            }
                        ],
                        "constraints": ["Do not modify the wheel solid."],
                        "success_criteria": [
                            "The complete host-side slot boundary has a 1 mm round."
                        ],
                        "assumptions": [],
                        "uncertainties": [],
                    },
                }
            ],
        }


class LevelProtrudingRegionPlanner:
    """Source-only plan for levelling an asymmetric side region to x=5."""

    name = "level-protruding-region-planner"
    metadata = PlannerMetadata(model="deterministic-level-region-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": "Level the protruding outer side to the declared plane.",
            "steps": [
                {
                    "step_id": "level-side",
                    "operation": "level_region_to_reference",
                    "target_description": (
                        "The outermost planar face of the asymmetric side region."
                    ),
                    "target_selector": {
                        "kind": "face",
                        "geometry_type": "PLANE",
                        "rank_by": "max_x",
                    },
                    "parameters": {
                        "reference_plane": {
                            "normal_xyz": [1.0, 0.0, 0.0],
                            "offset_mm": 5.0,
                        }
                    },
                    "rationale": (
                        "The source face and declared reference plane determine the "
                        "cut direction and extent without a target edit."
                    ),
                }
            ],
            "constraints": [
                "Keep one valid connected solid.",
                "Preserve openings bounded by the selected planar region.",
            ],
            "success_criteria": [
                "The asymmetric protrusion is level with x=5 mm.",
            ],
        }


class LevelRecessedRegionPlanner:
    """Source-only face-to-face plan for levelling a recessed, perforated region."""

    name = "level-recessed-region-planner"
    metadata = PlannerMetadata(model="deterministic-level-recessed-region-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": "Extend the recessed perforated side to its reference face.",
            "steps": [
                {
                    "step_id": "level-recess",
                    "operation": "level_region_to_reference",
                    "target_description": "The planar floor of the side recess.",
                    "target_selector": {
                        "kind": "face",
                        "geometry_type": "PLANE",
                        "center_near_xyz_mm": [3.0, 0.0, 0.0],
                        "center_tolerance_mm": 0.1,
                        "rank_by": "nearest_center",
                    },
                    "parameters": {
                        "reference_face_selector": {
                            "kind": "face",
                            "geometry_type": "PLANE",
                            "center_near_xyz_mm": [5.0, 0.0, 0.0],
                            "center_tolerance_mm": 0.1,
                            "rank_by": "nearest_center",
                        }
                    },
                    "rationale": (
                        "The source recess floor and outer reference face define a "
                        "material addition while the floor wire preserves its bore."
                    ),
                }
            ],
            "constraints": ["Keep the through-bore open and one connected solid."],
            "success_criteria": ["The recess is level with the reference side."],
        }


class NonUnitLevelReferencePlanner(LevelProtrudingRegionPlanner):
    """Equivalent x=5 reference expressed with a non-unit source normal."""

    name = "non-unit-level-reference-planner"
    metadata = PlannerMetadata(model="deterministic-non-unit-level-planner")

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        payload["steps"][0]["parameters"]["reference_plane"] = {
            "normal_xyz": [2.0, 0.0, 0.0],
            "offset_mm": 10.0,
        }
        return payload


class NonparallelLevelReferencePlanner(LevelProtrudingRegionPlanner):
    """Deliberately incompatible plane relation used to prove rejection."""

    name = "nonparallel-level-reference-planner"
    metadata = PlannerMetadata(model="deterministic-nonparallel-level-planner")

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        payload["steps"][0]["parameters"]["reference_plane"] = {
            "normal_xyz": [0.0, 0.0, 1.0],
            "offset_mm": -5.0,
        }
        return payload


class MissingCurrentReferencePlanner(LevelProtrudingRegionPlanner):
    """Parallel plane with no current owner-face witness."""

    name = "missing-current-reference-planner"
    metadata = PlannerMetadata(model="deterministic-missing-reference-planner")

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        payload["steps"][0]["parameters"]["reference_plane"] = {
            "normal_xyz": [1.0, 0.0, 0.0],
            "offset_mm": 4.0,
        }
        return payload


class CrossSolidLevelReferencePlanner:
    """Select a level target and reference face on intentionally distinct solids."""

    name = "cross-solid-level-reference-planner"
    metadata = PlannerMetadata(model="deterministic-cross-solid-level-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": "Attempt to level a region against another solid.",
            "steps": [
                {
                    "step_id": "cross-solid-level",
                    "operation": "level_region_to_reference",
                    "target_description": "The first solid's outer protruding face.",
                    "target_selector": {
                        "kind": "face",
                        "geometry_type": "PLANE",
                        "center_near_xyz_mm": [9.0, 0.0, 0.0],
                        "center_tolerance_mm": 0.1,
                        "rank_by": "nearest_center",
                    },
                    "parameters": {
                        "reference_face_selector": {
                            "kind": "face",
                            "geometry_type": "PLANE",
                            "center_near_xyz_mm": [20.0, 0.0, 0.0],
                            "center_tolerance_mm": 0.1,
                            "rank_by": "nearest_center",
                        }
                    },
                    "rationale": "The test verifies same-owner enforcement.",
                }
            ],
            "constraints": ["Do not level material across separate solids."],
            "success_criteria": ["The invalid cross-solid relation is rejected."],
        }


class ReobserveThenLevelPlanner:
    """Force reobserve before levelling a whistle-like head underside relation."""

    name = "reobserve-then-level-planner"
    metadata = PlannerMetadata(model="deterministic-reobserve-level-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": "Chamfer, then level the lower head underside to the body.",
            "steps": [
                {
                    "step_id": "reobserve-chamfer",
                    "operation": "chamfer_edges",
                    "target_description": "One longest linear edge.",
                    "target_selector": {
                        "kind": "edge",
                        "geometry_type": "LINE",
                        "rank_by": "longest",
                    },
                    "parameters": {"distance_mm": 0.25},
                    "rationale": "This topology-changing step requires reobservation.",
                },
                {
                    "step_id": "level-after-reobserve",
                    "operation": "level_region_to_reference",
                    "target_description": "The lower planar underside of the head.",
                    "target_selector": {
                        "kind": "face",
                        "geometry_type": "PLANE",
                        "center_near_xyz_mm": [0.0, 0.0, -450.0],
                        "center_tolerance_mm": 0.1,
                        "rank_by": "nearest_center",
                    },
                    "parameters": {
                        "reference_face_selector": {
                            "kind": "face",
                            "geometry_type": "PLANE",
                            "center_near_xyz_mm": [0.0, 0.0, -445.0],
                            "center_tolerance_mm": 0.1,
                            "rank_by": "nearest_center",
                        }
                    },
                    "rationale": (
                        "The source z=-450 to z=-445 relation is revalidated after "
                        "the chamfer checkpoint."
                    ),
                },
            ],
            "constraints": ["Keep one connected solid."],
            "success_criteria": ["The second step levels the head underside."],
        }


class ImpossibleSemanticAllEdgeFilletPlanner(SemanticAllEdgeFilletPlanner):
    name = "impossible-semantic-all-edge-fillet-planner"

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        payload["contract"]["objective"] = "Round every source edge by 1000 mm."
        payload["contract"]["parameters"][0]["value"] = 1000.0
        payload["variants"][0]["plan"]["steps"][0]["parameters"]["radius_mm"] = 1000.0
        return payload


class ClarificationPlanner:
    name = "clarification-planner"
    metadata = PlannerMetadata(model="deterministic-clarification-planner")

    def propose(self, task, snapshot, feedback):
        raise ClarificationRequired(
            ("Should the lock be a hinged gate or a removable pin?",),
            unresolved_parameters=("mechanism_type", "load_direction"),
        )


class BranchingPlanner:
    name = "branching-planner"
    metadata = PlannerMetadata(model="deterministic-branching-planner")

    def propose(self, task, snapshot, feedback):
        valid_target = next(
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        )

        def plan(target, radius):
            return {
                "source_sha256": snapshot.source_sha256,
                "summary": f"Apply a {radius} mm policy radius.",
                "steps": [
                    {
                        "step_id": "fillet-1",
                        "operation": "fillet_edges",
                        "target_handles": [target],
                        "parameters": {"radius_mm": radius},
                        "parameter_provenance": {"radius_mm": "design_policy"},
                    }
                ],
                "invariants": ["Preserve the source bounding box."],
                "success_criteria": ["The selected edge has the chosen radius."],
            }

        return {
            "contract": {
                "objective": "Round the selected edge.",
                "hard_constraints": ["Modify one source edge only."],
                "invariants": ["Preserve the source bounding box."],
                "parameters": [
                    {
                        "name": "radius_mm",
                        "source": "design_policy",
                        "value": None,
                        "units": "mm",
                        "rationale": "The request delegates the radius choice.",
                    }
                ],
                "free_parameters": ["radius_mm"],
                "missing_decisions": [],
                "assumptions": [],
                "route": IntentRoute.BOUNDED_VARIANTS.value,
            },
            "variants": [
                {
                    "variant_id": "small-invalid",
                    "plan": plan("edge:missing", 0.5),
                    "assumptions": ["A small radius is preferred."],
                    "varied_parameters": {"radius_mm": 0.5},
                },
                {
                    "variant_id": "large-valid",
                    "plan": plan(valid_target, 1.0),
                    "assumptions": ["A larger radius is preferred."],
                    "varied_parameters": {"radius_mm": 1.0},
                },
            ],
        }


class ClarifyThenBranchPlanner(BranchingPlanner):
    name = "clarify-then-branch-planner"

    def __init__(self) -> None:
        self.calls = 0
        self.feedback_seen = []

    def propose(self, task, snapshot, feedback):
        self.calls += 1
        self.feedback_seen.append(feedback)
        if not feedback:
            raise ClarificationRequired(
                ("Which mechanically plausible radius policy should be used?",),
                unresolved_parameters=("radius_mm",),
            )
        return super().propose(task, snapshot, feedback)


class ClarificationAnswerPlanner(SnapshotPlanner):
    name = "clarification-answer-planner"

    def __init__(self, *, honor_answer: bool) -> None:
        super().__init__()
        self.honor_answer = honor_answer

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        if self.honor_answer:
            contract = task.metadata["clarification_contract"]
            payload["invariants"].append(contract["constraints"][0]["answer_text"])
        return payload


class ThreeRoundClarificationPlanner(SnapshotPlanner):
    name = "three-round-clarification-planner"

    def propose(self, task, snapshot, feedback):
        contract = task.metadata.get("clarification_contract")
        round_number = contract["round"] if isinstance(contract, dict) else 0
        if round_number < 3:
            raise ClarificationRequired(
                (f"Resolve design decision for round {round_number + 1}.",),
                unresolved_parameters=(f"decision_{round_number + 1}",),
            )
        payload = super().propose(task, snapshot, feedback)
        payload["invariants"].extend(
            constraint["answer_text"] for constraint in contract["constraints"]
        )
        return payload


class ClarifyThenCopyVariantsPlanner:
    name = "clarify-then-copy-variants-planner"
    metadata = PlannerMetadata(model="deterministic-copy-variant-planner")

    def propose(self, task, snapshot, feedback):
        if not feedback:
            raise ClarificationRequired(
                ("Should the request create one copy or two copies?",),
                unresolved_parameters=("copy_count",),
            )

        def plan(variant_id, translations, expected_count):
            target = next(
                feature.handle
                for feature in snapshot.features
                if feature.kind == "solid"
            )
            return {
                "source_sha256": snapshot.source_sha256,
                "summary": f"Execute {variant_id}.",
                "obligations": [
                    {
                        "obligation_id": "O1",
                        "requirement": "Create the assumed number of copies.",
                        "required_predicates": [
                            {
                                "predicate_id": "identity",
                                "predicate": "component_identity",
                                "parameters": {
                                    "action": "copy",
                                    "expected_count": expected_count,
                                },
                            }
                        ],
                    }
                ],
                "steps": [
                    {
                        "step_id": "copy-component",
                        "operation": "copy",
                        "target_handles": [target],
                        "parameters": {"translations_xyz_mm": translations},
                        "obligation_ids": ["O1"],
                    }
                ],
                "invariants": ["Keep the source component."],
                "success_criteria": ["The assumed copy count is present."],
            }

        return {
            "contract": {
                "objective": "Create a bounded number of translated copies.",
                "hard_constraints": ["Keep the source component."],
                "invariants": ["Preserve component identity."],
                "parameters": [],
                "free_parameters": [],
                "missing_decisions": ["copy_count"],
                "assumptions": [],
                "route": "concept_branches",
            },
            "variants": [
                {
                    "variant_id": "one-uncertified",
                    "plan": plan("one copy", [[20.0, 0.0, 0.0]], 2),
                    "assumptions": ["Assume one copy is enough."],
                },
                {
                    "variant_id": "two-certified",
                    "plan": plan(
                        "two copies",
                        [[20.0, 0.0, 0.0], [40.0, 0.0, 0.0]],
                        2,
                    ),
                    "assumptions": ["Assume two copies are required."],
                },
            ],
        }


class UnderBranchedPlanner(BranchingPlanner):
    name = "under-branched-planner"

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        payload["variants"] = payload["variants"][:1]
        return payload


class SingleValidBranchPlanner(BranchingPlanner):
    name = "single-valid-branch-planner"

    def propose(self, task, snapshot, feedback):
        payload = super().propose(task, snapshot, feedback)
        payload["variants"] = payload["variants"][1:]
        return payload


class RepairingBranchingPlanner(BranchingPlanner):
    name = "repairing-branching-planner"

    def __init__(self) -> None:
        self.calls = 0
        self.feedback_seen = []

    def propose(self, task, snapshot, feedback):
        self.calls += 1
        self.feedback_seen.append(feedback)
        payload = super().propose(task, snapshot, feedback)
        if not feedback:
            payload["variants"] = payload["variants"][:1]
        return payload


class RouteRepairPlanner(BranchingPlanner):
    name = "route-repair-planner"

    def __init__(self, *, stubborn: bool = False) -> None:
        self.calls = 0
        self.feedback_seen = []
        self.stubborn = stubborn

    def propose(self, task, snapshot, feedback):
        self.calls += 1
        self.feedback_seen.append(feedback)
        payload = super().propose(task, snapshot, feedback)
        payload["contract"]["missing_decisions"] = ["mechanism_type"]
        if self.stubborn or not feedback:
            payload["contract"]["route"] = IntentRoute.BOUNDED_VARIANTS.value
        else:
            payload["contract"]["route"] = IntentRoute.CONCEPT_BRANCHES.value
        return payload


class HarnessInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="neuralcad-harness-test-")
        self.root = Path(self.temp.name)
        self.step_path = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(self.step_path))
        self.task = EditTask(
            request_id="box-test",
            instruction="Round one edge by 1 mm.",
            step_path=self.step_path,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_observation_returns_deterministic_snapshot_and_artifacts(self) -> None:
        first = Harness().run(self.task, self.root / "run-1")
        second = Harness().run(self.task, self.root / "run-2")

        self.assertEqual(first.status, HarnessStatus.OBSERVED)
        self.assertIsNotNone(first.snapshot)
        assert first.snapshot is not None
        assert second.snapshot is not None
        self.assertTrue(first.snapshot.summary.valid)
        self.assertEqual(first.snapshot.summary.solids, 1)
        self.assertEqual(first.snapshot.summary.faces, 6)
        self.assertEqual(first.snapshot.summary.edges, 12)
        self.assertEqual(first.snapshot, second.snapshot)
        self.assertTrue((self.root / "run-1/task.json").is_file())
        self.assertTrue((self.root / "run-1/run.json").is_file())
        self.assertTrue((self.root / "run-1/snapshot.json").is_file())
        self.assertTrue((self.root / "run-1/result.json").is_file())
        with self.assertRaises(FileExistsError):
            Harness().run(self.task, self.root / "run-1")

    def test_valid_plan_crosses_the_public_seam(self) -> None:
        planner = SnapshotPlanner()
        result = Harness(planner=planner).run(self.task, self.root / "planned")

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        self.assertEqual(result.planner_name, "snapshot-planner")
        self.assertEqual(len(result.attempts), 1)
        self.assertTrue(result.attempts[0].passed)
        self.assertIsNotNone(result.plan)
        stored = json.loads((self.root / "planned/result.json").read_text())
        self.assertEqual(stored["status"], "plan_ready")

    def test_typed_fillet_executes_through_the_public_seam(self) -> None:
        result = Harness(planner=SnapshotPlanner(), execute=True).run(
            self.task,
            self.root / "executed-fillet",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertIsNotNone(result.execution)
        assert result.execution is not None
        self.assertTrue(result.execution.valid)
        self.assertEqual(result.execution.source_solids, 1)
        self.assertEqual(result.execution.output_solids, 1)
        self.assertLess(result.execution.volume_delta_mm3, 0.0)
        self.assertTrue(Path(result.execution.output_step_path).is_file())
        self.assertTrue(Path(result.execution.output_stl_path).is_file())
        self.assertTrue((self.root / "executed-fillet/execution.json").is_file())

    def test_candidate_review_retries_without_overwriting_first_execution(
        self,
    ) -> None:
        planner = CandidateRepairPlanner()
        reviewer = RejectFirstCandidateReviewer()

        result = Harness(
            planner=planner,
            reviewer=reviewer,
            max_attempts=2,
            execute=True,
        ).run(self.task, self.root / "review-repair")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertEqual(planner.calls, 2)
        self.assertEqual(len(reviewer.packets), 2)
        self.assertEqual(
            [review.decision for review in result.candidate_reviews],
            [ReviewDecision.RETRY, ReviewDecision.ACCEPT],
        )
        assert result.plan is not None
        self.assertEqual(
            result.plan.steps[0].parameters["radius_mm"],
            0.5,
        )
        first_feedback = planner.feedback_seen[1][0]
        self.assertEqual(first_feedback.code, "candidate_radius_too_large")
        self.assertEqual(len(first_feedback.source_view_paths), 7)
        self.assertEqual(len(first_feedback.candidate_view_paths), 7)
        self.assertTrue(
            all(Path(path).is_file() for path in first_feedback.source_view_paths)
        )
        self.assertTrue(
            all(Path(path).is_file() for path in first_feedback.candidate_view_paths)
        )
        self.assertTrue(
            (self.root / "review-repair/execution_attempt_01/candidate.step").is_file()
        )
        self.assertTrue(
            (self.root / "review-repair/execution_attempt_02/candidate.step").is_file()
        )
        self.assertTrue(
            (self.root / "review-repair/review_attempt_01/packet.json").is_file()
        )
        self.assertTrue(
            (self.root / "review-repair/review_attempt_02/review.json").is_file()
        )

    def test_visual_rejection_downgrades_without_erasing_candidate(self) -> None:
        result = Harness(
            planner=SnapshotPlanner(),
            reviewer=OpposingVariantReviewer(),
            max_attempts=1,
            execute=True,
        ).run(self.task, self.root / "visual-downgrade")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertEqual(result.candidate_disposition.value, "best_effort")
        self.assertIsNotNone(result.execution)
        self.assertEqual(result.candidate_reviews[0].decision, ReviewDecision.REJECT)

    def test_execution_failure_is_repair_feedback_when_review_loop_is_enabled(
        self,
    ) -> None:
        planner = ExecutionRepairPlanner()
        reviewer = AcceptCandidateReviewer()

        result = Harness(
            planner=planner,
            reviewer=reviewer,
            max_attempts=2,
            execute=True,
        ).run(self.task, self.root / "execution-repair")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertEqual(planner.calls, 2)
        self.assertEqual(len(reviewer.packets), 1)
        self.assertEqual(planner.feedback_seen[1][0].code, "execution_error")
        self.assertTrue(
            (self.root / "execution-repair/execution_attempt_01/failure.json").is_file()
        )
        self.assertTrue(
            (
                self.root / "execution-repair/execution_attempt_02/candidate.step"
            ).is_file()
        )

    def test_semantic_all_edge_recipe_compiles_and_executes_through_harness(
        self,
    ) -> None:
        task = EditTask(
            request_id="semantic-all-edge-box",
            instruction="Round every edge by 1 mm.",
            step_path=self.step_path,
        )

        result = Harness(
            planner=SemanticAllEdgeFilletPlanner(),
            execute=True,
        ).run(task, self.root / "semantic-all-edge")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertIsNotNone(result.plan)
        assert result.plan is not None
        self.assertEqual(len(result.plan.steps[0].target_handles), 12)
        self.assertEqual(
            result.plan.steps[0].parameters,
            {"radius_mm": 1.0, "execution_policy": "record_partial"},
        )
        self.assertTrue(
            (self.root / "semantic-all-edge/attempt_01_compilation.json").is_file()
        )
        compilation = json.loads(
            (self.root / "semantic-all-edge/attempt_01_compilation.json").read_text()
        )
        self.assertEqual(
            compilation["steps"][0]["discarded_recipe_parameters"],
            [],
        )
        assert result.execution is not None
        self.assertTrue(Path(result.execution.output_step_path).is_file())
        checks = {
            check.code: check
            for check in verify_execution_contract(result.plan, result.execution)
        }
        self.assertTrue(checks["fillet-all.constant_radius"].passed)
        self.assertTrue(checks["fillet-all.all_resolved_targets_applied"].passed)

        executed_step = result.execution.steps[0]
        incomplete_step = executed_step.model_copy(
            update={
                "applied_target_handles": executed_step.target_handles[:-1],
                "excluded_target_handles": (executed_step.target_handles[-1],),
                "complete": True,
                "applied_parameters": {
                    **executed_step.applied_parameters,
                    "applied_edge_count": len(executed_step.target_handles) - 1,
                    "excluded_edge_count": 1,
                },
            }
        )
        incomplete_execution = result.execution.model_copy(
            update={"steps": (incomplete_step,), "complete": True}
        )
        incomplete_checks = {
            check.code: check
            for check in verify_execution_contract(result.plan, incomplete_execution)
        }
        self.assertFalse(
            incomplete_checks["fillet-all.all_resolved_targets_applied"].passed
        )

    def test_infeasible_all_edge_recipe_returns_visible_partial_candidate(
        self,
    ) -> None:
        thin_step = self.root / "thin-box.step"
        cq.exporters.export(
            cq.Workplane("XY").box(10, 10, 1),
            str(thin_step),
        )
        task = EditTask(
            request_id="semantic-partial-box",
            instruction="Round every edge by 1 mm.",
            step_path=thin_step,
        )

        result = Harness(
            planner=SemanticAllEdgeFilletPlanner(),
            execute=True,
        ).run(task, self.root / "semantic-partial")

        self.assertEqual(result.status, HarnessStatus.PARTIAL)
        assert result.execution is not None
        self.assertFalse(result.execution.complete)
        step = result.execution.steps[0]
        self.assertFalse(step.complete)
        self.assertGreater(len(step.applied_target_handles), 0)
        self.assertGreater(len(step.excluded_target_handles), 0)
        self.assertEqual(
            len(step.applied_target_handles) + len(step.excluded_target_handles),
            12,
        )
        self.assertEqual(step.applied_parameters["radius_mm"], 1.0)
        self.assertEqual(step.applied_parameters["requested_radius_mm"], 1.0)
        self.assertEqual(step.applied_parameters["applied_radius_mm"], 1.0)
        # The published radius is the requested one.  Kernel probing may try
        # values below it, but only inside the bounded relative band: the rule
        # this guards was written after a requested 0.2 mm shipped as 0.05 mm,
        # a 75 % cut, so the assertion is on the band and not on "some radii".
        attempted_radii = [
            attempt.parameters["radius_mm"]
            for attempt in step.kernel_attempts
            if "radius_mm" in attempt.parameters
        ]
        self.assertIn(1.0, attempted_radii)
        deviations = [
            abs(1.0 - radius) / 1.0
            for radius in attempted_radii
            if isinstance(radius, float)
        ]
        self.assertEqual(len(deviations), len(attempted_radii))
        self.assertLessEqual(
            max(deviations), _EXACT_FILLET_RELATIVE_BAND * (1.0 + 1.0e-9)
        )
        self.assertTrue(
            result.execution.output_step_path.endswith("candidate.partial.step")
        )
        self.assertTrue(Path(result.execution.output_step_path).is_file())

    def test_exact_topology_fillet_records_fresh_complete_partition(self) -> None:
        result = Harness(
            planner=ExactTopologyFilletPlanner(all_edges=True),
            execute=True,
        ).run(self.task, self.root / "exact-topology-complete")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.plan is not None
        assert result.execution is not None
        step = result.execution.steps[0]
        self.assertTrue(step.complete)
        self.assertEqual(step.applied_target_handles, step.target_handles)
        self.assertEqual(step.induced_resolved_target_handles, ())
        self.assertEqual(step.excluded_target_handles, ())
        self.assertEqual(
            step.applied_parameters["remaining_eligible_edge_count"],
            0,
        )
        checkpoint = self.root / "exact-topology-complete/checkpoints/step_01.step"
        self.assertTrue(checkpoint.is_file())
        checks = {
            check.code: check
            for check in verify_execution_contract(result.plan, result.execution)
        }
        self.assertTrue(checks["topology-fillet.all_resolved_targets_applied"].passed)
        self.assertTrue(checks["topology-fillet.fresh_topology_postcondition"].passed)

        tampered_step = step.model_copy(
            update={"postcondition_observation_sha256": "0" * 64}
        )
        tampered_execution = result.execution.model_copy(
            update={"steps": (tampered_step,)}
        )
        tampered_checks = {
            check.code: check
            for check in verify_execution_contract(result.plan, tampered_execution)
        }
        self.assertFalse(
            tampered_checks["topology-fillet.fresh_topology_postcondition"].passed
        )

        inconsistent_step = step.model_copy(
            update={
                "induced_resolved_target_handles": (step.target_handles[-1],),
            }
        )
        inconsistent_execution = result.execution.model_copy(
            update={"steps": (inconsistent_step,)}
        )
        inconsistent_checks = {
            check.code: check
            for check in verify_execution_contract(result.plan, inconsistent_execution)
        }
        self.assertFalse(
            inconsistent_checks["topology-fillet.all_resolved_targets_applied"].passed
        )

    def test_exact_topology_fillet_rejects_remaining_eligible_edges(self) -> None:
        result = Harness(
            planner=ExactTopologyFilletPlanner(all_edges=False),
            execute=True,
        ).run(self.task, self.root / "exact-topology-incomplete")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "execution")
        self.assertIn("eligible exterior sharp", result.error or "")
        self.assertFalse(
            (self.root / "exact-topology-incomplete/candidate.step").exists()
        )

    def test_semantic_wheel_slot_recipe_excludes_wheel_and_executes(self) -> None:
        host = cq.Workplane("XY").box(30, 20, 10).cut(cq.Workplane("XY").box(8, 12, 20))
        wheel = cq.Workplane("XY").workplane(offset=-2).circle(3).extrude(4)
        host_shape = host.val()
        wheel_shape = wheel.val()
        assert isinstance(host_shape, cq.Shape)
        assert isinstance(wheel_shape, cq.Shape)
        assembly_step = self.root / "synthetic-wheel-slot.step"
        cq.exporters.export(
            cq.Compound.makeCompound([host_shape, wheel_shape]),
            str(assembly_step),
        )
        task = EditTask(
            request_id="semantic-wheel-slot",
            instruction="Add a 1 mm fillet to the scrolling-wheel slot edges.",
            step_path=assembly_step,
        )

        result = Harness(
            planner=SemanticWheelSlotFilletPlanner(),
            execute=True,
        ).run(task, self.root / "semantic-wheel-slot")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.plan is not None
        self.assertEqual(len(result.plan.steps[0].target_handles), 12)
        assert result.execution is not None
        self.assertEqual(result.execution.source_solids, 2)
        self.assertEqual(result.execution.output_solids, 2)
        self.assertTrue(result.execution.complete)
        compilation = json.loads(
            (self.root / "semantic-wheel-slot/attempt_01_compilation.json").read_text()
        )
        self.assertEqual(
            compilation["steps"][0]["compiler_rule"],
            "wheel-slot bbox neighborhood -> host-side slot boundary edges",
        )
        note = result.plan.steps[0].note
        assert note is not None
        self.assertIn("wheel-slot", note)
        self.assertEqual(
            compilation["steps"][0]["discarded_recipe_parameters"],
            [],
        )

    def test_level_region_to_reference_executes_source_only_through_harness(
        self,
    ) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        protrusion = cq.Solid.makeBox(4, 8, 6, cq.Vector(5, -4, -3))
        source = base.fuse(protrusion)
        level_step = self.root / "asymmetric-protrusion.step"
        cq.exporters.export(source, str(level_step))
        task = EditTask(
            request_id="level-protruding-region",
            instruction="Level the asymmetric side region with the reference side.",
            step_path=level_step,
        )

        result = Harness(
            planner=LevelProtrudingRegionPlanner(),
            execute=True,
        ).run(task, self.root / "level-protruding-region")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertTrue(result.execution.valid)
        self.assertEqual(result.execution.source_solids, 1)
        self.assertEqual(result.execution.output_solids, 1)
        self.assertAlmostEqual(result.execution.volume_delta_mm3, -192.0, places=4)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["action"], "cut")
        applied_reference_plane = applied["reference_plane"]
        assert isinstance(applied_reference_plane, dict)
        self.assertEqual(applied_reference_plane["offset_mm"], 5.0)
        self.assertTrue(applied["current_reference_face_verified"])
        self.assertTrue(applied["locality_bounded"])
        output = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(output, cq.Shape)
        self.assertLess(float(output.cut(base).Volume()), 1e-5)
        self.assertLess(float(base.cut(output).Volume()), 1e-5)
        assert result.plan is not None
        checks = {
            check.code: check
            for check in verify_execution_contract(result.plan, result.execution)
        }
        self.assertTrue(checks["level-side.current_reference_face"].passed)
        self.assertTrue(checks["level-side.locality_bounded"].passed)
        self.assertTrue(checks["level-side.reference_plane_created"].passed)

    def test_level_region_to_reference_fuses_to_face_and_preserves_bore(
        self,
    ) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        recess = cq.Solid.makeBox(2, 8, 6, cq.Vector(3, -4, -3))
        through_bore = cq.Solid.makeCylinder(
            1,
            12,
            cq.Vector(-6, 0, 0),
            cq.Vector(1, 0, 0),
        )
        source = base.cut(recess).cut(through_bore)
        expected = base.cut(through_bore)
        level_step = self.root / "recessed-perforated-side.step"
        cq.exporters.export(source, str(level_step))
        task = EditTask(
            request_id="level-recessed-region",
            instruction="Level the recessed perforated side with its reference face.",
            step_path=level_step,
        )

        result = Harness(
            planner=LevelRecessedRegionPlanner(),
            execute=True,
        ).run(task, self.root / "level-recessed-region")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertTrue(result.execution.valid)
        self.assertEqual(result.execution.output_solids, 1)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["action"], "fuse")
        self.assertEqual(applied["reference_source"], "source_face_relation")
        self.assertEqual(applied["opening_wire_count"], 1)
        output = cq.importers.importStep(result.execution.output_step_path).val()
        assert isinstance(output, cq.Shape)
        self.assertLess(float(output.cut(expected).Volume()), 1e-5)
        self.assertLess(float(expected.cut(output).Volume()), 1e-5)

    def test_level_region_normalizes_non_unit_plane_before_execution(self) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        protrusion = cq.Solid.makeBox(4, 8, 6, cq.Vector(5, -4, -3))
        level_step = self.root / "non-unit-level-reference.step"
        cq.exporters.export(base.fuse(protrusion), str(level_step))
        task = EditTask(
            request_id="non-unit-level-reference",
            instruction="Level the protruding side to the reference plane.",
            step_path=level_step,
        )

        result = Harness(
            planner=NonUnitLevelReferencePlanner(),
            execute=True,
        ).run(task, self.root / "non-unit-level-reference")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.plan is not None
        plane = result.plan.steps[0].parameters["reference_plane"]
        assert isinstance(plane, dict)
        self.assertEqual(plane["normal_xyz"], [1.0, 0.0, 0.0])
        self.assertEqual(plane["offset_mm"], 5.0)
        assert result.execution is not None
        self.assertEqual(
            result.execution.steps[0].applied_parameters["reference_plane"],
            plane,
        )

    def test_level_region_rejects_nonparallel_reference_plane(self) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        protrusion = cq.Solid.makeBox(4, 8, 6, cq.Vector(5, -4, -3))
        level_step = self.root / "nonparallel-level-reference.step"
        cq.exporters.export(base.fuse(protrusion), str(level_step))
        task = EditTask(
            request_id="nonparallel-level-reference",
            instruction="Level the protruding side to the reference plane.",
            step_path=level_step,
        )

        result = Harness(
            planner=NonparallelLevelReferencePlanner(),
            max_attempts=1,
            execute=True,
        ).run(task, self.root / "nonparallel-level-reference")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "execution")
        assert result.error is not None
        self.assertIn("not parallel", result.error)

    def test_level_region_requires_a_current_reference_face(self) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        protrusion = cq.Solid.makeBox(4, 8, 6, cq.Vector(5, -4, -3))
        level_step = self.root / "missing-current-reference.step"
        cq.exporters.export(base.fuse(protrusion), str(level_step))
        task = EditTask(
            request_id="missing-current-reference",
            instruction="Level the protruding side to the declared plane.",
            step_path=level_step,
        )

        result = Harness(
            planner=MissingCurrentReferencePlanner(),
            max_attempts=1,
            execute=True,
        ).run(task, self.root / "missing-current-reference")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "execution")
        assert result.error is not None
        self.assertIn("No coincident current reference face", result.error)

    def test_level_region_rejects_cross_solid_reference_face(self) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        protrusion = cq.Solid.makeBox(4, 8, 6, cq.Vector(5, -4, -3))
        other = cq.Solid.makeBox(10, 20, 10, cq.Vector(20, -10, -5))
        level_step = self.root / "cross-solid-level-reference.step"
        cq.exporters.export(
            cq.Compound.makeCompound([base.fuse(protrusion), other]),
            str(level_step),
        )
        task = EditTask(
            request_id="cross-solid-level-reference",
            instruction="Level the protrusion to the other solid's face.",
            step_path=level_step,
        )

        result = Harness(
            planner=CrossSolidLevelReferencePlanner(),
            max_attempts=1,
        ).run(task, self.root / "cross-solid-level-reference")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(
            result.attempts[0].issues[0].code,
            "cross_solid_reference_relation",
        )

    def test_level_region_reobserves_face_relation_after_prior_step(self) -> None:
        body = cq.Solid.makeBox(
            100,
            80,
            45,
            cq.Vector(-50, -40, -445),
        )
        head = cq.Solid.makeBox(40, 20, 5, cq.Vector(-20, -10, -450))
        level_step = self.root / "reobserve-level-reference.step"
        cq.exporters.export(body.fuse(head), str(level_step))
        task = EditTask(
            request_id="reobserve-level-reference",
            instruction="Chamfer, then level the head underside with the body underside.",
            step_path=level_step,
        )

        result = Harness(
            planner=ReobserveThenLevelPlanner(),
            execute=True,
        ).run(task, self.root / "reobserve-level-reference")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.plan is not None
        level = result.plan.steps[1]
        self.assertNotIn("reference_face_handle", level.parameters)
        self.assertEqual(
            level.parameters["reference_plane"],
            {"normal_xyz": [0.0, 0.0, 1.0], "offset_mm": -445.0},
        )
        relation = level.parameters["reference_relation"]
        assert isinstance(relation, dict)
        self.assertEqual(relation["kind"], "source_face_plane")
        self.assertEqual(
            level.parameter_provenance["reference_plane"].value,
            "geometry_derived",
        )
        assert result.execution is not None
        applied = result.execution.steps[1].applied_parameters
        self.assertTrue(applied["current_reference_face_verified"])
        current_reference_face_count = applied["current_reference_face_count"]
        assert isinstance(current_reference_face_count, int)
        self.assertGreater(current_reference_face_count, 0)
        self.assertTrue(applied["reference_region_anchored"])

    def test_level_region_rejects_added_material_collision(self) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        recess = cq.Solid.makeBox(2, 8, 6, cq.Vector(3, -4, -3))
        host = base.cut(recess)
        blocker = cq.Solid.makeBox(1, 4, 4, cq.Vector(3.5, -2, -2))
        level_step = self.root / "blocked-level-sweep.step"
        cq.exporters.export(
            cq.Compound.makeCompound([host, blocker]),
            str(level_step),
        )
        task = EditTask(
            request_id="blocked-level-sweep",
            instruction="Level the recess without colliding with another component.",
            step_path=level_step,
        )

        result = Harness(
            planner=LevelRecessedRegionPlanner(),
            max_attempts=1,
            execute=True,
        ).run(task, self.root / "blocked-level-sweep")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "execution")
        assert result.error is not None
        self.assertIn("intersects another assembly solid", result.error)

    def test_level_region_rejects_micro_collision_below_old_relative_bound(
        self,
    ) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        recess = cq.Solid.makeBox(2, 8, 6, cq.Vector(3, -4, -3))
        host = base.cut(recess)
        blocker = cq.Solid.makeBox(
            0.04,
            0.04,
            0.04,
            cq.Vector(4.0, 0.0, 0.0),
        )
        level_step = self.root / "micro-blocked-level-sweep.step"
        cq.exporters.export(
            cq.Compound.makeCompound([host, blocker]),
            str(level_step),
        )
        task = EditTask(
            request_id="micro-blocked-level-sweep",
            instruction="Level the recess without any component collision.",
            step_path=level_step,
        )

        result = Harness(
            planner=LevelRecessedRegionPlanner(),
            max_attempts=1,
            execute=True,
        ).run(task, self.root / "micro-blocked-level-sweep")

        self.assertAlmostEqual(float(blocker.Volume()), 0.000064, places=9)
        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "execution")
        assert result.error is not None
        self.assertIn("intersects another assembly solid", result.error)

    def test_terminal_partial_fillet_failure_preserves_every_kernel_attempt(
        self,
    ) -> None:
        task = EditTask(
            request_id="semantic-impossible-box",
            instruction="Round every edge by 1000 mm.",
            step_path=self.step_path,
        )

        result = Harness(
            planner=ImpossibleSemanticAllEdgeFilletPlanner(),
            execute=True,
        ).run(task, self.root / "semantic-impossible")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        failure = json.loads(
            (self.root / "semantic-impossible/execution_failure.json").read_text()
        )
        attempts = failure["kernel_attempts"]
        # One joint attempt per bounded-band rung, then one individual
        # feasibility probe per requested edge; the box has twelve.
        joint = [item for item in attempts if "phase" not in item["parameters"]]
        individual = [
            item
            for item in attempts
            if item["parameters"].get("phase") == "individual_feasibility"
        ]
        self.assertEqual(len(joint), len(_EXACT_FILLET_REPAIR_FACTORS))
        self.assertEqual(len(individual), 12)
        self.assertEqual(len(attempts), len(joint) + len(individual))
        self.assertNotIn("phase", attempts[0]["parameters"])
        self.assertEqual(
            attempts[len(joint)]["parameters"]["phase"],
            "individual_feasibility",
        )

    def test_preflight_feedback_repairs_an_unknown_handle(self) -> None:
        planner = SnapshotPlanner(fail_first=True)
        result = Harness(planner=planner, max_attempts=2).run(
            self.task, self.root / "repair"
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        self.assertEqual(planner.calls, 2)
        self.assertEqual(result.attempts[0].terminal_stage, "preflight")
        self.assertFalse(result.attempts[0].passed)
        self.assertEqual(planner.feedback_seen[1][0].code, "unknown_target")
        self.assertEqual(planner.feedback_seen[1][0].step_id, "fillet-1")
        self.assertIn("absent from the snapshot", planner.feedback_seen[1][0].message)
        self.assertTrue(result.attempts[1].passed)

    def test_typed_plan_payload_is_recorded_without_reclassification(self) -> None:
        planner = SnapshotPlanner(return_model=True)
        result = Harness(planner=planner).run(self.task, self.root / "typed-plan")

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        self.assertTrue((self.root / "typed-plan/attempt_01_raw.json").is_file())
        self.assertEqual(result.attempts[0].terminal_stage, "success")

    def test_malformed_json_enters_schema_failure(self) -> None:
        result = Harness(planner=MalformedJsonPlanner(), max_attempts=1).run(
            self.task, self.root / "malformed"
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "schema")
        self.assertEqual(result.attempts[0].issues[0].code, "schema_error")

    def test_camera_ablation_exposes_two_deterministic_seven_view_sets(self) -> None:
        canonical = canonical_camera_set()
        orbit = orbit_camera_set()

        self.assertEqual(len(canonical), 7)
        self.assertEqual(len(orbit), 7)
        self.assertEqual(canonical[0].name, "toprightiso")
        self.assertEqual(
            canonical[0].eye_offset_direction_xyz,
            (1.0, -1.0, 1.0),
        )
        self.assertEqual(orbit[0].name, "orbit_000")
        self.assertEqual(orbit[0].eye_offset_direction_xyz, (0.0, -0.65, 1.0))
        self.assertEqual(len({camera.name for camera in orbit}), 7)

    def test_grounded_view_packet_renders_a_single_body_step(self) -> None:
        packet = build_grounded_view_packet(
            self.task,
            canonical_camera_set(),
            self.root / "grounded-views",
            marker_mode="handles",
            marker_limit=4,
            width=256,
            height=256,
        )

        self.assertEqual(len(packet.views), 7)
        self.assertEqual(len(packet.candidates), 4)
        self.assertIn("solid", {candidate.kind for candidate in packet.candidates})
        self.assertIn("edge", {candidate.kind for candidate in packet.candidates})
        self.assertTrue(all(Path(view.plain_path).is_file() for view in packet.views))
        self.assertTrue(
            all(
                view.grounded_path is not None and Path(view.grounded_path).is_file()
                for view in packet.views
            )
        )
        self.assertTrue(
            all(
                marker.handle in {candidate.handle for candidate in packet.candidates}
                for view in packet.views
                for marker in view.projected_markers
            )
        )

    def test_typed_pin_uses_two_bores_and_remains_a_separate_solid(self) -> None:
        step_path = self.root / "synthetic-pin-bearing.step"
        rings = [
            cq.Workplane("XZ", origin=(0, -8, 0)).circle(10).circle(3).extrude(4).val(),
            cq.Workplane("XZ", origin=(0, 4, 0)).circle(10).circle(3).extrude(4).val(),
            cq.Workplane("XZ", origin=(30, -2, 0)).circle(8).circle(3).extrude(4).val(),
        ]
        ring_shapes = [ring for ring in rings if isinstance(ring, cq.Shape)]
        cq.exporters.export(cq.Compound.makeCompound(ring_shapes), str(step_path))
        task = EditTask(
            request_id="synthetic-pin-bearing",
            instruction="Add a pin through the paired bearing bores.",
            step_path=step_path,
        )

        result = Harness(planner=CoaxialPinPlanner(), execute=True).run(
            task,
            self.root / "executed-pin",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertIsNotNone(result.execution)
        assert result.execution is not None
        self.assertEqual(result.execution.source_solids, 3)
        self.assertEqual(result.execution.output_solids, 4)
        step = result.execution.steps[0]
        self.assertEqual(step.applied_parameters["pin_radius_mm"], 2.9)
        self.assertEqual(step.applied_parameters["length_mm"], 18.0)
        self.assertEqual(step.applied_parameters["overlap_volume_mm3"], 0.0)

    def test_typed_pattern_cuts_each_target_solid(self) -> None:
        step_path = self.root / "two-plates.step"
        plates = [
            cq.Workplane("XY", origin=(0, offset, 0)).box(20, 2, 20).val()
            for offset in (-5, 5)
        ]
        shapes = [plate for plate in plates if isinstance(plate, cq.Shape)]
        cq.exporters.export(cq.Compound.makeCompound(shapes), str(step_path))
        task = EditTask(
            request_id="two-plate-pattern",
            instruction="Add a pattern of cylindrical holes to both plates.",
            step_path=step_path,
        )

        result = Harness(planner=HolePatternPlanner(), execute=True).run(
            task,
            self.root / "executed-pattern",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.source_solids, 2)
        self.assertEqual(result.execution.output_solids, 2)
        self.assertLess(result.execution.volume_delta_mm3, 0.0)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["holes_per_target"], 4)
        centers = applied["centers_xyz_mm"]
        assert isinstance(centers, dict)
        self.assertEqual(len(centers), 2)

    def test_typed_box_add_joins_to_one_source_solid(self) -> None:
        result = Harness(planner=BoxAddPlanner(), execute=True).run(
            self.task,
            self.root / "executed-box-add",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.source_solids, 1)
        self.assertEqual(result.execution.output_solids, 1)
        self.assertGreater(result.execution.volume_delta_mm3, 0.0)

    def test_typed_face_cover_is_separate_and_non_overlapping(self) -> None:
        result = Harness(planner=FaceCoverPlanner(), execute=True).run(
            self.task,
            self.root / "executed-face-cover",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.source_solids, 1)
        self.assertEqual(result.execution.output_solids, 2)
        covers = result.execution.steps[0].applied_parameters["covers"]
        assert isinstance(covers, list)
        cover = covers[0]
        assert isinstance(cover, dict)
        self.assertEqual(cover["overlap_volume_mm3"], 0.0)

    def test_failed_typed_fillet_preserves_each_kernel_attempt(self) -> None:
        result = Harness(
            planner=ImpossibleAllEdgeFilletPlanner(),
            max_attempts=1,
            execute=True,
        ).run(self.task, self.root / "failed-fillet-evidence")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "execution")
        failure = json.loads(
            (self.root / "failed-fillet-evidence/execution_failure.json").read_text()
        )
        self.assertEqual(len(failure["kernel_attempts"]), 5)
        self.assertEqual(
            failure["kernel_attempts"][0]["parameters"]["radius_mm"],
            1000.0,
        )
        self.assertTrue(
            all(not attempt["passed"] for attempt in failure["kernel_attempts"])
        )

    def test_planner_can_request_clarification_without_execution(self) -> None:
        result = Harness(
            planner=ClarificationPlanner(),
            execute=True,
            interaction_policy=InteractionPolicy(enabled=True),
        ).run(
            self.task,
            self.root / "clarification",
        )

        self.assertEqual(result.status, HarnessStatus.CLARIFICATION_REQUIRED)
        self.assertEqual(result.failure_stage, "grounding")
        self.assertEqual(result.attempts[0].terminal_stage, "grounding")
        self.assertEqual(
            result.unresolved_parameters,
            ("mechanism_type", "load_direction"),
        )
        ticket = result.interaction_ticket
        self.assertIsNotNone(ticket)
        assert ticket is not None
        self.assertEqual(ticket.reason, "design_choice")
        self.assertEqual(ticket.round, 1)
        self.assertEqual(
            ticket.questions[0].prompt,
            "Should the lock be a hinged gate or a removable pin?",
        )
        stored = json.loads((self.root / "clarification/result.json").read_text())
        self.assertEqual(stored["status"], "clarification_required")

    def test_interaction_off_turns_design_question_into_autonomous_variants(
        self,
    ) -> None:
        planner = ClarifyThenBranchPlanner()
        result = Harness(planner=planner, max_attempts=2).run(
            self.task,
            self.root / "autonomous-design",
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(result.interaction_state, "autonomous")
        self.assertEqual(planner.calls, 2)
        self.assertEqual(
            planner.feedback_seen[1][0].code,
            "autonomous_completion_required",
        )
        self.assertEqual(len(result.plan_variants), 2)
        self.assertEqual(result.selected_variant_id, "large-valid")
        self.assertEqual(
            result.interaction_assumptions,
            ("A larger radius is preferred.",),
        )

    def test_design_answer_is_an_immutable_plan_constraint(self) -> None:
        policy = InteractionPolicy(enabled=True)
        first = Harness(
            planner=ClarificationPlanner(),
            interaction_policy=policy,
        ).run(self.task, self.root / "design-ticket")
        ticket = first.interaction_ticket
        assert ticket is not None
        answer = "Use a hinged gate that opens away from the load."
        resumed_task = self.task.model_copy(
            update={
                "metadata": {
                    "interaction_resume": {
                        "ticket": ticket.model_dump(mode="json"),
                        "response": {
                            "ticket_id": ticket.ticket_id,
                            "resume_token": ticket.resume_token,
                            "disposition": "answered",
                            "answers": [
                                {
                                    "question_id": "Q01",
                                    "answer_text": answer,
                                }
                            ],
                        },
                    }
                }
            }
        )

        ignored = Harness(
            planner=ClarificationAnswerPlanner(honor_answer=False),
            max_attempts=1,
            interaction_policy=policy,
        ).run(resumed_task, self.root / "design-answer-ignored")
        honored = Harness(
            planner=ClarificationAnswerPlanner(honor_answer=True),
            max_attempts=1,
            interaction_policy=policy,
        ).run(resumed_task, self.root / "design-answer-honored")

        self.assertEqual(ignored.status, HarnessStatus.FAILED)
        self.assertEqual(ignored.failure_stage, "preflight")
        self.assertEqual(
            ignored.attempts[0].issues[0].code,
            "requester_constraint_missing",
        )
        self.assertEqual(honored.status, HarnessStatus.PLAN_READY, honored.error)
        self.assertEqual(honored.interaction_state, "resumed")
        assert honored.clarification_contract is not None
        self.assertEqual(honored.clarification_contract.reason, "design_choice")
        assert honored.plan is not None
        self.assertIn(answer, honored.plan.invariants)

    def test_three_interaction_rounds_preserve_all_prior_answers(self) -> None:
        policy = InteractionPolicy(enabled=True)
        planner = ThreeRoundClarificationPlanner()
        task = self.task
        question_ids = []
        for round_number in range(1, 4):
            result = Harness(
                planner=planner,
                interaction_policy=policy,
            ).run(task, self.root / f"interaction-round-{round_number}")
            self.assertEqual(result.status, HarnessStatus.CLARIFICATION_REQUIRED)
            ticket = result.interaction_ticket
            assert ticket is not None
            self.assertEqual(ticket.round, round_number)
            question = ticket.questions[0]
            question_ids.append(question.question_id)
            task = self.task.model_copy(
                update={
                    "metadata": {
                        "interaction_resume": {
                            "ticket": ticket.model_dump(mode="json"),
                            "response": {
                                "ticket_id": ticket.ticket_id,
                                "resume_token": ticket.resume_token,
                                "disposition": "answered",
                                "answers": [
                                    {
                                        "question_id": question.question_id,
                                        "answer_text": f"Requester answer {round_number}.",
                                    }
                                ],
                            },
                        }
                    }
                }
            )

        final = Harness(
            planner=planner,
            interaction_policy=policy,
        ).run(task, self.root / "interaction-round-final")

        self.assertEqual(question_ids, ["Q01", "Q04", "Q07"])
        self.assertEqual(final.status, HarnessStatus.PLAN_READY, final.error)
        assert final.clarification_contract is not None
        self.assertEqual(final.clarification_contract.round, 3)
        self.assertEqual(
            tuple(
                constraint.answer_text
                for constraint in final.clarification_contract.constraints
            ),
            (
                "Requester answer 1.",
                "Requester answer 2.",
                "Requester answer 3.",
            ),
        )

    def test_autonomous_variants_execute_and_semantic_certification_selects(
        self,
    ) -> None:
        result = Harness(
            planner=ClarifyThenCopyVariantsPlanner(),
            max_attempts=2,
            execute=True,
            reviewer=OpposingVariantReviewer(),
        ).run(self.task, self.root / "executed-autonomous-variants")

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        self.assertEqual(result.interaction_state, "autonomous")
        self.assertEqual(result.selected_variant_id, "two-certified")
        self.assertEqual(result.candidate_disposition, "certified")
        self.assertEqual(len(result.variant_trials), 2)
        by_id = {trial.variant_id: trial for trial in result.variant_trials}
        self.assertTrue(by_id["one-uncertified"].deterministic_geometry_passed)
        self.assertFalse(by_id["one-uncertified"].semantic_postconditions_passed)
        self.assertTrue(by_id["one-uncertified"].visual_review_passed)
        self.assertTrue(by_id["two-certified"].semantic_postconditions_passed)
        self.assertFalse(by_id["two-certified"].visual_review_passed)
        self.assertTrue(by_id["two-certified"].selected)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 3)

    def test_intent_router_selects_the_source_valid_bounded_variant(self) -> None:
        result = Harness(planner=BranchingPlanner()).run(
            self.task,
            self.root / "bounded-variants",
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        self.assertIsNotNone(result.edit_contract)
        assert result.edit_contract is not None
        self.assertEqual(result.edit_contract.route, IntentRoute.BOUNDED_VARIANTS)
        self.assertEqual(result.selected_variant_id, "large-valid")
        self.assertEqual(len(result.plan_variants), 2)
        self.assertFalse(result.variant_assessments[0].preflight_passed)
        self.assertTrue(result.variant_assessments[1].preflight_passed)
        assert result.plan is not None
        self.assertEqual(
            result.plan.steps[0].parameters["radius_mm"],
            1.0,
        )
        self.assertTrue(
            (self.root / "bounded-variants/attempt_01_proposal.json").is_file()
        )
        self.assertTrue(
            (
                self.root / "bounded-variants/attempt_01_variant_assessments.json"
            ).is_file()
        )

    def test_intent_router_rejects_an_under_branched_contract(self) -> None:
        result = Harness(planner=UnderBranchedPlanner(), max_attempts=1).run(
            self.task,
            self.root / "under-branched",
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "schema")
        self.assertEqual(
            result.attempts[0].issues[0].code,
            "variant_count_mismatch",
        )
        self.assertIn("requires 2-3 variants", result.attempts[0].issues[0].message)

    def test_intent_router_repairs_an_under_branched_contract(self) -> None:
        planner = RepairingBranchingPlanner()
        result = Harness(planner=planner, max_attempts=2).run(
            self.task,
            self.root / "repaired-branch",
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        self.assertEqual(planner.calls, 2)
        self.assertEqual(result.attempts[0].terminal_stage, "schema")
        self.assertEqual(result.attempts[1].terminal_stage, "success")
        self.assertEqual(
            planner.feedback_seen[1][0].code,
            "variant_count_mismatch",
        )
        self.assertEqual(result.selected_variant_id, "large-valid")

    def test_normalizer_waives_one_recorded_branch_obligation(self) -> None:
        result = Harness(
            planner=SingleValidBranchPlanner(),
            max_attempts=1,
            normalize_plans=True,
        ).run(
            self.task,
            self.root / "normalized-single-branch",
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(result.selected_variant_id, "large-valid")
        self.assertEqual(len(result.plan_variants), 1)
        self.assertEqual(
            [item.rule for item in result.plan_normalizations],
            ["variant_count_from_route"],
        )
        normalization = json.loads(
            (
                self.root / "normalized-single-branch/attempt_01_normalization.json"
            ).read_text()
        )
        self.assertEqual(
            normalization["normalizations"][0]["rule"],
            "variant_count_from_route",
        )

    def test_route_precedence_is_normalized_without_a_repair_turn(
        self,
    ) -> None:
        planner = RouteRepairPlanner()
        result = Harness(
            planner=planner,
            max_attempts=3,
            normalize_plans=True,
        ).run(
            self.task,
            self.root / "route-repair",
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        self.assertEqual(planner.calls, 1)
        self.assertEqual(planner.feedback_seen, [()])
        assert result.edit_contract is not None
        self.assertEqual(result.edit_contract.route, IntentRoute.CONCEPT_BRANCHES)
        self.assertEqual(
            [item.rule for item in result.plan_normalizations],
            ["route_from_fields"],
        )
        first_raw = json.loads(
            (self.root / "route-repair/attempt_01_raw.json").read_text()
        )
        self.assertEqual(first_raw["contract"]["route"], "bounded_variants")
        normalized = json.loads(
            (self.root / "route-repair/attempt_01_normalization.json").read_text()
        )
        self.assertEqual(normalized["payload"]["contract"]["route"], "concept_branches")
        self.assertEqual(
            normalized["normalizations"][0]["rule"],
            "route_from_fields",
        )

    def test_route_normalization_does_not_consume_the_structured_repair_turn(
        self,
    ) -> None:
        planner = RouteRepairPlanner(stubborn=True)
        result = Harness(
            planner=planner,
            max_attempts=1,
            normalize_plans=True,
        ).run(
            self.task,
            self.root / "route-repair-cap",
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        self.assertEqual(planner.calls, 1)
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(result.attempts[0].terminal_stage, "success")


if __name__ == "__main__":
    unittest.main()
