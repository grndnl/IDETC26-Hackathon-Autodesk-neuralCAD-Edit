"""Public-harness controls for request-relative constructed features."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from src.harnesses.neuralcad import (
    CandidateTargetGroup,
    EditTask,
    Harness,
    HarnessStatus,
    Operation,
    PlannerMetadata,
    verify_execution_contract,
)
from src.harnesses.neuralcad.certification import build_candidate_review_packet
from src.harnesses.neuralcad.observer import inspect_step


class FeaturePlanner:
    name = "feature-contract-control-planner"
    metadata = PlannerMetadata(model="deterministic-feature-contract-control")

    def __init__(self, contract: dict[str, Any], rank_by: str) -> None:
        self.contract = contract
        self.rank_by = rank_by

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": task.instruction,
            "steps": [
                {
                    "step_id": "construct-feature",
                    "operation": "construct_feature",
                    "target_description": "The visible host face named by the request.",
                    "target_selector": {
                        "kind": "face",
                        "scope": "single",
                        "geometry_type": "PLANE",
                        "rank_by": self.rank_by,
                    },
                    "parameters": {"feature_contract": self.contract},
                    "rationale": "Ground construction in a human-relative frame.",
                }
            ],
            "constraints": ["Preserve unrelated assembly owners."],
            "success_criteria": ["The semantic feature predicate passes."],
            "assumptions": [],
            "uncertainties": [],
        }


class PluralHostFeaturePlanner:
    name = "plural-host-feature-planner"
    metadata = PlannerMetadata(model="deterministic-plural-host-feature")

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("No planner repair expected")
        return {
            "task_summary": "Cut one matching opening through each selected host.",
            "steps": [
                {
                    "step_id": "open-both-hosts",
                    "operation": "construct_feature",
                    "target_description": "Both matching broad platform faces.",
                    "target_selector": {
                        "kind": "face",
                        "scope": "multiple",
                        "count": 2,
                        "candidate_group_ids": ["TG01", "TG02"],
                    },
                    "parameters": {
                        "feature_contract": {
                            "feature_kind": "opening",
                            "profile": {"kind": "circle", "radius_mm": 2.0},
                            "placement": {
                                "reference_view": "front",
                                "horizontal": "center",
                                "vertical": "center",
                                "margin_policy": "none",
                            },
                            "extent": {
                                "policy": "through_host",
                                "affected_owner_scope": "host",
                            },
                        }
                    },
                    "rationale": "Apply the identical opening contract per host.",
                }
            ],
            "constraints": ["Preserve both hosts outside the openings."],
            "success_criteria": ["Each selected host receives one opening."],
        }


def _opening_contract(
    *,
    reference_view: str = "back",
    extent: str = "through_host",
    owner_scope: str = "host",
) -> dict[str, Any]:
    return {
        "feature_kind": "opening",
        "profile": {
            "kind": "rounded_rectangle",
            "width_mm": 60.0,
            "height_mm": 20.0,
            "corner_radius_mm": 3.0,
        },
        "placement": {
            "reference_view": reference_view,
            "horizontal": "center",
            "vertical": "lower",
            "margin_policy": "equal_side_and_vertical",
        },
        "extent": {
            "policy": extent,
            "affected_owner_scope": owner_scope,
        },
    }


class FeatureConstructionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-feature-")
        self.root = Path(self.temporary.name)
        self.source = self.root / "source.step"
        cq.exporters.export(cq.Workplane("XY").box(100, 80, 20), str(self.source))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def run_contract(
        self,
        label: str,
        contract: dict[str, Any],
        rank_by: str,
        *,
        source: Path | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        task = EditTask(
            request_id=label,
            instruction="Add the requested new geometric feature.",
            step_path=source or self.source,
            metadata=metadata or {},
        )
        return Harness(
            planner=FeaturePlanner(contract, rank_by),
            execute=True,
        ).run(task, self.root / label)

    def test_lower_back_opening_is_grounded_and_cut_through_host(self) -> None:
        result = self.run_contract(
            "lower-back-opening",
            _opening_contract(),
            "min_z",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        assert result.plan is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["reference_view"], "back")
        self.assertEqual(applied["affected_owner_count"], 1)
        self.assertEqual(applied["affected_owner_scope"], "host")
        self.assertTrue(applied["profile_footprint_inside_host"])
        self.assertTrue(applied["semantic_postcondition_passed"])
        self.assertEqual(applied["post_edit_tool_residual_volume_mm3"], 0.0)
        self.assertLess(result.execution.volume_delta_mm3, 0.0)
        checks = verify_execution_contract(result.plan, result.execution)
        self.assertTrue(all(check.passed for check in checks), checks)

    def test_wrong_view_host_is_rejected_before_boolean_execution(self) -> None:
        result = self.run_contract(
            "wrong-view-host",
            _opening_contract(),
            "max_z",
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertIn("not outward-facing", result.error or "")
        self.assertIsNone(result.execution)

    def test_host_normal_policy_rebinds_only_the_selected_host_frame(self) -> None:
        contract = _opening_contract(reference_view="bottom")
        contract["placement"]["frame_policy"] = "host_normal"

        result = self.run_contract(
            "host-normal-frame-rebind",
            contract,
            "min_z",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["declared_reference_view"], "bottom")
        self.assertEqual(applied["resolved_reference_view"], "back")
        self.assertTrue(applied["host_frame_rebound"])
        self.assertAlmostEqual(
            float(applied["host_reference_view_alignment_cosine"]),
            1.0,
        )
        self.assertTrue(applied["profile_footprint_inside_host"])
        assert result.plan is not None
        checks = verify_execution_contract(result.plan, result.execution)
        frame_check = next(
            check for check in checks if check.code.endswith("authorized_frame_rebind")
        )
        self.assertTrue(frame_check.passed)

    def test_task_policy_injects_host_normal_frame_without_planner_dialect(
        self,
    ) -> None:
        result = self.run_contract(
            "host-normal-task-policy",
            _opening_contract(reference_view="bottom"),
            "min_z",
            metadata={"allow_host_frame_rebind": True},
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.plan is not None
        placement = result.plan.steps[0].parameters["feature_contract"]["placement"]
        self.assertEqual(placement["frame_policy"], "host_normal")
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["declared_reference_view"], "bottom")
        self.assertEqual(applied["resolved_reference_view"], "back")

    def test_invalid_feature_contract_is_rejected_before_execution(self) -> None:
        invalid = _opening_contract()
        invalid["profile"] = {
            "kind": "descriptive_cutout",
            "width_mm": 60.0,
            "height_mm": 20.0,
        }

        result = self.run_contract(
            "invalid-feature-contract",
            invalid,
            "min_z",
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertIsNone(result.execution)
        self.assertIn("published feature contract exactly", result.error or "")
        self.assertTrue(
            any(
                issue.code == "invalid_feature_contract"
                for attempt in result.attempts
                for issue in attempt.issues
            )
        )

    def test_centered_feature_canonicalizes_inapplicable_equal_margin(self) -> None:
        contract = _opening_contract()
        contract["placement"] = {
            "reference_view": "back",
            "horizontal": "center",
            "vertical": "center",
            "margin_policy": "equal_side_and_vertical",
        }

        result = self.run_contract(
            "centered-feature-margin",
            contract,
            "min_z",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.plan is not None
        canonical = result.plan.steps[0].parameters["feature_contract"]
        self.assertEqual(canonical["placement"]["horizontal"], "center")
        self.assertEqual(canonical["placement"]["vertical"], "center")
        self.assertEqual(canonical["placement"]["margin_policy"], "none")

    def test_review_uses_matched_request_relative_cameras(self) -> None:
        result = self.run_contract(
            "review-lower-back-opening",
            _opening_contract(),
            "min_z",
        )
        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.snapshot is not None
        assert result.plan is not None
        assert result.execution is not None
        task = EditTask(
            request_id="review-lower-back-opening",
            instruction="Add the requested new geometric feature.",
            step_path=self.source,
        )
        packet = build_candidate_review_packet(
            task,
            result.snapshot,
            result.plan,
            result.execution,
            self.root / "review-lower-back-opening-evidence",
        )

        self.assertEqual(packet.camera_policy, "request_relative_feature::back")
        self.assertEqual(
            packet.source_views.views[0].camera.spec.name,
            "request_back",
        )
        self.assertEqual(
            [view.camera.spec for view in packet.source_views.views],
            [view.camera.spec for view in packet.candidate_views.views],
        )

    def test_through_all_changes_every_intersecting_owner(self) -> None:
        source = self.root / "two-plates.step"
        first = cast(
            cq.Shape,
            cq.Workplane("XY").box(100, 80, 10).translate((0, 0, 0)).val(),
        )
        second = cast(
            cq.Shape,
            cq.Workplane("XY").box(100, 80, 10).translate((0, 0, 25)).val(),
        )
        cq.exporters.export(cq.Compound.makeCompound([first, second]), str(source))
        result = self.run_contract(
            "through-all-opening",
            _opening_contract(extent="through_all", owner_scope="intersecting"),
            "min_z",
            source=source,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["affected_owner_count"], 2)
        self.assertEqual(len(applied["affected_owner_handles"]), 2)
        self.assertEqual(result.execution.output_solids, 2)

    def test_attached_ring_uses_request_frame_and_preserves_opening(self) -> None:
        contract = {
            "feature_kind": "attached_ring",
            "profile": {
                "kind": "ring",
                "outer_radius_mm": 4.0,
                "inner_radius_mm": 2.0,
                "thickness_mm": 6.0,
            },
            "placement": {
                "reference_view": "right",
                "horizontal": "center",
                "vertical": "center",
                "margin_policy": "none",
                "attachment_axis": "view_horizontal",
                "embed_depth_mm": 0.5,
            },
        }
        result = self.run_contract("attached-ring", contract, "max_x")

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["lowered_operation"], "construct_and_attach")
        self.assertTrue(applied["ring_opening_preserved_by_embedding_bound"])
        self.assertTrue(applied["semantic_postcondition_passed"])
        self.assertEqual(result.execution.output_solids, 1)

    def test_common_profile_feature_kinds_share_one_contract(self) -> None:
        cases = {
            "boss": {"kind": "circle", "radius_mm": 5.0},
            "rib": {"kind": "rectangle", "width_mm": 30.0, "height_mm": 4.0},
            "slot": {"kind": "slot", "length_mm": 24.0, "width_mm": 6.0},
            "groove": {
                "kind": "rounded_rectangle",
                "width_mm": 30.0,
                "height_mm": 6.0,
                "corner_radius_mm": 2.0,
            },
            "flange": {
                "kind": "ring",
                "outer_radius_mm": 12.0,
                "inner_radius_mm": 8.0,
            },
        }
        for feature_kind, profile in cases.items():
            with self.subTest(feature_kind=feature_kind):
                contract = {
                    "feature_kind": feature_kind,
                    "profile": profile,
                    "placement": {
                        "reference_view": "front",
                        "horizontal": "center",
                        "vertical": "center",
                        "margin_policy": "none",
                    },
                    "extent": {
                        "policy": "blind",
                        "affected_owner_scope": "host",
                        "depth_mm": 2.0,
                    },
                }
                result = self.run_contract(
                    f"common-{feature_kind}",
                    contract,
                    "max_z",
                )
                self.assertEqual(
                    result.status,
                    HarnessStatus.EXECUTED,
                    result.error,
                )
                assert result.execution is not None
                applied = result.execution.steps[0].applied_parameters
                self.assertTrue(applied["semantic_postcondition_passed"])
                expected_positive = feature_kind in {"boss", "rib", "flange"}
                self.assertEqual(
                    result.execution.volume_delta_mm3 > 0.0,
                    expected_positive,
                )

    def test_plural_feature_step_lowers_to_transactional_host_local_steps(self) -> None:
        source = self.root / "two-platforms.step"
        first = cast(
            cq.Shape,
            cq.Workplane("XY").box(40, 30, 6).translate((0, -25, 0)).val(),
        )
        second = cast(
            cq.Shape,
            cq.Workplane("XY").box(40, 30, 6).translate((0, 25, 0)).val(),
        )
        cq.exporters.export(cq.Compound.makeCompound([first, second]), str(source))
        base_task = EditTask(
            request_id="plural-host-feature",
            instruction="Add one matching hole to each platform.",
            step_path=source,
        )
        snapshot = inspect_step(base_task)
        solids = [feature for feature in snapshot.features if feature.kind == "solid"]
        targets = []
        for solid in solids:
            targets.append(
                max(
                    (
                        feature
                        for feature in snapshot.features
                        if feature.kind == "face"
                        and feature.geometry_type == "PLANE"
                        and solid.handle in feature.owner_solid_handles
                        and feature.direction_xyz is not None
                        and feature.direction_xyz[2] > 0.99
                    ),
                    key=lambda feature: feature.center_xyz_mm[2],
                )
            )
        groups = [
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=snapshot.source_sha256,
                member_kind="face",
                member_handles=(target.handle,),
                marker_handles=(target.handle,),
                compatible_operations=(Operation.CONSTRUCT_FEATURE,),
                semantic_summary=f"Broad platform host {index}.",
            )
            for index, target in enumerate(targets, start=1)
        ]
        task = base_task.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [
                        group.model_dump(mode="json") for group in groups
                    ]
                }
            }
        )

        result = Harness(
            planner=PluralHostFeaturePlanner(),
            max_attempts=1,
            execute=True,
        ).run(task, self.root / "plural-host-feature")

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.plan is not None
        assert result.execution is not None
        self.assertEqual(len(result.plan.steps), 2)
        self.assertEqual(
            [step.step_id for step in result.plan.steps],
            ["open-both-hosts__host_01", "open-both-hosts__host_02"],
        )
        self.assertTrue(
            all(len(step.target_handles) == 1 for step in result.plan.steps)
        )
        self.assertEqual(len(result.execution.steps), 2)
        self.assertEqual(
            len(
                {
                    step.applied_parameters["selected_host_owner_handle"]
                    for step in result.execution.steps
                }
            ),
            2,
        )
        self.assertEqual(result.execution.source_solids, 2)
        self.assertEqual(result.execution.output_solids, 2)
        self.assertLess(result.execution.volume_delta_mm3, 0.0)


if __name__ == "__main__":
    unittest.main()
