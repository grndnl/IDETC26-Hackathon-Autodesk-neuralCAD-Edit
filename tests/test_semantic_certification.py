"""Public-harness controls for request-level semantic certification."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.harnesses.neuralcad import (
    CertificationStatus,
    EditTask,
    Harness,
    HarnessStatus,
    PlannerMetadata,
    PredicateOutcome,
)


class CertificationPlanner:
    name = "deterministic-certification-control"
    metadata = PlannerMetadata(model="deterministic-certification-control")

    def __init__(self, payload_kind: str, *, expected_copy_count: int = 1) -> None:
        self.payload_kind = payload_kind
        self.expected_copy_count = expected_copy_count
        self.include_predicate = True

    def propose(self, task, snapshot, feedback):
        if self.payload_kind == "opening":
            region = {
                "min_xyz_mm": [-21.0, -16.0, -6.0],
                "max_xyz_mm": [21.0, 16.0, 6.0],
            }
            return {
                "task_summary": task.instruction,
                "obligations": [
                    {
                        "obligation_id": "O1",
                        "requirement": "Create one lower-back rounded opening.",
                        "required_predicates": [
                            {
                                "predicate_id": "feature",
                                "predicate": "feature_exists_in_region",
                                "parameters": {
                                    "feature_kind": "opening",
                                    "region": region,
                                },
                            },
                            {
                                "predicate_id": "locality",
                                "predicate": "bounded_semantic_diff",
                                "parameters": {"region": region},
                            },
                        ],
                    }
                ],
                "steps": [
                    {
                        "step_id": "construct-opening",
                        "operation": "construct_feature",
                        "target_description": "The back exterior face.",
                        "target_selector": {
                            "kind": "face",
                            "scope": "single",
                            "geometry_type": "PLANE",
                            "rank_by": "min_z",
                        },
                        "parameters": {
                            "feature_contract": {
                                "feature_kind": "opening",
                                "profile": {
                                    "kind": "rounded_rectangle",
                                    "width_mm": 20.0,
                                    "height_mm": 10.0,
                                    "corner_radius_mm": 2.0,
                                },
                                "placement": {
                                    "reference_view": "back",
                                    "horizontal": "center",
                                    "vertical": "lower",
                                    "margin_policy": "equal_side_and_vertical",
                                },
                                "extent": {
                                    "policy": "through_host",
                                    "affected_owner_scope": "host",
                                },
                            }
                        },
                        "obligation_ids": ["O1"],
                        "rationale": "Use the typed request-relative feature contract.",
                    }
                ],
                "constraints": ["Preserve material outside the declared region."],
                "success_criteria": [
                    "The opening exists and collateral change is bounded."
                ],
            }
        if self.payload_kind == "level":
            return {
                "task_summary": task.instruction,
                "obligations": [
                    {
                        "obligation_id": "O1",
                        "requirement": "Level the recessed face to its source reference face.",
                        "required_predicates": [
                            {
                                "predicate_id": "relation",
                                "predicate": "reference_relation",
                                "parameters": {
                                    "relation": "reference_plane_reached",
                                    "require_source_relation": True,
                                },
                            }
                        ],
                    }
                ],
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
                        "obligation_ids": ["O1"],
                        "rationale": "Derive the plane from the same-owner source face.",
                    }
                ],
                "constraints": ["Preserve the bore and connected host."],
                "success_criteria": [
                    "The target footprint reaches the reference plane."
                ],
            }
        if self.payload_kind == "copy":
            predicates = (
                [
                    {
                        "predicate_id": "identity",
                        "predicate": "component_identity",
                        "parameters": {
                            "action": "copy",
                            "expected_count": self.expected_copy_count,
                        },
                    }
                ]
                if self.include_predicate
                else []
            )
            return {
                "task_summary": task.instruction,
                "obligations": [
                    {
                        "obligation_id": "O1",
                        "requirement": "Create one translated copy of the component.",
                        "required_predicates": predicates,
                    }
                ],
                "steps": [
                    {
                        "step_id": "copy-component",
                        "operation": "copy",
                        "target_description": "The only source component.",
                        "target_selector": {
                            "kind": "solid",
                            "scope": "single",
                            "rank_by": "largest_volume",
                        },
                        "parameters": {
                            "translations_xyz_mm": [[20.0, 0.0, 0.0]],
                        },
                        "obligation_ids": ["O1"],
                        "rationale": "A rigid translation must preserve component identity.",
                    }
                ],
                "constraints": ["Keep the source component."],
                "success_criteria": [
                    "Exactly one identical translated component exists."
                ],
            }
        if self.payload_kind == "attached_ring":
            return {
                "task_summary": task.instruction,
                "obligations": [
                    {
                        "obligation_id": "O1",
                        "requirement": "Attach one open ring to the host.",
                        "required_predicates": [
                            {
                                "predicate_id": "feature",
                                "predicate": "feature_exists_in_region",
                                "parameters": {"feature_kind": "attached_ring"},
                            }
                        ],
                    }
                ],
                "steps": [
                    {
                        "step_id": "attach-ring",
                        "operation": "construct_and_attach",
                        "target_description": "The right planar host face.",
                        "target_selector": {
                            "kind": "face",
                            "scope": "single",
                            "geometry_type": "PLANE",
                            "rank_by": "max_x",
                        },
                        "parameters": {
                            "feature": {
                                "kind": "ring",
                                "outer_diameter_mm": 8.0,
                                "inner_diameter_mm": 4.0,
                                "thickness_mm": 6.0,
                            },
                            "placement": {
                                "anchor": "face_center",
                                "axis": "global_y",
                                "contact": "embedded",
                                "embed_depth_mm": 0.5,
                                "offset_uv_mm": [0.0, 0.0],
                                "side": "outward",
                            },
                        },
                        "obligation_ids": ["O1"],
                        "rationale": "Use the existing typed attached-feature hand.",
                    }
                ],
                "constraints": ["Preserve the ring opening."],
                "success_criteria": ["The ring is connected and remains open."],
            }
        raise AssertionError(f"Unknown payload kind {self.payload_kind!r}")


class CertificationRepairPlanner(CertificationPlanner):
    def __init__(self, *, stubborn: bool = False) -> None:
        super().__init__("copy", expected_copy_count=2)
        self.stubborn = stubborn
        self.feedback_seen = []

    def propose(self, task, snapshot, feedback):
        self.feedback_seen.append(feedback)
        payload = super().propose(task, snapshot, feedback)
        payload["obligations"][0]["requirement"] = (
            "Create two translated copies of the component."
        )
        if feedback and not self.stubborn:
            payload["steps"][0]["parameters"]["translations_xyz_mm"] = [
                [20.0, 0.0, 0.0],
                [40.0, 0.0, 0.0],
            ]
        return payload


class SemanticCertificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-certification-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _run(self, label: str, source: Path, planner: CertificationPlanner):
        task = EditTask(
            request_id=label,
            instruction={
                "opening": "Create a rounded rectangular opening in the lower back.",
                "level": "Level the recessed face with its adjacent reference face.",
                "copy": "Create one translated copy of the component.",
                "attached_ring": "Attach one open ring to the host.",
            }[planner.payload_kind],
            step_path=source,
            metadata={"require_obligation_ledger": True},
        )
        return Harness(planner=planner, execute=True).run(task, self.root / label)

    def test_feature_existence_and_bounded_diff_certify_fresh_opening(self) -> None:
        source = self.root / "opening-source.step"
        cq.exporters.export(cq.Workplane("XY").box(40, 30, 10), str(source))

        result = self._run(
            "certified-opening",
            source,
            CertificationPlanner("opening"),
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        self.assertEqual(result.candidate_disposition, "certified")
        assert result.certification is not None
        self.assertEqual(result.certification.status, CertificationStatus.CERTIFIED)
        self.assertTrue(result.certification.request_complete)
        evidence = result.certification.obligations[0].predicate_evidence
        self.assertEqual(
            [item.predicate.value for item in evidence],
            ["feature_exists_in_region", "bounded_semantic_diff"],
        )
        self.assertTrue(all(item.outcome == PredicateOutcome.PASS for item in evidence))
        artifact = json.loads(
            (self.root / "certified-opening/certification.json").read_text()
        )
        self.assertTrue(artifact["request_complete"])
        self.assertEqual(
            artifact["candidate_sha256"],
            artifact["candidate_snapshot_sha256"],
        )

    def test_source_face_relation_is_reobserved_and_certified(self) -> None:
        base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
        recess = cq.Solid.makeBox(2, 8, 6, cq.Vector(3, -4, -3))
        bore = cq.Solid.makeCylinder(
            1,
            12,
            cq.Vector(-6, 0, 0),
            cq.Vector(1, 0, 0),
        )
        source = self.root / "level-source.step"
        cq.exporters.export(base.cut(recess).cut(bore), str(source))

        result = self._run(
            "certified-reference-relation",
            source,
            CertificationPlanner("level"),
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        self.assertEqual(result.candidate_disposition, "certified")
        assert result.certification is not None
        self.assertTrue(result.certification.request_complete)
        relation = result.certification.obligations[0].predicate_evidence[0]
        self.assertEqual(relation.outcome, PredicateOutcome.PASS)
        assert isinstance(relation.observed, dict)
        rows = relation.observed["relations"]
        assert isinstance(rows, list)
        self.assertGreater(rows[0]["coincident_candidate_face_count"], 0)

    def test_translated_component_identity_and_count_are_certified(self) -> None:
        source = self.root / "copy-source.step"
        cq.exporters.export(
            cq.Solid.makeBox(4, 6, 8, cq.Vector(-2, -3, -4)),
            str(source),
        )

        result = self._run(
            "certified-component-copy",
            source,
            CertificationPlanner("copy"),
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 2)
        assert result.certification is not None
        self.assertTrue(result.certification.request_complete)
        identity = result.certification.obligations[0].predicate_evidence[0]
        self.assertEqual(identity.outcome, PredicateOutcome.PASS)

    def test_existing_attached_feature_hand_can_supply_feature_evidence(self) -> None:
        source = self.root / "attached-ring-source.step"
        cq.exporters.export(cq.Workplane("XY").box(20, 20, 20), str(source))

        result = self._run(
            "certified-attached-ring",
            source,
            CertificationPlanner("attached_ring"),
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.certification is not None
        self.assertEqual(result.certification.status, CertificationStatus.CERTIFIED)
        evidence = result.certification.obligations[0].predicate_evidence[0]
        self.assertEqual(evidence.outcome, PredicateOutcome.PASS)

    def test_valid_geometry_remains_explicitly_uncertified_on_wrong_semantics(
        self,
    ) -> None:
        source = self.root / "wrong-count-source.step"
        cq.exporters.export(
            cq.Solid.makeBox(4, 6, 8, cq.Vector(-2, -3, -4)),
            str(source),
        )

        result = self._run(
            "uncertified-component-copy",
            source,
            CertificationPlanner("copy", expected_copy_count=2),
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        self.assertEqual(result.candidate_disposition, "best_effort")
        assert result.execution is not None
        self.assertTrue(result.execution.valid)
        assert result.certification is not None
        self.assertEqual(
            result.certification.status,
            CertificationStatus.UNCERTIFIED,
        )
        self.assertFalse(result.certification.request_complete)
        identity = result.certification.obligations[0].predicate_evidence[0]
        self.assertEqual(identity.outcome, PredicateOutcome.FAIL)
        self.assertIn(
            "predicate_failed",
            {issue.code for issue in result.certification.issues},
        )

    def test_missing_semantic_postcondition_never_inherits_execution_success(
        self,
    ) -> None:
        source = self.root / "missing-predicate-source.step"
        cq.exporters.export(
            cq.Solid.makeBox(4, 6, 8, cq.Vector(-2, -3, -4)),
            str(source),
        )
        planner = CertificationPlanner("copy")
        planner.include_predicate = False

        result = self._run(
            "uncertified-missing-predicate",
            source,
            planner,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        self.assertEqual(result.candidate_disposition, "best_effort")
        assert result.certification is not None
        self.assertFalse(result.certification.request_complete)
        self.assertIn(
            "missing_predicate_contract",
            {issue.code for issue in result.certification.issues},
        )

    def test_failed_predicate_drives_one_repair_and_preserves_both_candidates(
        self,
    ) -> None:
        source = self.root / "repair-source.step"
        cq.exporters.export(
            cq.Solid.makeBox(4, 6, 8, cq.Vector(-2, -3, -4)),
            str(source),
        )
        planner = CertificationRepairPlanner()
        task = EditTask(
            request_id="certification-repair",
            instruction="Create two translated copies of the component.",
            step_path=source,
            metadata={"require_obligation_ledger": True},
        )
        output = self.root / "certification-repair"

        result = Harness(
            planner=planner,
            execute=True,
            certification_repair=True,
            max_attempts=3,
        ).run(task, output)

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 3)
        assert result.certification is not None
        self.assertEqual(result.certification.status, CertificationStatus.CERTIFIED)
        self.assertEqual(len(result.certification_attempts), 2)
        first, second = result.certification_attempts
        self.assertEqual(
            first.certification.status,
            CertificationStatus.UNCERTIFIED,
        )
        self.assertTrue(first.repair_requested)
        self.assertEqual(second.certification.status, CertificationStatus.CERTIFIED)
        self.assertFalse(second.repair_requested)
        self.assertNotEqual(first.candidate_sha256, second.candidate_sha256)
        self.assertTrue(Path(first.candidate_step_path).is_file())
        self.assertTrue(Path(second.candidate_step_path).is_file())
        self.assertEqual(len(planner.feedback_seen), 2)
        repair_issue = planner.feedback_seen[1][0]
        self.assertEqual(repair_issue.code, "certification_predicate_fail")
        assert isinstance(repair_issue.details, dict)
        self.assertEqual(repair_issue.details["expected"]["expected_count"], 2)
        self.assertEqual(repair_issue.details["observed"]["observed_count_delta"], 1)
        self.assertTrue((output / "certification_attempt_01.json").is_file())
        self.assertTrue((output / "certification_repair_attempt_01.json").is_file())
        self.assertTrue((output / "certification_attempt_02.json").is_file())
        self.assertTrue((output / "execution_attempt_01/candidate.step").is_file())
        self.assertTrue((output / "execution_attempt_02/candidate.step").is_file())

    def test_stubborn_plan_gets_exactly_one_certification_repair_turn(self) -> None:
        source = self.root / "bounded-repair-source.step"
        cq.exporters.export(
            cq.Solid.makeBox(4, 6, 8, cq.Vector(-2, -3, -4)),
            str(source),
        )
        planner = CertificationRepairPlanner(stubborn=True)
        task = EditTask(
            request_id="bounded-certification-repair",
            instruction="Create two translated copies of the component.",
            step_path=source,
            metadata={"require_obligation_ledger": True},
        )
        output = self.root / "bounded-certification-repair"

        result = Harness(
            planner=planner,
            execute=True,
            certification_repair=True,
            max_attempts=3,
        ).run(task, output)

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.certification is not None
        self.assertEqual(
            result.certification.status,
            CertificationStatus.UNCERTIFIED,
        )
        self.assertEqual(len(planner.feedback_seen), 2)
        self.assertEqual(len(result.certification_attempts), 2)
        self.assertEqual(
            [item.repair_requested for item in result.certification_attempts],
            [True, False],
        )
        self.assertFalse((output / "attempt_03_raw.json").exists())
        self.assertTrue((output / "execution_attempt_01/candidate.step").is_file())
        self.assertTrue((output / "execution_attempt_02/candidate.step").is_file())


if __name__ == "__main__":
    unittest.main()
