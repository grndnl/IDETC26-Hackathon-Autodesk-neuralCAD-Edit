"""Phase 6 hand-repair controls: guards demote with evidence instead of raising.

Every test here fixes one previously terminal stop.  The geometric thresholds are
unchanged; only the control flow and the recorded evidence differ.  The single
deliberate numeric change is the scale-relative copy-overlap allowance, which is
covered from both the accept and the reject side with synthetic solids.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessStatus,
    Operation,
    PlannerMetadata,
)
from src.harnesses.neuralcad.capabilities.runtime import (
    CatalogExecutionError,
    ExecutionRefusal,
    _reject_copy_overlap,
    _reject_material_overlap,
)
from src.harnesses.neuralcad.executor import (
    _EXACT_FILLET_REPAIR_FACTORS,
    _execute_fillet,
)
from src.harnesses.neuralcad.feature_construction import (
    _HOST_ALIGNMENT_MIN_COSINE,
    FeatureConstructionRefusal,
    _verify_profile_footprint,
    resolve_feature_construction,
)
from src.harnesses.neuralcad.models import CandidateDisposition, EditStep
from src.harnesses.neuralcad.observer import _shape_records


class DraftPlanner:
    """Return one frozen source-only draft so the hand is the only variable."""

    name = "hand-repair-test-planner"
    metadata = PlannerMetadata(model="deterministic-hand-repair-planner")

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def propose(self, task, snapshot, feedback):  # type: ignore[no-untyped-def]
        return self.payload


def _draft(steps: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "task_summary": "Deterministic hand-repair control.",
        "steps": steps,
        "constraints": ["Keep every unrelated source solid unchanged."],
        "success_criteria": ["The hand either executes or refuses with evidence."],
        "assumptions": [],
        "uncertainties": [],
    }
    payload.update(extra)
    return payload


def _feature_contract(profile: dict[str, Any], reference_view: str) -> dict[str, Any]:
    return {
        "feature_kind": "opening",
        "profile": profile,
        "placement": {
            "reference_view": reference_view,
            "horizontal": "center",
            "vertical": "center",
            "margin_policy": "none",
        },
        "extent": {"policy": "through_host", "affected_owner_scope": "host"},
    }


class HandRepairTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-hand-repair-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def run_draft(
        self,
        label: str,
        source: Path,
        payload: dict[str, Any],
        instruction: str = "Apply the requested edit.",
    ):  # type: ignore[no-untyped-def]
        task = EditTask(
            request_id=label,
            instruction=instruction,
            step_path=source,
            metadata={},
        )
        return Harness(planner=DraftPlanner(payload), execute=True).run(
            task,
            self.root / label,
        )

    def write_box(self, name: str, *dimensions: float) -> Path:
        path = self.root / name
        cq.exporters.export(cq.Workplane("XY").box(*dimensions), str(path))
        return path

    def write_button_assembly(self, name: str) -> Path:
        """A flush-mounted button on a plate: zero source contact volume."""

        path = self.root / name
        assembly = cq.Compound.makeCompound(
            [
                cq.Workplane("XY").box(100.0, 100.0, 10.0).val(),
                cq.Workplane("XY")
                .box(10.0, 10.0, 10.0)
                .translate((0.0, 0.0, 10.0))
                .val(),
            ]
        )
        cq.exporters.export(assembly, str(path))
        return path


class SingleTargetFilletRefusalTests(HandRepairTestCase):
    """A single-edge fillet that the kernel refuses must not end the request."""

    def test_execute_fillet_returns_a_refusal_with_every_kernel_attempt(self) -> None:
        root = cq.Workplane("XY").box(10.0, 20.0, 30.0).val()
        longest = max(root.Edges(), key=lambda edge: float(edge.Length()))
        handle = next(
            item
            for item, _, shape in _shape_records("edge", list(root.Edges()))
            if shape.wrapped.IsSame(longest.wrapped)
        )
        step = EditStep(
            step_id="impossible-fillet",
            operation=Operation.FILLET_EDGES,
            target_handles=(handle,),
            parameters={"radius_mm": 50.0, "execution_policy": "exact"},
        )

        outcome = _execute_fillet(root, step)

        self.assertIsInstance(outcome, ExecutionRefusal)
        assert isinstance(outcome, ExecutionRefusal)
        self.assertEqual(outcome.code, "fillet_radius_infeasible")
        self.assertEqual(outcome.measurements["requested_radius_mm"], 50.0)
        self.assertEqual(outcome.measurements["target_edge_count"], 1)
        self.assertFalse(outcome.measurements["subset_fallback_available"])
        self.assertEqual(
            outcome.measurements["attempted_radii_mm"],
            [50.0 * factor for factor in _EXACT_FILLET_REPAIR_FACTORS],
        )
        self.assertTrue(outcome.kernel_attempts)
        self.assertTrue(
            all(not attempt.passed for attempt in outcome.kernel_attempts),
            outcome.kernel_attempts,
        )
        self.assertTrue(
            all(attempt.error for attempt in outcome.kernel_attempts),
            outcome.kernel_attempts,
        )

    def test_exact_policy_keeps_every_attempt_inside_the_bounded_band(self) -> None:
        root = cq.Workplane("XY").box(10.0, 20.0, 30.0).val()
        handles = [item for item, _, _ in _shape_records("edge", list(root.Edges()))]
        step = EditStep(
            step_id="impossible-fillet",
            operation=Operation.FILLET_EDGES,
            target_handles=(handles[0],),
            parameters={"radius_mm": 12.5, "execution_policy": "exact"},
        )

        outcome = _execute_fillet(root, step)

        assert isinstance(outcome, ExecutionRefusal)
        self.assertEqual(
            [attempt.parameters["radius_mm"] for attempt in outcome.kernel_attempts],
            [12.5 * factor for factor in _EXACT_FILLET_REPAIR_FACTORS],
        )
        self.assertEqual(
            [
                attempt.parameters["requested_radius_mm"]
                for attempt in outcome.kernel_attempts
            ],
            [12.5] * len(_EXACT_FILLET_REPAIR_FACTORS),
        )
        self.assertTrue(outcome.measurements["requested_radius_preserved"])

    def test_refused_first_step_records_kernel_attempts_in_the_trace(self) -> None:
        source = self.write_box("fillet-source.step", 10.0, 20.0, 30.0)
        result = self.run_draft(
            "single-fillet-refusal",
            source,
            _draft(
                [
                    {
                        "step_id": "impossible-fillet",
                        "operation": "fillet_edges",
                        "target_description": "One long vertical edge.",
                        "target_selector": {
                            "kind": "edge",
                            "scope": "single",
                            "rank_by": "longest",
                        },
                        "parameters": {
                            "radius_mm": 50.0,
                            "execution_policy": "exact",
                        },
                        "rationale": "Request an infeasible exact radius.",
                    }
                ]
            ),
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "execution")
        self.assertIsNone(result.execution)
        error = result.error or ""
        self.assertIn("fillet_radius_infeasible", error)
        self.assertIn("requested_radius_mm=50.0", error)
        run_dir = self.root / "single-fillet-refusal"
        failure = json.loads((run_dir / "execution_failure.json").read_text())
        self.assertEqual(
            [item["parameters"]["radius_mm"] for item in failure["kernel_attempts"]],
            [50.0 * factor for factor in _EXACT_FILLET_REPAIR_FACTORS],
        )
        refusal = json.loads((run_dir / "step_01.refusal.json").read_text())
        self.assertEqual(refusal["code"], "fillet_radius_infeasible")
        self.assertEqual(refusal["measurements"]["requested_radius_mm"], 50.0)


class PartialCheckpointTests(HandRepairTestCase):
    """A later-step failure keeps the last valid re-imported STEP as PARTIAL."""

    def test_second_step_refusal_publishes_the_first_step_checkpoint(self) -> None:
        source = self.write_box("checkpoint-source.step", 10.0, 20.0, 30.0)
        result = self.run_draft(
            "partial-checkpoint",
            source,
            _draft(
                [
                    {
                        "step_id": "raise-top",
                        "operation": "offset_face",
                        "target_description": "The top planar face.",
                        "target_selector": {
                            "kind": "face",
                            "scope": "single",
                            "rank_by": "max_z",
                            "geometry_type": "PLANE",
                        },
                        "parameters": {"distance_mm": 2.0},
                        "obligation_ids": ["OB1"],
                        "rationale": "This step succeeds and is worth keeping.",
                    },
                    {
                        "step_id": "impossible-fillet",
                        "operation": "fillet_edges",
                        "target_description": "One long vertical edge.",
                        "target_selector": {
                            "kind": "edge",
                            "scope": "single",
                            "rank_by": "longest",
                        },
                        "parameters": {
                            "radius_mm": 50.0,
                            "execution_policy": "exact",
                        },
                        "obligation_ids": ["OB2"],
                        "rationale": "This step must refuse.",
                    },
                ],
                obligations=[
                    {
                        "obligation_id": "OB1",
                        "requirement": "Raise the top face by 2 mm.",
                    },
                    {
                        "obligation_id": "OB2",
                        "requirement": "Fillet one vertical edge at R50.",
                    },
                ],
            ),
        )

        self.assertEqual(result.status, HarnessStatus.PARTIAL, result.error)
        self.assertEqual(result.candidate_disposition, CandidateDisposition.PARTIAL)
        assert result.execution is not None
        self.assertFalse(result.execution.complete)
        self.assertEqual(
            [step.step_id for step in result.execution.steps],
            ["raise-top"],
        )
        candidate = Path(result.execution.output_step_path)
        self.assertTrue(candidate.is_file())
        self.assertTrue(candidate.name.endswith(".partial.step"))
        reimported = cq.importers.importStep(str(candidate)).val()
        assert isinstance(reimported, cq.Shape)
        self.assertTrue(reimported.isValid())
        notes = result.execution.unmet_requirements
        self.assertTrue(
            any("Checkpoint covers obligations: OB1." in note for note in notes),
            notes,
        )
        self.assertTrue(
            any(
                "Checkpoint does not cover obligations: OB2." in note for note in notes
            ),
            notes,
        )
        self.assertTrue(
            any("fillet_radius_infeasible" in note for note in notes),
            notes,
        )
        self.assertTrue(
            any("requested_radius_mm=50.0" in note for note in notes),
            notes,
        )
        refusal = json.loads(
            (self.root / "partial-checkpoint" / "step_02.refusal.json").read_text()
        )
        self.assertEqual(refusal["code"], "fillet_radius_infeasible")


class CopyOverlapGuardTests(HandRepairTestCase):
    """The copy allowance is scale-relative; the separate-solid guard is not."""

    def setUp(self) -> None:
        super().setUp()
        self.host = cq.Workplane("XY").box(100.0, 100.0, 10.0).val()
        self.parent = (
            cq.Workplane("XY").box(10.0, 10.0, 10.0).translate((0.0, 0.0, 10.0)).val()
        )
        self.source_solids = [self.host, self.parent]

    def test_flush_source_has_no_contact_volume_to_inherit(self) -> None:
        self.assertAlmostEqual(
            float(self.host.intersect(self.parent).Volume()),
            0.0,
            places=9,
        )

    def test_sub_two_percent_interpenetration_is_accepted(self) -> None:
        copy = self.parent.translate((20.0, 0.0, -0.05))
        overlap = float(self.host.intersect(copy).Volume())
        self.assertAlmostEqual(overlap, 5.0, places=6)
        self.assertLess(overlap, float(copy.Volume()) * 0.02)

        _reject_copy_overlap(self.source_solids, [(self.parent, copy)])

    def test_overlap_above_the_allowance_is_still_rejected(self) -> None:
        copy = self.parent.translate((20.0, 0.0, -0.5))
        overlap = float(self.host.intersect(copy).Volume())
        self.assertAlmostEqual(overlap, 50.0, places=6)
        self.assertGreater(overlap, float(copy.Volume()) * 0.02)

        with self.assertRaises(CatalogExecutionError) as caught:
            _reject_copy_overlap(self.source_solids, [(self.parent, copy)])

        message = str(caught.exception)
        self.assertIn("50.000000 mm3", message)
        self.assertIn("20.000000 mm3", message)

    def test_overlap_with_the_parent_solid_is_always_rejected(self) -> None:
        copy = self.parent.translate((1.0, 0.0, 0.0))

        with self.assertRaises(CatalogExecutionError) as caught:
            _reject_copy_overlap(self.source_solids, [(self.parent, copy)])

        self.assertIn("overlaps its source", str(caught.exception))

    def test_inherited_source_contact_still_bounds_the_copy(self) -> None:
        embedded = (
            cq.Workplane("XY").box(10.0, 10.0, 10.0).translate((0.0, 0.0, 9.0)).val()
        )
        contact = float(self.host.intersect(embedded).Volume())
        self.assertAlmostEqual(contact, 100.0, places=6)
        inherited = embedded.translate((20.0, 0.0, 0.0))
        excessive = embedded.translate((20.0, 0.0, -1.0))

        _reject_copy_overlap([self.host, embedded], [(embedded, inherited)])

        with self.assertRaises(CatalogExecutionError):
            _reject_copy_overlap([self.host, embedded], [(embedded, excessive)])

    def test_separate_new_solid_guard_is_not_loosened(self) -> None:
        addition = (
            cq.Workplane("XY").box(10.0, 10.0, 10.0).translate((0.0, 0.0, 9.95)).val()
        )
        overlap = float(self.host.intersect(addition).Volume())
        self.assertAlmostEqual(overlap, 5.0, places=6)

        with self.assertRaises(CatalogExecutionError) as caught:
            _reject_material_overlap(self.host, [addition])

        self.assertIn("New separate solid overlaps source", str(caught.exception))

    def test_copy_accept_and_reject_through_the_public_harness(self) -> None:
        source = self.write_button_assembly("buttons.step")
        accepted = self.run_draft(
            "copy-accept",
            source,
            _draft(
                [
                    {
                        "step_id": "copy-button",
                        "operation": "copy",
                        "target_description": "The small button solid.",
                        "target_selector": {
                            "kind": "solid",
                            "scope": "single",
                            "rank_by": "smallest_volume",
                        },
                        "parameters": {"translations_xyz_mm": [[20.0, 0.0, -0.05]]},
                        "rationale": "Placement rounding must not block the copy.",
                    }
                ]
            ),
        )
        rejected = self.run_draft(
            "copy-reject",
            source,
            _draft(
                [
                    {
                        "step_id": "copy-button",
                        "operation": "copy",
                        "target_description": "The small button solid.",
                        "target_selector": {
                            "kind": "solid",
                            "scope": "single",
                            "rank_by": "smallest_volume",
                        },
                        "parameters": {"translations_xyz_mm": [[20.0, 0.0, -0.5]]},
                        "rationale": "A five-percent sink is a modelling error.",
                    }
                ]
            ),
        )

        self.assertEqual(accepted.status, HarnessStatus.EXECUTED, accepted.error)
        assert accepted.execution is not None
        self.assertEqual(accepted.execution.output_solids, 3)
        self.assertEqual(rejected.status, HarnessStatus.FAILED)
        self.assertIn("material overlap", rejected.error or "")


class FeatureConstructionRefusalTests(HandRepairTestCase):
    """Host-orientation and profile-fit stops return measured refusals."""

    def setUp(self) -> None:
        super().setUp()
        self.box = cq.Workplane("XY").box(40.0, 60.0, 20.0).val()
        self.face_handles = [
            item for item, _, _ in _shape_records("face", list(self.box.Faces()))
        ]

    def _step(self, handle: str, contract: dict[str, Any]) -> EditStep:
        return EditStep(
            step_id="construct",
            operation=Operation.CONSTRUCT_FEATURE,
            target_handles=(handle,),
            parameters={"feature_contract": contract},
        )

    def test_host_alignment_refusal_carries_the_cosine_and_threshold(self) -> None:
        side_face = self.face_handles[0]
        step = self._step(
            side_face,
            _feature_contract(
                {"kind": "rectangle", "width_mm": 10.0, "height_mm": 5.0},
                "front",
            ),
        )

        refusal = resolve_feature_construction(self.box, step)

        self.assertIsInstance(refusal, FeatureConstructionRefusal)
        assert isinstance(refusal, FeatureConstructionRefusal)
        self.assertEqual(refusal.code, "host_face_not_outward_facing")
        self.assertIn("not outward-facing", refusal.message)
        self.assertAlmostEqual(
            float(refusal.measurements["alignment_cosine"]),  # type: ignore[arg-type]
            0.0,
            places=9,
        )
        self.assertEqual(
            refusal.measurements["minimum_alignment_cosine"],
            _HOST_ALIGNMENT_MIN_COSINE,
        )
        self.assertEqual(refusal.measurements["declared_reference_view"], "front")
        self.assertEqual(refusal.measurements["host_face_handle"], side_face)

    def test_profile_fit_refusal_carries_the_footprint_and_face_bounds(self) -> None:
        top_face = self.face_handles[3]
        step = self._step(
            top_face,
            _feature_contract(
                {"kind": "rectangle", "width_mm": 100.0, "height_mm": 10.0},
                "front",
            ),
        )

        refusal = resolve_feature_construction(self.box, step)

        self.assertIsInstance(refusal, FeatureConstructionRefusal)
        assert isinstance(refusal, FeatureConstructionRefusal)
        self.assertEqual(refusal.code, "profile_does_not_fit_host_face")
        self.assertEqual(refusal.measurements["profile_width_mm"], 100.0)
        self.assertEqual(refusal.measurements["face_span_x_mm"], 40.0)
        self.assertEqual(refusal.measurements["available_x_mm"], -60.0)
        self.assertEqual(
            refusal.measurements["face_bounds_request_frame_mm"],
            [-20.0, 20.0, -30.0, 30.0],
        )

    def test_bounded_host_face_accepts_a_profile_that_fits(self) -> None:
        top_face = self.face_handles[3]
        step = self._step(
            top_face,
            _feature_contract(
                {"kind": "rectangle", "width_mm": 10.0, "height_mm": 5.0},
                "front",
            ),
        )

        resolved = resolve_feature_construction(self.box, step)

        self.assertNotIsInstance(resolved, FeatureConstructionRefusal)

    def test_footprint_that_leaves_a_non_rectangular_face_is_refused(self) -> None:
        cylinder = cq.Workplane("XY").circle(10.0).extrude(20.0).val()
        disc = next(
            face
            for face in cylinder.Faces()
            if face.geomType() == "PLANE" and float(face.Center().z) > 19.0
        )

        refusal = _verify_profile_footprint(
            disc,
            (0.0, 0.0, 20.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            9.0,
            9.0,
        )
        accepted = _verify_profile_footprint(
            disc,
            (0.0, 0.0, 20.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            3.0,
            3.0,
        )

        self.assertIsNone(accepted)
        self.assertIsInstance(refusal, FeatureConstructionRefusal)
        assert isinstance(refusal, FeatureConstructionRefusal)
        self.assertEqual(refusal.code, "profile_footprint_crosses_host_face")
        self.assertEqual(refusal.measurements["off_face_point_count"], 4)
        self.assertEqual(refusal.measurements["sampled_point_count"], 8)
        self.assertGreater(
            float(refusal.measurements["max_off_face_distance_mm"]),  # type: ignore[arg-type]
            float(refusal.measurements["tolerance_mm"]),  # type: ignore[arg-type]
        )

    def test_wrong_view_host_refusal_reaches_the_harness_error(self) -> None:
        source = self.write_box("feature-source.step", 40.0, 60.0, 20.0)
        result = self.run_draft(
            "wrong-view-host",
            source,
            _draft(
                [
                    {
                        "step_id": "construct",
                        "operation": "construct_feature",
                        "target_description": "A side face of the block.",
                        "target_selector": {
                            "kind": "face",
                            "scope": "single",
                            "rank_by": "min_x",
                            "geometry_type": "PLANE",
                        },
                        "parameters": {
                            "feature_contract": _feature_contract(
                                {
                                    "kind": "rectangle",
                                    "width_mm": 10.0,
                                    "height_mm": 5.0,
                                },
                                "front",
                            )
                        },
                        "rationale": "The declared view does not face this host.",
                    }
                ]
            ),
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertIsNone(result.execution)
        error = result.error or ""
        self.assertIn("not outward-facing", error)
        self.assertIn("host_face_not_outward_facing", error)
        self.assertIn("minimum_alignment_cosine=0.8", error)
        refusal = json.loads(
            (self.root / "wrong-view-host" / "step_01.refusal.json").read_text()
        )
        self.assertEqual(refusal["code"], "host_face_not_outward_facing")
        self.assertIn("alignment_cosine", refusal["measurements"])


if __name__ == "__main__":
    unittest.main()
