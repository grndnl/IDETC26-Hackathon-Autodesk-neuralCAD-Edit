"""Controls for placement grounding and the additive-not-destructive invariant.

Three mechanisms are covered here, each with the general behaviour it must have
rather than the request that exposed it:

* a rotational-symmetry placement solver that puts an added copy of a repeated
  feature where the existing instances say it belongs;
* a named-face scorer that turns "the back of the model" into a ranked list of
  host faces with the measurements that ordered them;
* an execution invariant that refuses a candidate which took material off a body
  the request only asked to add to.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from src.harnesses.neuralcad.capabilities.runtime import (
    ExecutionRefusal,
    execute_catalog_operation,
    execute_generic_pattern,
)
from src.harnesses.neuralcad.feature_construction import (
    FeatureConstructionRefusal,
    NamedFaceRanking,
    ObjectFrame,
    RotationalSymmetryPlacement,
    classify_additive_request,
    derive_object_frame,
    measure_removed_source_material,
    rank_named_faces,
    solve_rotational_symmetry_placement,
)
from src.harnesses.neuralcad.models import EditStep, EditTask, Operation
from src.harnesses.neuralcad.observer import _shape_records

_ADDITIVE_REQUEST = "Add a cylindrical pin to the bearing area of the part."


def _rotor(blade_angles_deg: tuple[float, ...]) -> cq.Shape:
    """Build a hub on the Z axis carrying one radial blade per given angle."""

    hub = cq.Workplane("XY").circle(10.0).extrude(20.0).translate((0.0, 0.0, -10.0))
    solids: list[cq.Shape] = [cast(cq.Shape, hub.val())]
    for angle in blade_angles_deg:
        blade = cq.Workplane("XY").box(40.0, 6.0, 8.0).translate((30.0, 0.0, 0.0))
        shape = cast(cq.Shape, blade.val())
        solids.append(shape.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), angle))
    return cq.Compound.makeCompound(solids)


def _solid_handles(root: cq.Shape) -> list[str]:
    return [handle for handle, _, _ in _shape_records("solid", list(root.Solids()))]


def _blade_handles(root: cq.Shape) -> list[str]:
    """Return every solid handle except the hub, which is created first."""

    return _solid_handles(root)[1:]


def _solve(
    root: cq.Shape,
    *,
    additional_count: int = 1,
) -> RotationalSymmetryPlacement:
    placement = solve_rotational_symmetry_placement(
        root,
        _blade_handles(root),
        additional_count=additional_count,
    )
    assert isinstance(placement, RotationalSymmetryPlacement), placement
    return placement


def _rank(
    root: cq.Shape,
    term: str,
    frame: ObjectFrame | None = None,
) -> NamedFaceRanking:
    ranking = rank_named_faces(root, term, frame=frame)
    assert isinstance(ranking, NamedFaceRanking), ranking
    return ranking


class RotationalSymmetryPlacementTests(unittest.TestCase):
    """A new instance belongs where the existing instances leave the widest gap."""

    def test_two_bladed_rotor_places_the_third_blade_bisecting_the_wide_gap(
        self,
    ) -> None:
        root = _rotor((0.0, 90.0))

        placement = _solve(root)

        self.assertEqual(placement.axis.direction_xyz, (0.0, 0.0, 1.0))
        self.assertEqual(placement.axis.point_xyz_mm, (0.0, 0.0, 0.0))
        self.assertEqual(placement.period_deg, 360.0)
        self.assertEqual(
            [round(item.angle_deg, 6) for item in placement.instances],
            [0.0, 90.0],
        )
        self.assertAlmostEqual(placement.largest_gap_deg, 270.0)
        self.assertAlmostEqual(placement.gap_start_angle_deg, 90.0)
        self.assertAlmostEqual(placement.placed_angles_deg[0], 225.0)
        self.assertAlmostEqual(placement.donor_rotation_angles_deg[0], 135.0)
        self.assertAlmostEqual(placement.source_asymmetry_deg, 90.0)
        self.assertAlmostEqual(placement.residual_asymmetry_deg, 30.0)

    def test_three_bladed_rotor_gains_a_fourth_blade_at_equal_spacing(self) -> None:
        root = _rotor((0.0, 90.0, 180.0))

        placement = _solve(root)

        self.assertAlmostEqual(placement.largest_gap_deg, 180.0)
        self.assertAlmostEqual(placement.placed_angles_deg[0], 270.0)
        self.assertAlmostEqual(placement.ideal_spacing_deg, 90.0)
        self.assertAlmostEqual(placement.residual_asymmetry_deg, 0.0)
        self.assertLess(
            placement.residual_asymmetry_deg, placement.source_asymmetry_deg
        )

    def test_two_additions_split_the_widest_gap_into_equal_thirds(self) -> None:
        root = _rotor((0.0,))

        placement = _solve(root, additional_count=2)

        self.assertAlmostEqual(placement.largest_gap_deg, 360.0)
        self.assertEqual(
            [round(angle, 6) for angle in placement.placed_angles_deg],
            [120.0, 240.0],
        )
        self.assertAlmostEqual(placement.residual_asymmetry_deg, 0.0)

    def test_axis_ranking_records_why_the_winning_axis_beat_the_alternatives(
        self,
    ) -> None:
        root = _rotor((0.0, 90.0))

        placement = _solve(root)

        self.assertGreater(len(placement.ranked_axes), 1)
        winner, runner_up = placement.ranked_axes[0], placement.ranked_axes[1]
        self.assertGreater(winner.score, runner_up.score)
        self.assertEqual(winner.radial_extent_spread, 0.0)
        self.assertGreater(winner.support_area_mm2, 0.0)
        self.assertGreater(runner_up.radial_extent_spread, 0.0)
        evidence = placement.evidence()
        self.assertEqual(evidence["placement_policy"], "preserve_rotational_symmetry")
        self.assertEqual(evidence["existing_angles_deg"], [0.0, 90.0])
        self.assertIn("period_reason", evidence)
        self.assertIn("residual_asymmetry_deg", evidence)

    def test_a_declared_axis_overrides_the_measured_hypotheses(self) -> None:
        root = _rotor((0.0, 90.0))

        placement = solve_rotational_symmetry_placement(
            root,
            _blade_handles(root),
            axis_direction_xyz=(0.0, 0.0, 1.0),
            axis_point_xyz_mm=(0.0, 0.0, 5.0),
        )

        assert isinstance(placement, RotationalSymmetryPlacement), placement
        self.assertEqual(placement.axis.origin, "declared")
        self.assertEqual(placement.axis.point_xyz_mm, (0.0, 0.0, 5.0))
        self.assertEqual(len(placement.ranked_axes), 1)

    def test_an_instance_centred_on_the_axis_refuses_instead_of_inventing_one(
        self,
    ) -> None:
        coaxial = cast(cq.Shape, cq.Workplane("XY").circle(10.0).extrude(20.0).val())

        placement = solve_rotational_symmetry_placement(
            coaxial, _solid_handles(coaxial)
        )

        assert isinstance(placement, FeatureConstructionRefusal), placement
        self.assertEqual(placement.code, "instance_angle_not_measurable")
        self.assertAlmostEqual(
            float(str(placement.measurements["centroid_offset_mm"])), 0.0
        )
        self.assertIn("radial_extent_mm", placement.measurements)


class RotationalSymmetryExecutionTests(unittest.TestCase):
    """The pattern operation applies the solved angles and records its evidence."""

    def test_pattern_operation_adds_the_blade_the_solver_placed(self) -> None:
        root = _rotor((0.0, 90.0))
        step = EditStep(
            step_id="third-blade",
            operation=Operation.PATTERN,
            target_handles=tuple(_blade_handles(root)),
            parameters={"pattern_kind": "rotational_symmetry", "copy_count": 1},
        )

        execution = execute_generic_pattern(root, step)

        self.assertEqual(execution.expected_solids, 4)
        self.assertEqual(len(execution.candidate.Solids()), 4)
        applied = execution.step_result.applied_parameters
        self.assertEqual(applied["pattern_kind"], "rotational_symmetry")
        self.assertEqual(applied["created_copy_count"], 1)
        self.assertEqual(applied["placed_angles_deg"], [225.0])
        self.assertEqual(applied["existing_angles_deg"], [0.0, 90.0])
        self.assertEqual(applied["residual_asymmetry_deg"], 30.0)
        added = sorted(
            execution.candidate.Solids(),
            key=lambda solid: float(solid.Center().y),
        )[0]
        self.assertLess(float(added.Center().x), 0.0)
        self.assertLess(float(added.Center().y), 0.0)

    def test_a_copy_that_meets_its_donor_is_merged_into_it(self) -> None:
        """Blades packed tightly enough to touch share that material.

        A rotational instance that reaches the axis meets every other instance
        there, which is a shared hub and not a modelling error; the relief is a
        merge, and the merge is recorded with the volumes that justified it.
        """

        root = _rotor((0.0, 90.0))
        step = EditStep(
            step_id="interfering-blades",
            operation=Operation.PATTERN,
            target_handles=tuple(_blade_handles(root)),
            parameters={"pattern_kind": "rotational_symmetry", "copy_count": 8},
        )

        execution = execute_generic_pattern(root, step)

        applied = execution.step_result.applied_parameters
        self.assertEqual(applied["interference_policy"], "merge_shared_donor_material")
        self.assertEqual(applied["relieved_copy_count"], 1)
        relief = cast(list[Any], applied["interference_relief"])[0]
        self.assertEqual(relief["relief"], "fused_with_donor")
        self.assertLess(relief["donor_overlap_mm3"], relief["new_material_mm3"])
        self.assertEqual(execution.expected_solids, len(execution.candidate.Solids()))
        self.assertEqual(execution.expected_solids, 3 + 8 - 1)


class NamedFaceDisambiguationTests(unittest.TestCase):
    """A face word is scored against the object frame, not against face area."""

    def setUp(self) -> None:
        self.box = cast(cq.Shape, cq.Workplane("XY").box(100.0, 60.0, 20.0).val())
        self.frame = ObjectFrame(
            front_xyz=(1.0, 0.0, 0.0),
            up_xyz=(0.0, 0.0, 1.0),
            right_xyz=(0.0, -1.0, 0.0),
            source="declared",
        )

    def _face_at(self, ranking: NamedFaceRanking, handle: str) -> Any:
        return next(item for item in ranking.ranked if item.handle == handle)

    def test_back_selects_the_face_opposite_the_declared_front(self) -> None:
        ranking = _rank(self.box, "back", self.frame)

        winner = ranking.winner
        self.assertAlmostEqual(winner.outward_normal_xyz[0], -1.0)
        self.assertAlmostEqual(winner.direction_alignment, 1.0)
        self.assertAlmostEqual(winner.area_mm2, 1200.0)
        self.assertLess(winner.area_fraction, 1.0)
        self.assertTrue(winner.exterior)

    def test_the_ranking_records_why_the_winner_beat_the_runner_up(self) -> None:
        ranking = _rank(self.box, "back", self.frame)

        runner_up = ranking.ranked[1]
        self.assertGreater(ranking.winning_margin, 0.0)
        self.assertGreater(ranking.winner.area_fraction, 0.0)
        self.assertLess(
            runner_up.direction_alignment, ranking.winner.direction_alignment
        )
        self.assertIn("decisive component was direction", ranking.rationale)
        self.assertIn(ranking.winner.handle, ranking.rationale)
        self.assertIn(runner_up.handle, ranking.rationale)
        payload = ranking.as_json()
        self.assertEqual(payload["selected_face_handle"], ranking.winner.handle)
        self.assertEqual(len(cast(list[Any], payload["ranked"])), 6)
        self.assertEqual(payload["primary_word"], "back")

    def test_the_largest_face_does_not_win_a_direction_term(self) -> None:
        ranking = _rank(self.box, "back", self.frame)

        largest = max(ranking.ranked, key=lambda item: item.area_mm2)
        self.assertAlmostEqual(largest.area_mm2, 6000.0)
        self.assertNotEqual(largest.handle, ranking.winner.handle)
        self.assertGreater(ranking.winner.score, largest.score)

    def test_opposite_terms_choose_opposite_faces(self) -> None:
        back = _rank(self.box, "back", self.frame).winner
        front = _rank(self.box, "front", self.frame).winner
        top = _rank(self.box, "top", self.frame).winner

        self.assertNotEqual(back.handle, front.handle)
        self.assertAlmostEqual(front.outward_normal_xyz[0], 1.0)
        self.assertAlmostEqual(top.outward_normal_xyz[2], 1.0)

    def test_a_qualified_term_keeps_its_primary_direction(self) -> None:
        ranking = _rank(self.box, "lower back panel", self.frame)

        self.assertEqual(ranking.primary_word, "back")
        self.assertEqual(ranking.secondary_words, ("lower",))
        self.assertLess(ranking.term_direction_xyz[0], -0.9)
        self.assertLess(ranking.term_direction_xyz[2], 0.0)
        self.assertAlmostEqual(ranking.winner.outward_normal_xyz[0], -1.0)

    def test_a_derived_frame_uses_the_longest_bounding_extent_as_fore_aft(
        self,
    ) -> None:
        frame = derive_object_frame(self.box)

        self.assertEqual(frame.source, "bounding_extent")
        self.assertEqual(frame.front_xyz, (1.0, 0.0, 0.0))
        self.assertEqual(frame.up_xyz, (0.0, 1.0, 0.0))

    def test_a_bore_wall_is_not_an_exterior_face(self) -> None:
        drilled = cast(
            cq.Shape,
            cq.Workplane("XY")
            .box(100.0, 60.0, 20.0)
            .faces(">Z")
            .workplane()
            .hole(10.0)
            .val(),
        )

        ranking = _rank(drilled, "top", self.frame)

        interior = [item for item in ranking.ranked if not item.exterior]
        self.assertEqual(len(interior), 1)
        self.assertNotEqual(interior[0].handle, ranking.winner.handle)

    def test_an_unrecognized_term_refuses_instead_of_guessing(self) -> None:
        outcome = rank_named_faces(self.box, "the shiny bit", frame=self.frame)

        assert isinstance(outcome, FeatureConstructionRefusal), outcome
        self.assertEqual(outcome.code, "face_term_not_recognized")
        self.assertIn("recognized_face_words", outcome.measurements)


class AdditiveRequestClassificationTests(unittest.TestCase):
    """The invariant only arms itself on a request that clearly adds a part."""

    def test_a_named_part_addition_is_additive(self) -> None:
        result = classify_additive_request(_ADDITIVE_REQUEST)

        self.assertTrue(result.adds_material)
        self.assertEqual(result.matched_verbs, ("add",))
        self.assertEqual(result.matched_part_nouns, ("part", "pin"))
        self.assertEqual(result.blocking_cues, ())

    def test_designing_a_mechanism_is_additive(self) -> None:
        result = classify_additive_request(
            "Design simple locking mechanism in the area of the hook."
        )

        self.assertTrue(result.adds_material)
        self.assertEqual(result.matched_verbs, ("design",))

    def test_adding_a_void_is_not_determined(self) -> None:
        result = classify_additive_request("Add one matching hole to each platform.")

        self.assertFalse(result.adds_material)
        self.assertEqual(result.verdict, "not_determined")
        self.assertEqual(result.blocking_cues, ("hole",))

    def test_an_edge_finish_request_is_not_determined(self) -> None:
        result = classify_additive_request("Add rounds to all edges of the part.")

        self.assertFalse(result.adds_material)
        self.assertEqual(result.blocking_cues, ("rounds",))

    def test_an_unnamed_addition_is_not_determined(self) -> None:
        result = classify_additive_request("Add the requested new geometric feature.")

        self.assertFalse(result.adds_material)
        self.assertEqual(result.matched_verbs, ("add",))
        self.assertEqual(result.matched_part_nouns, ())

    def test_a_request_that_also_reduces_material_is_not_determined(self) -> None:
        result = classify_additive_request(
            "Add third rotor blade to the assembly. Reduce thickness of the "
            "central portion to 0.42 mm."
        )

        self.assertFalse(result.adds_material)
        self.assertIn("reduce", result.blocking_cues)


class SourceMaterialRemovalTests(unittest.TestCase):
    """The invariant measures the loss it reports."""

    def setUp(self) -> None:
        self.source = cast(cq.Shape, cq.Workplane("XY").box(40.0, 40.0, 10.0).val())

    def test_an_addition_removes_nothing(self) -> None:
        candidate = cq.Compound.makeCompound(
            [
                self.source,
                cast(
                    cq.Shape,
                    cq.Workplane("XY").box(6.0, 6.0, 6.0).translate((0, 0, 8.0)).val(),
                ),
            ]
        )

        removal = measure_removed_source_material(self.source, candidate)

        self.assertTrue(removal.measured)
        self.assertFalse(removal.violates)
        self.assertLessEqual(removal.removed_volume_mm3, removal.tolerance_mm3)

    def test_a_cut_reports_the_removed_volume(self) -> None:
        tool = cast(cq.Shape, cq.Workplane("XY").box(10.0, 10.0, 20.0).val())
        candidate = self.source.cut(tool)

        removal = measure_removed_source_material(self.source, candidate)

        self.assertTrue(removal.violates)
        self.assertAlmostEqual(removal.removed_volume_mm3, 1000.0, places=3)
        self.assertAlmostEqual(removal.removed_fraction, 1000.0 / 16000.0, places=6)
        self.assertEqual(removal.largest_loss_solid_index, 0)
        self.assertAlmostEqual(removal.largest_loss_volume_mm3, 1000.0, places=3)


class AdditiveExecutionInvariantTests(unittest.TestCase):
    """A destructive candidate for an additive request refuses, never raises."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-additive-")
        self.root_dir = Path(self.temporary.name)
        self.source_path = self.root_dir / "source.step"
        cq.exporters.export(
            cq.Workplane("XY").box(40.0, 40.0, 10.0), str(self.source_path)
        )
        self.root = cast(cq.Shape, cq.importers.importStep(str(self.source_path)).val())

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _task(self, instruction: str) -> EditTask:
        return EditTask(
            request_id="additive-invariant",
            instruction=instruction,
            step_path=self.source_path,
        )

    def _cut_step(self) -> EditStep:
        return EditStep(
            step_id="cut-the-original",
            operation=Operation.BOOLEAN_CUT,
            target_handles=tuple(_solid_handles(self.root)),
            parameters={
                "tool": {
                    "kind": "cylinder",
                    "radius_mm": 4.0,
                    "height_mm": 40.0,
                    "start_xyz_mm": [0.0, 0.0, -20.0],
                    "axis_xyz": [0.0, 0.0, 1.0],
                }
            },
        )

    def _add_step(self) -> EditStep:
        return EditStep(
            step_id="add-a-pin",
            operation=Operation.CREATE_PRIMITIVE,
            target_handles=(),
            parameters={
                "primitive": {
                    "kind": "cylinder",
                    "radius_mm": 3.0,
                    "height_mm": 10.0,
                    "start_xyz_mm": [0.0, 0.0, 5.0],
                    "axis_xyz": [0.0, 0.0, 1.0],
                }
            },
        )

    def test_a_destructive_candidate_returns_a_refusal_with_the_volume(self) -> None:
        outcome = execute_catalog_operation(
            self.root,
            self._cut_step(),
            self._task(_ADDITIVE_REQUEST),
            self.root_dir,
        )

        assert isinstance(outcome, ExecutionRefusal), outcome
        self.assertEqual(outcome.code, "additive_request_removed_source_material")
        self.assertAlmostEqual(
            float(str(outcome.measurements["removed_volume_mm3"])),
            502.654825,
            places=3,
        )
        self.assertEqual(outcome.measurements["largest_loss_solid_index"], 0)
        self.assertEqual(outcome.measurements["step_id"], "cut-the-original")
        self.assertIn("request_classification", outcome.measurements)
        self.assertIn("removed_volume_mm3", outcome.describe())

    def test_a_genuinely_additive_candidate_passes_the_invariant(self) -> None:
        outcome = execute_catalog_operation(
            self.root,
            self._add_step(),
            self._task(_ADDITIVE_REQUEST),
            self.root_dir,
        )

        self.assertNotIsInstance(outcome, ExecutionRefusal)
        assert not isinstance(outcome, ExecutionRefusal)
        self.assertEqual(outcome.expected_solids, 2)

    def test_an_undetermined_request_leaves_a_cut_untouched(self) -> None:
        outcome = execute_catalog_operation(
            self.root,
            self._cut_step(),
            self._task("Add one matching hole to the platform."),
            self.root_dir,
        )

        self.assertNotIsInstance(outcome, ExecutionRefusal)
        assert not isinstance(outcome, ExecutionRefusal)
        self.assertEqual(outcome.expected_solids, 1)


if __name__ == "__main__":
    unittest.main()
