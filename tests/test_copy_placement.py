"""Controls for copy placement and for what a placed copy may share.

Two mechanisms are covered, each by the general behaviour it must have rather
than by the request that exposed it:

* the placements a ``copy`` step may declare -- translations, rotations about a
  declared axis through a declared centre, or both -- read from the model
  dialect and applied to every named target;
* what happens when a placed copy meets material that already exists: contact
  with a body other than the donor stays bounded by the donor's own precedent,
  while material shared with the donor itself is merged rather than refused,
  up to the point where the copy restates more of the donor than it adds.
"""

from __future__ import annotations

import math
import unittest
from typing import Any, cast

import cadquery as cq

from src.harnesses.neuralcad.capabilities.copy_placement import (
    CopyPlacementError,
    RotationCopy,
    read_rotation_copies,
    resolve_copy_interference,
)
from src.harnesses.neuralcad.capabilities.runtime import (
    CatalogExecutionError,
    execute_generic_copy,
)
from src.harnesses.neuralcad.models import EditStep, Operation
from src.harnesses.neuralcad.observer import _shape_records

_CUBE_SIDE_MM = 10.0
_CUBE_VOLUME_MM3 = _CUBE_SIDE_MM**3


def _compound(*solids: cq.Shape) -> cq.Shape:
    return cast(cq.Shape, cq.Compound.makeCompound(list(solids)))


def _box(
    size: tuple[float, float, float],
    center: tuple[float, float, float],
) -> cq.Shape:
    workplane = cq.Workplane("XY").box(*size).translate(center)
    return cast(cq.Shape, workplane.val())


def _handles(root: cq.Shape) -> list[str]:
    return [handle for handle, _, _ in _shape_records("solid", list(root.Solids()))]


def _copy_step(parameters: dict[str, Any], root: cq.Shape, target: int = 0) -> EditStep:
    return EditStep(
        step_id="copy",
        operation=Operation.COPY,
        target_handles=(_handles(root)[target],),
        parameters=parameters,
    )


def _centers(candidate: cq.Shape) -> list[tuple[float, float, float]]:
    return sorted(
        (
            round(float(solid.Center().x), 6),
            round(float(solid.Center().y), 6),
            round(float(solid.Center().z), 6),
        )
        for solid in candidate.Solids()
    )


class RotationCopyPlacementTests(unittest.TestCase):
    """A declared rotation places a copy where the declared axis sends it."""

    def setUp(self) -> None:
        # One bar standing well clear of the Z axis, so a rotation about that
        # axis moves it to a position no translation of the same step reaches.
        self.bar = _box((20.0, 4.0, 4.0), (40.0, 0.0, 0.0))
        self.root = _compound(self.bar)

    def test_a_rotation_copy_lands_at_the_declared_angle_about_the_axis(self) -> None:
        step = _copy_step(
            {
                "rotation_copies": [
                    {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "angle_deg": 90.0,
                    }
                ]
            },
            self.root,
        )

        execution = execute_generic_copy(self.root, step)

        self.assertEqual(execution.expected_solids, 2)
        self.assertEqual(len(execution.candidate.Solids()), 2)
        self.assertEqual(
            _centers(execution.candidate), [(0.0, 40.0, 0.0), (40.0, 0.0, 0.0)]
        )
        applied = execution.step_result.applied_parameters
        self.assertEqual(
            applied["rotation_copies"],
            [
                {
                    "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                    "axis_direction_xyz": [0.0, 0.0, 1.0],
                    "angle_deg": 90.0,
                }
            ],
        )
        self.assertEqual(applied["created_copy_count"], 1)

    def test_the_rotation_centre_is_the_declared_point_not_the_origin(self) -> None:
        step = _copy_step(
            {
                "rotation_copies": [
                    {
                        "axis_start_xyz_mm": [20.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "angle_deg": 90.0,
                    }
                ]
            },
            self.root,
        )

        execution = execute_generic_copy(self.root, step)

        # Turning about (20,0,0) sends the bar to (20,20,0); the same angle
        # about the origin would have sent it to (0,40,0).
        self.assertEqual(
            _centers(execution.candidate),
            [(20.0, 20.0, 0.0), (40.0, 0.0, 0.0)],
        )
        rotated = min(
            execution.candidate.Solids(),
            key=lambda solid: solid.BoundingBox().xlen,
        )
        self.assertAlmostEqual(rotated.BoundingBox().xlen, 4.0, places=6)
        self.assertAlmostEqual(rotated.BoundingBox().ylen, 20.0, places=6)

    def test_a_declared_axis_need_not_be_unit_length(self) -> None:
        step = _copy_step(
            {
                "rotation_copies": [
                    {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 7.5],
                        "angle_deg": 180.0,
                    }
                ]
            },
            self.root,
        )

        execution = execute_generic_copy(self.root, step)

        self.assertEqual(
            _centers(execution.candidate), [(-40.0, 0.0, 0.0), (40.0, 0.0, 0.0)]
        )

    def test_translations_and_rotations_compose_as_one_placement_set(self) -> None:
        step = _copy_step(
            {
                "translations_xyz_mm": [[0.0, 0.0, 20.0], [0.0, 0.0, -20.0]],
                "rotation_copies": [
                    {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "angle_deg": 180.0,
                    }
                ],
            },
            self.root,
        )

        execution = execute_generic_copy(self.root, step)

        self.assertEqual(execution.expected_solids, 4)
        self.assertEqual(
            _centers(execution.candidate),
            [
                (-40.0, 0.0, 0.0),
                (40.0, 0.0, -20.0),
                (40.0, 0.0, 0.0),
                (40.0, 0.0, 20.0),
            ],
        )
        applied = execution.step_result.applied_parameters
        self.assertEqual(applied["created_copy_count"], 3)

    def test_a_copy_step_that_declares_no_placement_is_refused(self) -> None:
        step = _copy_step({}, self.root)

        with self.assertRaises(CatalogExecutionError) as caught:
            execute_generic_copy(self.root, step)

        message = str(caught.exception)
        self.assertIn("translations_xyz_mm", message)
        self.assertIn("rotation_copies", message)


class RotationCopyDialectTests(unittest.TestCase):
    """The reader accepts the spellings the harness itself uses, and no more."""

    def test_a_single_record_reads_like_a_list_of_one(self) -> None:
        placements = read_rotation_copies(
            {
                "rotation_copies": {
                    "axis_start_xyz_mm": [0.0, 1.0, 0.0],
                    "axis_direction_xyz": [0.0, 1.0, 0.0],
                    "angle_deg": 120.0,
                }
            }
        )

        self.assertEqual(
            placements,
            (
                RotationCopy(
                    axis_start_xyz_mm=(0.0, 1.0, 0.0),
                    axis_direction_xyz=(0.0, 1.0, 0.0),
                    angle_deg=120.0,
                ),
            ),
        )

    def test_shared_axis_angles_expand_to_one_placement_each(self) -> None:
        placements = read_rotation_copies(
            {
                "rotation_copies": {
                    "axis_start_xyz_mm": [80.0, 22.5, 4.0],
                    "unit_axis_direction_xyz": [1.0, 0.0, 0.0],
                    "angles_deg": [45.0, 90.0, 135.0],
                    "copy_count": 3,
                    "keep_original": True,
                }
            }
        )

        self.assertEqual([item.angle_deg for item in placements], [45.0, 90.0, 135.0])
        self.assertEqual(
            {item.axis_start_xyz_mm for item in placements},
            {(80.0, 22.5, 4.0)},
        )
        self.assertEqual(
            {item.axis_direction_xyz for item in placements},
            {(1.0, 0.0, 0.0)},
        )

    def test_the_axis_point_may_be_spelled_the_way_the_solver_spells_it(self) -> None:
        placements = read_rotation_copies(
            {
                "rotation_copies": [
                    {
                        "axis_point_xyz_mm": [0.0, 6.35, 0.0],
                        "axis_direction_xyz": [0.0, 1.0, 0.0],
                        "angle_deg": 120.0,
                    }
                ]
            }
        )

        self.assertEqual(placements[0].axis_start_xyz_mm, (0.0, 6.35, 0.0))

    def test_a_copy_count_that_contradicts_the_angles_is_refused(self) -> None:
        with self.assertRaises(CopyPlacementError) as caught:
            read_rotation_copies(
                {
                    "rotation_copies": {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "angles_deg": [45.0, 90.0],
                        "copy_count": 7,
                    }
                }
            )

        self.assertIn("copy_count is 7 but 2", str(caught.exception))

    def test_a_whole_turn_places_the_copy_on_its_donor_and_is_refused(self) -> None:
        for angle in (0.0, 360.0, -720.0):
            with self.subTest(angle=angle), self.assertRaises(CopyPlacementError):
                read_rotation_copies(
                    {
                        "rotation_copies": {
                            "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                            "axis_direction_xyz": [0.0, 0.0, 1.0],
                            "angle_deg": angle,
                        }
                    }
                )

    def test_removing_the_donor_is_not_a_copy(self) -> None:
        with self.assertRaises(CopyPlacementError) as caught:
            read_rotation_copies(
                {
                    "rotation_copies": {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "angle_deg": 90.0,
                        "keep_original": False,
                    }
                }
            )

        self.assertIn("keep_original", str(caught.exception))

    def test_an_axis_without_a_direction_is_refused_rather_than_assumed(self) -> None:
        with self.assertRaises(CopyPlacementError):
            read_rotation_copies(
                {
                    "rotation_copies": {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "angle_deg": 90.0,
                    }
                }
            )

    def test_a_zero_length_axis_is_refused(self) -> None:
        with self.assertRaises(CopyPlacementError):
            read_rotation_copies(
                {
                    "rotation_copies": {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 0.0],
                        "angle_deg": 90.0,
                    }
                }
            )


class DonorInterferenceReliefTests(unittest.TestCase):
    """Material a copy shares with its own donor is merged, up to a boundary.

    The boundary is stated exactly by the two cubes below: a copy displaced by
    half its own length shares exactly half its volume with the donor, adds
    exactly as much material as it restates, and is refused; displaced further
    it adds more than it restates and the pair is merged.  Nothing between the
    two cases is tuned -- the majority of the copy's own volume is the whole
    criterion.
    """

    def setUp(self) -> None:
        self.donor = _box(
            (_CUBE_SIDE_MM, _CUBE_SIDE_MM, _CUBE_SIDE_MM),
            (0.0, 0.0, 0.0),
        )
        self.root = _compound(self.donor)

    def _shift(self, distance: float) -> Any:
        step = _copy_step(
            {"translations_xyz_mm": [[distance, 0.0, 0.0]]},
            self.root,
        )
        return execute_generic_copy(self.root, step)

    def test_a_copy_that_adds_more_than_it_restates_is_merged(self) -> None:
        execution = self._shift(_CUBE_SIDE_MM / 2.0 + 0.1)

        applied = execution.step_result.applied_parameters
        self.assertEqual(applied["interference_policy"], "merge_shared_donor_material")
        relief = cast(list[Any], applied["interference_relief"])
        self.assertEqual(len(relief), 1)
        self.assertEqual(relief[0]["relief"], "fused_with_donor")
        self.assertAlmostEqual(relief[0]["donor_overlap_mm3"], 490.0, places=6)
        self.assertAlmostEqual(relief[0]["new_material_mm3"], 510.0, places=6)
        self.assertEqual(execution.expected_solids, 1)
        self.assertEqual(len(execution.candidate.Solids()), 1)
        self.assertAlmostEqual(
            float(execution.candidate.Volume()),
            _CUBE_VOLUME_MM3 + 510.0,
            places=6,
        )

    def test_a_copy_that_restates_as_much_as_it_adds_is_refused(self) -> None:
        with self.assertRaises(CatalogExecutionError) as caught:
            self._shift(_CUBE_SIDE_MM / 2.0)

        message = str(caught.exception)
        self.assertIn("overlaps its source by 500.000000 mm3", message)
        self.assertIn("adds only 500.000000 mm3", message)

    def test_a_copy_placed_on_its_donor_is_refused(self) -> None:
        with self.assertRaises(CatalogExecutionError) as caught:
            self._shift(1e-9)

        self.assertIn("overlaps its source", str(caught.exception))

    def test_a_copy_clear_of_its_donor_is_published_unmerged(self) -> None:
        execution = self._shift(_CUBE_SIDE_MM * 2.0)

        applied = execution.step_result.applied_parameters
        self.assertEqual(applied["relieved_copy_count"], 0)
        self.assertEqual(execution.expected_solids, 2)
        self.assertEqual(len(execution.candidate.Solids()), 2)

    def test_a_rotation_copy_sharing_the_axis_material_is_merged(self) -> None:
        # A bar crossing the rotation axis meets every rotated instance of
        # itself there; that shared material is a hub, not a placement error.
        crossbar = _box((80.0, 6.0, 6.0), (0.0, 0.0, 0.0))
        root = _compound(crossbar)
        step = _copy_step(
            {
                "rotation_copies": [
                    {
                        "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                        "axis_direction_xyz": [0.0, 0.0, 1.0],
                        "angle_deg": 90.0,
                    }
                ]
            },
            root,
        )

        execution = execute_generic_copy(root, step)

        relief = cast(
            list[Any],
            execution.step_result.applied_parameters["interference_relief"],
        )
        self.assertEqual(len(relief), 1)
        self.assertAlmostEqual(
            relief[0]["donor_overlap_mm3"], 6.0 * 6.0 * 6.0, places=6
        )
        self.assertEqual(execution.expected_solids, 1)
        self.assertTrue(execution.candidate.isValid())
        self.assertAlmostEqual(
            float(execution.candidate.Volume()),
            2.0 * 80.0 * 6.0 * 6.0 - 6.0**3,
            places=6,
        )

    def test_allow_overlap_still_publishes_the_copies_untouched(self) -> None:
        step = _copy_step(
            {
                "translations_xyz_mm": [[_CUBE_SIDE_MM / 2.0, 0.0, 0.0]],
                "allow_overlap": True,
            },
            self.root,
        )

        execution = execute_generic_copy(self.root, step)

        self.assertEqual(execution.expected_solids, 2)
        self.assertEqual(
            execution.step_result.applied_parameters["interference_policy"],
            "allowed_by_step",
        )


class ForeignBodyInterferenceTests(unittest.TestCase):
    """Relief never loosens the rule for a body that is not the donor."""

    def setUp(self) -> None:
        self.host = _box((100.0, 100.0, 10.0), (0.0, 0.0, 0.0))
        self.embedded = _box(
            (_CUBE_SIDE_MM, _CUBE_SIDE_MM, _CUBE_SIDE_MM),
            (0.0, 0.0, 9.0),
        )
        self.root = _compound(self.host, self.embedded)

    def test_a_copy_that_reproduces_the_donors_own_contact_is_published(self) -> None:
        resolution = resolve_copy_interference(
            [self.host, self.embedded],
            [(self.embedded, self.embedded.translate((20.0, 0.0, 0.0)))],
        )

        self.assertEqual(resolution.relief_records, ())
        self.assertEqual(len(resolution.solids), 3)

    def test_a_copy_that_sinks_deeper_than_its_donor_is_refused(self) -> None:
        with self.assertRaises(CopyPlacementError) as caught:
            resolve_copy_interference(
                [self.host, self.embedded],
                [(self.embedded, self.embedded.translate((20.0, 0.0, -1.0)))],
            )

        self.assertIn("the source feature did not establish", str(caught.exception))

    def test_a_copy_swallowed_by_a_foreign_body_is_refused(self) -> None:
        swallowed = self.embedded.translate((20.0, 0.0, -9.0))
        self.assertAlmostEqual(
            float(self.host.intersect(swallowed).Volume()),
            _CUBE_VOLUME_MM3,
            places=6,
        )

        with self.assertRaises(CopyPlacementError):
            resolve_copy_interference(
                [self.host, self.embedded],
                [(self.embedded, swallowed)],
            )


class RotationCopyGeometryTests(unittest.TestCase):
    """The placement record is the transform it claims to be."""

    def test_the_record_rotates_a_point_by_the_declared_angle(self) -> None:
        placement = RotationCopy(
            axis_start_xyz_mm=(0.0, 6.35, 0.0),
            axis_direction_xyz=(0.0, 1.0, 0.0),
            angle_deg=120.0,
        )
        probe = _box((2.0, 2.0, 2.0), (0.0, 6.35, 100.0))

        placed = placement.place(probe)

        center = placed.Center()
        self.assertAlmostEqual(
            float(center.x), 100.0 * math.sin(math.radians(120.0)), places=6
        )
        self.assertAlmostEqual(float(center.y), 6.35, places=6)
        self.assertAlmostEqual(
            float(center.z), 100.0 * math.cos(math.radians(120.0)), places=6
        )


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    unittest.main()
