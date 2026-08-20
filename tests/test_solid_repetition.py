"""Repeated-solid families: matching, placement guards, and the evidence block."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad.models import (
    EditTask,
    SolidPlacementOption,
    SolidRepetitionFamily,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import build_source_inventory
from src.harnesses.neuralcad.solid_repetition import (
    MAX_SOLIDS_CONSIDERED,
    PLANNER_REPETITION_LIMIT,
    solid_repetition_families,
    solid_repetition_payload,
)


def _task(path: Path, request_id: str) -> EditTask:
    return EditTask(
        request_id=request_id,
        instruction="Add another instance of the repeated feature.",
        step_path=path,
    )


def _blade(
    *,
    angle_deg: float,
    length: float = 30.0,
    height: float = 8.0,
    inner: float = 12.0,
) -> cq.Shape:
    """One radial blade sitting outward from the Z axis at ``angle_deg``."""

    blade = (
        cq.Workplane("XY")
        .box(length, 6.0, height)
        .translate((inner + length / 2.0, 0.0, 0.0))
        .val()
    )
    return cast(cq.Shape, blade).rotate(
        cq.Vector(0.0, 0.0, 0.0), cq.Vector(0.0, 0.0, 1.0), angle_deg
    )


def _export(path: Path, shapes: list[cq.Shape]) -> Path:
    compound = cq.Compound.makeCompound(shapes)
    cq.exporters.export(cast(cq.Shape, compound), str(path))
    return path


def _rotor(path: Path, angles: tuple[float, ...] = (0.0, 90.0)) -> Path:
    hub = cast(cq.Shape, cq.Workplane("XY").circle(10.0).extrude(8.0).val())
    return _export(path, [hub, *(_blade(angle_deg=angle) for angle in angles)])


def _uneven_rotor(path: Path) -> Path:
    """Two blades of different volume that still reach the same radius."""

    hub = cast(cq.Shape, cq.Workplane("XY").circle(10.0).extrude(8.0).val())
    return _export(
        path,
        [
            hub,
            _blade(angle_deg=0.0, height=8.0),
            _blade(angle_deg=90.0, height=11.0),
        ],
    )


def _two_unrelated_solids(path: Path) -> Path:
    left = cast(cq.Shape, cq.Workplane("XY").box(10.0, 10.0, 10.0).val())
    right = cast(
        cq.Shape,
        cq.Workplane("XY").box(3.0, 40.0, 2.0).translate((40.0, 0.0, 0.0)).val(),
    )
    return _export(path, [left, right])


def _many_solids(path: Path) -> Path:
    count = MAX_SOLIDS_CONSIDERED + 2
    shapes = [
        cast(
            cq.Shape,
            cq.Workplane("XY")
            .box(4.0, 4.0, 4.0)
            .translate(
                (
                    30.0 * math.cos(2.0 * math.pi * index / count),
                    30.0 * math.sin(2.0 * math.pi * index / count),
                    0.0,
                )
            )
            .val(),
        )
        for index in range(count)
    ]
    return _export(path, shapes)


def _root(path: Path) -> cq.Shape:
    return cast(cq.Shape, cq.importers.importStep(str(path)).val())


def _family(
    family_id: str,
    *,
    members: tuple[str, ...] = ("solid:0001:aaaaaaaaaa", "solid:0002:bbbbbbbbbb"),
    radial: float = 40.0,
) -> SolidRepetitionFamily:
    return SolidRepetitionFamily(
        family_id=family_id,
        match_basis="congruent_volume_area_moments",
        member_handles=members,
        axis_direction_xyz=(0.0, 0.0, 1.0),
        axis_point_xyz_mm=(0.0, 0.0, 0.0),
        existing_angles_deg=(0.0, 90.0),
        radial_extent_mm=radial,
        source_asymmetry_deg=180.0,
        placements=(
            SolidPlacementOption(
                added_count=1,
                placed_angles_deg=(225.0,),
                residual_asymmetry_deg=30.0,
            ),
        ),
    )


class MatchingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-repeat-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_two_congruent_blades_form_one_family(self) -> None:
        families = solid_repetition_families(_root(_rotor(self.root / "rotor.step")))
        self.assertEqual(len(families), 1)
        family = families[0]
        self.assertEqual(family.family_id, "SR01")
        self.assertEqual(family.match_basis, "congruent_volume_area_moments")
        self.assertEqual(len(family.member_handles), 2)
        self.assertEqual(family.axis_direction_xyz, (0.0, 0.0, 1.0))
        self.assertTrue(family.placements)

    def test_blades_of_different_volume_still_match_on_radial_extent(self) -> None:
        families = solid_repetition_families(
            _root(_uneven_rotor(self.root / "uneven.step"))
        )
        self.assertEqual(len(families), 1)
        self.assertEqual(families[0].match_basis, "coaxial_radial_extent")
        self.assertEqual(len(families[0].member_handles), 2)

    def test_two_unrelated_solids_are_not_a_family(self) -> None:
        self.assertEqual(
            solid_repetition_families(
                _root(_two_unrelated_solids(self.root / "unrelated.step"))
            ),
            (),
        )

    def test_a_single_solid_is_not_a_family(self) -> None:
        path = self.root / "one.step"
        cq.exporters.export(
            cast(cq.Shape, cq.Workplane("XY").box(10.0, 10.0, 10.0).val()), str(path)
        )
        self.assertEqual(solid_repetition_families(_root(path)), ())

    def test_a_crowded_assembly_is_left_alone(self) -> None:
        """Above the solid budget the search is not attempted at all."""

        self.assertEqual(
            solid_repetition_families(_root(_many_solids(self.root / "many.step"))),
            (),
        )

    def test_detection_is_reproducible(self) -> None:
        first = solid_repetition_families(_root(_rotor(self.root / "a.step")))
        second = solid_repetition_families(_root(_rotor(self.root / "b.step")))
        self.assertEqual(first, second)


class PlacementGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-repeat-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_every_published_count_improves_on_the_source(self) -> None:
        families = solid_repetition_families(_root(_rotor(self.root / "rotor.step")))
        family = families[0]
        self.assertTrue(family.placements)
        for option in family.placements:
            self.assertLess(
                option.residual_asymmetry_deg,
                family.source_asymmetry_deg,
                msg=f"added_count {option.added_count} does not improve symmetry",
            )

    def test_a_third_blade_bisects_the_widest_gap(self) -> None:
        families = solid_repetition_families(
            _root(_rotor(self.root / "rotor.step", angles=(0.0, 90.0)))
        )
        first = next(
            option for option in families[0].placements if option.added_count == 1
        )
        self.assertEqual(len(first.placed_angles_deg), 1)
        angle = first.placed_angles_deg[0] % 360.0
        self.assertGreater(angle, 90.0)
        self.assertLess(angle, 360.0)


class PayloadTests(unittest.TestCase):
    def test_members_are_named_by_public_solid_references(self) -> None:
        payload = solid_repetition_payload(
            (_family("SR01"),),
            {
                "solid:0001:aaaaaaaaaa": "S001",
                "solid:0002:bbbbbbbbbb": "S002",
            },
        )
        self.assertEqual(payload[0]["member_source_refs"], ["S001", "S002"])
        self.assertNotIn("member_handles", payload[0])
        self.assertNotIn("aaaaaaaaaa", repr(payload))

    def test_a_family_without_public_references_is_dropped(self) -> None:
        self.assertEqual(solid_repetition_payload((_family("SR01"),), {}), [])

    def test_the_payload_is_capped(self) -> None:
        families = tuple(
            _family(f"SR{index:02d}", radial=float(50 - index)) for index in range(1, 9)
        )
        references = {
            "solid:0001:aaaaaaaaaa": "S001",
            "solid:0002:bbbbbbbbbb": "S002",
        }
        self.assertEqual(
            len(solid_repetition_payload(families, references)),
            PLANNER_REPETITION_LIMIT,
        )
        self.assertEqual(
            len(solid_repetition_payload(families, references, limit=2)), 2
        )

    def test_placement_options_reach_the_payload(self) -> None:
        payload = solid_repetition_payload(
            (_family("SR01"),),
            {
                "solid:0001:aaaaaaaaaa": "S001",
                "solid:0002:bbbbbbbbbb": "S002",
            },
        )
        self.assertEqual(
            payload[0]["placement_by_added_count"],
            [
                {
                    "added_count": 1,
                    "placed_angles_deg": [225.0],
                    "regularity_placement_deg": 30.0,
                }
            ],
        )


class PlannerEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-repeat-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_the_inventory_carries_the_repeated_solid_block(self) -> None:
        task = _task(_rotor(self.root / "rotor.step"), "rotor")
        inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        block = inventory["repeated_solid_families"]
        assert isinstance(block, list)
        entry = block[0]
        assert isinstance(entry, dict)
        self.assertEqual(entry["member_count"], 2)
        self.assertIn("rotation_axis_direction_xyz", entry)
        self.assertIn("repeated_solid_families_note", inventory)

    def test_the_existing_solid_group_signature_is_untouched(self) -> None:
        task = _task(_rotor(self.root / "rotor.step"), "rotor")
        inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        groups = inventory["solid_groups"]
        assert isinstance(groups, list)
        for group in groups:
            assert isinstance(group, dict)
            self.assertEqual(
                set(group),
                {
                    "group_ref",
                    "count",
                    "geometry_type",
                    "bbox_size_xyz_mm",
                    "volume_mm3_each",
                    "face_count_each",
                    "instances",
                },
            )

    def test_a_part_without_repetition_keeps_the_key_absent(self) -> None:
        task = _task(_two_unrelated_solids(self.root / "plain.step"), "plain")
        inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        self.assertNotIn("repeated_solid_families", inventory)
        self.assertNotIn("repeated_solid_families_note", inventory)

    def test_the_block_never_leaks_a_source_handle(self) -> None:
        task = _task(_rotor(self.root / "rotor.step"), "rotor")
        snapshot = inspect_step(task)
        rendered = repr(build_source_inventory(task, snapshot, mode="compact"))
        for feature in snapshot.features:
            self.assertNotIn(feature.handle, rendered)


if __name__ == "__main__":
    unittest.main()
