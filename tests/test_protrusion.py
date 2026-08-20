"""Directional extents, leads, and elongation published as source evidence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad.models import EditTask
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import (
    PLANNER_ELONGATED_LIMIT,
    build_source_inventory,
)
from src.harnesses.neuralcad.protrusion import (
    ELONGATED_ASPECT_RATIO,
    RANKED_PER_DIRECTION,
    ProtrusionAnalysis,
    directional_extremes,
    solid_extents,
    source_protrusion_analysis,
)

PUBLIC_BREPS = Path(__file__).resolve().parents[1] / "data/edit_192_external/breps"
COFFEE_MACHINE = PUBLIC_BREPS / "B7A2N74ZJBF9MZHU_1770174182.8249135.step"
"""Request 22's source: the 140 mm portafilter post leads +Z by 82 mm."""


def _task(path: Path, instruction: str = "Extend the protruding part.") -> EditTask:
    return EditTask(request_id="protrusion", instruction=instruction, step_path=path)


def _export(path: Path, shapes: list[cq.Shape]) -> Path:
    compound = cq.Compound.makeCompound(shapes)
    cq.exporters.export(cast(cq.Shape, compound), str(path))
    return path


def _block(
    size: tuple[float, float, float], at: tuple[float, float, float]
) -> cq.Shape:
    solid = cq.Workplane("XY").box(*size).val()
    return cast(cq.Shape, solid).translate(cq.Vector(*at))


def _root(step: Path) -> cq.Shape:
    return cast(cq.Shape, cq.importers.importStep(str(step)).val())


def _lead(analysis: ProtrusionAnalysis, direction: str) -> tuple[str, float]:
    entry = next(item for item in analysis.directions if item.direction == direction)
    return entry.lead_handle, entry.lead_over_next_mm


class PlateAndPostTests(unittest.TestCase):
    """A 100 x 100 x 10 plate with an 8 x 8 x 60 post standing on it."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-protrusion-")
        self.root = Path(self.temporary.name)
        self.step = _export(
            self.root / "plate_and_post.step",
            [
                _block((100.0, 100.0, 10.0), (0.0, 0.0, 0.0)),
                _block((8.0, 8.0, 60.0), (0.0, 0.0, 35.0)),
            ],
        )
        self.analysis = source_protrusion_analysis(str(self.step), "b" * 64)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_the_post_leads_plus_z_by_its_own_free_length(self) -> None:
        handle, lead = _lead(self.analysis, "+z")
        post = self.analysis.by_handle[handle]
        self.assertEqual(post.size_xyz_mm, (8.0, 8.0, 60.0))
        self.assertAlmostEqual(lead, 60.0, places=3)

    def test_the_plate_leads_sideways_and_is_reported_with_its_box(self) -> None:
        """The lead is a measurement, not a verdict that the plate sticks out.

        An earlier draft applied a threshold and duly called this plate a
        protrusion along +X, which is exactly backwards.  Publishing the lead
        beside the leading solid's box lets a reader see 46 mm of lead on a
        100 x 100 x 10 slab and read it as "the plate is simply wider".
        """

        handle, lead = _lead(self.analysis, "+x")
        plate = self.analysis.by_handle[handle]
        self.assertEqual(plate.size_xyz_mm, (100.0, 100.0, 10.0))
        self.assertAlmostEqual(lead, 46.0, places=3)

    def test_the_post_is_the_only_elongated_solid(self) -> None:
        elongated = self.analysis.elongated_handles()
        self.assertEqual(len(elongated), 1)
        post = self.analysis.by_handle[elongated[0]]
        self.assertEqual(post.elongation_axis, "z")
        self.assertGreaterEqual(post.aspect_ratio, ELONGATED_ASPECT_RATIO)

    def test_extent_and_centroid_rankings_are_published_separately(self) -> None:
        entry = next(
            item for item in self.analysis.directions if item.direction == "+z"
        )
        self.assertEqual(len(entry.ranked_by_extent), 2)
        self.assertEqual(entry.ranked_by_extent[0], entry.lead_handle)
        self.assertEqual(entry.ranked_by_centroid[0], entry.lead_handle)

    def test_the_rankings_are_capped(self) -> None:
        step = _export(
            self.root / "many.step",
            [_block((5.0, 5.0, 5.0), (10.0 * index, 0.0, 0.0)) for index in range(8)],
        )
        analysis = source_protrusion_analysis(str(step), "c" * 64)
        for entry in analysis.directions:
            self.assertLessEqual(len(entry.ranked_by_extent), RANKED_PER_DIRECTION)
            self.assertLessEqual(len(entry.ranked_by_centroid), RANKED_PER_DIRECTION)


class NothingToSayTests(unittest.TestCase):
    """Nothing to say means the key is absent, not present and empty."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-protrusion-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_a_single_solid_part_publishes_nothing(self) -> None:
        step = _export(self.root / "one.step", [_block((10.0, 10.0, 10.0), (0, 0, 0))])
        task = _task(step)
        inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        self.assertNotIn("directional_protrusions", inventory)
        self.assertNotIn("elongated_solids", inventory)

    def test_a_single_solid_part_has_no_directional_entries(self) -> None:
        step = _export(self.root / "one.step", [_block((10.0, 10.0, 10.0), (0, 0, 0))])
        self.assertEqual(directional_extremes(solid_extents(_root(step))), ())

    def test_two_solids_sharing_one_box_publish_nothing(self) -> None:
        # Concentric boxes: no solid's box reaches past the other's anywhere,
        # so every lead is zero and there is nothing worth transmitting.
        step = _export(
            self.root / "concentric.step",
            [
                _block((20.0, 20.0, 20.0), (0.0, 0.0, 0.0)),
                _block((20.0, 20.0, 20.0), (0.0, 0.0, 0.0)),
            ],
        )
        task = _task(step)
        inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        self.assertNotIn("directional_protrusions", inventory)

    def test_a_stacked_pair_reports_its_lead_without_calling_it_a_protrusion(
        self,
    ) -> None:
        step = _export(
            self.root / "stack.step",
            [
                _block((20.0, 20.0, 10.0), (0.0, 0.0, -5.0)),
                _block((20.0, 20.0, 10.0), (0.0, 0.0, 5.0)),
            ],
        )
        task = _task(step)
        inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        entries = inventory["directional_protrusions"]
        assert isinstance(entries, list)
        upward = next(item for item in entries if item["direction"] == "+z")
        leader = upward["farthest_solid"]
        assert isinstance(leader, dict)
        self.assertAlmostEqual(cast(float, leader["lead_over_next_mm"]), 10.0, places=3)
        # The box is as wide as the whole part, which is how a reader tells this
        # from a spike without the block having to decide for them.
        self.assertEqual(leader["size_xyz_mm"], [20.0, 20.0, 10.0])
        self.assertNotIn("elongated_solids", inventory)


@unittest.skipUnless(COFFEE_MACHINE.is_file(), "public benchmark source required")
class CoffeeMachineProtrusionTests(unittest.TestCase):
    """The measurement that names request 22's target without a vision model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.task = _task(
            COFFEE_MACHINE,
            "Prolong black lever sticking out to the front by 5cm.",
        )
        cls.snapshot = inspect_step(cls.task)
        cls.analysis = source_protrusion_analysis(
            cls.snapshot.source_path,
            cls.snapshot.source_sha256,
        )

    def test_the_plus_z_leader_is_the_solid_the_reference_edit_moves(self) -> None:
        entry = next(
            item for item in self.analysis.directions if item.direction == "+z"
        )
        post = self.analysis.by_handle[entry.lead_handle]
        self.assertEqual(post.size_xyz_mm, (29.24, 29.24, 140.0))
        self.assertAlmostEqual(entry.lead_over_next_mm, 82.0, places=3)
        # Farthest by box and farthest by centre of mass agree on it, so the
        # 56 solids of this part collapse to one along the requested direction.
        self.assertEqual(entry.ranked_by_extent[0], entry.lead_handle)
        self.assertEqual(entry.ranked_by_centroid[0], entry.lead_handle)

    def test_the_post_survives_the_per_axis_elongation_cap(self) -> None:
        """A global cap would bury it behind twenty 218 mm wires."""

        inventory = build_source_inventory(self.task, self.snapshot, mode="compact")
        groups = inventory["elongated_solids"]
        assert isinstance(groups, list)
        z_group = next(item for item in groups if item["elongation_axis"] == "z")
        members = z_group["solids"]
        assert isinstance(members, list)
        self.assertLessEqual(len(members), PLANNER_ELONGATED_LIMIT)
        self.assertIn("S032", [item["source_ref"] for item in members])
        # Dimensions are not repeated here; solid_groups already carries them.
        self.assertEqual(set(members[0]), {"source_ref", "aspect_ratio"})
        x_group = next(item for item in groups if item["elongation_axis"] == "x")
        self.assertGreater(cast(int, x_group["count"]), PLANNER_ELONGATED_LIMIT)

    def test_the_block_never_leaks_a_source_handle(self) -> None:
        rendered = repr(
            build_source_inventory(self.task, self.snapshot, mode="compact")
        )
        for feature in self.snapshot.features:
            self.assertNotIn(feature.handle, rendered)


if __name__ == "__main__":
    unittest.main()
