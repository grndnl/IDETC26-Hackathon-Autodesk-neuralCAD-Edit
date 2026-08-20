"""Repeated-feature periodicity: detection, ranking, and the evidence block."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad.models import CircularEdge, EditTask, PeriodicFamily
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.periodicity import (
    PLANNER_PERIODIC_LIMIT,
    dominant_rotational_orders,
    periodic_families,
    periodic_family_payload,
)
from src.harnesses.neuralcad.planner_evidence import build_source_inventory


def _task(path: Path, request_id: str) -> EditTask:
    return EditTask(
        request_id=request_id,
        instruction="Reshape the repeated feature.",
        step_path=path,
    )


def _bolt_circle(path: Path, *, count: int, ring: float = 20.0) -> Path:
    points = [
        (
            ring * math.cos(2.0 * math.pi * index / count),
            ring * math.sin(2.0 * math.pi * index / count),
        )
        for index in range(count)
    ]
    plate = (
        cq.Workplane("XY")
        .box(60.0, 60.0, 6.0)
        .faces(">Z")
        .workplane()
        .pushPoints(points)
        .hole(4.0)
    )
    cq.exporters.export(cast(cq.Shape, plate.val()), str(path))
    return path


def _uneven_ring(path: Path) -> Path:
    angles = (0.0, 40.0, 130.0, 200.0, 250.0, 310.0)
    points = [
        (20.0 * math.cos(math.radians(a)), 20.0 * math.sin(math.radians(a)))
        for a in angles
    ]
    plate = (
        cq.Workplane("XY")
        .box(60.0, 60.0, 6.0)
        .faces(">Z")
        .workplane()
        .pushPoints(points)
        .hole(4.0)
    )
    cq.exporters.export(cast(cq.Shape, plate.val()), str(path))
    return path


def _hole_row(path: Path, *, count: int = 4, pitch: float = 9.0) -> Path:
    points = [((index - (count - 1) / 2.0) * pitch, 0.0) for index in range(count)]
    plate = (
        cq.Workplane("XY")
        .box(60.0, 20.0, 6.0)
        .faces(">Z")
        .workplane()
        .pushPoints(points)
        .hole(4.0)
    )
    cq.exporters.export(cast(cq.Shape, plate.val()), str(path))
    return path


def _plain_box(path: Path) -> Path:
    cq.exporters.export(
        cast(cq.Shape, cq.Workplane("XY").box(30.0, 20.0, 10.0).val()), str(path)
    )
    return path


def _ring_edges(
    *,
    count: int,
    ring: float = 20.0,
    radius: float = 2.0,
    start_deg: float = 0.0,
    height: float = 0.0,
    prefix: str = "edge",
) -> tuple[CircularEdge, ...]:
    edges = []
    for index in range(count):
        angle = math.radians(start_deg + 360.0 * index / count)
        edges.append(
            CircularEdge(
                handle=f"{prefix}:{index:04d}",
                radius_mm=radius,
                center_xyz_mm=(
                    round(ring * math.cos(angle), 6),
                    round(ring * math.sin(angle), 6),
                    height,
                ),
                axis_direction_xyz=(0.0, 0.0, 1.0),
                sweep_deg=360.0,
            )
        )
    return tuple(edges)


def _row_edges(
    *, count: int, pitch: float = 9.0, radius: float = 2.0
) -> tuple[CircularEdge, ...]:
    return tuple(
        CircularEdge(
            handle=f"edge:{index:04d}",
            radius_mm=radius,
            center_xyz_mm=(index * pitch, 0.0, 0.0),
            axis_direction_xyz=(0.0, 0.0, 1.0),
            sweep_deg=360.0,
        )
        for index in range(count)
    )


def _family(
    family_id: str,
    *,
    order: int,
    members: int = 6,
    ring: float = 20.0,
    radius: float = 2.0,
) -> PeriodicFamily:
    return PeriodicFamily(
        family_id=family_id,
        kind="rotational",
        order=order,
        member_handles=tuple(f"edge:{index:04d}" for index in range(members)),
        member_radius_mm=radius,
        axis_direction_xyz=(0.0, 0.0, 1.0),
        axis_point_xyz_mm=(0.0, 0.0, 0.0),
        reference_direction_xyz=(1.0, 0.0, 0.0),
        ring_radius_mm=ring,
        pitch_deg=360.0 / order,
        phase_deg=0.0,
        regularity=1.0,
    )


class RotationalDetectionTests(unittest.TestCase):
    def test_a_six_hole_bolt_circle_reports_order_six(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-period-") as raw:
            snapshot = inspect_step(
                _task(_bolt_circle(Path(raw) / "six.step", count=6), "six")
            )
        rings = [
            family
            for family in snapshot.periodic_families
            if family.kind == "rotational"
        ]
        self.assertTrue(rings)
        best = rings[0]
        self.assertEqual(best.order, 6)
        self.assertEqual(len(best.member_handles), 12)
        self.assertEqual(best.member_radius_mm, 2.0)
        assert best.ring_radius_mm is not None
        self.assertAlmostEqual(best.ring_radius_mm, 20.0, places=6)
        assert best.pitch_deg is not None
        self.assertAlmostEqual(best.pitch_deg, 60.0, places=6)
        self.assertEqual(best.axis_direction_xyz, (0.0, 0.0, 1.0))
        self.assertGreaterEqual(best.regularity, 0.999)

    def test_the_fundamental_order_wins_over_its_multiples(self) -> None:
        """A 6-fold ring seen twice per position is order 6, not order 12."""

        edges = _ring_edges(count=6, height=0.0) + _ring_edges(
            count=6, height=6.0, prefix="other"
        )
        families = periodic_families(edges)
        self.assertEqual(len(families), 1)
        self.assertEqual(families[0].order, 6)
        self.assertEqual(len(families[0].member_handles), 12)

    def test_an_uneven_ring_is_not_reported(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-period-") as raw:
            snapshot = inspect_step(
                _task(_uneven_ring(Path(raw) / "uneven.step"), "uneven")
            )
        self.assertEqual(
            [f for f in snapshot.periodic_families if f.kind == "rotational"], []
        )

    def test_an_incomplete_orbit_is_not_reported(self) -> None:
        """Five holes on a six-fold pitch do not claim a six-fold pattern."""

        edges = tuple(edge for edge in _ring_edges(count=6) if edge.handle[-1] != "5")
        self.assertEqual(periodic_families(edges), ())

    def test_two_circles_are_not_a_pattern(self) -> None:
        self.assertEqual(periodic_families(_ring_edges(count=2)), ())

    def test_a_mirror_pair_is_not_promoted_to_its_own_multiple(self) -> None:
        """Two circles seen twice are 2-fold, not 4-fold, so nothing is published."""

        edges = _ring_edges(count=2) + _ring_edges(count=2, height=5.0, prefix="b")
        self.assertEqual(
            [f for f in periodic_families(edges) if f.kind == "rotational"], []
        )

    def test_phase_follows_a_rotation_of_the_whole_ring(self) -> None:
        base = periodic_families(_ring_edges(count=6))[0]
        turned = periodic_families(_ring_edges(count=6, start_deg=20.0))[0]
        assert base.phase_deg is not None and turned.phase_deg is not None
        self.assertAlmostEqual((turned.phase_deg - base.phase_deg) % 60.0, 20.0, 4)
        self.assertEqual(base.reference_direction_xyz, turned.reference_direction_xyz)

    def test_rings_of_different_radius_are_separate_families(self) -> None:
        edges = _ring_edges(count=6, radius=2.0) + _ring_edges(
            count=4, radius=3.0, ring=30.0, prefix="b"
        )
        families = periodic_families(edges)
        self.assertEqual([family.order for family in families], [6, 4])
        self.assertEqual([family.family_id for family in families], ["PF01", "PF02"])

    def test_detection_is_independent_of_input_order(self) -> None:
        edges = list(_ring_edges(count=6))
        self.assertEqual(
            periodic_families(edges), periodic_families(list(reversed(edges)))
        )


class LinearDetectionTests(unittest.TestCase):
    def test_a_row_of_holes_reports_one_station_per_hole(self) -> None:
        """Four through holes give eight rims but four stations."""

        with tempfile.TemporaryDirectory(prefix="neuralcad-period-") as raw:
            snapshot = inspect_step(
                _task(_hole_row(Path(raw) / "row.step", count=4, pitch=9.0), "row")
            )
        linear = [
            family for family in snapshot.periodic_families if family.kind == "linear"
        ]
        self.assertTrue(linear)
        best = linear[0]
        self.assertEqual(best.order, 4)
        self.assertEqual(len(best.member_handles), 8)
        assert best.pitch_mm is not None
        self.assertAlmostEqual(best.pitch_mm, 9.0, places=6)
        self.assertEqual(best.axis_direction_xyz, (1.0, 0.0, 0.0))

    def test_a_single_plane_row_reports_the_pitch(self) -> None:
        family = periodic_families(_row_edges(count=4, pitch=9.0))[0]
        self.assertEqual(family.kind, "linear")
        self.assertEqual(family.order, 4)
        assert family.pitch_mm is not None
        self.assertAlmostEqual(family.pitch_mm, 9.0, places=6)
        self.assertEqual(family.axis_direction_xyz, (1.0, 0.0, 0.0))

    def test_uneven_spacing_is_not_a_linear_family(self) -> None:
        edges = _row_edges(count=3)
        moved = (
            edges[0],
            edges[1].model_copy(update={"center_xyz_mm": (13.0, 0.0, 0.0)}),
            edges[2],
        )
        self.assertEqual(periodic_families(moved), ())

    def test_a_box_has_no_periodic_family(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-period-") as raw:
            snapshot = inspect_step(_task(_plain_box(Path(raw) / "box.step"), "box"))
        self.assertEqual(snapshot.periodic_families, ())


class RankingAndPayloadTests(unittest.TestCase):
    def test_highest_order_ranks_first(self) -> None:
        edges = _ring_edges(count=8, radius=1.0) + _ring_edges(
            count=3, radius=5.0, ring=30.0, prefix="b"
        )
        self.assertEqual([f.order for f in periodic_families(edges)], [8, 3])

    def test_the_payload_is_capped(self) -> None:
        families = tuple(
            _family(f"PF{index:02d}", order=index + 3) for index in range(1, 20)
        )
        self.assertEqual(len(periodic_family_payload(families)), PLANNER_PERIODIC_LIMIT)
        self.assertEqual(len(periodic_family_payload(families, limit=2)), 2)

    def test_coincident_families_collapse_to_one_entry(self) -> None:
        """A sprocket detects its 27-fold pattern once per blend radius."""

        families = tuple(
            _family(f"PF{index:02d}", order=27, ring=54.698) for index in range(1, 6)
        ) + (_family("PF06", order=8, ring=15.228),)
        payload = periodic_family_payload(families)
        self.assertEqual([entry["order"] for entry in payload], [27, 8])
        self.assertEqual(payload[0]["coincident_family_count"], 5)
        self.assertNotIn("coincident_family_count", payload[1])

    def test_the_payload_withholds_handles(self) -> None:
        payload = periodic_family_payload((_family("PF01", order=6),))
        self.assertNotIn("member_handles", payload[0])
        self.assertEqual(payload[0]["member_count"], 6)
        self.assertEqual(payload[0]["order"], 6)
        self.assertEqual(payload[0]["pitch_deg"], 60.0)

    def test_dominant_orders_are_keyed_by_axis_and_ring(self) -> None:
        families = (
            _family("PF01", order=6, ring=20.0),
            _family("PF02", order=3, ring=20.0),
        )
        self.assertEqual(
            dominant_rotational_orders(families), {((0.0, 0.0, 1.0), 20): 6}
        )


class PlannerEvidenceTests(unittest.TestCase):
    def test_the_inventory_carries_the_periodic_block(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-period-") as raw:
            task = _task(_bolt_circle(Path(raw) / "six.step", count=6), "six")
            inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        families = inventory["periodic_feature_families"]
        assert isinstance(families, list)
        entry = families[0]
        assert isinstance(entry, dict)
        self.assertEqual(entry["kind"], "rotational")
        self.assertEqual(entry["order"], 6)
        self.assertIn("periodic_feature_families_note", inventory)

    def test_a_part_without_patterns_keeps_the_key_absent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-period-") as raw:
            task = _task(_plain_box(Path(raw) / "box.step"), "box")
            inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        self.assertNotIn("periodic_feature_families", inventory)
        self.assertNotIn("periodic_feature_families_note", inventory)

    def test_the_block_never_leaks_a_source_handle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-period-") as raw:
            task = _task(_bolt_circle(Path(raw) / "six.step", count=6), "six")
            snapshot = inspect_step(task)
            rendered = repr(build_source_inventory(task, snapshot, mode="compact"))
        for feature in snapshot.features:
            self.assertNotIn(feature.handle, rendered)


if __name__ == "__main__":
    unittest.main()
