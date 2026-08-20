"""Cylinder evidence, coaxial families, and the handle stability that guards them."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cylinder  # ty: ignore[unresolved-import]

from src.harnesses.neuralcad.bore_families import (
    AXIS_POSITION_TOLERANCE_MM,
    PLANNER_FAMILY_LIMIT,
    RADIUS_TOLERANCE_MM,
    bore_family_payload,
    canonical_direction,
    coaxial_bore_families,
    cylindrical_surface,
    cylindrical_surfaces,
)
from src.harnesses.neuralcad.models import (
    AxialInterval,
    CoaxialBoreFamily,
    CylindricalSurface,
    EditTask,
    SurfaceRole,
)
from src.harnesses.neuralcad.observer import _raw_feature, _shape_records, inspect_step
from src.harnesses.neuralcad.planner_evidence import build_source_inventory

# Handles of the clevis fixture below, recorded from the observer as it stood
# before cylinder evidence existed (commit dc89dc3).  Cylinder axes and radii are
# derived after handles are assigned, so this list must never move.
CLEVIS_HANDLES = (
    "solid:0001:c0032d0d12",
    "face:0001:f768c6d50d",
    "face:0002:4a788073dc",
    "face:0003:0107683228",
    "face:0004:1cb13fbc85",
    "face:0005:911263e492",
    "face:0006:d28e488ad1",
    "face:0007:261bb654c0",
    "face:0008:d48e214906",
    "face:0009:9ff0380965",
    "face:0010:a21ea742c3",
    "face:0011:f148d649f0",
    "face:0012:5da5ce7cb4",
    "edge:0001:86501609da",
    "edge:0002:5b65fb4332",
    "edge:0003:a156635186",
    "edge:0004:d2e5dec8fd",
    "edge:0005:ce5374fe27",
    "edge:0006:50801b7a8d",
    "edge:0007:54e2923cde",
    "edge:0008:76bbf0ba34",
    "edge:0009:ee74645b69",
    "edge:0010:ec2f85e42f",
    "edge:0011:98bee4fd0b",
    "edge:0012:ea86c0021e",
    "edge:0013:050d633a63",
    "edge:0014:a5f04dba2b",
    "edge:0015:6332f8bea8",
    "edge:0016:b5860e83c0",
    "edge:0017:83102a8921",
    "edge:0018:617d6a0629",
    "edge:0019:b3c1fa4214",
    "edge:0020:14f990324b",
    "edge:0021:e208256ceb",
    "edge:0022:b90fc897a1",
    "edge:0023:7447b58362",
    "edge:0024:ad5bd439e6",
    "edge:0025:42180ff091",
    "edge:0026:1cf435f596",
    "edge:0027:e73b195561",
    "edge:0028:fbf95bd115",
    "edge:0029:4130fa2e1b",
    "edge:0030:ff078186e8",
)


def _clevis(path: Path) -> Path:
    """Two upright slabs on one base, bored through on one shared X axis."""

    left = cq.Workplane("XY").box(6.0, 20.0, 20.0).translate((3.0, 0.0, 0.0))
    right = cq.Workplane("XY").box(6.0, 20.0, 20.0).translate((17.0, 0.0, 0.0))
    base = cq.Workplane("XY").box(20.0, 20.0, 4.0).translate((10.0, 0.0, -12.0))
    body = cast(cq.Shape, left.union(right).union(base).val())
    bore = cq.Solid.makeCylinder(
        2.5,
        40.0,
        cq.Vector(-5.0, 0.0, 0.0),
        cq.Vector(1.0, 0.0, 0.0),
    )
    cq.exporters.export(body.cut(bore), str(path))
    return path


def _plain_box(path: Path) -> Path:
    cq.exporters.export(
        cast(cq.Shape, cq.Workplane("XY").box(30.0, 20.0, 10.0).val()), str(path)
    )
    return path


def _boss_plate(path: Path) -> Path:
    """One plate carrying a standing pin, i.e. a convex cylinder."""

    plate = cq.Workplane("XY").box(20.0, 20.0, 4.0)
    pin = plate.faces(">Z").workplane().circle(3.0).extrude(10.0)
    cq.exporters.export(cast(cq.Shape, pin.val()), str(path))
    return path


def _task(path: Path, request_id: str) -> EditTask:
    return EditTask(
        request_id=request_id,
        instruction="Connect the two holes.",
        step_path=path,
    )


def _surface(
    handle: str,
    *,
    radius: float = 2.5,
    direction: tuple[float, float, float] = (1.0, 0.0, 0.0),
    point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    start: float = 0.0,
    end: float = 1.0,
    role: SurfaceRole = "bore",
    area: float = 10.0,
) -> CylindricalSurface:
    return CylindricalSurface(
        handle=handle,
        surface_role=role,
        radius_mm=radius,
        axis_direction_xyz=direction,
        axis_point_xyz_mm=point,
        axial_start_mm=start,
        axial_end_mm=end,
        area_mm2=area,
    )


def _family(
    family_id: str,
    *,
    radius: float,
    gaps: tuple[AxialInterval, ...] = (),
    span: float = 1.0,
    role: SurfaceRole = "bore",
) -> CoaxialBoreFamily:
    return CoaxialBoreFamily(
        family_id=family_id,
        surface_role=role,
        radius_mm=radius,
        diameter_mm=radius * 2.0,
        axis_direction_xyz=(1.0, 0.0, 0.0),
        axis_point_xyz_mm=(0.0, 0.0, 0.0),
        member_handles=("face:0001:aaaaaaaaaa", "face:0002:bbbbbbbbbb"),
        occupied_segments=(),
        gaps=gaps,
        total_span_mm=span,
        max_gap_mm=max((gap.length_mm for gap in gaps), default=0.0),
        total_area_mm2=1.0,
    )


def _interval(start: float, end: float) -> AxialInterval:
    return AxialInterval(
        start_mm=start,
        end_mm=end,
        length_mm=end - start,
        start_xyz_mm=(start, 0.0, 0.0),
        end_xyz_mm=(end, 0.0, 0.0),
    )


class HandleStabilityTests(unittest.TestCase):
    """Derived cylinder evidence must never move a single handle."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-bore-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_clevis_handles_match_the_pre_cylinder_evidence_observer(self) -> None:
        snapshot = inspect_step(_task(_clevis(self.root / "clevis.step"), "clevis"))
        self.assertEqual(
            tuple(feature.handle for feature in snapshot.features),
            CLEVIS_HANDLES,
        )

    def test_raw_payload_excludes_every_derived_cylinder_field(self) -> None:
        """The hash preimage and the sort key stay free of derived evidence."""

        root = cast(
            cq.Shape,
            cq.importers.importStep(str(_clevis(self.root / "raw.step"))).val(),
        )
        cylinders = [
            face
            for face in root.Faces()
            if BRepAdaptor_Surface(face.wrapped).GetType() == GeomAbs_Cylinder
        ]
        self.assertEqual(len(cylinders), 2)
        for face in cylinders:
            payload = _raw_feature("face", face)
            self.assertNotIn("radius_mm", payload)
            self.assertNotIn("direction_xyz", payload)

    def test_handles_are_reproducible_across_two_observations(self) -> None:
        first = _clevis(self.root / "one.step")
        second = _clevis(self.root / "two.step")
        self.assertEqual(
            [feature.handle for feature in inspect_step(_task(first, "a")).features],
            [feature.handle for feature in inspect_step(_task(second, "b")).features],
        )


class CylinderEvidenceTests(unittest.TestCase):
    """Cylindrical faces now carry the two numbers that define a hole."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-bore-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_cylinder_faces_report_radius_and_axis(self) -> None:
        snapshot = inspect_step(_task(_clevis(self.root / "clevis.step"), "clevis"))
        cylinders = [
            feature
            for feature in snapshot.features
            if feature.kind == "face" and feature.geometry_type == "CYLINDER"
        ]
        self.assertEqual(len(cylinders), 2)
        for feature in cylinders:
            self.assertEqual(feature.radius_mm, 2.5)
            self.assertEqual(feature.direction_xyz, (1.0, 0.0, 0.0))

    def test_planes_keep_their_normal_and_edges_keep_their_radius(self) -> None:
        snapshot = inspect_step(_task(_clevis(self.root / "clevis.step"), "clevis"))
        planes = [
            feature
            for feature in snapshot.features
            if feature.kind == "face" and feature.geometry_type == "PLANE"
        ]
        self.assertTrue(planes)
        self.assertTrue(all(item.direction_xyz is not None for item in planes))
        self.assertTrue(all(item.radius_mm is None for item in planes))
        circles = [
            feature
            for feature in snapshot.features
            if feature.kind == "edge" and feature.geometry_type == "CIRCLE"
        ]
        self.assertTrue(circles)
        self.assertTrue(all(item.radius_mm == 2.5 for item in circles))

    def test_non_cylindrical_faces_gain_nothing(self) -> None:
        snapshot = inspect_step(_task(_plain_box(self.root / "box.step"), "box"))
        faces = [feature for feature in snapshot.features if feature.kind == "face"]
        self.assertEqual(len(faces), 6)
        self.assertTrue(all(feature.radius_mm is None for feature in faces))


class AxisCanonicalisationTests(unittest.TestCase):
    def test_a_direction_and_its_negation_agree(self) -> None:
        for direction in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            flipped = tuple(-value for value in direction)
            self.assertEqual(
                canonical_direction(direction),
                canonical_direction(flipped),
                msg=f"{direction} and {flipped} must canonicalise together",
            )

    def test_the_leading_non_zero_component_is_made_positive(self) -> None:
        self.assertEqual(canonical_direction((-0.5, 0.5, 0.0)), (0.5, -0.5, 0.0))
        self.assertEqual(canonical_direction((0.0, -1.0, 0.0)), (0.0, 1.0, 0.0))

    def test_a_negatively_oriented_bore_still_canonicalises_upward(self) -> None:
        """A cylinder built along -Z reports the same axis as one along +Z."""

        with tempfile.TemporaryDirectory(prefix="neuralcad-bore-") as raw:
            path = Path(raw) / "down.step"
            plate = cast(cq.Shape, cq.Workplane("XY").box(20.0, 20.0, 10.0).val())
            bore = cq.Solid.makeCylinder(
                3.0,
                30.0,
                cq.Vector(0.0, 0.0, 15.0),
                cq.Vector(0.0, 0.0, -1.0),
            )
            cq.exporters.export(plate.cut(bore), str(path))
            snapshot = inspect_step(_task(path, "down"))
        cylinders = [
            feature
            for feature in snapshot.features
            if feature.geometry_type == "CYLINDER"
        ]
        self.assertEqual(len(cylinders), 1)
        self.assertEqual(cylinders[0].direction_xyz, (0.0, 0.0, 1.0))


class SurfaceRoleTests(unittest.TestCase):
    """Bores and bosses are told apart, and by a method the kernel agrees with."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-bore-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _roles(self, path: Path) -> list[str]:
        root = cast(cq.Shape, cq.importers.importStep(str(path)).val())
        surfaces = cylindrical_surfaces(
            [(f"face:{index:04d}", face) for index, face in enumerate(root.Faces())]
        )
        return [surface.surface_role for surface in surfaces]

    def test_a_cut_hole_is_a_bore(self) -> None:
        self.assertEqual(self._roles(_clevis(self.root / "clevis.step")), ["bore"] * 2)

    def test_a_standing_pin_is_a_boss(self) -> None:
        self.assertEqual(self._roles(_boss_plate(self.root / "boss.step")), ["boss"])

    def test_the_fast_role_test_matches_the_kernel_normal(self) -> None:
        """The frame/orientation product agrees with an evaluated face normal."""

        for builder, path in (
            (_clevis, self.root / "roles-clevis.step"),
            (_boss_plate, self.root / "roles-boss.step"),
        ):
            root = cast(cq.Shape, cq.importers.importStep(str(builder(path))).val())
            for index, face in enumerate(root.Faces()):
                adaptor = BRepAdaptor_Surface(face.wrapped)
                if adaptor.GetType() != GeomAbs_Cylinder:
                    continue
                surface = cylindrical_surface(f"face:{index:04d}", face)
                self.assertIsNotNone(surface)
                assert surface is not None
                self.assertEqual(surface.surface_role, _kernel_role(adaptor, face))


def _kernel_role(adaptor: object, face: cq.Face) -> SurfaceRole:
    """Classify by evaluating the outward normal against the radial direction."""

    surface = cast(BRepAdaptor_Surface, adaptor)
    u = 0.5 * (surface.FirstUParameter() + surface.LastUParameter())
    v = 0.5 * (surface.FirstVParameter() + surface.LastVParameter())
    sample = surface.Value(u, v)
    point = cq.Vector(sample.X(), sample.Y(), sample.Z())
    axis = surface.Cylinder().Axis()
    location = cq.Vector(axis.Location().X(), axis.Location().Y(), axis.Location().Z())
    direction = cq.Vector(
        axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()
    )
    delta = point - location
    radial = delta - direction.multiply(delta.dot(direction))
    normal = face.normalAt(point)
    return "boss" if normal.dot(radial.normalized()) > 0.0 else "bore"


class FamilyDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-bore-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_a_bored_clevis_yields_one_family_with_the_measured_gap(self) -> None:
        snapshot = inspect_step(_task(_clevis(self.root / "clevis.step"), "clevis"))
        self.assertEqual(len(snapshot.bore_families), 1)
        family = snapshot.bore_families[0]
        self.assertEqual(family.family_id, "CB01")
        self.assertEqual(family.surface_role, "bore")
        self.assertEqual(family.radius_mm, 2.5)
        self.assertEqual(family.diameter_mm, 5.0)
        self.assertEqual(family.axis_direction_xyz, (1.0, 0.0, 0.0))
        self.assertEqual(family.axis_point_xyz_mm, (0.0, 0.0, 0.0))
        self.assertEqual(len(family.member_handles), 2)
        self.assertEqual(
            [
                (segment.start_mm, segment.end_mm)
                for segment in family.occupied_segments
            ],
            [(0.0, 6.0), (14.0, 20.0)],
        )
        self.assertEqual(len(family.gaps), 1)
        self.assertEqual(family.gaps[0].length_mm, 8.0)
        self.assertEqual(family.max_gap_mm, 8.0)
        self.assertEqual(family.total_span_mm, 20.0)

    def test_gap_endpoints_land_on_the_axis(self) -> None:
        snapshot = inspect_step(_task(_clevis(self.root / "clevis.step"), "clevis"))
        gap = snapshot.bore_families[0].gaps[0]
        self.assertEqual(gap.start_xyz_mm, (6.0, 0.0, 0.0))
        self.assertEqual(gap.end_xyz_mm, (14.0, 0.0, 0.0))

    def test_a_solid_without_cylinders_has_no_families(self) -> None:
        snapshot = inspect_step(_task(_plain_box(self.root / "box.step"), "box"))
        self.assertEqual(snapshot.bore_families, ())

    def test_a_single_cylinder_is_not_a_family(self) -> None:
        snapshot = inspect_step(_task(_boss_plate(self.root / "boss.step"), "boss"))
        self.assertEqual(snapshot.bore_families, ())

    def test_two_coaxial_faces_without_a_gap_merge_into_one_segment(self) -> None:
        surfaces = (
            _surface("face:0001", start=0.0, end=5.0),
            _surface("face:0002", start=5.0, end=9.0),
        )
        families = coaxial_bore_families(surfaces)
        self.assertEqual(len(families), 1)
        self.assertEqual(families[0].gaps, ())
        self.assertEqual(families[0].max_gap_mm, 0.0)
        self.assertEqual(
            [
                (segment.start_mm, segment.end_mm)
                for segment in families[0].occupied_segments
            ],
            [(0.0, 9.0)],
        )

    def test_two_gaps_are_reported_in_axis_order(self) -> None:
        surfaces = (
            _surface("face:0003", start=20.0, end=25.0),
            _surface("face:0001", start=0.0, end=5.0),
            _surface("face:0002", start=10.0, end=12.0),
        )
        family = coaxial_bore_families(surfaces)[0]
        self.assertEqual(
            [(gap.start_mm, gap.end_mm) for gap in family.gaps],
            [(5.0, 10.0), (12.0, 20.0)],
        )
        self.assertEqual(family.max_gap_mm, 8.0)

    def test_a_bore_and_a_boss_on_one_axis_stay_apart(self) -> None:
        surfaces = (
            _surface("face:0001", role="bore"),
            _surface("face:0002", role="boss", start=4.0, end=5.0),
        )
        self.assertEqual(coaxial_bore_families(surfaces), ())

    def test_radii_beyond_tolerance_are_different_families(self) -> None:
        surfaces = (
            _surface("face:0001", radius=2.5),
            _surface("face:0002", radius=2.5 + 10.0 * RADIUS_TOLERANCE_MM),
        )
        self.assertEqual(coaxial_bore_families(surfaces), ())

    def test_parallel_axes_off_the_same_line_are_different_families(self) -> None:
        surfaces = (
            _surface("face:0001", point=(0.0, 0.0, 0.0)),
            _surface(
                "face:0002",
                point=(0.0, 10.0 * AXIS_POSITION_TOLERANCE_MM, 0.0),
                start=4.0,
                end=5.0,
            ),
        )
        self.assertEqual(coaxial_bore_families(surfaces), ())

    def test_axes_within_tolerance_stay_one_family(self) -> None:
        surfaces = (
            _surface("face:0001", point=(0.0, 0.0, 0.0)),
            _surface(
                "face:0002",
                point=(0.0, AXIS_POSITION_TOLERANCE_MM / 10.0, 0.0),
                start=4.0,
                end=5.0,
            ),
        )
        self.assertEqual(len(coaxial_bore_families(surfaces)), 1)

    def test_detection_is_deterministic_regardless_of_input_order(self) -> None:
        surfaces = [
            _surface("face:0003", radius=1.0, start=0.0, end=1.0),
            _surface("face:0004", radius=1.0, start=3.0, end=4.0),
            _surface("face:0001", radius=4.0, start=0.0, end=1.0),
            _surface("face:0002", radius=4.0, start=6.0, end=7.0),
        ]
        forward = coaxial_bore_families(surfaces)
        backward = coaxial_bore_families(list(reversed(surfaces)))
        self.assertEqual(forward, backward)
        self.assertEqual([item.family_id for item in forward], ["CB01", "CB02"])
        self.assertEqual([item.radius_mm for item in forward], [4.0, 1.0])


class RankingAndCapTests(unittest.TestCase):
    def test_separated_families_outrank_continuous_ones(self) -> None:
        families = coaxial_bore_families(
            (
                _surface("face:0001", radius=9.0, start=0.0, end=4.0),
                _surface("face:0002", radius=9.0, start=4.0, end=8.0),
                _surface("face:0003", radius=1.0, start=0.0, end=1.0),
                _surface("face:0004", radius=1.0, start=5.0, end=6.0),
            )
        )
        self.assertEqual([item.radius_mm for item in families], [1.0, 9.0])
        self.assertEqual([bool(item.gaps) for item in families], [True, False])

    def test_the_payload_is_capped_and_keeps_the_ranked_prefix(self) -> None:
        families = tuple(
            _family(f"CB{index:02d}", radius=float(20 - index), gaps=())
            for index in range(1, 12)
        )
        payload = bore_family_payload(families, limit=3)
        self.assertEqual(len(payload), 3)
        self.assertEqual(
            [item["family_ref"] for item in payload], ["CB01", "CB02", "CB03"]
        )

    def test_the_default_cap_is_the_published_limit(self) -> None:
        families = tuple(
            _family(f"CB{index:02d}", radius=1.0) for index in range(1, 40)
        )
        self.assertEqual(len(bore_family_payload(families)), PLANNER_FAMILY_LIMIT)

    def test_the_payload_withholds_exact_handles(self) -> None:
        payload = bore_family_payload((_family("CB01", radius=2.0),))
        self.assertNotIn("member_handles", payload[0])
        self.assertEqual(payload[0]["member_face_count"], 2)
        self.assertNotIn("aaaaaaaaaa", repr(payload))

    def test_an_empty_family_list_produces_an_empty_payload(self) -> None:
        self.assertEqual(bore_family_payload(()), [])

    def test_gap_intervals_survive_into_the_payload(self) -> None:
        payload = bore_family_payload(
            (_family("CB01", radius=2.0, gaps=(_interval(6.0, 14.0),)),)
        )
        self.assertEqual(payload[0]["max_gap_mm"], 8.0)
        self.assertEqual(
            payload[0]["gaps"],
            [
                {
                    "start_xyz_mm": [6.0, 0.0, 0.0],
                    "end_xyz_mm": [14.0, 0.0, 0.0],
                    "length_mm": 8.0,
                }
            ],
        )


class PlannerEvidenceTests(unittest.TestCase):
    """The families reach the compact inventory every live route consumes."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-bore-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_the_compact_inventory_carries_the_family_block(self) -> None:
        task = _task(_clevis(self.root / "clevis.step"), "clevis")
        inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        families = inventory["coaxial_cylinder_families"]
        assert isinstance(families, list)
        self.assertEqual(len(families), 1)
        entry = families[0]
        assert isinstance(entry, dict)
        self.assertEqual(entry["surface_role"], "bore")
        self.assertEqual(entry["diameter_mm"], 5.0)
        self.assertEqual(entry["axis_direction_xyz"], [1.0, 0.0, 0.0])
        self.assertEqual(entry["max_gap_mm"], 8.0)
        self.assertEqual(entry["occupied_axis_intervals"], [[0.0, 6.0], [14.0, 20.0]])
        self.assertIn("coaxial_cylinder_families_note", inventory)

    def test_a_part_without_families_keeps_a_byte_identical_inventory(self) -> None:
        task = _task(_plain_box(self.root / "box.step"), "box")
        inventory = build_source_inventory(task, inspect_step(task), mode="compact")
        self.assertNotIn("coaxial_cylinder_families", inventory)
        self.assertNotIn("coaxial_cylinder_families_note", inventory)

    def test_the_full_inventory_exposes_derived_cylinder_fields(self) -> None:
        task = _task(_clevis(self.root / "clevis.step"), "clevis")
        inventory = build_source_inventory(task, inspect_step(task), mode="full")
        features = inventory["features_without_topology_handles"]
        assert isinstance(features, list)
        cylinders = [
            item
            for item in features
            if isinstance(item, dict) and item.get("geometry_type") == "CYLINDER"
        ]
        self.assertEqual(len(cylinders), 2)
        self.assertTrue(all(item["radius_mm"] == 2.5 for item in cylinders))

    def test_the_block_never_leaks_a_source_handle(self) -> None:
        task = _task(_clevis(self.root / "clevis.step"), "clevis")
        snapshot = inspect_step(task)
        rendered = repr(build_source_inventory(task, snapshot, mode="compact"))
        for feature in snapshot.features:
            self.assertNotIn(feature.handle, rendered)


class ObserverRecordShapeTests(unittest.TestCase):
    """Records keep the triple shape the rest of the harness depends on."""

    def test_shape_records_still_yield_handle_payload_shape(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-bore-") as raw:
            path = _plain_box(Path(raw) / "box.step")
            root = cast(cq.Shape, cq.importers.importStep(str(path)).val())
            records = _shape_records("face", list(root.Faces()))
        self.assertEqual(len(records), 6)
        for handle, payload, shape in records:
            self.assertTrue(handle.startswith("face:"))
            self.assertEqual(payload["kind"], "face")
            self.assertTrue(hasattr(shape, "Area"))


if __name__ == "__main__":
    unittest.main()
