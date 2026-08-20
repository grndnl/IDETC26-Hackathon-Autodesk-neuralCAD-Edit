"""The periodic tooth primitive: measured from the source, subtractive by build.

Public-48 request 29 planned the right policy - ``inscribed_source_envelope``
plus ``preserve_inner_profiles`` - and died on ``sides <= 12, got 108``.  These
tests pin the primitive that replaces that dead end, and specifically the two
failures round 1 measured: teeth placed half a pitch out of phase, and a crown
destroyed and rebuilt rather than reshaped.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import cast

import cadquery as cq
from pydantic import ValidationError

from src.harnesses.neuralcad.capabilities import (
    CAPABILITY_REGISTRY,
    capability_prompt,
    required_parameters_for,
)
from src.harnesses.neuralcad.models import (
    EditStep,
    EditTask,
    HarnessStatus,
    Operation,
    PlannerMetadata,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.periodic_profile import (
    PeriodicProfileError,
    PeriodicToothProfileSpec,
    _assert_phase_sits_on_teeth,
    _solids,
    measure_crown,
    replace_periodic_teeth,
)
from src.harnesses.neuralcad.profile_replacement import (
    ProfileReplacementError,
    ProfileReplacementSpec,
    replace_profile,
)
from src.harnesses.neuralcad.runner import Harness

TOOTH_COUNT = 8
PHASE_DEG = 7.0
ROOT_RADIUS = 20.0
TIP_RADIUS = 25.0
SHOULDER_RADIUS = 24.0
FLANK_HALF_ANGLE_DEG = 12.0
SHOULDER_HALF_ANGLE_DEG = 5.0
DISC_THICKNESS = 10.0
BORE_RADIUS = 5.0

PERIODIC_PARAMETERS = {
    "profile_kind": "periodic_teeth",
    "flank_form": "straight",
    "count_policy": "preserve_source_order",
    "phase_policy": "preserve_source_phase",
    "fit_policy": "inscribed_source_envelope",
    "crown_policy": "truncate_at_profile_departure",
    "extent_policy": "through_source_extent",
    "preserve_inner_profiles": True,
}


def _polar(angle_deg: float, radius: float, z: float = 0.0) -> cq.Vector:
    angle = math.radians(angle_deg)
    return cq.Vector(radius * math.cos(angle), radius * math.sin(angle), z)


def _toothed_disc() -> cq.Shape:
    """A disc with round-crowned teeth and a central bore, built from arcs.

    The crowns are real circular arcs, so :mod:`.periodicity` sees an eight-fold
    ring of equal coaxial circles exactly as it does on the Public-48 sprocket,
    and the contour has a rounded tip for the crown-truncation estimate to find.
    """

    pitch = 360.0 / TOOTH_COUNT
    edges: list[cq.Edge] = []
    for index in range(TOOTH_COUNT):
        centre = PHASE_DEG + index * pitch
        rising_root = _polar(centre - FLANK_HALF_ANGLE_DEG, ROOT_RADIUS)
        rising_shoulder = _polar(
            centre - SHOULDER_HALF_ANGLE_DEG,
            SHOULDER_RADIUS,
        )
        crown = _polar(centre, TIP_RADIUS)
        falling_shoulder = _polar(
            centre + SHOULDER_HALF_ANGLE_DEG,
            SHOULDER_RADIUS,
        )
        falling_root = _polar(centre + FLANK_HALF_ANGLE_DEG, ROOT_RADIUS)
        next_root = _polar(centre + pitch - FLANK_HALF_ANGLE_DEG, ROOT_RADIUS)
        root_middle = _polar(centre + pitch / 2.0, ROOT_RADIUS)
        edges.append(cq.Edge.makeLine(rising_root, rising_shoulder))
        edges.append(
            cq.Edge.makeThreePointArc(rising_shoulder, crown, falling_shoulder)
        )
        edges.append(cq.Edge.makeLine(falling_shoulder, falling_root))
        edges.append(cq.Edge.makeThreePointArc(falling_root, root_middle, next_root))
    wire = cq.Wire.assembleEdges(edges)
    body = cq.Solid.extrudeLinear(wire, [], cq.Vector(0.0, 0.0, DISC_THICKNESS))
    bore = cq.Solid.makeCylinder(
        BORE_RADIUS,
        DISC_THICKNESS + 2.0,
        cq.Vector(0.0, 0.0, -1.0),
        cq.Vector(0.0, 0.0, 1.0),
    )
    return cast(cq.Shape, body).cut(cast(cq.Shape, bore))


def _step(target_handle: str) -> EditStep:
    return EditStep(
        step_id="S1",
        operation=Operation.REPLACE_PROFILE,
        target_handles=(target_handle,),
        parameters=dict(PERIODIC_PARAMETERS),
    )


def _top_face_handle(root: cq.Shape) -> str:
    from src.harnesses.neuralcad.observer import _shape_records

    best: tuple[float, str] | None = None
    for handle, _, face in _shape_records("face", list(root.Faces())):
        if face.geomType() != "PLANE":
            continue
        area = float(face.Area())
        if best is None or area > best[0]:
            best = (area, handle)
    assert best is not None
    return best[1]


class SpecTests(unittest.TestCase):
    """The primitive accepts policies and refuses dimensions."""

    def test_the_polygon_spec_still_caps_its_side_count(self) -> None:
        with self.assertRaises(ValidationError):
            ProfileReplacementSpec.model_validate(
                {
                    "profile_kind": "polygon",
                    "sides": 108,
                    "fit_policy": "inscribed_source_envelope",
                    "orientation": "flat_horizontal",
                    "extent_policy": "nearest_parallel_interface",
                    "preserve_inner_profiles": True,
                }
            )

    def test_the_periodic_spec_takes_no_tooth_dimension(self) -> None:
        with self.assertRaises(ValidationError):
            PeriodicToothProfileSpec.model_validate(
                {**PERIODIC_PARAMETERS, "tooth_count": 27}
            )
        with self.assertRaises(ValidationError):
            PeriodicToothProfileSpec.model_validate(
                {**PERIODIC_PARAMETERS, "phase_deg": 0.0}
            )

    def test_the_periodic_spec_accepts_only_its_own_policies(self) -> None:
        spec = PeriodicToothProfileSpec.model_validate(PERIODIC_PARAMETERS)

        self.assertEqual(spec.profile_kind, "periodic_teeth")
        self.assertEqual(spec.flank_form, "straight")
        self.assertTrue(spec.preserve_inner_profiles)


class CatalogContractTests(unittest.TestCase):
    """The catalog advertises exactly the two kinds the executor implements."""

    def test_the_contract_names_both_profile_kinds(self) -> None:
        contract = CAPABILITY_REGISTRY[Operation.REPLACE_PROFILE].parameter_contract

        self.assertIn("profile_kind=polygon|periodic_teeth", contract)
        self.assertIn("count_policy=preserve_source_order", contract)
        self.assertIn("phase_policy=preserve_source_phase", contract)
        self.assertIn("periodic_teeth can only remove", contract)

    def test_the_rendered_prompt_carries_the_new_contract(self) -> None:
        self.assertIn("periodic_teeth", capability_prompt())

    def test_each_kind_requires_only_its_own_parameters(self) -> None:
        polygon = required_parameters_for(
            Operation.REPLACE_PROFILE,
            {"profile_kind": "polygon"},
        )
        periodic = required_parameters_for(
            Operation.REPLACE_PROFILE,
            {"profile_kind": "periodic_teeth"},
        )

        self.assertIn("sides", polygon)
        self.assertIn("orientation", polygon)
        self.assertNotIn("sides", periodic)
        self.assertNotIn("orientation", periodic)
        for name in ("flank_form", "count_policy", "phase_policy", "crown_policy"):
            self.assertIn(name, periodic)
        for name in ("profile_kind", "fit_policy", "preserve_inner_profiles"):
            self.assertIn(name, polygon)
            self.assertIn(name, periodic)


class MeasurementTests(unittest.TestCase):
    """Count, phase, tip, and root all come off the part."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = _toothed_disc()
        cls.owner = max(_solids(cls.root), key=lambda solid: solid.Volume())
        cls.measurement = measure_crown(cls.owner)

    def test_the_order_is_the_tooth_count(self) -> None:
        self.assertEqual(self.measurement.order, TOOTH_COUNT)
        self.assertAlmostEqual(
            math.degrees(self.measurement.pitch_rad),
            360.0 / TOOTH_COUNT,
        )

    def test_the_tip_and_root_radii_are_the_built_ones(self) -> None:
        self.assertAlmostEqual(self.measurement.tip_radius_mm, TIP_RADIUS, delta=0.05)
        self.assertAlmostEqual(self.measurement.root_radius_mm, ROOT_RADIUS, delta=0.05)

    def test_the_crown_truncation_sits_inside_the_band(self) -> None:
        self.assertLess(
            self.measurement.crown_radius_mm, self.measurement.tip_radius_mm
        )
        self.assertGreater(
            self.measurement.crown_radius_mm,
            self.measurement.root_radius_mm,
        )

    def test_the_measured_phase_lands_on_the_built_teeth(self) -> None:
        # Convert one measured crown position back to a world angle, so the
        # assertion does not depend on the module's own reference frame.
        measurement = self.measurement
        angle = measurement.phase_rad
        direction = tuple(
            math.cos(angle) * measurement.reference[index]
            + math.sin(angle) * measurement.cross[index]
            for index in range(3)
        )
        world_deg = math.degrees(math.atan2(direction[1], direction[0])) % (
            360.0 / TOOTH_COUNT
        )

        self.assertAlmostEqual(world_deg, PHASE_DEG, delta=0.2)

    def test_an_antiphase_placement_is_refused(self) -> None:
        antiphase = replace(
            self.measurement,
            phase_rad=self.measurement.phase_rad + self.measurement.pitch_rad / 2.0,
        )

        _assert_phase_sits_on_teeth(self.measurement)
        with self.assertRaises(PeriodicProfileError) as caught:
            _assert_phase_sits_on_teeth(antiphase)

        self.assertIn("does not sit on a source tooth", str(caught.exception))


class ExecutionTests(unittest.TestCase):
    """The operation reshapes inside the envelope and never adds material."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = _toothed_disc()
        cls.execution = replace_periodic_teeth(
            cls.root, _step(_top_face_handle(cls.root))
        )

    def test_no_material_is_added(self) -> None:
        added = self.execution.candidate.cut(self.root)
        volume = 0.0 if added.isNull() else float(added.Volume())

        self.assertLessEqual(volume, 1.0e-6)
        self.assertEqual(self.execution.applied_parameters["material_added_mm3"], 0.0)

    def test_material_is_removed(self) -> None:
        delta = cast(
            float,
            self.execution.applied_parameters["operation_volume_delta_mm3"],
        )

        self.assertLess(delta, 0.0)
        self.assertLess(abs(delta), 0.5 * float(self.root.Volume()))

    def test_the_bounding_box_cannot_grow(self) -> None:
        source = self.root.BoundingBox()
        candidate = self.execution.candidate.BoundingBox()

        for low, high in (
            (candidate.xmin, source.xmin),
            (candidate.ymin, source.ymin),
            (candidate.zmin, source.zmin),
        ):
            self.assertGreaterEqual(low, high - 1.0e-6)
        for high, low in (
            (candidate.xmax, source.xmax),
            (candidate.ymax, source.ymax),
            (candidate.zmax, source.zmax),
        ):
            self.assertLessEqual(high, low + 1.0e-6)

    def test_the_bore_survives(self) -> None:
        radii = {
            round(float(face.Area()), 3)
            for face in self.execution.candidate.Faces()
            if face.geomType() == "CYLINDER"
        }
        expected = round(2.0 * math.pi * BORE_RADIUS * DISC_THICKNESS, 3)

        self.assertIn(expected, radii)

    def test_the_applied_parameters_declare_their_provenance(self) -> None:
        applied = self.execution.applied_parameters

        self.assertEqual(applied["parameter_source"], "measured_from_source")
        self.assertEqual(applied["measured_order"], TOOTH_COUNT)
        self.assertTrue(applied["inscribed_in_source_envelope"])

    def test_the_polygon_path_is_not_reachable_from_periodic_parameters(self) -> None:
        step = EditStep(
            step_id="S1",
            operation=Operation.REPLACE_PROFILE,
            target_handles=(_top_face_handle(self.root),),
            parameters={**PERIODIC_PARAMETERS, "sides": 108},
        )

        with self.assertRaises(ProfileReplacementError) as caught:
            replace_profile(self.root, step)

        self.assertIn(
            "Invalid periodic replace_profile parameters", str(caught.exception)
        )


class _PeriodicPlanner:
    name = "periodic-profile-regression-planner"
    metadata = PlannerMetadata(model="deterministic-periodic-profile")

    def propose(self, task, snapshot, feedback):  # noqa: ANN001, ANN201
        if feedback:
            raise RuntimeError("No repair expected")
        return {
            "task_summary": "Reshape the rounded teeth into straight spur teeth.",
            "steps": [
                {
                    "step_id": "S1",
                    "operation": "replace_profile",
                    "target_description": "The marked planar gear-profile host.",
                    "target_selector": {
                        "kind": "face",
                        "candidate_group_ids": ["TG01"],
                    },
                    "parameters": dict(PERIODIC_PARAMETERS),
                    "rationale": (
                        "The band's order, phase, tip radius, root radius and "
                        "crown truncation are measured from the source itself."
                    ),
                }
            ],
            "constraints": ["Preserve the central bore."],
            "success_criteria": [
                "The outer band carries straight-flanked teeth at the measured count."
            ],
        }


class HarnessTests(unittest.TestCase):
    """The public Harness executes the primitive end to end."""

    def test_the_public_harness_executes_a_periodic_reprofile(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-periodic-") as raw:
            root_dir = Path(raw)
            source_path = root_dir / "source.step"
            cq.exporters.export(cq.Workplane(_toothed_disc()), str(source_path))
            base_task = EditTask(
                request_id="periodic-tooth-reprofile",
                instruction=(
                    "Convert the round edges of the gear into straight spur gear teeth."
                ),
                step_path=source_path,
            )
            snapshot = inspect_step(base_task)
            target = max(
                (
                    feature
                    for feature in snapshot.features
                    if feature.kind == "face" and feature.geometry_type == "PLANE"
                ),
                key=lambda feature: feature.area_mm2 or 0.0,
            )
            task = base_task.model_copy(
                update={
                    "metadata": {
                        "candidate_target_groups": [
                            {
                                "group_id": "TG01",
                                "source_sha256": snapshot.source_sha256,
                                "member_kind": "face",
                                "member_handles": [target.handle],
                                "marker_handles": [target.handle],
                                "compatible_operations": ["replace_profile"],
                                "semantic_summary": (
                                    "Planar gear-profile host carrying the outer "
                                    "tooth contour."
                                ),
                            }
                        ]
                    }
                }
            )

            result = Harness(
                planner=_PeriodicPlanner(),
                max_attempts=1,
                execute=True,
            ).run(task, root_dir / "run")

            self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
            assert result.execution is not None
            applied = result.execution.steps[0].applied_parameters
            self.assertEqual(applied["measured_order"], TOOTH_COUNT)
            self.assertEqual(applied["material_added_mm3"], 0.0)
            self.assertLess(
                cast(float, applied["operation_volume_delta_mm3"]),
                0.0,
            )


if __name__ == "__main__":
    unittest.main()
