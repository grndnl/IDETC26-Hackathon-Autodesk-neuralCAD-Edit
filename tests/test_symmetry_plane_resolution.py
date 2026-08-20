"""Regressions for recovering a named datum plane that STEP export destroyed.

Request ``B7A2N74ZJBF9MZHU_1770167800.9857888`` asks for symmetry "with respect
to ZX plane", but its source STEP carries no ``DATUM``,
``CONSTRUCTION_GEOMETRY`` or ``SHAPE_ASPECT`` entity: Fusion 360 construction
planes do not survive export.  The MIRROR capability's world-origin default is
provably wrong there -- ``y=0`` is the part's own bounding face and mirrors the
solid entirely outside itself.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from src.harnesses.neuralcad import EditTask, Harness, HarnessStatus, PlannerMetadata
from src.harnesses.neuralcad.symmetry_relations import (
    resolve_symmetry_plane,
    symmetry_intent_from_request,
)

DATA = Path("data/edit_192_external/breps")
PLATEAU = DATA / "B7A2N74ZJBF9MZHU_1770167964.8837814.step"
PLATEAU_REQUEST = (
    "Make the part symmetrical with respect to ZX plane by adding lowered "
    "plateau to the bottom. Then add embossed text to the top to distinguish "
    'the top (text should be "TOP", Arial, 10mm height, 1mm raised above '
    "lowered plateau, not sticking out of the plateau, approximately centered "
    "to the middle)."
)


class _BooleanHostileShape:
    """A measurable shape whose every kernel boolean fails.

    The resolver must survive this: a raise would convert a missing assumption
    into a missing candidate, and a missing candidate scores 0.0 on every
    benchmark metric.
    """

    def __init__(self, solid: cq.Shape) -> None:
        self._solid = solid

    def Solids(self) -> list[cq.Shape]:
        return [self._solid]

    def Faces(self) -> list[cq.Face]:
        return list(self._solid.Faces())

    def BoundingBox(self) -> cq.BoundBox:
        return self._solid.BoundingBox()

    def mirror(self, *_args: Any, **_kwargs: Any) -> cq.Shape:
        raise RuntimeError("synthetic kernel mirror failure")

    def intersect(self, *_args: Any, **_kwargs: Any) -> cq.Shape:
        raise RuntimeError("synthetic kernel intersect failure")


class _MirrorPlanner:
    name = "symmetry-plane-resolution-test-planner"
    metadata = PlannerMetadata(model="deterministic-symmetry-plane-planner")

    def __init__(self, parameters: dict[str, Any]) -> None:
        self.parameters = parameters

    def propose(
        self,
        task: EditTask,
        snapshot: Any,
        feedback: Any,
    ) -> dict[str, Any]:
        del snapshot, feedback
        return {
            "task_summary": task.instruction,
            "steps": [
                {
                    "step_id": "mirror",
                    "operation": "mirror",
                    "target_description": "The single source solid.",
                    "parameters": self.parameters,
                    "rationale": "Mirror about the requested global datum plane.",
                    "target_selector": {
                        "kind": "solid",
                        "scope": "single",
                        "rank_by": "largest_volume",
                    },
                }
            ],
            "constraints": ["Keep every unrelated source solid unchanged."],
            "success_criteria": ["The mirror produces one valid solid."],
            "assumptions": [],
            "uncertainties": [],
        }


class SymmetryIntentMappingTests(unittest.TestCase):
    def test_make_symmetric_requests_ask_to_complete_symmetry(self) -> None:
        self.assertEqual(
            symmetry_intent_from_request(PLATEAU_REQUEST),
            "complete_symmetry",
        )
        self.assertEqual(
            symmetry_intent_from_request(
                "Make the body symmetrical about the YZ datum"
            ),
            "complete_symmetry",
        )
        self.assertEqual(
            symmetry_intent_from_request("symmetric with respect to the ZX plane"),
            "complete_symmetry",
        )

    def test_mirror_requests_and_unmatched_text_ask_for_a_plain_mirror(self) -> None:
        self.assertEqual(
            symmetry_intent_from_request("Mirror the bracket about the XY plane"),
            "mirror_about",
        )
        self.assertEqual(
            symmetry_intent_from_request("Add a rib under the shelf"),
            "mirror_about",
        )


class SymmetryPlaneGuardTests(unittest.TestCase):
    def test_failed_booleans_resolve_to_none_instead_of_raising(self) -> None:
        solid = cq.Workplane("XY").box(10.0, 20.0, 30.0).val()
        assert isinstance(solid, cq.Shape)
        hostile = cast(cq.Shape, _BooleanHostileShape(solid))

        self.assertIsNone(resolve_symmetry_plane(hostile, "XZ"))
        self.assertIsNone(resolve_symmetry_plane(hostile, "YZ", intent="mirror_about"))

    def test_an_unknown_plane_name_resolves_to_none(self) -> None:
        solid = cq.Workplane("XY").box(10.0, 20.0, 30.0).val()
        assert isinstance(solid, cq.Shape)

        self.assertIsNone(resolve_symmetry_plane(solid, "ZX"))


@unittest.skipUnless(PLATEAU.is_file(), "external CAD dataset unavailable")
class PlateauSymmetryPlaneTests(unittest.TestCase):
    def setUp(self) -> None:
        source = cq.importers.importStep(str(PLATEAU)).val()
        assert isinstance(source, cq.Shape)
        self.source = source

    def test_zx_plane_completes_symmetry_at_the_bbox_mid_plane(self) -> None:
        resolved = resolve_symmetry_plane(
            self.source,
            "XZ",
            intent="complete_symmetry",
        )

        assert resolved is not None
        self.assertEqual(resolved.plane, "XZ")
        self.assertEqual(resolved.axis, "y")
        self.assertEqual(resolved.intent, "complete_symmetry")
        self.assertAlmostEqual(resolved.base_point_xyz_mm[0], 0.0, places=9)
        self.assertAlmostEqual(resolved.base_point_xyz_mm[1], 7.5, places=6)
        self.assertAlmostEqual(resolved.base_point_xyz_mm[2], 0.0, places=9)
        self.assertAlmostEqual(resolved.overlap_fraction, 0.9774, places=4)

    def test_the_naive_world_zero_reading_is_reported_as_degenerate(self) -> None:
        resolved = resolve_symmetry_plane(
            self.source,
            "XZ",
            intent="complete_symmetry",
        )

        assert resolved is not None
        self.assertNotAlmostEqual(resolved.base_point_xyz_mm[1], 0.0, places=6)
        world_zero = [
            candidate
            for candidate in resolved.candidates
            if abs(candidate.offset_mm) <= 1e-9
        ]
        self.assertEqual(len(world_zero), 1)
        self.assertTrue(world_zero[0].degenerate)
        self.assertAlmostEqual(world_zero[0].overlap_fraction, 0.0, places=9)
        self.assertEqual(world_zero[0].origin, "world_zero")

    def test_every_named_plane_axis_and_ranking_is_recorded(self) -> None:
        resolved = resolve_symmetry_plane(
            self.source,
            "XZ",
            intent="complete_symmetry",
        )

        assert resolved is not None
        self.assertTrue(all(item.axis == "y" for item in resolved.candidates))
        overlaps = [item.overlap_fraction for item in resolved.candidates]
        self.assertEqual(overlaps, sorted(overlaps, reverse=True))
        origins = {item.origin for item in resolved.candidates}
        self.assertIn("bbox_mid", origins)
        self.assertIn("centroid", origins)
        self.assertIn("world_zero", origins)
        self.assertIn("planar_face", origins)

    def test_mirror_about_prefers_the_near_symmetric_yz_plane(self) -> None:
        resolved = resolve_symmetry_plane(
            self.source,
            "YZ",
            intent="mirror_about",
        )

        assert resolved is not None
        self.assertEqual(resolved.axis, "x")
        self.assertEqual(resolved.intent, "mirror_about")
        self.assertAlmostEqual(resolved.base_point_xyz_mm[0], 0.0, places=6)
        self.assertAlmostEqual(resolved.overlap_fraction, 0.9915, places=4)


@unittest.skipUnless(PLATEAU.is_file(), "external CAD dataset unavailable")
class MirrorBindingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="neuralcad-symmetry-plane-")
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run(self, label: str, parameters: dict[str, Any]) -> Any:
        task = EditTask(
            request_id=label,
            instruction=PLATEAU_REQUEST,
            step_path=PLATEAU,
            metadata={},
        )
        return Harness(planner=_MirrorPlanner(parameters), execute=True).run(
            task,
            self.root / label,
        )

    def test_absent_base_point_binds_the_resolved_datum_plane(self) -> None:
        result = self._run("resolved", {"plane": "XZ"})

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        base = applied["base_point_xyz_mm"]
        assert isinstance(base, list)
        self.assertAlmostEqual(float(cast(float, base[1])), 7.5, places=6)
        self.assertIs(applied["symmetry_plane_resolution_applied"], True)
        resolution = applied["symmetry_plane_resolution"]
        assert isinstance(resolution, dict)
        self.assertEqual(resolution["axis"], "y")
        self.assertEqual(resolution["intent"], "complete_symmetry")

    def test_explicit_planner_base_point_is_never_overridden(self) -> None:
        result = self._run(
            "explicit",
            {"plane": "XZ", "base_point_xyz_mm": [0.0, 0.0, 0.0]},
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["base_point_xyz_mm"], [0.0, 0.0, 0.0])
        self.assertNotIn("symmetry_plane_resolution", applied)
        self.assertNotIn("symmetry_plane_resolution_applied", applied)


class MirrorNoOpGuardTests(unittest.TestCase):
    """A resolved plane at unity overlap must not replace a real edit."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="neuralcad-symmetry-noop-")
        self.root = Path(self.temp.name)
        self.source = self.root / "shifted.step"
        cq.exporters.export(
            cq.Workplane("XY").box(2.0, 4.0, 6.0).translate((5.0, 0.0, 0.0)),
            str(self.source),
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_a_unity_overlap_plane_is_recorded_but_declined(self) -> None:
        task = EditTask(
            request_id="noop-guard",
            instruction="Mirror the block about the YZ plane and keep the original.",
            step_path=self.source,
            metadata={},
        )
        result = Harness(
            planner=_MirrorPlanner({"plane": "YZ", "keep_original": True}),
            execute=True,
        ).run(task, self.root / "noop-guard")

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 2)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["base_point_xyz_mm"], [0.0, 0.0, 0.0])
        self.assertIs(applied["symmetry_plane_resolution_applied"], False)
        resolution = applied["symmetry_plane_resolution"]
        assert isinstance(resolution, dict)
        self.assertEqual(resolution["overlap_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
