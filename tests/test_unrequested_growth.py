"""The postcondition that rejects growth nothing asked for.

Public-48 request 29 shipped a candidate twice as thick as its source along the
gear axis - 25.9% of its volume outside the source's own axial extent - and
nothing noticed.  These tests pin the three parts of the rule that make it safe
to run on every route: the measurement is per axis and per side, the threshold
is one scoring voxel rather than a magnitude cap, and the warrant is a union
over the request and the plan so a route with no obligation ledger is judged
against the request alone.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq

from src.harnesses.neuralcad.models import (
    BoundingBox,
    CandidateDisposition,
    EditObligation,
    EditPlan,
    EditStep,
    GeometrySummary,
    HarnessResult,
    HarnessStatus,
    Operation,
    RouteStatus,
    RouteTrial,
    SceneSnapshot,
)
from src.harnesses.neuralcad.portfolio import rank_portfolio
from src.harnesses.neuralcad.unrequested_growth import (
    GROWTH_TOLERANCE_VOXELS,
    VOXEL_DIVISOR,
    assess_growth,
    axis_growth,
    growth_warrant,
    plan_warrant,
    shape_bounds,
    voxel_edge_mm,
)

_GEAR_REQUEST = (
    "Hi , Please convert the round edges of the gear into straight spur gear teeth."
)
_SOURCE_SHA = "a" * 64


def _bbox(
    low: tuple[float, float, float],
    high: tuple[float, float, float],
) -> BoundingBox:
    return BoundingBox(
        center_xyz_mm=tuple((a + b) / 2.0 for a, b in zip(low, high, strict=True)),
        size_xyz_mm=tuple(b - a for a, b in zip(low, high, strict=True)),
        min_xyz_mm=low,
        max_xyz_mm=high,
    )


class WarrantTests(unittest.TestCase):
    """Which wording licenses a part that occupies space the source does not."""

    def test_a_reshape_request_licenses_no_growth(self) -> None:
        self.assertIsNone(growth_warrant((_GEAR_REQUEST,)))

    def test_every_public48_shrink_request_licenses_no_growth(self) -> None:
        for request in (
            "Make the cutout shallower by 10mm, but keep the size of the spanner "
            "the same",
            "Reduce overall height of Nozzle Volcano part by 1mm",
            "Please change the center flower type profile into a hexagonal profile",
            "Change that vertical slot to cut through complete body to decrease weight",
            "Remove the largest radius that is all around the part and replace it "
            "by the same size radius as others",
            "Remove the collision between handle and cofeepot",
        ):
            with self.subTest(request=request):
                self.assertIsNone(growth_warrant((request,)))

    def test_the_measured_growers_are_all_licensed_by_their_own_request(self) -> None:
        # Every Public-48 request whose published candidates grew the box by more
        # than one scoring voxel, other than 29.
        for request, rule in (
            ("Add cylindrical heads on the long pins", "adds_a_body_or_feature"),
            (
                "Add cylindrical pin into the bearing area of the part",
                "adds_a_body_or_feature",
            ),
            (
                "Design simple locking mechanism in the area of the hook",
                "adds_a_body_or_feature",
            ),
            ("Add third rotor blade to the assembly", "adds_a_body_or_feature"),
            (
                "Add circular feature that will act as a attachment for hanging rope",
                "adds_a_body_or_feature",
            ),
            (
                "Prolong black lever sticking out to the front by 5cm",
                "extends_a_dimension",
            ),
            (
                "Add two click buttons with the height of 2 millimetre",
                "adds_a_body_or_feature",
            ),
            ("Add a sliding switch on the bottom", "adds_a_body_or_feature"),
            (
                "Mirror the part according to the plane lying on the not rounded end",
                "duplicates_the_part",
            ),
            (
                "Design cylindrical bearing on the flat end of the part",
                "adds_a_body_or_feature",
            ),
            ("Multiply amount of cylindrical feature to 4", "duplicates_the_part"),
            (
                "Add flange with thickness of 0,5mm and width of 2mm",
                "adds_a_body_or_feature",
            ),
            (
                "Insert screws to both holes to be able to fix tool on the table",
                "adds_a_body_or_feature",
            ),
            (
                "Design a fixation rod mounted from the top with arm length 200mm",
                "adds_a_body_or_feature",
            ),
            (
                "Change the current plug for Europlug with two round pins and try to copy the real shape",
                "duplicates_the_part",
            ),
            (
                "Create two cover parts, that have matching outer shape",
                "adds_a_body_or_feature",
            ),
            ("Make the whole frame structure taller by 0,5cm", "extends_a_dimension"),
        ):
            with self.subTest(request=request):
                found = growth_warrant((request,))
                self.assertIsNotNone(found, request)
                assert found is not None
                self.assertEqual(found[0], rule)

    def test_a_growth_capable_plan_operation_is_its_own_warrant(self) -> None:
        plan = EditPlan(
            source_sha256=_SOURCE_SHA,
            summary="Mirror and merge the body.",
            steps=(EditStep(step_id="S1", operation=Operation.MIRROR),),
            success_criteria=("One body.",),
        )

        found = plan_warrant(plan)

        self.assertEqual(found, ("plan_declares_growth_capable_operation", "mirror"))

    def test_a_reshaping_plan_operation_is_not_a_warrant(self) -> None:
        plan = EditPlan(
            source_sha256=_SOURCE_SHA,
            summary="Reprofile the band.",
            steps=(EditStep(step_id="S1", operation=Operation.REPLACE_PROFILE),),
            success_criteria=("Straight teeth.",),
        )

        self.assertIsNone(plan_warrant(plan))

    def test_an_obligation_can_license_what_the_request_does_not_spell(self) -> None:
        obligation = EditObligation(
            obligation_id="O1",
            requirement="Extend the lever so it reaches the front panel.",
        )

        found = growth_warrant((obligation.requirement,))

        self.assertEqual(found, ("extends_a_dimension", "extend"))


class MeasurementTests(unittest.TestCase):
    """Per axis, per side, and against the benchmark's own resolution."""

    def test_one_voxel_is_the_scoring_grid_edge(self) -> None:
        box = _bbox((0.0, 0.0, 0.0), (3.0, 4.0, 12.0))

        self.assertAlmostEqual(voxel_edge_mm(box), 13.0 / VOXEL_DIVISOR)

    def test_growth_is_measured_on_each_side_of_each_axis(self) -> None:
        box = _bbox((-10.0, -1.0, -10.0), (10.0, 1.0, 10.0))

        grown = axis_growth(box, (-10.0, -3.0, -10.0), (10.0, 2.0, 10.0), 1.0)

        self.assertEqual([item.axis for item in grown], ["x", "y", "z"])
        self.assertAlmostEqual(grown[0].growth_mm, 0.0)
        self.assertAlmostEqual(grown[1].below_mm, 2.0)
        self.assertAlmostEqual(grown[1].above_mm, 1.0)
        self.assertAlmostEqual(grown[1].growth_mm, 2.0)
        self.assertAlmostEqual(grown[1].voxels, 2.0)

    def test_a_candidate_inside_the_source_box_never_grows(self) -> None:
        box = _bbox((-10.0, -1.0, -10.0), (10.0, 1.0, 10.0))

        grown = axis_growth(box, (-9.0, -0.5, -9.0), (9.0, 0.5, 9.0), 1.0)

        self.assertEqual([item.growth_mm for item in grown], [0.0, 0.0, 0.0])


def _write_box(path: Path, size: tuple[float, float, float]) -> None:
    solid = cast(
        cq.Shape,
        cq.Workplane("XY").box(size[0], size[1], size[2], centered=True).val(),
    )
    cq.exporters.export(cq.Workplane(solid), str(path))


def _trial(
    route: str,
    candidate_step: Path | None,
    source_box: BoundingBox,
    *,
    plan: EditPlan | None = None,
    disposition: CandidateDisposition = CandidateDisposition.BEST_EFFORT,
) -> RouteTrial:
    snapshot = SceneSnapshot(
        source_path="source.step",
        source_sha256=_SOURCE_SHA,
        import_container="compound",
        root_shape="compound",
        summary=GeometrySummary(
            valid=True,
            solids=1,
            faces=6,
            edges=12,
            vertices=8,
            volume_mm3=1.0,
            area_mm2=1.0,
            bbox=source_box,
            face_geometry_counts={},
            edge_geometry_counts={},
        ),
        features=(),
    )
    result = HarnessResult(
        request_id="growth",
        status=HarnessStatus.EXECUTED,
        snapshot=snapshot,
        plan=plan,
        candidate_step=None if candidate_step is None else str(candidate_step),
        artifact_dir="artifact",
    )
    return RouteTrial(
        route=route,
        status=RouteStatus.PRODUCED,
        disposition=disposition,
        candidate_step=None if candidate_step is None else str(candidate_step),
        source_similarity=0.9,
        artifact_dir="artifact",
        result=result,
    )


class AssessmentTests(unittest.TestCase):
    """End-to-end judgement on real STEP geometry."""

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="neuralcad-growth-")
        self.addCleanup(self._temp.cleanup)
        self.root = Path(self._temp.name)
        self.source_step = self.root / "source.step"
        self.grown_step = self.root / "grown.step"
        self.tight_step = self.root / "tight.step"
        _write_box(self.source_step, (40.0, 10.0, 40.0))
        _write_box(self.grown_step, (40.0, 20.0, 40.0))
        _write_box(self.tight_step, (40.0, 10.0, 40.0))
        shape_bounds.cache_clear()
        bounds = shape_bounds(str(self.source_step))
        assert bounds is not None
        self.source_box = _bbox(bounds[0], bounds[1])
        self.voxel = voxel_edge_mm(self.source_box)

    def test_a_doubled_axis_is_rejected_under_a_reshape_request(self) -> None:
        assessment = assess_growth(
            source_bbox=self.source_box,
            candidate_step=self.grown_step,
            request_text=_GEAR_REQUEST,
            result=None,
        )

        self.assertTrue(assessment.measured)
        self.assertTrue(assessment.unwarranted)
        self.assertEqual([item.axis for item in assessment.axes], ["y"])
        self.assertAlmostEqual(assessment.axes[0].growth_mm, 5.0, places=6)
        self.assertGreater(assessment.axes[0].voxels, GROWTH_TOLERANCE_VOXELS)
        self.assertIsNone(assessment.warrant)

    def test_the_same_growth_is_kept_when_the_request_asks_for_it(self) -> None:
        assessment = assess_growth(
            source_bbox=self.source_box,
            candidate_step=self.grown_step,
            request_text="Add a 5 mm cover plate on each face of the part.",
            result=None,
        )

        self.assertTrue(assessment.measured)
        self.assertFalse(assessment.unwarranted)
        self.assertEqual(assessment.warrant, "adds_a_body_or_feature")
        self.assertEqual(assessment.warrant_source, "request_text")

    def test_a_candidate_that_does_not_grow_is_never_rejected(self) -> None:
        assessment = assess_growth(
            source_bbox=self.source_box,
            candidate_step=self.tight_step,
            request_text=_GEAR_REQUEST,
            result=None,
        )

        self.assertTrue(assessment.measured)
        self.assertFalse(assessment.unwarranted)
        self.assertEqual(assessment.axes, ())

    def test_a_missing_candidate_fails_open(self) -> None:
        assessment = assess_growth(
            source_bbox=self.source_box,
            candidate_step=self.root / "absent.step",
            request_text=_GEAR_REQUEST,
            result=None,
        )

        self.assertFalse(assessment.measured)
        self.assertFalse(assessment.unwarranted)

    def test_a_missing_snapshot_fails_open(self) -> None:
        assessment = assess_growth(
            source_bbox=None,
            candidate_step=self.grown_step,
            request_text=_GEAR_REQUEST,
            result=None,
        )

        self.assertFalse(assessment.measured)
        self.assertFalse(assessment.unwarranted)


class PortfolioIntegrationTests(AssessmentTests):
    """The ranking drops an unwarranted grower and says why."""

    def test_the_portfolio_falls_back_to_the_source(self) -> None:
        trials = (
            _trial("script", self.grown_step, self.source_box),
            _trial(
                "passthrough",
                self.source_step,
                self.source_box,
                disposition=CandidateDisposition.SOURCE_FALLBACK,
            ),
        )

        selection = rank_portfolio(trials, request_text=_GEAR_REQUEST)

        self.assertEqual(selection.winner.route, "passthrough")
        script = next(item for item in selection.ranking if item["route"] == "script")
        self.assertFalse(script["retained"])
        self.assertEqual(script["drop_reason"], "unwarranted_bounding_box_growth")
        growth = cast(dict[str, object], script["unrequested_growth"])
        self.assertTrue(growth["unwarranted"])
        self.assertEqual(growth["warrant"], None)

    def test_the_same_candidate_wins_when_the_request_asks_for_growth(self) -> None:
        trials = (
            _trial("script", self.grown_step, self.source_box),
            _trial(
                "passthrough",
                self.source_step,
                self.source_box,
                disposition=CandidateDisposition.SOURCE_FALLBACK,
            ),
        )

        selection = rank_portfolio(
            trials,
            request_text="Add a 5 mm cover plate on each face of the part.",
        )

        self.assertEqual(selection.winner.route, "script")
        script = next(item for item in selection.ranking if item["route"] == "script")
        self.assertTrue(script["retained"])
        self.assertIsNone(script["drop_reason"])

    def test_a_plan_operation_rescues_a_request_that_says_nothing(self) -> None:
        plan = EditPlan(
            source_sha256=_SOURCE_SHA,
            summary="Mirror the body onto its other side.",
            steps=(EditStep(step_id="S1", operation=Operation.MIRROR),),
            success_criteria=("One body.",),
        )
        trials = (
            _trial("typed_direct", self.grown_step, self.source_box, plan=plan),
            _trial(
                "passthrough",
                self.source_step,
                self.source_box,
                disposition=CandidateDisposition.SOURCE_FALLBACK,
            ),
        )

        selection = rank_portfolio(trials, request_text=_GEAR_REQUEST)

        self.assertEqual(selection.winner.route, "typed_direct")

    def test_a_route_with_no_ledger_is_judged_against_the_request_alone(self) -> None:
        # The script route carries no plan at all; it must still be measured, and
        # it must still be kept when the request itself licenses the growth.
        trial = _trial("script", self.grown_step, self.source_box)
        self.assertIsNone(trial.result.plan if trial.result else "missing")

        rejected = assess_growth(
            source_bbox=self.source_box,
            candidate_step=self.grown_step,
            request_text=_GEAR_REQUEST,
            result=trial.result,
        )
        kept = assess_growth(
            source_bbox=self.source_box,
            candidate_step=self.grown_step,
            request_text="Add a taller cap to the part.",
            result=trial.result,
        )

        self.assertTrue(rejected.unwarranted)
        self.assertFalse(kept.unwarranted)


class ThresholdTests(AssessmentTests):
    """Sub-voxel growth is not material to any metric this benchmark computes."""

    def test_growth_below_one_voxel_is_not_material(self) -> None:
        nearly = self.root / "nearly.step"
        margin = self.voxel * 0.5
        _write_box(nearly, (40.0, 10.0 + margin, 40.0))
        shape_bounds.cache_clear()

        assessment = assess_growth(
            source_bbox=self.source_box,
            candidate_step=nearly,
            request_text=_GEAR_REQUEST,
            result=None,
        )

        self.assertTrue(assessment.measured)
        self.assertFalse(assessment.unwarranted)
        self.assertEqual(assessment.axes, ())
        self.assertEqual(assessment.note, "within_scoring_voxel")

    def test_growth_above_one_voxel_is_material(self) -> None:
        beyond = self.root / "beyond.step"
        margin = self.voxel * 4.0
        _write_box(beyond, (40.0, 10.0 + margin, 40.0))
        shape_bounds.cache_clear()

        assessment = assess_growth(
            source_bbox=self.source_box,
            candidate_step=beyond,
            request_text=_GEAR_REQUEST,
            result=None,
        )

        self.assertTrue(assessment.unwarranted)
        self.assertAlmostEqual(
            assessment.axes[0].voxels,
            2.0,
            delta=0.05,
        )


class VoxelFrameTests(unittest.TestCase):
    """The threshold tracks the metric it is derived from."""

    def test_the_divisor_matches_the_exporter_and_the_metric(self) -> None:
        from src.utils.mesh_export import VOXEL_DIVISOR as EXPORT_DIVISOR

        self.assertEqual(VOXEL_DIVISOR, EXPORT_DIVISOR)

    def test_a_degenerate_source_box_is_refused(self) -> None:
        box = _bbox((1.0, 1.0, 1.0), (1.0, 1.0, 1.0))

        with self.assertRaises(ValueError):
            voxel_edge_mm(box)

    def test_the_diagonal_is_the_euclidean_one(self) -> None:
        box = _bbox((0.0, 0.0, 0.0), (1.0, 2.0, 2.0))

        self.assertAlmostEqual(voxel_edge_mm(box), math.sqrt(9.0) / VOXEL_DIVISOR)


if __name__ == "__main__":
    unittest.main()
