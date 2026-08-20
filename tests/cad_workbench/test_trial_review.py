from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

import cadquery as cq
from PIL import Image

from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.controller import WorkbenchController
from tests.cad_workbench.render_fakes import install_fast_rendering


TRANSLATE = '''
def my_cad_function(args):
    start = cq.importers.importStep(args["input_file"])
    return start.translate((5, 0, 0))
'''


class DetachedTrialReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        install_fast_rendering(self)
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        task = TaskSpec("review-task", "Move the box.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(96, 80),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_successful_trial_renders_without_snapshot_promotion(self) -> None:
        trial = self.controller.try_code(TRANSLATE)

        review = self.controller.review_trial(trial.trial_id, view="front")

        self.assertEqual(review.review_id, "rv-000000")
        self.assertEqual(review.trial_id, trial.trial_id)
        self.assertEqual(review.base_snapshot_id, "s-000000")
        self.assertEqual(review.view_name, "front")
        self.assertEqual(self.controller.current.snapshot_id, "s-000000")
        self.assertEqual(len(self.controller.snapshots), 1)
        self.assertEqual(review.delta["center"], [5.0, 0.0, 0.0])
        self.assertEqual(review.delta["volume"], 0.0)
        self.assertTrue(review.image_path.is_file())
        with Image.open(review.image_path) as image:
            self.assertEqual(image.size, (96, 80))

    def test_failed_trial_cannot_be_reviewed(self) -> None:
        trial = self.controller.try_code("raise RuntimeError('boom')")

        with self.assertRaisesRegex(WorkbenchFailure, "trial_not_reviewable"):
            self.controller.review_trial(trial.trial_id)

    def test_unknown_view_is_rejected_before_creating_review(self) -> None:
        trial = self.controller.try_code(TRANSLATE)

        with self.assertRaisesRegex(WorkbenchFailure, "unknown_view"):
            self.controller.review_trial(trial.trial_id, view="diagonal-ish")

        self.assertEqual(self.controller.reviews, ())

    def test_compare_trials_builds_same_camera_evidence_without_promotion(self) -> None:
        positive = self.controller.try_code(TRANSLATE, label="positive-x")
        negative = self.controller.try_code(
            TRANSLATE.replace("(5, 0, 0)", "(-5, 0, 0)"), label="negative-x"
        )

        comparison = self.controller.compare_trials(
            [positive.trial_id, negative.trial_id], views=["front", "right"]
        )

        data = comparison.to_data()
        self.assertEqual(data["evidence_id"], "cmp-000000")
        self.assertEqual(data["trial_ids"], ["t-000000", "t-000001"])
        self.assertEqual(data["views"], ["front", "right"])
        self.assertEqual(
            [entry["label"] for entry in data["entries"]],
            ["positive-x", "negative-x"],
        )
        cameras = {
            view["view_name"]: view["camera"]
            for view in data["entries"][0]["renders"]
        }
        for entry in data["entries"][1:]:
            self.assertEqual(
                {view["view_name"]: view["camera"] for view in entry["renders"]},
                cameras,
            )
        self.assertNotIn("winner", json.dumps(data).lower())
        self.assertNotIn("ranking", json.dumps(data).lower())
        self.assertEqual(self.controller.current.snapshot_id, "s-000000")
        self.assertEqual(len(self.controller.snapshots), 1)
        for entry in data["entries"]:
            for render in entry["renders"]:
                self.assertTrue(Path(render["image_path"]).is_file())

    def test_comparison_camera_frames_base_and_all_candidates(self) -> None:
        positive = self.controller.try_code(
            TRANSLATE.replace("(5, 0, 0)", "(100, 0, 0)")
        )
        negative = self.controller.try_code(
            TRANSLATE.replace("(5, 0, 0)", "(-100, 0, 0)")
        )

        comparison = self.controller.compare_trials(
            [positive.trial_id, negative.trial_id], views=["front"]
        ).to_data()

        self.assertEqual(comparison["framing_bounds"][0], -101.0)
        self.assertEqual(comparison["framing_bounds"][3], 101.0)
        camera = comparison["entries"][0]["renders"][0]["camera"]
        self.assertGreater(camera["scale"], 100.0)

    def test_comparison_cache_binds_geometry_order_views_and_layout(self) -> None:
        first = self.controller.try_code(TRANSLATE, label="first")
        second = self.controller.try_code(
            TRANSLATE.replace("(5, 0, 0)", "(0, 5, 0)"), label="second"
        )

        original = self.controller.compare_trials(
            [first.trial_id, second.trial_id], views=["front", "right"]
        )
        repeated = self.controller.compare_trials(
            [first.trial_id, second.trial_id], views=["front", "right"]
        )
        reversed_order = self.controller.compare_trials(
            [second.trial_id, first.trial_id], views=["front", "right"]
        )

        self.assertEqual(original.evidence_id, repeated.evidence_id)
        self.assertNotEqual(original.evidence_id, reversed_order.evidence_id)
        self.assertEqual(original.to_data()["layout_version"], "trial-comparison-v2")
        self.assertEqual(
            original.to_data()["source_step_sha256"],
            [first.candidate_sha256, second.candidate_sha256],
        )

    def test_comparison_is_registered_integrity_checked_evidence(self) -> None:
        service = WorkbenchService(self.controller)
        self.addCleanup(service.close)
        first = self.controller.try_code(TRANSLATE, label="first")
        second = self.controller.try_code(
            TRANSLATE.replace("(5, 0, 0)", "(0, 5, 0)"), label="second"
        )
        comparison = self.controller.compare_trials(
            [first.trial_id, second.trial_id], views=["toprightiso"]
        )

        evidence = service.read_evidence(comparison.evidence_id)
        self.assertEqual(evidence["evidence_id"], comparison.evidence_id)
        comparison.path.write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            service.read_evidence(comparison.evidence_id)

    def test_comparison_detects_modified_registered_image(self) -> None:
        service = WorkbenchService(self.controller)
        self.addCleanup(service.close)
        first = self.controller.try_code(TRANSLATE, label="first")
        second = self.controller.try_code(
            TRANSLATE.replace("(5, 0, 0)", "(0, 5, 0)"), label="second"
        )
        comparison = self.controller.compare_trials(
            [first.trial_id, second.trial_id], views=["front"]
        )
        image_path = Path(
            comparison.to_data()["entries"][0]["renders"][0]["image_path"]
        )
        image_path.write_bytes(b"not the registered image")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            service.read_evidence(comparison.evidence_id)

    def test_comparison_rejects_duplicates_before_rendering(self) -> None:
        trial = self.controller.try_code(TRANSLATE)

        with self.assertRaisesRegex(WorkbenchFailure, "invalid_trial_comparison"):
            self.controller.compare_trials(
                [trial.trial_id, trial.trial_id], views=["front"]
            )

        self.assertEqual(self.controller.reviews, ())


if __name__ == "__main__":
    unittest.main()
