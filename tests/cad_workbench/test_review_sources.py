from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.critic_tools import CriticToolRouter
from src.cad_workbench.review_sources import BoundReviewSource


class ReviewSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        task = TaskSpec("review-source", "Inspect alternatives.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service = WorkbenchService(self.controller, viewport_size=(64, 64))
        self.addCleanup(self.service.close)
        self.first = self.controller.try_action("noop_probe")
        self.second = self.controller.try_action("translate", vector=(1, 0, 0))
        self.sources = (
            BoundReviewSource.from_snapshot(
                self.service, "s-000000", role="START"
            ),
            BoundReviewSource.from_trial(
                self.service, self.first.trial_id, role="A"
            ),
            BoundReviewSource.from_trial(
                self.service, self.second.trial_id, role="B"
            ),
        )
        self.router = CriticToolRouter.from_sources(
            self.service,
            self.sources,
            max_output_chars=4096,
            analysis_role="selection_critic",
        )
        self.addCleanup(self.router.close)

    def execute(self, call_id: str, name: str, arguments: dict[str, object]):
        return self.router.execute(call_id, name, json.dumps(arguments))

    def test_sources_preserve_kind_identity_even_for_identical_bytes(self) -> None:
        start, first, second = self.sources
        identical_trial = BoundReviewSource(
            "A", "TRIAL", "t-identical", start.step_path, start.candidate_sha256
        )
        self.assertEqual(start.source_kind, "SNAPSHOT")
        self.assertEqual(first.source_kind, "TRIAL")
        self.assertEqual(start.candidate_sha256, identical_trial.candidate_sha256)
        self.assertEqual(start.bound_id, "snapshot:s-000000")
        self.assertEqual(identical_trial.bound_id, "trial:t-identical")
        self.assertNotEqual(start.bound_id, identical_trial.bound_id)
        self.assertNotEqual(first.candidate_sha256, second.candidate_sha256)

    def test_exact_handles_are_source_bound_and_cross_slot_use_is_stale(self) -> None:
        listed = self.execute(
            "list-a",
            "critic_list_entities",
            {"role": "A", "kind": "body", "offset": 0, "limit": 1},
        )
        handle = listed.output["result"]["entities"][0]["handle"]
        self.assertEqual(handle["snapshot_id"], "slot:A")

        stale = self.execute(
            "measure-b",
            "critic_measure_entities",
            {"role": "B", "handles": [handle]},
        )
        self.assertFalse(stale.output["ok"])
        self.assertEqual(stale.output["error"]["code"], "stale_selection")

    def test_selection_python_has_start_and_read_only_slots(self) -> None:
        result = self.execute(
            "python",
            "critic_python_eval",
            {
                "expression": (
                    "(start.val().Volume(), slots['A'].val().Volume(), "
                    "slots['B'].val().Center().x, 'workspace' in globals())"
                )
            },
        )
        self.assertTrue(result.output["ok"])
        self.assertEqual(result.output["result"]["value"], [6000.0, 6000.0, 1.0, False])

    @patch("src.cad_workbench.atlases.render_step_cameras")
    def test_atlas_uses_matched_framing_and_separates_source_cache(self, render) -> None:
        def fake(_step_path, outputs, **_kwargs):
            paths = {}
            for name, (output_path, camera) in outputs.items():
                output_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (camera.width, camera.height), "white").save(output_path)
                paths[name] = output_path
            return paths

        render.side_effect = fake
        start_source = self.sources[0]
        identical_trial = BoundReviewSource(
            "A",
            "TRIAL",
            "t-identical",
            start_source.step_path,
            start_source.candidate_sha256,
        )
        router = CriticToolRouter.from_sources(
            self.service,
            (start_source, identical_trial),
            max_output_chars=4096,
            analysis_role="selection_critic",
        )
        self.addCleanup(router.close)

        def execute(call_id, role):
            return router.execute(
                call_id, "critic_render_atlas", json.dumps({"role": role})
            )

        start = execute("atlas-start", "START")
        first = execute("atlas-a", "A")
        repeated = execute("atlas-a-2", "A")

        self.assertTrue(start.output["result"]["matched_framing"])
        self.assertTrue(first.output["result"]["matched_framing"])
        self.assertNotEqual(
            start.output["result"]["atlas_id"], first.output["result"]["atlas_id"]
        )
        self.assertEqual(
            first.output["result"]["atlas_id"], repeated.output["result"]["atlas_id"]
        )
        self.assertEqual(render.call_count, 2)

    def test_source_rejects_changed_geometry_bytes(self) -> None:
        source = self.sources[1]
        original = source.step_path.read_bytes()
        source.step_path.write_bytes(original + b"\nchanged")
        self.addCleanup(source.step_path.write_bytes, original)
        with self.assertRaisesRegex(ValueError, "changed"):
            source.verify()


if __name__ == "__main__":
    unittest.main()
