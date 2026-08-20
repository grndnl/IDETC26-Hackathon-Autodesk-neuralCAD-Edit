from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.cad_workbench.atlases import STANDARD_ATLAS_VIEWS
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController


class AtlasStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        task = TaskSpec("atlas-task", "Inspect the box.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(32, 32),
        )

    @staticmethod
    def _fake_render_batch(step_path, outputs, **kwargs):
        rendered = {}
        for name, (output_path, camera) in outputs.items():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (camera.width, camera.height), "white").save(output_path)
            rendered[name] = output_path
        return rendered

    @patch(
        "src.cad_workbench.atlases.render_step_cameras",
        side_effect=_fake_render_batch,
    )
    def test_snapshot_atlas_is_complete_cached_and_integrity_checked(self, render) -> None:
        first = self.controller.atlases.render_snapshot("s-000000")
        replay = self.controller.atlases.render_snapshot("s-000000")

        self.assertIs(first, replay)
        self.assertEqual(first.evidence_id, "a-000000")
        self.assertEqual(first.artifact["views"], list(STANDARD_ATLAS_VIEWS))
        self.assertEqual(len(first.artifact["renders"]), 7)
        self.assertEqual(render.call_count, 1)
        self.assertTrue(first.atlas_path.is_file())
        with Image.open(first.atlas_path) as image:
            self.assertEqual(image.size, (128, 64))

        first.atlas_path.write_bytes(b"changed")
        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.controller.atlases.record(first.evidence_id)

    @patch(
        "src.cad_workbench.atlases.render_step_cameras",
        side_effect=_fake_render_batch,
    )
    def test_trial_atlases_can_share_union_framing(self, render) -> None:
        left = self.controller.try_action("translate", vector=(-100, 0, 0))
        right = self.controller.try_action("translate", vector=(100, 0, 0))

        records = self.controller.atlases.render_trial_comparison(
            [left.trial_id, right.trial_id]
        )

        self.assertEqual([item.evidence_id for item in records], ["a-000000", "a-000001"])
        self.assertEqual(
            records[0].artifact["framing_bounds"],
            records[1].artifact["framing_bounds"],
        )
        self.assertEqual(render.call_count, 2)
        left_outputs = render.call_args_list[0].args[1]
        right_outputs = render.call_args_list[1].args[1]
        for view_name in STANDARD_ATLAS_VIEWS:
            left_camera = left_outputs[view_name][1]
            right_camera = right_outputs[view_name][1]
            self.assertEqual(left_camera, right_camera)

    @patch(
        "src.cad_workbench.atlases.render_step_cameras",
        side_effect=_fake_render_batch,
    )
    def test_promoted_trial_gets_snapshot_bound_atlas_record(self, render) -> None:
        trial = self.controller.try_action("translate", vector=(10, 0, 0))
        trial_atlas = self.controller.atlases.render_trial(trial.trial_id)
        accepted = self.controller.keep(trial.trial_id)

        snapshot_atlas = self.controller.atlases.render_snapshot(accepted.snapshot_id)

        self.assertNotEqual(snapshot_atlas.evidence_id, trial_atlas.evidence_id)
        self.assertEqual(trial_atlas.artifact["source_kind"], "trial")
        self.assertEqual(trial_atlas.artifact["source_id"], trial.trial_id)
        self.assertEqual(snapshot_atlas.artifact["source_kind"], "snapshot")
        self.assertEqual(snapshot_atlas.artifact["source_id"], accepted.snapshot_id)
        self.assertEqual(render.call_count, 2)

    @patch(
        "src.cad_workbench.atlases.render_step_cameras",
        side_effect=_fake_render_batch,
    )
    def test_matched_framing_identity_is_part_of_atlas_cache(self, render) -> None:
        start_only = self.controller.atlases.render_snapshot("s-000000")
        trial = self.controller.try_action("noop_probe")
        accepted = self.controller.keep(trial.trial_id)

        start_matched, candidate_matched = (
            self.controller.atlases.render_snapshot_comparison(
                ["s-000000", accepted.snapshot_id]
            )
        )

        self.assertNotEqual(start_only.evidence_id, start_matched.evidence_id)
        self.assertEqual(
            start_matched.artifact["framing_source_ids"],
            ["s-000000", accepted.snapshot_id],
        )
        self.assertTrue(start_matched.artifact["matched_framing"])
        self.assertTrue(candidate_matched.artifact["matched_framing"])
        self.assertEqual(render.call_count, 3)

    @patch(
        "src.cad_workbench.atlases.render_step_cameras",
        side_effect=_fake_render_batch,
    )
    def test_manifest_and_component_image_tampering_are_detected(self, render) -> None:
        record = self.controller.atlases.render_snapshot("s-000000")
        component = Path(record.artifact["renders"][0]["image_path"])
        component.write_bytes(b"changed")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.controller.atlases.record(record.evidence_id)

        self.assertNotEqual(
            hashlib.sha256(component.read_bytes()).hexdigest(),
            record.artifact["renders"][0]["image_sha256"],
        )

    @patch(
        "src.cad_workbench.atlases.render_step_cameras",
        side_effect=WorkbenchFailure("atlas_render_failure", "display exited"),
    )
    def test_failed_atlas_retains_diagnostics_and_next_attempt_uses_new_id(
        self, render
    ) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "atlas_render_failure"):
            self.controller.atlases.render_snapshot("s-000000")

        failed = self.controller.store.root / "atlases/a-000000/failure.json"
        self.assertTrue(failed.is_file())
        failure = __import__("json").loads(failed.read_text())
        self.assertEqual(failure["status"], "RENDER_FAILED")
        self.assertEqual(failure["error_type"], "WorkbenchFailure")

        render.side_effect = self._fake_render_batch
        recovered = self.controller.atlases.render_snapshot("s-000000")
        self.assertEqual(recovered.evidence_id, "a-000001")


if __name__ == "__main__":
    unittest.main()
