from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench.artifacts import SnapshotStore
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.inference_sandbox import build_inference_sandbox_policy
from src.cad_workbench.trials import TrialExecutor


VALID_EDIT = '''
def my_cad_function(args):
    start = cq.importers.importStep(args["input_file"])
    return start.translate((5, 0, 0))
'''

RAISING_EDIT = '''
def my_cad_function(args):
    raise RuntimeError("boom")
'''

TIMEOUT_EDIT = '''
def my_cad_function(args):
    import time
    time.sleep(2)
    return cq.importers.importStep(args["input_file"])
'''


class TrialExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.start_step = self.root / "start.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(self.start_step))
        task = TaskSpec(
            task_id="task-1",
            request_text="Move the box.",
            request_type="edit",
            source_name="box",
            start_step=self.start_step,
        )
        self.store = SnapshotStore.initialize(task, self.root / "case")
        self.denied_root = self.root / "targets"
        self.denied_root.mkdir()
        self.denied_sentinel = self.denied_root / "human.step"
        self.denied_sentinel.write_text("target", encoding="utf-8")
        self.sandbox_policy = build_inference_sandbox_policy(
            self.store.root,
            writable_roots=(),
            denied_roots=(self.denied_root,),
        )
        self.executor = TrialExecutor(
            self.store,
            python_executable=Path(__import__("sys").executable),
            timeout_seconds=5.0,
            sandbox_policy=self.sandbox_policy,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_valid_source_crosses_fresh_step_boundary(self) -> None:
        trial = self.executor.try_code(
            "s-000000", VALID_EDIT, label="translate"
        )

        self.assertEqual(trial.trial_id, "t-000000")
        self.assertEqual(trial.status, "validated")
        self.assertTrue(trial.is_keepable)
        self.assertEqual(trial.base_snapshot_id, "s-000000")
        self.assertEqual(trial.label, "translate")
        self.assertIsNone(trial.failure)
        self.assertIsNotNone(trial.candidate_step)
        self.assertTrue(trial.candidate_step.is_file())
        self.assertAlmostEqual(trial.summary.volume, 6000.0, places=3)
        self.assertEqual(trial.summary.center, (5.0, 0.0, 0.0))
        record = json.loads(
            (self.store.root / "trials/t-000000/record.json").read_text()
        )
        self.assertEqual(record["status"], "validated")
        self.assertEqual(record["label"], "translate")
        self.assertEqual(record["candidate_sha256"], trial.candidate_sha256)
        self.assertEqual(len(trial.candidate_sha256), 64)
        self.assertTrue((self.store.root / "trials/t-000000/source.py").is_file())

    def test_validated_candidate_cannot_change_before_review_or_keep(self) -> None:
        trial = self.executor.try_code("s-000000", VALID_EDIT)
        cq.exporters.export(
            cq.Workplane("XY").box(2, 3, 4), str(trial.candidate_step)
        )

        with self.assertRaises(WorkbenchFailure) as caught:
            self.executor.trial(trial.trial_id)

        self.assertEqual(caught.exception.code, "trial_artifact_integrity_error")

    def test_candidate_environment_does_not_expose_xauthority(self) -> None:
        source = '''
def my_cad_function(args):
    import os
    print("XAUTHORITY=" + str(os.environ.get("XAUTHORITY")))
    return cq.importers.importStep(args["input_file"])
'''
        with patch.dict(os.environ, {"XAUTHORITY": "/tmp/private-xauthority"}):
            trial = self.executor.try_code("s-000000", source)

        stdout = (
            self.store.root / "trials" / trial.trial_id / "stdout.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("XAUTHORITY=None", stdout)

    def test_exception_cannot_change_current_snapshot(self) -> None:
        before = self.store.current.snapshot_id

        trial = self.executor.try_code(before, RAISING_EDIT)

        self.assertEqual(trial.status, "failed")
        self.assertFalse(trial.is_keepable)
        self.assertEqual(trial.failure.code, "candidate_exception")
        self.assertIn("RuntimeError: boom", trial.failure.message)
        self.assertEqual(self.store.current.snapshot_id, before)

    def test_candidate_cannot_read_target_sentinel(self) -> None:
        source = f'''\
def my_cad_function(args):
    open({str(self.denied_sentinel)!r}, encoding="utf-8").read()
    return cq.importers.importStep(args["input_file"])
'''

        trial = self.executor.try_code("s-000000", source)

        self.assertEqual(trial.status, "failed")
        self.assertEqual(trial.failure.code, "candidate_exception")
        self.assertIn("PermissionError", trial.failure.message)

    def test_missing_function_is_recorded_as_candidate_exception(self) -> None:
        trial = self.executor.try_code("s-000000", "value = 3")

        self.assertEqual(trial.status, "failed")
        self.assertEqual(trial.failure.code, "candidate_exception")
        self.assertIn("my_cad_function", trial.failure.message)

    def test_none_result_is_recorded_as_export_failure(self) -> None:
        source = "def my_cad_function(args):\n    return None\n"

        trial = self.executor.try_code("s-000000", source)

        self.assertEqual(trial.status, "failed")
        self.assertEqual(trial.failure.code, "export_failure")

    def test_timeout_is_recorded_and_process_is_stopped(self) -> None:
        executor = TrialExecutor(
            self.store,
            python_executable=Path(__import__("sys").executable),
            timeout_seconds=0.1,
            sandbox_policy=self.sandbox_policy,
        )

        trial = executor.try_code("s-000000", TIMEOUT_EDIT)

        self.assertEqual(trial.status, "failed")
        self.assertEqual(trial.failure.code, "candidate_timeout")
        self.assertEqual(self.store.current.snapshot_id, "s-000000")

    def test_candidate_receives_copy_not_authoritative_parent_step(self) -> None:
        parent_bytes = self.store.current.step_path.read_bytes()
        source = '''
def my_cad_function(args):
    with open(args["input_file"], "wb") as stream:
        stream.write(b"corrupted by candidate")
    return cq.Workplane("XY").box(1, 1, 1)
'''

        trial = self.executor.try_code("s-000000", source)

        self.assertEqual(trial.status, "validated")
        self.assertEqual(self.store.current.step_path.read_bytes(), parent_bytes)
        self.assertEqual(trial.summary.volume, 1.0)

    def test_candidate_write_to_known_snapshot_path_is_blocked(self) -> None:
        parent_step = self.store.current.step_path
        parent_bytes = parent_step.read_bytes()
        source = f'''
def my_cad_function(args):
    try:
        with open({str(parent_step)!r}, "wb") as stream:
            stream.write(b"corrupted by candidate")
        print("AUTHORITATIVE_WRITE_ALLOWED")
    except PermissionError:
        print("AUTHORITATIVE_WRITE_BLOCKED")
    return cq.Workplane("XY").box(1, 1, 1)
'''

        trial = self.executor.try_code("s-000000", source)

        self.assertEqual(trial.status, "validated")
        stdout = (
            self.store.root / "trials" / trial.trial_id / "stdout.txt"
        ).read_text()
        self.assertIn("AUTHORITATIVE_WRITE_BLOCKED", stdout)
        self.assertNotIn("AUTHORITATIVE_WRITE_ALLOWED", stdout)
        self.assertEqual(parent_step.read_bytes(), parent_bytes)

    def test_unknown_parent_does_not_create_trial_directory(self) -> None:
        with self.assertRaisesRegex(Exception, "unknown_snapshot"):
            self.executor.try_code("s-999999", VALID_EDIT)

        self.assertEqual(list((self.store.root / "trials").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
