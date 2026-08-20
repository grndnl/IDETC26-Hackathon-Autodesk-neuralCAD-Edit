from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.executions import ExecutionStore
from src.cad_workbench.worker import PersistentWorker
from tests.cad_workbench.test_intent import minimal_ledger, minimal_v2_ledger


class ExecutionStoreTests(unittest.TestCase):
    def test_records_immutable_sequential_cell_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ExecutionStore.initialize(root)

            first = store.record(
                {
                    "command": "exec",
                    "source": "print('hello')",
                    "value": None,
                    "stdout": "hello\n",
                    "stderr": "",
                    "exception": None,
                    "status": "succeeded",
                    "started_at_utc": "2026-08-15T12:00:00+00:00",
                    "ended_at_utc": "2026-08-15T12:00:00.010000+00:00",
                    "kernel": {"kernel_id": "kernel-test"},
                    "parent_event_sequence": 1,
                    "created_references": ["s-000000"],
                    "wall_time_seconds": 0.01,
                }
            )
            second = store.record(
                {
                    "command": "eval",
                    "source": "1 + 1",
                    "value": 2,
                    "stdout": "",
                    "stderr": "",
                    "exception": None,
                    "status": "succeeded",
                    "started_at_utc": "2026-08-15T12:00:01+00:00",
                    "ended_at_utc": "2026-08-15T12:00:01.001000+00:00",
                    "kernel": {"kernel_id": "kernel-test"},
                    "parent_event_sequence": 2,
                    "created_references": [],
                    "wall_time_seconds": 0.001,
                }
            )

            self.assertEqual(first.execution_id, "x-000000")
            self.assertEqual(second.execution_id, "x-000001")
            self.assertEqual(
                store.record_for_id("x-000000").created_references,
                ("s-000000",),
            )
            artifact = json.loads(first.path.read_text(encoding="utf-8"))
            self.assertEqual(artifact["source"], "print('hello')")
            self.assertEqual(artifact["stdout"], "hello\n")
            self.assertEqual(artifact["status"], "succeeded")
            self.assertIn("started_at_utc", artifact)
            self.assertIn("ended_at_utc", artifact)
            self.assertIn("kernel", artifact)
            self.assertIn("parent_event_sequence", artifact)

            first.path.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
                store.record_for_id("x-000000")


class WorkerExecutionEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        task = TaskSpec("execution-task", "Translate the body.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
        )
        self.service = WorkbenchService(self.controller, viewport_size=(64, 64))
        self.addCleanup(self.service.close)
        self.worker = PersistentWorker(self.controller.store.root, self.service).start()
        self.addCleanup(self.worker.shutdown)
        self.client = self.worker.client()

    def test_cell_writes_direct_ledger_and_returns_both_artifact_ids(self) -> None:
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_ledger()!r}))\n"
            "print('ledger written')"
        )

        result = self.client.exec(source)

        self.assertIsNone(result.exception)
        self.assertEqual(result.execution_id, "x-000000")
        self.assertEqual(result.intent_capture["status"], "valid")
        self.assertEqual(
            result.intent_capture["revision"]["revision_id"], "i-000000"
        )
        execution_path = self.controller.store.root / "executions/x-000000.json"
        revision_path = self.controller.store.root / "intent/revisions/i-000000.json"
        self.assertTrue(execution_path.is_file())
        self.assertTrue(revision_path.is_file())
        artifact = json.loads(execution_path.read_text(encoding="utf-8"))
        self.assertEqual(artifact["command"], "exec")
        self.assertEqual(artifact["stdout"], "ledger written\n")
        self.assertEqual(artifact["intent_revision_id"], "i-000000")
        self.assertEqual(artifact["status"], "succeeded")
        self.assertEqual(artifact["kernel"]["kernel_id"], self.worker.kernel_id)
        events = [
            json.loads(line)
            for line in (self.controller.store.root / "events.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        cell_event = next(item for item in events if item["kind"] == "workbench_cell")
        self.assertEqual(
            artifact["parent_event_sequence"], cell_event["event_sequence"]
        )

    def test_failing_cell_is_still_recorded(self) -> None:
        result = self.client.exec("raise RuntimeError('record me')")

        self.assertEqual(result.execution_id, "x-000000")
        self.assertIn("RuntimeError: record me", result.exception)
        artifact = json.loads(
            (self.controller.store.root / "executions/x-000000.json").read_text()
        )
        self.assertIn("RuntimeError: record me", artifact["exception"])
        self.assertEqual(artifact["status"], "failed")
        self.assertEqual(result.intent_capture["status"], "missing")

    def test_malformed_ledger_is_reported_without_worker_protocol_failure(self) -> None:
        result = self.client.exec("intent_path.write_text('{')")

        self.assertIsNone(result.exception)
        self.assertEqual(result.intent_capture["status"], "invalid")
        self.assertEqual(
            result.intent_capture["error"]["code"], "invalid_intent_ledger"
        )
        self.assertTrue(
            Path(result.intent_capture["invalid_path"]).is_file()
        )

    def test_transactional_worker_keeps_invalid_draft_recoverable(self) -> None:
        self.worker.shutdown()
        self.service.close()
        self.service = WorkbenchService(
            self.controller, viewport_size=(64, 64), run_mode="strict"
        )
        self.worker = PersistentWorker(
            self.controller.store.root, self.service
        ).start()
        self.addCleanup(self.service.close)
        self.addCleanup(self.worker.shutdown)
        self.client = self.worker.client()

        invalid = self.client.exec("intent_path.write_text('{')")
        trial = self.client.exec(
            "source = '''\n"
            "def my_cad_function(args):\n"
            "    return cq.importers.importStep(args['input_file'])\n"
            "'''\n"
            "candidate = workspace.try_code(source, label='draft-independent')"
        )

        self.assertIsNone(invalid.exception)
        self.assertEqual(invalid.intent_capture["draft_status"], "invalid")
        self.assertEqual(
            invalid.intent_capture["error"]["code"], "invalid_intent_draft"
        )
        self.assertIsNone(trial.exception)
        self.assertIn("t-000000", trial.created_references)

    def test_transactional_worker_explicitly_commits_migrated_draft(self) -> None:
        self.worker.shutdown()
        self.service.close()
        self.service = WorkbenchService(
            self.controller, viewport_size=(64, 64), run_mode="strict"
        )
        self.worker = PersistentWorker(
            self.controller.store.root, self.service
        ).start()
        self.addCleanup(self.service.close)
        self.addCleanup(self.worker.shutdown)
        self.client = self.worker.client()
        ledger = minimal_v2_ledger("Translate the body.")

        result = self.client.exec(
            "import json\n"
            f"intent_path.write_text(json.dumps({ledger!r}))\n"
            "checked = intent.validate_draft()\n"
            "revision = intent.commit_draft()"
        )

        self.assertIsNone(result.exception)
        self.assertTrue(self.client.eval("checked['valid']").value)
        self.assertEqual(
            self.client.eval("revision.revision_id").value, "i-000000"
        )
        self.assertEqual(result.intent_capture["current_revision_id"], "i-000000")
        self.assertTrue(
            (
                self.controller.store.root
                / "intent/revisions/i-000000/revision.json"
            ).is_file()
        )


if __name__ == "__main__":
    unittest.main()
