from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cadquery as cq
import pandas as pd

from scripts.audit_text_case_starts import audit_text_case_starts


class StartAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "breps").mkdir(parents=True)
        self.start_step = self.dataset / "breps" / "start.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(self.start_step))
        self.parquet = self.root / "tasks.parquet"
        self.output = self.root / "audit.json"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_audit_reads_only_allowlisted_start_fields(self) -> None:
        forbidden_value = "DO_NOT_EXPOSE_HUMAN_TARGET"
        pd.DataFrame(
            [
                {
                    "request": "request-1",
                    "request_text": "Add a hole.",
                    "request_type": "text",
                    "file_name": "source.step",
                    "brep_start_path": [["breps/start.step"]],
                    "views": [],
                    "brep_end_path": forbidden_value,
                    "human_result": forbidden_value,
                    "evaluator_score": 1.0,
                },
                {
                    "request": "request-video",
                    "request_text": None,
                    "request_type": "video",
                    "file_name": "source.step",
                    "brep_start_path": [["breps/start.step"]],
                    "views": [],
                    "brep_end_path": forbidden_value,
                    "human_result": forbidden_value,
                    "evaluator_score": 1.0,
                },
            ]
        ).to_parquet(self.parquet, index=False)

        report = audit_text_case_starts(self.parquet, self.dataset, self.output)

        persisted = json.loads(self.output.read_text(encoding="utf-8"))
        serialized = json.dumps(persisted)
        self.assertEqual(report["source_row_count"], 2)
        self.assertEqual(report["text_task_count"], 1)
        self.assertEqual(report["processed_count"], 1)
        self.assertEqual(report["valid_count"], 1)
        self.assertEqual(report["invalid_count"], 0)
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(persisted["cases"][0]["request_id"], "request-1")
        self.assertEqual(persisted["cases"][0]["source_step"], "breps/start.step")
        self.assertEqual(persisted["cases"][0]["summary"]["solid_count"], 1)
        self.assertNotIn(forbidden_value, serialized)
        self.assertNotIn("brep_end_path", serialized)
        self.assertNotIn("human_result", serialized)
        self.assertNotIn("evaluator_score", serialized)

    def test_audit_refuses_to_overwrite_output(self) -> None:
        self.output.write_text("occupied", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            audit_text_case_starts(self.parquet, self.dataset, self.output)


if __name__ == "__main__":
    unittest.main()
