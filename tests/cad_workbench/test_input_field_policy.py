from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from src.cad_workbench.input_field_policy import (
    allowed_inference_fields,
    audit_input_record,
)


class InputFieldPolicyTests(unittest.TestCase):
    def test_original_and_normalized_start_fields_are_allowed(self) -> None:
        original = audit_input_record(
            {
                "request": "a",
                "request_text": "edit",
                "request_type": "edit",
                "file_name": "part",
                "brep_start_path": [["start.step"]],
                "views": [],
            }
        )
        normalized = audit_input_record(
            {
                "task_id": "a",
                "request_text": "edit",
                "request_type": "edit",
                "source_name": "part",
                "start_step": "start.step",
                "permitted_views": [],
            }
        )
        self.assertTrue(original.allowed)
        self.assertTrue(normalized.allowed)
        self.assertIn("request_text", allowed_inference_fields())

    def test_target_and_unknown_fields_fail_closed_without_values(self) -> None:
        audit = audit_input_record(
            {
                "request": "a",
                "human_reference_step": "secret.step",
                "sibling_run_score": 1.0,
                "new_unclassified_field": "value",
            }
        )
        self.assertFalse(audit.allowed)
        self.assertEqual(
            audit.forbidden_fields,
            ("human_reference_step", "sibling_run_score"),
        )
        self.assertEqual(audit.unknown_fields, ("new_unclassified_field",))

    def test_frozen_generation_manifest_contains_no_offline_selection_fields(self) -> None:
        root = Path(__file__).resolve().parents[2]
        manifest = json.loads(
            (
                root
                / "data/pilots/late-commitment-portfolio-v2-matched-10.json"
            ).read_text(encoding="utf-8")
        )
        forbidden = re.compile(
            r"(?:score|metric|rank|cohort|human|reference|target|previous|evaluator)",
            re.IGNORECASE,
        )

        def keys(value):
            if isinstance(value, dict):
                for name, item in value.items():
                    yield str(name)
                    yield from keys(item)
            elif isinstance(value, list):
                for item in value:
                    yield from keys(item)

        self.assertEqual(len(manifest["request_ids"]), 10)
        self.assertEqual(len(set(manifest["request_ids"])), 10)
        self.assertEqual([name for name in keys(manifest) if forbidden.search(name)], [])


if __name__ == "__main__":
    unittest.main()
