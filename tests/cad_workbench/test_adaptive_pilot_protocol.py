from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq
import pandas as pd

from scripts.audit_reference_agreement import audit_reference_agreement
from scripts.build_text_case_audit import build_case_manifest
from scripts.run_adaptive_pilot import build_run_plan, validate_pilot_protocol
from src.cad_workbench.contracts import WorkbenchFailure


PROTOCOL_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs/evaluations/adaptive-harness-pilot-protocol.json"
)


class AdaptivePilotProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_committed_protocol_is_complete_and_target_blind(self) -> None:
        validate_pilot_protocol(self.protocol)

        inference = self.protocol["inference_configuration"]
        self.assertEqual(inference["model"], "gpt-5.6-sol")
        self.assertEqual(inference["reasoning_effort"], "high")
        self.assertEqual(inference["run_mode"], "strict")
        self.assertEqual(inference["max_estimated_cost_usd_per_run"], 5.0)
        self.assertEqual(len(inference["request_ids"]), 10)
        self.assertEqual(self.protocol["paired_run_count"], 20)
        self.assertEqual(self.protocol["maximum_aggregate_exposure_usd"], 100.0)
        forbidden = {"difficulty", "human_result", "target", "evaluator_score"}
        self.assertTrue(forbidden.isdisjoint(inference))

    def test_validator_rejects_missing_fields_and_hidden_target_configuration(self) -> None:
        missing = copy.deepcopy(self.protocol)
        del missing["outcome_schema"]["required_fields"]
        with self.assertRaisesRegex(WorkbenchFailure, "invalid_pilot_protocol"):
            validate_pilot_protocol(missing)

        leaked = copy.deepcopy(self.protocol)
        leaked["inference_configuration"]["renderer"]["target"] = "human.step"
        with self.assertRaisesRegex(WorkbenchFailure, "target-blind"):
            validate_pilot_protocol(leaked)

    def test_build_run_plan_is_paired_and_create_only(self) -> None:
        plan = build_run_plan(self.protocol, self.root / "runs")

        self.assertEqual(len(plan["runs"]), 20)
        self.assertEqual(len({run["task_json"] for run in plan["runs"]}), 20)
        by_request: dict[str, list[dict[str, object]]] = {}
        for run in plan["runs"]:
            by_request.setdefault(str(run["request_id"]), []).append(run)
            self.assertFalse(Path(str(run["case_root"])).exists())
        self.assertTrue(all(len(items) == 2 for items in by_request.values()))
        self.assertTrue(
            all(
                {str(item["profile_label"]) for item in items}
                == {"published_autodesk", "adaptive_workbench"}
                for items in by_request.values()
            )
        )

    def test_case_manifest_reads_only_allowlisted_inputs_and_records_metadata(self) -> None:
        dataset = self.root / "dataset"
        (dataset / "breps").mkdir(parents=True)
        step = dataset / "breps/start.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
        parquet = self.root / "tasks.parquet"
        forbidden = "HUMAN_TARGET_SENTINEL"
        pd.DataFrame(
            [
                {
                    "request": "request-1",
                    "request_text": "Add a hole.",
                    "request_type": "text",
                    "file_name": "start.step",
                    "brep_start_path": [["breps/start.step"]],
                    "views": [],
                    "brep_end_path": forbidden,
                    "human_result": forbidden,
                    "evaluator_score": 1.0,
                }
            ]
        ).to_parquet(parquet, index=False)

        manifest = build_case_manifest(parquet, dataset)
        serialized = json.dumps(manifest)

        self.assertEqual(manifest["source_row_count"], 1)
        self.assertEqual(manifest["text_case_count"], 1)
        case = manifest["cases"][0]
        self.assertEqual(case["topology_counts"]["solid"], 1)
        self.assertEqual(case["topology_counts"]["face"], 6)
        self.assertEqual(case["topology_counts"]["edge"], 12)
        self.assertIn("request_sha256", case)
        self.assertIn("metadata_availability", case)
        self.assertNotIn(forbidden, serialized)
        self.assertNotIn("request_text", case)

    def test_reference_audit_requires_offline_flag_and_calls_repository_metrics(self) -> None:
        external = self.root / "external"
        external.mkdir()
        for name in ("start.stl", "a.stl", "b.stl"):
            cq.exporters.export(cq.Workplane("XY").box(1, 1, 1), str(external / name))
        pairs = self.root / "pairs.json"
        pairs.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "pairs": [
                        {
                            "request_id": "request-1",
                            "start_stl": "start.stl",
                            "reference_a_stl": "a.stl",
                            "reference_b_stl": "b.stl",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        output = self.root / "agreement.json"

        with self.assertRaisesRegex(WorkbenchFailure, "offline_evaluation_required"):
            audit_reference_agreement(
                pairs,
                external,
                output,
                offline_evaluation=False,
            )

        with (
            patch(
                "scripts.audit_reference_agreement.chamfer_similarity_norm",
                return_value=0.9,
            ) as chamfer,
            patch(
                "scripts.audit_reference_agreement.volumetric_f1",
                return_value=0.8,
            ) as volume,
            patch(
                "scripts.audit_reference_agreement.diff_f1",
                return_value=0.7,
            ) as diff,
        ):
            report = audit_reference_agreement(
                pairs,
                external,
                output,
                offline_evaluation=True,
            )

        self.assertEqual(report["pair_count"], 1)
        self.assertEqual(report["metrics"]["chamfer_similarity_norm"]["mean"], 0.9)
        self.assertTrue(output.is_file())
        chamfer.assert_called_once()
        volume.assert_called_once()
        diff.assert_called_once()
        self.assertIsInstance(chamfer.call_args.args[2], SimpleNamespace)


if __name__ == "__main__":
    unittest.main()
