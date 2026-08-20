from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.record_completed_case_metrics import record_completed_case_metrics
from src.cad_workbench.contracts import WorkbenchFailure


class RecordCompletedCaseMetricsTest(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path, Path]:
        case = root / "case"
        external = root / "external"
        packet = case / "final" / "edit-1" / "brep_end" / "1.0"
        packet.mkdir(parents=True)
        (external / "breps").mkdir(parents=True)
        candidate = packet / "tmp.stl"
        candidate.write_bytes(b"candidate")
        for name in ("start", "primary", "second"):
            (external / "breps" / f"{name}.stl").write_bytes(name.encode())
        task = {
            "task_id": "task-1",
            "request_text": "Make the requested edit.",
            "request_type": "edit",
            "source_name": "fixture",
            "start_step": str(external / "breps" / "start.step"),
            "permitted_views": [],
        }
        (case / "manifest.json").write_text(
            json.dumps({"schema_version": 1, "task": task}), encoding="utf-8"
        )
        workbench = {
            "schema_version": 1,
            "task_id": "task-1",
            "request_text": "Make the requested edit.",
            "run_mode": "strict",
            "selected_snapshot_id": "s-000001",
            "semantic_status": "verified",
            "semantic_finalization": {"outcome": "VERIFIED"},
            "validation": {"is_valid": True},
            "artifacts": {"stl": "tmp.stl", "settings": "settings.json"},
            "artifact_sha256": {
                "stl": hashlib.sha256(candidate.read_bytes()).hexdigest()
            },
        }
        (packet / "workbench.json").write_text(
            json.dumps(workbench), encoding="utf-8"
        )
        (packet / "settings.json").write_text(
            json.dumps(
                {
                    "edit_request_id": "task-1",
                    "start_time": 10.0,
                    "end_time": 13.5,
                    "failed_run": False,
                    "semantic_outcome": "VERIFIED",
                }
            ),
            encoding="utf-8",
        )
        (case / "openai_run_manifest.json").write_text(
            json.dumps(
                {
                    "manifest_version": 2,
                    "task_id": "task-1",
                    "run_id": "run-1",
                    "code_provenance": {"git_commit": "abc123"},
                    "config": {"model": "gpt-test"},
                }
            ),
            encoding="utf-8",
        )
        (case / "openai_events.jsonl").write_text(
            json.dumps({"kind": "api_response", "estimated_cost_usd": 1.25})
            + "\n"
            + json.dumps(
                {
                    "kind": "agent_usage",
                    "agent_role": "solver",
                    "usage_increment": {
                        "input_tokens": 100,
                        "cached_input_tokens": 20,
                        "output_tokens": 30,
                    },
                }
            )
            + "\n"
            + json.dumps(
                {
                    "kind": "agent_usage",
                    "agent_role": "decision_critic",
                    "usage_increment": {
                        "input_tokens": 40,
                        "cached_input_tokens": 0,
                        "output_tokens": 10,
                    },
                }
            )
            + "\n"
            + json.dumps(
                {
                    "kind": "orchestration_stage_metrics",
                    "metrics": {
                        "scout": {"count": 1, "elapsed_seconds": 0.4},
                        "solver": {"count": 3, "elapsed_seconds": 1.2},
                        "critic": {"count": 1, "elapsed_seconds": 0.8},
                        "recovery": {"count": 0, "elapsed_seconds": 0.0},
                        "render": {"count": 7, "elapsed_seconds": 0.6},
                        "finalize": {"count": 1, "elapsed_seconds": 0.5},
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (case / "case_state.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "task_id": "task-1",
                    "state": "SUCCEEDED",
                    "started_at": 10.0,
                    "ended_at": 13.5,
                    "stop_reason": "finalized",
                    "error": None,
                }
            ),
            encoding="utf-8",
        )
        references = root / "references.json"
        references.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "cases": [
                        {
                            "request_id": "task-1",
                            "request_text": "Make the requested edit.",
                            "start_stl": "breps/start.stl",
                            "primary_human_stl": "breps/primary.stl",
                            "second_human_stl": "breps/second.stl",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return case, references, external, root / "metrics.json"

    def test_requires_explicit_offline_evaluation_before_reading_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(
                WorkbenchFailure, "offline_evaluation_required"
            ):
                record_completed_case_metrics(
                    root / "missing-case",
                    root / "missing-references.json",
                    root / "missing-external",
                    root / "metrics.json",
                    offline_evaluation=False,
                    surface_sampling_seed=20260817,
                )

    def test_rejects_output_inside_case_and_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case, references, external, output = self._fixture(Path(temporary))
            with self.assertRaisesRegex(WorkbenchFailure, "output_inside_case"):
                record_completed_case_metrics(
                    case,
                    references,
                    external,
                    case / "metrics.json",
                    offline_evaluation=True,
                    surface_sampling_seed=7,
                )
            output.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(WorkbenchFailure, "metrics_output_exists"):
                record_completed_case_metrics(
                    case,
                    references,
                    external,
                    output,
                    offline_evaluation=True,
                    surface_sampling_seed=7,
                )
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve")

    def test_rejects_reference_request_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case, references, external, output = self._fixture(Path(temporary))
            raw = json.loads(references.read_text(encoding="utf-8"))
            raw["cases"][0]["request_text"] = "Different request."
            references.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(WorkbenchFailure, "request_mismatch"):
                record_completed_case_metrics(
                    case,
                    references,
                    external,
                    output,
                    offline_evaluation=True,
                    surface_sampling_seed=7,
                )

    def test_failed_terminal_case_without_final_packet_scores_zero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case, references, external, output = self._fixture(Path(temporary))
            for path in sorted((case / "final").rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink()
                else:
                    path.rmdir()
            (case / "final").rmdir()
            state = json.loads((case / "case_state.json").read_text(encoding="utf-8"))
            state["state"] = "FAILED"
            state["stop_reason"] = "model_error"
            (case / "case_state.json").write_text(json.dumps(state), encoding="utf-8")
            report = record_completed_case_metrics(
                case,
                references,
                external,
                output,
                offline_evaluation=True,
                surface_sampling_seed=7,
            )
            self.assertEqual(report["status"], "failed_zero")
            self.assertEqual(
                report["primary_human"],
                {
                    "chamfer_similarity_norm": 0.0,
                    "volumetric_f1": 0.0,
                    "diff_f1": 0.0,
                },
            )
            self.assertIsNone(report["input_sha256"]["candidate_stl"])
            self.assertIn("no finalized STL", report["failures"][0])

    def test_running_case_is_not_scoreable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case, references, external, output = self._fixture(Path(temporary))
            state = json.loads((case / "case_state.json").read_text(encoding="utf-8"))
            state["state"] = "RUNNING"
            state["ended_at"] = None
            (case / "case_state.json").write_text(json.dumps(state), encoding="utf-8")

            with self.assertRaisesRegex(WorkbenchFailure, "case_not_terminal"):
                record_completed_case_metrics(
                    case,
                    references,
                    external,
                    output,
                    offline_evaluation=True,
                    surface_sampling_seed=7,
                )

    def test_succeeded_case_without_final_packet_is_invalid_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case, references, external, output = self._fixture(Path(temporary))
            for path in sorted((case / "final").rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink()
                else:
                    path.rmdir()
            (case / "final").rmdir()

            with self.assertRaisesRegex(WorkbenchFailure, "invalid_final_packet"):
                record_completed_case_metrics(
                    case,
                    references,
                    external,
                    output,
                    offline_evaluation=True,
                    surface_sampling_seed=7,
                )

    @patch("scripts.record_completed_case_metrics.evals_diff.diff_f1")
    @patch("scripts.record_completed_case_metrics.evals_diff.volumetric_f1")
    @patch(
        "scripts.record_completed_case_metrics.evals_feature_geometric.chamfer_similarity_norm"
    )
    def test_records_two_references_metrics_and_provenance(
        self, chamfer, volume, difference
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case, references, external, output = self._fixture(Path(temporary))
            chamfer.side_effect = [0.8, 0.6, 0.75]
            volume.side_effect = [0.9, 0.7, 0.85]
            difference.side_effect = [0.5, 0.3, 0.8]
            report = record_completed_case_metrics(
                case,
                references,
                external,
                output,
                offline_evaluation=True,
                surface_sampling_seed=20260817,
                process_memory_limit_bytes=16 * 1024**3,
            )
            self.assertEqual(report, json.loads(output.read_text(encoding="utf-8")))
            self.assertEqual(report["request_id"], "task-1")
            self.assertEqual(report["status"], "scored")
            self.assertEqual(report["primary_human"]["diff_f1"], 0.5)
            self.assertEqual(report["second_human"]["diff_f1"], 0.3)
            self.assertEqual(report["mean_across_humans"]["diff_f1"], 0.4)
            self.assertEqual(report["worst_across_humans"]["diff_f1"], 0.3)
            self.assertEqual(report["human_reference_agreement"]["diff_f1"], 0.8)
            self.assertEqual(
                report["metric_outcomes"]["primary_human"]["diff_f1"]["status"],
                "COMPUTED",
            )
            self.assertEqual(report["run"]["estimated_cost_usd"], 1.25)
            self.assertEqual(
                report["run"]["agent_usage"]["solver"]["input_tokens"], 100
            )
            self.assertEqual(
                report["run"]["agent_usage"]["decision_critic"]["output_tokens"],
                10,
            )
            self.assertEqual(report["run"]["total_agent_usage"]["input_tokens"], 140)
            self.assertEqual(report["run"]["duration_seconds"], 3.5)
            self.assertEqual(
                report["run"]["stage_metrics"]["solver"],
                {"count": 3, "elapsed_seconds": 1.2},
            )
            self.assertEqual(report["run"]["git_commit"], "abc123")
            self.assertEqual(report["surface_sampling_seed"], 20260817)
            self.assertEqual(
                report["evaluator_configuration"],
                {
                    "voxel_divisor": 512,
                    "max_grid_voxels": None,
                    "process_memory_limit_bytes": 16 * 1024**3,
                },
            )
            for call in volume.call_args_list:
                self.assertEqual(call.kwargs["voxel_divisor"], 512)
                self.assertIsNone(call.kwargs["max_grid_voxels"])
            for call in difference.call_args_list:
                self.assertEqual(call.kwargs["voxel_divisor"], 512)
                self.assertIsNone(call.kwargs["max_grid_voxels"])
            self.assertEqual(len(report["input_sha256"]), 4)
            self.assertEqual(report["failures"], [])

    @patch("scripts.record_completed_case_metrics.evals_diff.diff_f1")
    @patch("scripts.record_completed_case_metrics.evals_diff.volumetric_f1")
    @patch(
        "scripts.record_completed_case_metrics.evals_feature_geometric.chamfer_similarity_norm"
    )
    def test_metric_error_or_nonfinite_is_not_mislabeled_as_numeric_zero(
        self, chamfer, volume, difference
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case, references, external, output = self._fixture(Path(temporary))
            chamfer.side_effect = RuntimeError("mesh failure")
            volume.return_value = float("nan")
            difference.return_value = 0.4
            report = record_completed_case_metrics(
                case,
                references,
                external,
                output,
                offline_evaluation=True,
                surface_sampling_seed=9,
            )
            self.assertIsNone(report["primary_human"]["chamfer_similarity_norm"])
            self.assertIsNone(report["primary_human"]["volumetric_f1"])
            self.assertEqual(report["primary_human"]["diff_f1"], 0.4)
            self.assertEqual(report["status"], "evaluation_incomplete")
            self.assertEqual(
                report["metric_outcomes"]["primary_human"]["volumetric_f1"]["status"],
                "EVALUATOR_ERROR",
            )
            self.assertEqual(len(report["failures"]), 6)

    @patch("scripts.record_completed_case_metrics._grid_cap_precondition")
    @patch("scripts.record_completed_case_metrics.evals_diff.diff_f1")
    def test_grid_cap_is_uncomputed_and_does_not_call_diff_evaluator(
        self, difference, grid_precondition
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case, references, external, output = self._fixture(Path(temporary))

            def precondition(metric_name, **_kwargs):
                if metric_name == "diff_f1":
                    return {
                        "code": "grid_cap_exceeded",
                        "dimensions": [1000, 1000, 300],
                        "required_voxels": 300_000_000,
                        "max_grid_voxels": 250_000_000,
                        "voxel_size": 0.1,
                        "estimated_boolean_grid_bytes_lower_bound": 900_000_000,
                    }
                return None

            grid_precondition.side_effect = precondition
            report = record_completed_case_metrics(
                case,
                references,
                external,
                output,
                offline_evaluation=True,
                surface_sampling_seed=9,
                max_grid_voxels=250_000_000,
            )

            self.assertIsNone(report["primary_human"]["diff_f1"])
            self.assertEqual(
                report["metric_outcomes"]["primary_human"]["diff_f1"]["status"],
                "UNCOMPUTED_GRID_CAP",
            )
            self.assertEqual(difference.call_count, 0)


if __name__ == "__main__":
    unittest.main()
