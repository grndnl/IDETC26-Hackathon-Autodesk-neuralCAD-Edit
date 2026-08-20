from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq

from scripts.consolidate_all48_results import (
    aggregate_metrics,
    discover_baseline_settings,
    evaluation_jobs,
    evaluation_paths,
    materialize_baseline_case,
    score_baseline_case,
    select_adaptive_cases,
    validate_existing_metric,
    validate_exact_request_set,
)
from src.cad_workbench.attempts import AttemptStore


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_adaptive_case(
    campaign: Path, request_id: str, state: str, *, stop_reason: str | None = None
) -> Path:
    case = campaign / "cases" / request_id
    write_json(
        case / "manifest.json",
        {
            "schema_version": 1,
            "task": {"task_id": request_id, "request_text": f"request {request_id}"},
        },
    )
    write_json(
        case / "case_state.json",
        {
            "schema_version": 1,
            "task_id": request_id,
            "state": state,
            "stop_reason": stop_reason,
        },
    )
    return case


class ConsolidatedInventoryTests(unittest.TestCase):
    def test_duplicate_legacy_roots_do_not_gain_precedence_from_argument_order(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first = root / "first"
            retry = root / "retry"
            write_adaptive_case(first, "a", "FAILED", stop_reason="render")
            write_adaptive_case(retry, "a", "SUCCEEDED")

            with self.assertRaisesRegex(RuntimeError, "ambiguous duplicate"):
                select_adaptive_cases([first, retry])
            with self.assertRaisesRegex(RuntimeError, "ambiguous duplicate"):
                select_adaptive_cases([retry, first])

    def test_explicit_attempt_policy_selects_success_independent_of_directory_order(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            campaign = Path(raw) / "campaign"
            container = campaign / "cases" / "a"
            store = AttemptStore(container, request_id="a")
            failed = store.create(configuration_sha256="config")
            failed_case = Path(failed.case_root)
            write_json(
                failed_case / "manifest.json",
                {"schema_version": 1, "task": {"task_id": "a"}},
            )
            write_json(
                failed_case / "case_state.json",
                {"schema_version": 1, "task_id": "a", "state": "FAILED", "stop_reason": "render"},
            )
            store.finalize(failed.attempt_id, state="FAILED", stop_reason="render", estimated_cost_usd=1.0)
            success = store.create(configuration_sha256="config")
            success_case = Path(success.case_root)
            write_json(
                success_case / "manifest.json",
                {"schema_version": 1, "task": {"task_id": "a"}},
            )
            write_json(
                success_case / "case_state.json",
                {"schema_version": 1, "task_id": "a", "state": "SUCCEEDED", "stop_reason": "finalized"},
            )
            store.finalize(success.attempt_id, state="SUCCEEDED", stop_reason="finalized", estimated_cost_usd=2.0)
            latest_failure = store.create(configuration_sha256="config")
            latest_case = Path(latest_failure.case_root)
            write_json(
                latest_case / "manifest.json",
                {"schema_version": 1, "task": {"task_id": "a"}},
            )
            write_json(
                latest_case / "case_state.json",
                {"schema_version": 1, "task_id": "a", "state": "FAILED", "stop_reason": "critic"},
            )
            store.finalize(latest_failure.attempt_id, state="FAILED", stop_reason="critic", estimated_cost_usd=3.0)
            store.write_canonical()

            selected, superseded = select_adaptive_cases([campaign])

            self.assertEqual(selected["a"].case_root, success_case.resolve())
            self.assertEqual(selected["a"].state, "SUCCEEDED")
            self.assertEqual(
                superseded["a"], [failed_case.resolve(), latest_case.resolve()]
            )

    def test_nonterminal_adaptive_attempt_is_not_collectable(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            write_adaptive_case(root, "a", "RUNNING")

            selected, superseded = select_adaptive_cases([root])

            self.assertEqual(selected, {})
            self.assertEqual(superseded, {})

    def test_baseline_discovery_requires_one_settings_record_per_request(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            candidate = root / "case" / "candidate.step"
            candidate.parent.mkdir(parents=True)
            candidate.write_text("STEP", encoding="utf-8")
            write_json(
                root / "case" / "settings.json",
                {
                    "edit_request_id": "a",
                    "filename": str(candidate),
                    "userId": "gpt-5.6-sol_openai-high_cadquery-script",
                },
            )

            selected = discover_baseline_settings([root])

            self.assertEqual(selected["a"].settings_path, (root / "case" / "settings.json").resolve())
            self.assertEqual(selected["a"].candidate_step, candidate.resolve())

    def test_exact_request_validation_reports_missing_and_extra_ids(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "missing=.*b.*extra=.*c"):
            validate_exact_request_set({"a", "b"}, {"a", "c"}, label="adaptive")

    def test_evaluation_jobs_are_adaptive_then_baseline_in_reference_order(self) -> None:
        jobs = evaluation_jobs(["b", "a"])

        self.assertEqual(
            jobs,
            [("adaptive", "b"), ("adaptive", "a"), ("baseline", "b"), ("baseline", "a")],
        )

    def test_materialized_baseline_settings_point_to_collection_step(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source_step = root / "source" / "candidate.step"
            source_step.parent.mkdir(parents=True)
            cq.exporters.export(cq.Workplane("XY").box(1, 2, 3), str(source_step))
            source_settings = root / "source" / "settings.json"
            write_json(
                source_settings,
                {
                    "edit_request_id": "a",
                    "filename": str(source_step),
                    "userId": "gpt-5.6-sol_openai-high_cadquery-script",
                },
            )
            collection = root / "collection"

            materialize_baseline_case(
                collection,
                type(
                    "Baseline",
                    (),
                    {
                        "request_id": "a",
                        "settings_path": source_settings.resolve(),
                        "candidate_step": source_step.resolve(),
                    },
                )(),
            )

            normalized = json.loads(
                (collection / "cases" / "a" / "settings.json").read_text()
            )
            self.assertEqual(
                Path(normalized["filename"]),
                (collection / "cases" / "a" / "candidate.step").absolute(),
            )
            self.assertEqual(json.loads(source_settings.read_text())["filename"], str(source_step))

    def test_aggregate_distinguishes_failure_messages_from_evaluator_errors(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for method, status, failures in (
                ("adaptive", "failed_zero", ["canonical case failed"]),
                ("baseline", "scored", []),
            ):
                write_json(
                    root / method / "metrics_128" / "a.json",
                    {
                        "status": status,
                        "failures": failures,
                        "mean_across_humans": {
                            "chamfer_similarity_norm": 0.1,
                            "volumetric_f1": 0.2,
                            "diff_f1": 0.3,
                        },
                    },
                )

            summary = aggregate_metrics(root, ["a"])

            self.assertEqual(
                summary["methods"]["adaptive"][
                    "records_with_failure_messages_count"
                ],
                1,
            )
            self.assertNotIn("metric_failure_count", summary["methods"]["adaptive"])

    def test_evaluation_paths_keep_512_artifacts_separate_from_128(self) -> None:
        root = Path("/collection")

        paths = evaluation_paths(root, voxel_divisor=512)

        self.assertEqual(paths.metrics_directory_name, "metrics_512")
        self.assertEqual(paths.progress_path, root / "evaluation_512_progress.json")
        self.assertEqual(paths.summary_path, root / "evaluation_512_summary.json")

    def test_existing_metric_requires_exact_resource_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            metric = Path(raw) / "metric.json"
            write_json(
                metric,
                {
                    "request_id": "a",
                    "evaluator_configuration": {
                        "voxel_divisor": 512,
                        "max_grid_voxels": 250_000_000,
                        "process_memory_limit_bytes": 16 * 1024**3,
                    },
                },
            )

            record = validate_existing_metric(
                metric,
                request_id="a",
                voxel_divisor=512,
                max_grid_voxels=250_000_000,
                process_memory_limit_bytes=16 * 1024**3,
            )

            self.assertEqual(record["request_id"], "a")
            with self.assertRaisesRegex(RuntimeError, "configuration mismatch"):
                validate_existing_metric(
                    metric,
                    request_id="a",
                    voxel_divisor=512,
                    max_grid_voxels=None,
                    process_memory_limit_bytes=16 * 1024**3,
                )

    def test_aggregate_reads_resolution_specific_metrics_and_records_limits(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for method in ("adaptive", "baseline"):
                write_json(
                    root / method / "metrics_512" / "a.json",
                    {
                        "status": "scored",
                        "failures": [],
                        "mean_across_humans": {
                            "chamfer_similarity_norm": 0.1,
                            "volumetric_f1": 0.2,
                            "diff_f1": 0.3,
                        },
                    },
                )

            summary = aggregate_metrics(
                root,
                ["a"],
                voxel_divisor=512,
                max_grid_voxels=250_000_000,
                process_memory_limit_bytes=16 * 1024**3,
            )

            self.assertEqual(summary["evaluator_configuration"], {
                "voxel_divisor": 512,
                "max_grid_voxels": 250_000_000,
                "process_memory_limit_bytes": 16 * 1024**3,
            })
            self.assertEqual(summary["methods"]["adaptive"]["case_count"], 1)

    @patch("scripts.consolidate_all48_results._score_reference")
    def test_baseline_score_passes_and_records_grid_and_memory_limits(
        self, score_reference
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            case = root / "case"
            external = root / "external"
            for path in (
                case / "candidate.step",
                case / "candidate.stl",
                external / "start.stl",
                external / "primary.stl",
                external / "second.stl",
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"mesh")
            write_json(
                case / "settings.json",
                {
                    "edit_request_id": "a",
                    "userId": "gpt-5.6-sol_openai-high_cadquery-script",
                },
            )
            (case / "source_settings.json").symlink_to(case / "settings.json")
            manifest = root / "references.json"
            write_json(manifest, {"cases": []})
            score_reference.return_value = (
                {
                    "chamfer_similarity_norm": 0.1,
                    "volumetric_f1": 0.2,
                    "diff_f1": 0.3,
                },
                [],
                {
                    name: {
                        "status": "COMPUTED",
                        "raw_value": value,
                        "reported_value": value,
                        "failure": None,
                        "config": {},
                    }
                    for name, value in {
                        "chamfer_similarity_norm": 0.1,
                        "volumetric_f1": 0.2,
                        "diff_f1": 0.3,
                    }.items()
                },
            )

            report = score_baseline_case(
                case_root=case,
                reference={
                    "request_id": "a",
                    "start_stl": "start.stl",
                    "primary_human_stl": "primary.stl",
                    "second_human_stl": "second.stl",
                },
                reference_manifest=manifest,
                external_root=external,
                output_path=root / "metric.json",
                voxel_divisor=512,
                max_grid_voxels=250_000_000,
                process_memory_limit_bytes=16 * 1024**3,
                surface_sampling_seed=20260817,
            )

            self.assertEqual(report["evaluator_configuration"], {
                "voxel_divisor": 512,
                "max_grid_voxels": 250_000_000,
                "process_memory_limit_bytes": 16 * 1024**3,
            })
            self.assertEqual(score_reference.call_count, 3)
            for call in score_reference.call_args_list:
                self.assertEqual(call.args[-2:], (512, 250_000_000))


if __name__ == "__main__":
    unittest.main()
