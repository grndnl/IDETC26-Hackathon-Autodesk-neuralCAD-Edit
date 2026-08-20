from __future__ import annotations

import contextlib
import inspect
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_resource_limited_evaluation import (
    build_worker_command,
    evaluate_one,
    parse_args,
    run_campaign,
    run_isolated_command,
    run_resolution_queue,
)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class ResourceLimitedEvaluationTests(unittest.TestCase):
    def test_programmatic_queue_defaults_to_128_only(self) -> None:
        default = inspect.signature(run_resolution_queue).parameters[
            "voxel_divisors"
        ].default

        self.assertEqual(default, (128,))

    def test_queue_cli_defaults_to_serial_128_only(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "evaluator",
                "queue",
                "--collection-root=/collection",
                "--reference-manifest=/references.json",
                "--external-root=/external",
                "--request-id=request-2",
                "--request-id=request-1",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.command, "queue")
        self.assertEqual(args.voxel_divisors, (128,))
        self.assertEqual(args.request_ids, ["request-2", "request-1"])
        self.assertFalse(hasattr(args, "voxel_divisor"))

    def test_resolution_queue_runs_128_then_512_and_freezes_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            references = root / "references.json"
            write_json(references, {"cases": []})
            calls: list[int] = []

            def fake_campaign_runner(**kwargs):
                divisor = kwargs["voxel_divisor"]
                calls.append(divisor)
                return {
                    "schema_version": 1,
                    "voxel_divisor": divisor,
                    "evaluation_count": 0,
                }

            result = run_resolution_queue(
                collection_root=root,
                reference_manifest=references,
                external_root=root / "external",
                python_executable=Path(sys.executable),
                voxel_divisors=(128, 512),
                max_grid_voxels=250_000_000,
                memory_limit_bytes=2 * 1024**3,
                surface_sampling_seed=20260817,
                timeout_seconds=10,
                campaign_runner=fake_campaign_runner,
            )

            self.assertEqual(calls, [128, 512])
            self.assertEqual(result["completed_divisors"], [128, 512])
            manifest = json.loads(
                (root / "evaluation_queue_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["voxel_divisors"], [128, 512])
            self.assertEqual(
                manifest["process_memory_limit_bytes"], 2 * 1024**3
            )
            self.assertTrue((root / "evaluation_queue_summary.json").is_file())

    def test_resolution_queue_passes_frozen_request_subset_to_each_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            references = root / "references.json"
            write_json(
                references,
                {"cases": [{"request_id": "request-1"}, {"request_id": "request-2"}]},
            )
            calls: list[tuple[int, tuple[str, ...]]] = []

            def fake_campaign_runner(**kwargs):
                calls.append(
                    (kwargs["voxel_divisor"], tuple(kwargs["request_ids"]))
                )
                return {"evaluation_count": 4}

            run_resolution_queue(
                collection_root=root,
                reference_manifest=references,
                external_root=root / "external",
                python_executable=Path(sys.executable),
                voxel_divisors=(128, 512),
                request_ids=("request-2",),
                campaign_runner=fake_campaign_runner,
            )

            self.assertEqual(calls, [(128, ("request-2",)), (512, ("request-2",))])
            manifest = json.loads(
                (root / "evaluation_queue_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["request_ids"], ["request-2"])

    def test_resolution_queue_preserves_virtualenv_python_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            references = root / "references.json"
            write_json(references, {"cases": []})
            python_link = root / "venv-python"
            python_link.symlink_to(Path(sys.executable))
            seen: list[Path] = []

            def fake_campaign_runner(**kwargs):
                seen.append(kwargs["python_executable"])
                return {"evaluation_count": 0}

            run_resolution_queue(
                collection_root=root,
                reference_manifest=references,
                external_root=root / "external",
                python_executable=python_link,
                voxel_divisors=(128,),
                campaign_runner=fake_campaign_runner,
            )

            self.assertEqual(seen, [python_link.absolute()])
            manifest = json.loads(
                (root / "evaluation_queue_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["python_executable"], str(python_link.absolute()))

    def test_resolution_queue_rejects_configuration_drift(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            references = root / "references.json"
            write_json(references, {"cases": []})
            kwargs = {
                "collection_root": root,
                "reference_manifest": references,
                "external_root": root / "external",
                "python_executable": Path(sys.executable),
                "voxel_divisors": (128, 512),
                "max_grid_voxels": 250_000_000,
                "memory_limit_bytes": 2 * 1024**3,
                "surface_sampling_seed": 20260817,
                "timeout_seconds": 10,
                "campaign_runner": lambda **_kwargs: {},
            }
            run_resolution_queue(**kwargs)

            with self.assertRaisesRegex(RuntimeError, "queue configuration"):
                run_resolution_queue(
                    **{**kwargs, "memory_limit_bytes": 3 * 1024**3}
                )

    def test_child_observes_configured_address_space_limit(self) -> None:
        memory_limit = 2 * 1024**3
        command = [
            sys.executable,
            "-c",
            (
                "import json, resource; "
                "print(json.dumps(resource.getrlimit(resource.RLIMIT_AS)))"
            ),
        ]

        result = run_isolated_command(
            command,
            memory_limit_bytes=memory_limit,
            timeout_seconds=10,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [memory_limit, memory_limit])

    def test_worker_command_carries_all_frozen_evaluation_parameters(self) -> None:
        command = build_worker_command(
            python_executable=Path("/python"),
            collection_root=Path("/collection"),
            reference_manifest=Path("/references.json"),
            external_root=Path("/external"),
            method="adaptive",
            request_id="request-1",
            voxel_divisor=512,
            max_grid_voxels=250_000_000,
            memory_limit_bytes=16 * 1024**3,
            surface_sampling_seed=20260817,
        )

        self.assertEqual(command[:4], [
            "/python",
            "-m",
            "scripts.run_resource_limited_evaluation",
            "worker",
        ])
        self.assertIn("--voxel-divisor=512", command)
        self.assertIn("--max-grid-voxels=250000000", command)
        self.assertIn("--memory-limit-bytes=17179869184", command)
        self.assertIn("--method=adaptive", command)
        self.assertIn("--request-id=request-1", command)

    def test_adaptive_worker_resolves_campaign_canonical_attempt_root(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            request_ids = [f"request-{index:02d}" for index in range(48)]
            references = root / "references.json"
            write_json(
                references,
                {"cases": [{"request_id": item} for item in request_ids]},
            )
            container = root / "adaptive" / "cases" / request_ids[0]
            case_root = container / "attempts" / "a-000000" / "case"
            case_root.mkdir(parents=True)
            write_json(case_root / "manifest.json", {"task": {"task_id": request_ids[0]}})
            write_json(
                container / "canonical_attempt.json",
                {
                    "schema_version": 1,
                    "policy": "latest_success_else_latest_terminal",
                    "request_id": request_ids[0],
                    "attempt_id": "a-000000",
                    "case_root": str(case_root),
                },
            )

            with patch(
                "scripts.run_resource_limited_evaluation.record_completed_case_metrics",
                return_value={"status": "scored"},
            ) as recorder:
                result = evaluate_one(
                    collection_root=root,
                    reference_manifest=references,
                    external_root=root / "external",
                    method="adaptive",
                    request_id=request_ids[0],
                    voxel_divisor=128,
                    max_grid_voxels=250_000_000,
                    memory_limit_bytes=2 * 1024**3,
                    surface_sampling_seed=20260817,
                )

            self.assertEqual(result, {"status": "scored"})
            self.assertEqual(recorder.call_args.args[0], case_root.resolve())

    def test_campaign_resumes_and_runs_adaptive_then_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            request_ids = [f"request-{index:02d}" for index in range(48)]
            references = root / "references.json"
            write_json(
                references,
                {"cases": [{"request_id": item} for item in request_ids]},
            )
            configuration = {
                "voxel_divisor": 512,
                "max_grid_voxels": 250_000_000,
                "process_memory_limit_bytes": 2 * 1024**3,
            }
            first = root / "adaptive" / "metrics_512" / f"{request_ids[0]}.json"
            write_json(first, {
                "request_id": request_ids[0],
                "status": "scored",
                "failures": [],
                "evaluator_configuration": configuration,
                "mean_across_humans": {
                    "chamfer_similarity_norm": 0.1,
                    "volumetric_f1": 0.2,
                    "diff_f1": 0.3,
                },
            })
            launched: list[tuple[str, str]] = []

            def fake_launcher(command, *, memory_limit_bytes, timeout_seconds):
                options = dict(item[2:].split("=", 1) for item in command if item.startswith("--"))
                method = options["method"]
                request_id = options["request-id"]
                launched.append((method, request_id))
                write_json(
                    root / method / "metrics_512" / f"{request_id}.json",
                    {
                        "request_id": request_id,
                        "status": "scored",
                        "failures": [],
                        "evaluator_configuration": configuration,
                        "mean_across_humans": {
                            "chamfer_similarity_norm": 0.1,
                            "volumetric_f1": 0.2,
                            "diff_f1": 0.3,
                        },
                    },
                )
                return subprocess.CompletedProcess(command, 0, "worker ok", "")

            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_campaign(
                    collection_root=root,
                    reference_manifest=references,
                    external_root=root / "external",
                    python_executable=Path(sys.executable),
                    voxel_divisor=512,
                    max_grid_voxels=250_000_000,
                    memory_limit_bytes=2 * 1024**3,
                    surface_sampling_seed=20260817,
                    timeout_seconds=10,
                    launcher=fake_launcher,
                )

            self.assertEqual(len(launched), 95)
            self.assertTrue(all(method == "adaptive" for method, _ in launched[:47]))
            self.assertTrue(all(method == "baseline" for method, _ in launched[47:]))
            progress = json.loads((root / "evaluation_512_progress.json").read_text())
            self.assertEqual(progress["completed_count"], 96)
            self.assertEqual(progress["error_count"], 0)
            self.assertEqual(summary["evaluation_count"], 96)
            self.assertTrue((root / "evaluation_512_summary.json").is_file())

    def test_campaign_evaluates_only_requested_reference_ids(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            references = root / "references.json"
            write_json(
                references,
                {
                    "cases": [
                        {"request_id": "request-1"},
                        {"request_id": "request-2"},
                        {"request_id": "request-3"},
                    ]
                },
            )
            configuration = {
                "voxel_divisor": 128,
                "max_grid_voxels": 250_000_000,
                "process_memory_limit_bytes": 2 * 1024**3,
            }
            launched: list[tuple[str, str]] = []

            def fake_launcher(command, **_kwargs):
                options = dict(
                    item[2:].split("=", 1)
                    for item in command
                    if item.startswith("--")
                )
                method = options["method"]
                request_id = options["request-id"]
                launched.append((method, request_id))
                write_json(
                    root / method / "metrics_128" / f"{request_id}.json",
                    {
                        "request_id": request_id,
                        "status": "scored",
                        "failures": [],
                        "evaluator_configuration": configuration,
                        "mean_across_humans": {
                            "chamfer_similarity_norm": 0.1,
                            "volumetric_f1": 0.2,
                            "diff_f1": 0.3,
                        },
                    },
                )
                return subprocess.CompletedProcess(command, 0, "", "")

            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_campaign(
                    collection_root=root,
                    reference_manifest=references,
                    external_root=root / "external",
                    python_executable=Path(sys.executable),
                    voxel_divisor=128,
                    max_grid_voxels=250_000_000,
                    memory_limit_bytes=2 * 1024**3,
                    surface_sampling_seed=20260817,
                    timeout_seconds=10,
                    request_ids=("request-3", "request-1"),
                    launcher=fake_launcher,
                )

            self.assertEqual(
                launched,
                [
                    ("adaptive", "request-3"),
                    ("adaptive", "request-1"),
                    ("baseline", "request-3"),
                    ("baseline", "request-1"),
                ],
            )
            self.assertEqual(summary["evaluation_count"], 4)

    def test_campaign_does_not_swallow_user_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            references = root / "references.json"
            write_json(
                references,
                {
                    "cases": [
                        {"request_id": f"request-{index:02d}"}
                        for index in range(48)
                    ]
                },
            )

            def interrupted_launcher(*args, **kwargs):
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                with contextlib.redirect_stdout(io.StringIO()):
                    run_campaign(
                        collection_root=root,
                        reference_manifest=references,
                        external_root=root / "external",
                        python_executable=Path(sys.executable),
                        voxel_divisor=512,
                        max_grid_voxels=250_000_000,
                        memory_limit_bytes=2 * 1024**3,
                        surface_sampling_seed=20260817,
                        timeout_seconds=10,
                        launcher=interrupted_launcher,
                    )
            cancelled = json.loads(
                (
                    root
                    / "evaluation_512_outcomes/adaptive/request-00.json"
                ).read_text()
            )
            self.assertEqual(cancelled["job_outcome"]["status"], "CANCELLED")

    def test_timeout_is_recorded_as_evaluator_error_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            request_ids = [f"request-{index:02d}" for index in range(48)]
            references = root / "references.json"
            write_json(
                references,
                {"cases": [{"request_id": item} for item in request_ids]},
            )
            configuration = {
                "voxel_divisor": 512,
                "max_grid_voxels": 250_000_000,
                "process_memory_limit_bytes": 2 * 1024**3,
            }
            calls = 0

            def launcher(command, **_kwargs):
                nonlocal calls
                calls += 1
                options = dict(
                    item[2:].split("=", 1)
                    for item in command
                    if item.startswith("--")
                )
                if calls == 1:
                    raise subprocess.TimeoutExpired(command, 10)
                write_json(
                    root
                    / options["method"]
                    / "metrics_512"
                    / f"{options['request-id']}.json",
                    {
                        "request_id": options["request-id"],
                        "status": "scored",
                        "failures": [],
                        "evaluator_configuration": configuration,
                        "mean_across_humans": {
                            "chamfer_similarity_norm": 0.1,
                            "volumetric_f1": 0.2,
                            "diff_f1": 0.3,
                        },
                    },
                )
                return subprocess.CompletedProcess(command, 0, "", "")

            with self.assertRaisesRegex(RuntimeError, "1 errors"):
                with contextlib.redirect_stdout(io.StringIO()):
                    run_campaign(
                        collection_root=root,
                        reference_manifest=references,
                        external_root=root / "external",
                        python_executable=Path(sys.executable),
                        voxel_divisor=512,
                        max_grid_voxels=250_000_000,
                        memory_limit_bytes=2 * 1024**3,
                        surface_sampling_seed=20260817,
                        timeout_seconds=10,
                        launcher=launcher,
                    )
            outcome = json.loads(
                (
                    root
                    / "evaluation_512_outcomes/adaptive/request-00.json"
                ).read_text()
            )
            self.assertEqual(outcome["job_outcome"]["status"], "EVALUATOR_ERROR")
            self.assertEqual(outcome["job_outcome"]["failure"]["code"], "timeout")
            self.assertIsNone(outcome["job_outcome"]["reported_value"])


if __name__ == "__main__":
    unittest.main()
