from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import open3d as o3d
from mongita import MongitaClientDisk

from src.utils.evals_diff import diff_f1, volumetric_f1
from src.utils.evals_feature_geometric import chamfer_similarity_norm

from .candidate_store import CandidateStore, atomic_json_write
from .experiment_log import ExperimentLedger
from .hashing import file_manifest, sha256_file, sha256_json


METRIC_NAMES = ("chamfer_similarity_norm", "volume_f1", "diff_f1")


def _single_path(document: dict[str, Any], key: str, root: Path) -> Path:
    value = document.get(key)
    if isinstance(value, list):
        values = value
    elif isinstance(value, str):
        values = [value]
    else:
        values = []
    if len(values) != 1:
        raise ValueError(f"Expected one {key} path, found {len(values)}")
    dataset = root.resolve(strict=True)
    resolved = (dataset / values[0]).resolve(strict=True)
    if resolved != dataset and dataset not in resolved.parents:
        raise ValueError(f"{key} path resolves outside the dataset root")
    return resolved


def _score_metric(call: Callable[[], float]) -> dict[str, Any]:
    """Keep metric failures distinct from legitimate numerical zeroes."""

    try:
        value = float(call())
    except Exception as error:
        return {
            "status": "error",
            "value": None,
            "error_type": type(error).__name__,
        }
    if not math.isfinite(value):
        return {"status": "undefined_nonfinite", "value": None}
    return {"status": "ok", "value": value}


def _score_vector(
    gt_stl: Path,
    prediction_stl: Path,
    source_stl: Path,
) -> dict[str, dict[str, Any]]:
    shim = SimpleNamespace(root_dir="")

    def seeded(call: Callable[[], float]) -> dict[str, Any]:
        np.random.seed(0)
        o3d.utility.random.seed(0)
        return _score_metric(call)

    return {
        "chamfer_similarity_norm": seeded(
            lambda: chamfer_similarity_norm(str(gt_stl), str(prediction_stl), shim)
        ),
        "volume_f1": seeded(
            lambda: volumetric_f1(str(gt_stl), str(prediction_stl), shim)
        ),
        "diff_f1": seeded(
            lambda: diff_f1(
                str(gt_stl),
                str(prediction_stl),
                shim,
                start_rel=str(source_stl),
            )
        ),
    }


def _values(scores: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    return {name: scores[name].get("value") for name in METRIC_NAMES}


def _validate_prediction_stl(path: Path) -> None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise ValueError("Selected candidate STL is absent, empty, or a symlink")
    mesh = o3d.io.read_triangle_mesh(str(path), enable_post_processing=False)
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if vertices.size == 0 or triangles.size == 0:
        raise ValueError("Selected candidate STL has no triangle mesh")
    if not np.isfinite(vertices).all():
        raise ValueError("Selected candidate STL contains non-finite vertices")


def _selected_candidate_stl(
    run: Path,
    final_manifest: dict[str, Any],
) -> tuple[Path | None, bool]:
    selected_id = final_manifest.get("selected_candidate_id")
    selected_value = final_manifest.get("selected_candidate_dir")
    if selected_id is None and selected_value is None:
        return None, False
    if not isinstance(selected_id, str) or not selected_id:
        raise ValueError("Selected candidate ID is missing or malformed")
    if not isinstance(selected_value, str) or not selected_value:
        raise ValueError("Selected candidate directory is missing or malformed")

    selected_path = Path(selected_value)
    if selected_path.is_absolute():
        raise ValueError("Selected candidate directory must be run-relative")
    candidates_root = (run / "candidates").resolve(strict=True)
    selected = (run / selected_path).resolve(strict=True)
    expected = (candidates_root / selected_id).resolve(strict=True)
    if selected != expected or selected.parent != candidates_root:
        raise ValueError("Selected candidate resolves outside its direct candidate-store slot")

    store = CandidateStore(run)
    verified, verification_errors = store.verify(selected)
    if not verified:
        raise ValueError(
            "Selected candidate artifact verification failed: "
            + "; ".join(verification_errors)
        )
    candidate_stl = selected / "candidate.stl"
    candidate_manifest = json.loads(
        (selected / "candidate_manifest.json").read_text(encoding="utf-8")
    )
    completion_status = final_manifest.get("completion_status")
    if candidate_manifest.get("candidate_id") != selected_id:
        raise ValueError("Selected candidate manifest ID does not match final manifest")
    if candidate_manifest.get("terminal_candidate_state") != completion_status:
        raise ValueError("Selected candidate state does not match final completion status")
    _validate_prediction_stl(candidate_stl)
    return candidate_stl, True


def _validated_results_dir(run: Path, dataset: Path, db_root: Path) -> Path:
    for protected in (dataset, db_root):
        if run == protected or run in protected.parents or protected in run.parents:
            raise ValueError("Experiment run and benchmark data paths must be disjoint")
    results = run / "results"
    if results.is_symlink():
        raise ValueError("Experiment results directory must not be a symlink")
    resolved = results.resolve(strict=True)
    if resolved.parent != run or resolved.name != "results":
        raise ValueError("Experiment results directory escapes the run root")
    return resolved


def evaluate_run(
    *,
    run_dir: str | Path,
    dataset_root: str | Path,
    mongita_path: str | Path,
    db_name: str,
    expected_run_manifest_sha256: str | None = None,
    expected_final_manifest_sha256: str | None = None,
    expected_candidate_manifests: dict[str, str] | None = None,
    ledger_anchor_verified: bool = False,
) -> dict[str, Any]:
    """Score one exact run against an isolated copy of the benchmark database."""

    run = Path(run_dir).resolve(strict=True)
    dataset = Path(dataset_root).resolve(strict=True)
    db_root = Path(mongita_path).resolve(strict=True)
    results_dir = _validated_results_dir(run, dataset, db_root)
    before_hashes = file_manifest(db_root)
    run_manifest_path = run / "run_manifest.json"
    final_manifest_path = run / "final_manifest.json"
    if expected_run_manifest_sha256 is not None and sha256_file(run_manifest_path) != expected_run_manifest_sha256:
        raise ValueError("Run manifest differs from its hash-chained generation anchor")
    if expected_final_manifest_sha256 is not None and sha256_file(final_manifest_path) != expected_final_manifest_sha256:
        raise ValueError("Final manifest differs from its hash-chained generation anchor")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    final_manifest = json.loads(final_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("task", {}).get("split") != "development" or run_manifest.get(
        "dataset_visibility_role"
    ) not in {"smoke", "development"}:
        raise PermissionError("Standalone evaluator is sealed against holdout runs")
    if expected_candidate_manifests is not None:
        candidates_root = run / "candidates"
        observed_ids = {
            path.name for path in candidates_root.iterdir() if path.is_dir() and not path.is_symlink()
        }
        if observed_ids != set(expected_candidate_manifests):
            raise ValueError("Candidate set differs from its hash-chained generation anchor")
        for candidate_id, expected in expected_candidate_manifests.items():
            manifest_path = candidates_root / candidate_id / "candidate_manifest.json"
            if sha256_file(manifest_path) != expected:
                raise ValueError("Candidate manifest differs from its hash-chained generation anchor")
    request_id = run_manifest["task"]["request_id"]

    with tempfile.TemporaryDirectory(prefix="v2-evaluator-db-") as temporary:
        isolated_db = Path(temporary) / "mongita_db"
        shutil.copytree(db_root, isolated_db)
        client = MongitaClientDisk(str(isolated_db))
        try:
            database = client[db_name]
            request = database.requests.find_one({"_id": request_id})
            if request is None:
                raise KeyError(f"Request not found: {request_id}")
            source_brep = database.breps.find_one({"_id": request["brep_start"]})
            gt_edit = database.edits.find_one(
                {"request": request_id, "user": request["user"]}
            )
            if gt_edit is None:
                raise KeyError("Ground-truth evaluator edit is unavailable")
            gt_brep = database.breps.find_one({"_id": gt_edit["brep_end"]})
            source_stl = _single_path(source_brep, "stl", dataset)
            gt_stl = _single_path(gt_brep, "stl", dataset)
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()

    source_scores = _score_vector(gt_stl, source_stl, source_stl)
    candidate_stl, candidate_artifact_verified = _selected_candidate_stl(
        run, final_manifest
    )
    if candidate_stl is None:
        candidate_scores = {
            name: {"status": "no_prediction", "value": None}
            for name in METRIC_NAMES
        }
    else:
        candidate_scores = _score_vector(gt_stl, candidate_stl, source_stl)

    source_values = _values(source_scores)
    candidate_values = _values(candidate_scores)
    deltas: dict[str, float | None] = {}
    for name in METRIC_NAMES:
        source_value = source_values[name]
        candidate_value = candidate_values[name]
        deltas[name] = (
            candidate_value - source_value
            if candidate_value is not None and source_value is not None
            else None
        )

    metric_failures = [
        {
            "role": role,
            "metric": name,
            "status": score["status"],
            "error_type": score.get("error_type"),
        }
        for role, scores in (("source_copy", source_scores), ("candidate", candidate_scores))
        for name, score in scores.items()
        if score["status"] != "ok"
        and not (role == "candidate" and candidate_stl is None)
    ]
    source_diff = source_values["diff_f1"]
    empty_diff_stratum = (
        "source_copy_diff_f1_one"
        if source_diff is not None and math.isclose(source_diff, 1.0, abs_tol=1e-12)
        else "other_or_unresolved"
    )

    after_hashes = file_manifest(db_root)
    database_unchanged = before_hashes == after_hashes
    if not database_unchanged:
        raise RuntimeError("Evaluator detected a benchmark database content change")

    if candidate_stl is None and metric_failures:
        evaluation_status = "control_metric_failure"
    elif candidate_stl is None:
        evaluation_status = "control_only_no_prediction"
    elif metric_failures:
        evaluation_status = "partial_metric_failure"
    else:
        evaluation_status = "complete"
    result = {
        "schema_version": "non-mutating-evaluation-0.2",
        "experiment_id": run_manifest["experiment_id"],
        "run_id": run_manifest["run_id"],
        "request_id": request_id,
        "source_design_group": run_manifest["task"]["source_design_group"],
        "difficulty": run_manifest["task"].get("difficulty"),
        "completion_status": final_manifest["completion_status"],
        "evaluation_status": evaluation_status,
        "valid_prediction_stl": candidate_stl is not None,
        "candidate_artifact_verified": candidate_artifact_verified,
        "candidate_metrics": candidate_values,
        "source_copy_control": source_values,
        "candidate_delta_vs_source_copy": deltas,
        "metric_status": {
            "candidate": candidate_scores,
            "source_copy_control": source_scores,
        },
        "metric_failures": metric_failures,
        "empty_gt_diff_stratum": empty_diff_stratum,
        "metric_seed": 0,
        "database_access": "isolated_copy",
        "database_unchanged": database_unchanged,
        "database_manifest_before_sha256": sha256_json(before_hashes),
        "database_manifest_after_sha256": sha256_json(after_hashes),
        "promotion_eligible": (
            ledger_anchor_verified
            and evaluation_status == "complete"
            and final_manifest["completion_status"] == "accepted_complete"
        ),
        "caller_provided_manifest_hashes_matched": (
            expected_run_manifest_sha256 is not None
            and expected_final_manifest_sha256 is not None
            and expected_candidate_manifests is not None
        ),
        "ledger_generation_anchor_verified": ledger_anchor_verified,
    }
    atomic_json_write(results_dir / "evaluation.json", result)
    # The output path was proven disjoint, but verify again after the write so
    # the non-mutation claim covers the evaluator's complete lifecycle.
    final_hashes = file_manifest(db_root)
    if final_hashes != before_hashes:
        raise RuntimeError("Evaluator changed the benchmark database while writing results")
    return result


def _format_metric(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"


def _format_delta(value: float | None) -> str:
    return "undefined" if value is None else f"{value:+.4f}"


def _verify_generation_anchor(
    ledger_jsonl: str | Path,
    ledger_markdown: str | Path,
    event_sha256: str,
    expected_anchors: dict[str, Any],
) -> bool:
    ledger = ExperimentLedger(ledger_jsonl, ledger_markdown)
    valid, errors = ledger.verify()
    if not valid:
        raise ValueError(f"Experiment ledger chain is invalid: {errors}")
    for raw in Path(ledger_jsonl).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        event = json.loads(raw)
        if event.get("event_sha256") != event_sha256:
            continue
        if event.get("event_type") != "generation_finished":
            raise ValueError("Expected ledger anchor is not a generation_finished event")
        if event.get("payload", {}).get("artifact_anchors") != expected_anchors:
            raise ValueError("Ledger generation event does not match supplied artifact anchors")
        return True
    raise ValueError("Expected generation event is absent from the experiment ledger")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Non-mutating evaluator for one v2 experiment run"
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--mongita-path", required=True)
    parser.add_argument("--db-name", default="v2_db")
    parser.add_argument("--ledger-jsonl")
    parser.add_argument("--ledger-markdown")
    parser.add_argument("--expected-run-manifest-sha256")
    parser.add_argument("--expected-final-manifest-sha256")
    parser.add_argument("--expected-candidate-manifests-json")
    parser.add_argument("--expected-artifact-anchors-json")
    parser.add_argument("--expected-generation-event-sha256")
    args = parser.parse_args()
    artifact_anchors = (
        json.loads(args.expected_artifact_anchors_json)
        if args.expected_artifact_anchors_json is not None
        else None
    )
    ledger_anchor_verified = False
    if args.expected_generation_event_sha256 is not None:
        if artifact_anchors is None or not args.ledger_jsonl or not args.ledger_markdown:
            raise ValueError("Ledger verification requires the complete artifact anchor payload")
        ledger_anchor_verified = _verify_generation_anchor(
            args.ledger_jsonl,
            args.ledger_markdown,
            args.expected_generation_event_sha256,
            artifact_anchors,
        )
    result = evaluate_run(
        run_dir=args.run_dir,
        dataset_root=args.dataset_root,
        mongita_path=args.mongita_path,
        db_name=args.db_name,
        expected_run_manifest_sha256=(
            artifact_anchors.get("run_manifest_sha256")
            if artifact_anchors is not None
            else args.expected_run_manifest_sha256
        ),
        expected_final_manifest_sha256=(
            artifact_anchors.get("final_manifest_sha256")
            if artifact_anchors is not None
            else args.expected_final_manifest_sha256
        ),
        expected_candidate_manifests=(
            artifact_anchors.get("candidate_manifest_sha256")
            if artifact_anchors is not None
            else (
                json.loads(args.expected_candidate_manifests_json)
                if args.expected_candidate_manifests_json is not None
                else None
            )
        ),
        ledger_anchor_verified=ledger_anchor_verified,
    )
    if args.ledger_jsonl and args.ledger_markdown:
        ledger = ExperimentLedger(args.ledger_jsonl, args.ledger_markdown)
        metrics = result["candidate_metrics"]
        deltas = result["candidate_delta_vs_source_copy"]
        ledger.append(
            experiment_id=result["experiment_id"],
            run_id=result["run_id"],
            event_type="evaluation_finished",
            payload=result,
            markdown_summary=(
                f"Evaluation status: `{result['evaluation_status']}`; terminal status: "
                f"`{result['completion_status']}`. Candidate metrics: Chamfer "
                f"`{_format_metric(metrics['chamfer_similarity_norm'])}`, Volume F1 "
                f"`{_format_metric(metrics['volume_f1'])}`, Diff F1 "
                f"`{_format_metric(metrics['diff_f1'])}`. Deltas versus the source-copy "
                f"control: Chamfer "
                f"`{_format_delta(deltas['chamfer_similarity_norm'])}`, Volume "
                f"`{_format_delta(deltas['volume_f1'])}`, Diff "
                f"`{_format_delta(deltas['diff_f1'])}`. Database unchanged: "
                f"`{result['database_unchanged']}`."
            ),
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
