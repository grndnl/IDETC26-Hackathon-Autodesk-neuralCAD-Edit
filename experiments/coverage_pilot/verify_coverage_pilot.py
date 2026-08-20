#!/usr/bin/env python3
"""Verify coverage-pilot separation, geometry, metrics, and report assets."""

from __future__ import annotations

import ast
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from src.harnesses.neuralcad import EditTask
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_SCRIPT = Path("experiments/coverage_pilot/run_source_only.py")
SOURCE_MANIFEST = Path(
    "experiments/coverage_pilot/artifacts/run_v1/source_only_manifest.json"
)
SCORES = Path("experiments/coverage_pilot/artifacts/run_v1/posthoc/scores.json")
VERIFICATION = Path(
    "experiments/coverage_pilot/artifacts/run_v1/posthoc/verification.json"
)
BATCH_MANIFEST = Path("experiments/bottleneck_study/batches/requests.csv")
REPORT = Path("reports/coverage-pilot-v1/index.html")
REPORT_ASSETS = REPORT.parent / "assets"
LABELS = {
    "platform-hole-pattern",
    "spanner-slot-depth",
    "central-part-covers",
    "hook-lock",
}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    checks: list[str] = []

    check(not source["ground_truth_read_during_generation"], "GT leakage flag")
    check(not source["oracle_read_during_generation"], "Oracle leakage flag")
    check(source["candidate_policy_frozen_before_posthoc"], "Policy was not frozen")
    forbidden_prefixes = (
        "experiments.camera_ablation.posthoc",
        "experiments.typed_execution.score_posthoc",
        "src.utils.db",
        "src.utils.evals",
    )
    imports = imported_modules(SOURCE_SCRIPT)
    check(
        not any(module.startswith(forbidden_prefixes) for module in imports),
        "Source-only generator imports post-hoc data or scoring code",
    )
    checks.append("source-only generator is statically separated from post-hoc data")

    by_label = {task["label"]: task for task in source["tasks"]}
    check(set(by_label) == LABELS, "Unexpected coverage task set")
    executed = [task for task in source["tasks"] if task["status"] == "executed"]
    clarification = [
        task for task in source["tasks"] if task["status"] == "clarification_required"
    ]
    check(len(executed) == 3, "Expected three executed coverage candidates")
    check(len(clarification) == 1, "Expected one clarification outcome")
    checks.append("four-request extension has three edits and one clarification")

    for task in executed:
        label = task["label"]
        candidate = Path(task["candidate_step"])
        check(candidate.is_file(), f"{label} candidate STEP is missing")
        check(
            file_sha256(candidate) == task["candidate_step_sha256"],
            f"{label} candidate hash drifted",
        )
        snapshot = inspect_step(
            EditTask(
                request_id=f"{task['request_id']}-verification",
                instruction=task["instruction"],
                step_path=candidate,
            )
        )
        execution = task["execution"]
        check(snapshot.summary.valid, f"{label} fresh import is invalid")
        check(
            snapshot.summary.solids == execution["output_solids"],
            f"{label} solid count drifted",
        )
        plan_step = task["plan"]["steps"][0]
        check(
            set(plan_step["parameters"]) == set(plan_step["parameter_provenance"]),
            f"{label} parameter provenance is incomplete",
        )
    checks.append("every candidate hash, fresh import, and parameter provenance pass")

    platform = by_label["platform-hole-pattern"]["execution"]
    platform_step = platform["steps"][0]["applied_parameters"]
    check(
        platform["source_solids"] == platform["output_solids"] == 12, "Platform solids"
    )
    check(platform_step["holes_per_target"] == 6, "Platform hole count")
    check(platform_step["axis_dimension"] == "y", "Platform through axis")
    check(platform["volume_delta_mm3"] < 0.0, "Platform did not remove volume")

    spanner = by_label["spanner-slot-depth"]["execution"]
    spanner_plan = by_label["spanner-slot-depth"]["plan"]["steps"][0]
    check(spanner["source_solids"] == spanner["output_solids"] == 1, "Spanner solids")
    check(
        spanner_plan["parameters"]["explicit_depth_reduction_mm"] == 10.0,
        "Spanner depth",
    )
    check(spanner["volume_delta_mm3"] > 0.0, "Spanner did not add material")

    covers = by_label["central-part-covers"]["execution"]
    cover_params = covers["steps"][0]["applied_parameters"]
    check(covers["source_solids"] == 3 and covers["output_solids"] == 5, "Cover solids")
    check(cover_params["thickness_mm"] == 2.54, "Cover thickness")
    check(
        all(item["overlap_volume_mm3"] == 0.0 for item in cover_params["covers"]),
        "Cover overlap",
    )

    hook = clarification[0]
    check("candidate_step" not in hook, "Clarification emitted a candidate")
    check(len(hook["clarification_questions"]) == 2, "Hook question count")
    check(len(hook["unresolved_parameters"]) == 5, "Hook unresolved count")
    checks.append("task-specific edit and abstention invariants pass")

    check(
        scores["source_manifest_sha256"] == file_sha256(SOURCE_MANIFEST),
        "Score manifest points to a different frozen source run",
    )
    check(
        not scores["ground_truth_exposed_during_candidate_generation"],
        "Post-hoc score leakage flag",
    )
    score_by_label = {task["label"]: task for task in scores["tasks"]}
    for label, task in score_by_label.items():
        check(task["scores"]["start_no_edit"]["diff_f1"] == 0.0, f"{label} no-edit")
    check(
        score_by_label["central-part-covers"]["scores"]["source_only_harness"][
            "diff_f1"
        ]
        == 1.0,
        "Cover score",
    )
    check(
        score_by_label["spanner-slot-depth"]["scores"]["source_only_harness"]["diff_f1"]
        > 0.98,
        "Spanner score",
    )
    platform_scores = score_by_label["platform-hole-pattern"]["scores"]
    check(platform_scores["source_only_harness"]["diff_f1"] < 0.1, "Platform diagnosis")
    check(
        platform_scores["source_only_harness"]["volumetric_f1"]
        < platform_scores["start_no_edit"]["volumetric_f1"],
        "Platform no-edit comparison",
    )
    checks.append("official metrics preserve the constrained/underdetermined split")

    request_ids = {
        "3YH2WFSRM22W7DKT_1769176912.388391",
        "F332D3FXML85WLR2_1770204558.429523",
        *(task["request_id"] for task in source["tasks"]),
    }
    with BATCH_MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream) if row["request_id"] in request_ids
        ]
    check(len(rows) == 6, "Six-request batch coverage is incomplete")
    structural = {row["structural_class"] for row in rows}
    difficulty = {row["difficulty"] for row in rows}
    tags = {tag for row in rows for tag in row["operation_tags"].split(";") if tag}
    check(len(structural) == 4, "Structural coverage")
    check(difficulty == {"easy", "medium", "hard"}, "Difficulty coverage")
    check(len(tags) == 6, "Operation-tag coverage")
    checks.append("six requests span four structures, three difficulties, six tags")

    report_text = REPORT.read_text(encoding="utf-8")
    expected_assets = {f"{label}.png" for label in LABELS}
    check(REPORT.is_file(), "HTML report is missing")
    for name in expected_assets:
        report_asset = REPORT_ASSETS / name
        source_board = Path(
            score_by_label[name.removesuffix(".png")]["comparison_board"]
        )
        check(report_asset.is_file(), f"Missing report asset {name}")
        check(
            file_sha256(report_asset) == file_sha256(source_board),
            f"Report asset {name} drifted from evidence",
        )
        with Image.open(report_asset) as image:
            check(image.width >= 1800 and image.height >= 1300, f"Small asset {name}")
        check(f"assets/{name}" in report_text, f"Report does not reference {name}")
    checks.append("four large source/candidate/reference report visuals are verified")

    failed_run = Path(
        "experiments/coverage_pilot/artifacts/failed_run_path_resolution/failure.json"
    )
    check(failed_run.is_file(), "Preserved orchestration failure record is missing")
    checks.append("initial path-serialization failure is preserved and labeled")

    write_json(
        VERIFICATION,
        {
            "verified_at_utc": datetime.now(UTC).isoformat(),
            "passed": True,
            "checks": checks,
            "source_manifest_sha256": file_sha256(SOURCE_MANIFEST),
            "scores_sha256": file_sha256(SCORES),
            "report_sha256": file_sha256(REPORT),
        },
    )
    print(VERIFICATION)


if __name__ == "__main__":
    main()
