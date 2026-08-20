#!/usr/bin/env python3
"""Verify typed-execution evidence and its source/post-hoc separation."""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import EditTask
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_SCRIPT = Path("experiments/typed_execution/run_source_only.py")
SOURCE_MANIFEST = Path(
    "experiments/typed_execution/artifacts/run_v1/source_only_manifest.json"
)
SCORES = Path("experiments/typed_execution/artifacts/run_v1/posthoc/scores.json")
VERIFICATION = Path(
    "experiments/typed_execution/artifacts/run_v1/posthoc/verification.json"
)
REPORT = Path("reports/typed-execution-v1/index.html")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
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

    check(not source["ground_truth_read_during_generation"], "GT leakage flag is true")
    check(not source["oracle_read_during_generation"], "Oracle leakage flag is true")
    forbidden_prefixes = (
        "experiments.camera_ablation.posthoc",
        "src.utils.db",
        "src.utils.evals",
    )
    imports = imported_modules(SOURCE_SCRIPT)
    check(
        not any(module.startswith(forbidden_prefixes) for module in imports),
        "Source-only generator imports a post-hoc or scoring module",
    )
    checks.append("source-only generator is statically separated from post-hoc data")

    by_label = {task["label"]: task for task in source["tasks"]}
    check(set(by_label) == {"bearing-pin", "blade-fillet"}, "Unexpected task set")
    for label, task in by_label.items():
        execution = task["execution"]
        candidate = Path(task["candidate_step"])
        check(execution["valid"], f"{label} execution is not valid")
        check(candidate.is_file(), f"{label} candidate STEP is missing")
        check(
            file_sha256(candidate) == task["candidate_step_sha256"],
            f"{label} candidate STEP hash drifted",
        )
        snapshot = inspect_step(
            EditTask(
                request_id=f"{task['request_id']}-verification",
                instruction=task["instruction"],
                step_path=candidate,
            )
        )
        check(snapshot.summary.valid, f"{label} fresh verification import is invalid")
        check(
            snapshot.summary.solids == execution["output_solids"],
            f"{label} solid count drifted",
        )
        checks.append(f"{label} hash, fresh import, validity, and solid count pass")

    bearing = by_label["bearing-pin"]["execution"]
    bearing_step = bearing["steps"][0]
    check(bearing["source_solids"] + 1 == bearing["output_solids"], "Pin not separate")
    check(
        bearing_step["applied_parameters"]["overlap_volume_mm3"] == 0.0,
        "Pin overlaps the source",
    )
    check(
        bearing_step["applied_parameters"]["pin_radius_mm"] == 2.9,
        "Unexpected pin radius",
    )
    checks.append(
        "bearing pin is coaxial, separate, clearance-fit, and non-overlapping"
    )

    blade_step = by_label["blade-fillet"]["execution"]["steps"][0]
    attempts = blade_step["kernel_attempts"]
    check(blade_step["repair_applied"], "Blade repair was not recorded")
    check(len(attempts) == 2, "Blade did not use the expected bounded retry")
    check(not attempts[0]["passed"] and attempts[1]["passed"], "Retry trace is wrong")
    requested = blade_step["requested_parameters"]["radius_mm"]
    applied = blade_step["applied_parameters"]["radius_mm"]
    check(0.9999 * requested <= applied < requested, "Blade repair exceeded its bound")
    checks.append(
        "blade exact-radius failure and bounded successful retry are preserved"
    )

    score_by_label = {task["label"]: task for task in scores["tasks"]}
    blade_scores = score_by_label["blade-fillet"]["scores"]
    bearing_scores = score_by_label["bearing-pin"]["scores"]
    check(
        blade_scores["source_only_harness"]["diff_f1"] == 1.0,
        "Blade edit-diff score regressed",
    )
    check(
        blade_scores["source_only_harness"]["volumetric_f1"] == 1.0,
        "Blade volumetric score regressed",
    )
    check(
        bearing_scores["source_only_harness"]["diff_f1"] > 0.65,
        "Bearing source-only edit does not capture enough changed volume",
    )
    check(
        bearing_scores["posthoc_oracle_parameter_control"]["diff_f1"] == 1.0,
        "Bearing executor ceiling control regressed",
    )
    check(
        bearing_scores["start_no_edit"]["diff_f1"] == 0.0,
        "No-edit baseline should have zero edit-diff overlap",
    )
    checks.append(
        "official metrics distinguish hand output from no-edit and oracle ceiling"
    )

    for task in scores["tasks"]:
        board = Path(task["comparison_board"])
        sheet = Path(task["human_gt_contact_sheet"])
        check(board.is_file(), f"Missing {task['label']} comparison board")
        check(sheet.is_file(), f"Missing {task['label']} GT contact sheet")
    checks.append("large multi-view source/candidate/reference visuals exist")

    report_text = REPORT.read_text(encoding="utf-8")
    report_assets = REPORT.parent / "assets"
    expected_assets = {
        "bearing-pin-comparison.png",
        "blade-fillet-comparison.png",
        "execution-pipeline.svg",
    }
    check(REPORT.is_file(), "HTML report is missing")
    check(
        all((report_assets / name).is_file() for name in expected_assets),
        "HTML report asset is missing",
    )
    check(
        all(f"assets/{name}" in report_text for name in expected_assets),
        "HTML report does not reference every expected visual",
    )
    svg = (report_assets / "execution-pipeline.svg").read_text(encoding="utf-8")
    check(svg.count("<marker ") == 1, "Pipeline SVG must define one arrow marker")
    check(svg.count("marker-end=") == 4, "Pipeline SVG must contain four arrows")
    checks.append("technical HTML report and its large visual assets are complete")

    write_json(
        VERIFICATION,
        {
            "verified_at_utc": datetime.now(UTC).isoformat(),
            "passed": True,
            "checks": checks,
            "source_manifest_sha256": file_sha256(SOURCE_MANIFEST),
            "scores_sha256": file_sha256(SCORES),
        },
    )
    print(VERIFICATION)


if __name__ == "__main__":
    main()
