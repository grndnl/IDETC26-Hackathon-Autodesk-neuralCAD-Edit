#!/usr/bin/env python3
"""Verify Milestone 23 artifacts and report claims without opening ground truth."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from experiments.semantic_binding_execution.protocol import REPORT_ROOT

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_PARENT = REPO_ROOT / "experiments/semantic_binding_execution/artifacts"
VERSIONS = {
    "v1": "milestone23_semantic_binding_execution_v1",
    "v2": "milestone23_semantic_binding_execution_v2",
    "v3": "milestone23_semantic_binding_execution_v3",
}
EXPECTED_CONTROLS = {
    "whistle-missing-radii": ["TG01", "TG02", "TG04"],
    "bracket-hole-chamfer": ["TG01", "TG02"],
    "lever-extension": ["TG04"],
}


def main() -> None:
    summaries = {
        version: json.loads((ARTIFACT_PARENT / experiment / "summary.json").read_text())
        for version, experiment in VERSIONS.items()
    }
    checks: list[tuple[str, bool]] = []
    for version, summary in summaries.items():
        checks.extend(
            [
                (f"{version}_ground_truth_closed", not summary["ground_truth_opened"]),
                (
                    f"{version}_reference_edit_closed",
                    not summary["reference_edit_opened"],
                ),
                (
                    f"{version}_experiment_id",
                    summary["experiment"] == VERSIONS[version],
                ),
            ]
        )

    v1 = _by_label(summaries["v1"])
    v2 = _by_label(summaries["v2"])
    v3 = _by_label(summaries["v3"])
    checks.extend(
        [
            ("v1_six_cases", len(v1) == 6),
            (
                "v1_all_orchestration_unavailable",
                all(
                    result["perception_outcome"] == "unavailable"
                    for result in v1.values()
                ),
            ),
            ("v2_six_cases", len(v2) == 6),
            ("v3_two_cases", set(v3) == {"spanner-cutout", "volcano-nozzle"}),
        ]
    )
    for label, expected in EXPECTED_CONTROLS.items():
        checks.append((f"{label}_binding", v2[label]["selected_group_ids"] == expected))

    blade = v2["blade-long-edge"]
    blade_step = _one_step(blade)
    attempts = blade_step["kernel_attempts"]
    applied_radius = blade_step["applied_parameters"].get("radius_mm")
    checks.extend(
        [
            ("blade_selected_tg01", blade["selected_group_ids"] == ["TG01"]),
            ("blade_executed", blade["execution_succeeded"]),
            (
                "blade_radius_bounded",
                isinstance(applied_radius, (int, float))
                and math.isclose(float(applied_radius), 6.35, abs_tol=1e-4),
            ),
            ("blade_two_attempts", len(attempts) == 2),
            (
                "blade_exact_failed_then_retry_passed",
                not attempts[0]["passed"] and attempts[1]["passed"],
            ),
        ]
    )

    spanner = v3["spanner-cutout"]
    nozzle_v2 = v2["volcano-nozzle"]
    nozzle_v3 = v3["volcano-nozzle"]
    nozzle_v2_step = _one_step(nozzle_v2)
    nozzle_v3_step = _one_step(nozzle_v3)
    checks.extend(
        [
            ("spanner_tg08", spanner["selected_group_ids"] == ["TG08"]),
            ("spanner_executed", spanner["execution_succeeded"]),
            ("spanner_all_postconditions", _all_postconditions(spanner)),
            (
                "nozzle_target_stable_across_ablation",
                nozzle_v2["selected_group_ids"]
                == nozzle_v3["selected_group_ids"]
                == ["TG12"],
            ),
            ("nozzle_v2_face_offset", nozzle_v2_step["operation"] == "offset_face"),
            (
                "nozzle_v3_component_trim",
                nozzle_v3_step["operation"] == "trim_component_end",
            ),
            (
                "nozzle_extent_21_to_20",
                nozzle_v3_step["applied_parameters"].get(
                    "source_terminal_projection_mm"
                )
                == 21.0
                and nozzle_v3_step["applied_parameters"].get(
                    "output_terminal_projection_mm"
                )
                == 20.0,
            ),
            ("nozzle_all_postconditions", _all_postconditions(nozzle_v3)),
        ]
    )

    report = (REPO_ROOT / REPORT_ROOT).resolve()
    html_text = (report / "index.html").read_text()
    evidence = json.loads((report / "evidence.json").read_text())
    checks.extend(
        [
            ("report_ground_truth_closed", not evidence["ground_truth_opened"]),
            ("report_reference_closed", not evidence["reference_edit_opened"]),
            (
                "report_contains_all_requests",
                all(
                    html.escape(result["instruction"], quote=True) in html_text
                    for result in summaries["v2"]["results"]
                ),
            ),
            (
                "report_diagrams_present",
                all(
                    (report / "assets" / name).is_file()
                    for name in (
                        "pipeline.svg",
                        "spanner-context.svg",
                        "nozzle-hand.svg",
                    )
                ),
            ),
            (
                "report_raster_assets_present",
                all(
                    (report / "assets" / name).is_file()
                    for name in evidence["copied_assets"]
                ),
            ),
        ]
    )
    failed = [name for name, passed in checks if not passed]
    print(
        json.dumps(
            {
                "check_count": len(checks),
                "passed": len(checks) - len(failed),
                "failed": failed,
                "ground_truth_opened": False,
            },
            indent=2,
        )
    )
    if failed:
        raise SystemExit(1)


def _by_label(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {result["label"]: result for result in summary["results"]}


def _one_step(result: dict[str, Any]) -> dict[str, Any]:
    execution = result.get("execution")
    if not isinstance(execution, dict):
        raise AssertionError(f"{result['label']} has no execution")
    steps = execution.get("steps")
    if not isinstance(steps, list) or len(steps) != 1:
        raise AssertionError(f"{result['label']} does not have one execution step")
    step = steps[0]
    if not isinstance(step, dict):
        raise AssertionError(f"{result['label']} execution step is invalid")
    return step


def _all_postconditions(result: dict[str, Any]) -> bool:
    conditions = result.get("postconditions")
    return bool(conditions) and all(condition["passed"] for condition in conditions)


if __name__ == "__main__":
    main()
