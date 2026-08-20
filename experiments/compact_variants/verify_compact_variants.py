#!/usr/bin/env python3
"""Verify Milestone 9 manifests, geometry traces, scores, and report assets."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from experiments.compact_variants.common import REPO_ROOT, read_json
from src.harnesses.neuralcad.trace import file_sha256

RECIPE = Path("experiments/compact_variants/artifacts/recipe_ceiling_v2/manifest.json")
LIVE = Path("experiments/compact_variants/artifacts/live_terra_v1/manifest.json")
SCORES = Path(
    "experiments/compact_variants/artifacts/live_terra_v1/posthoc/scores.json"
)
PROBE = Path(
    "experiments/compact_variants/artifacts/reviewer_policy_probe_v1/manifest.json"
)
REPORT = Path("reports/compact-variants-v1/index.html")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _check_paths_and_hashes(candidates: list[dict[str, Any]]) -> None:
    for candidate in candidates:
        path_value = candidate["candidate_step"]
        require(path_value is not None, "Every bounded candidate must have STEP output")
        path = Path(path_value)
        require(path.is_file(), f"Missing candidate STEP: {path}")
        require(
            file_sha256(path) == candidate["candidate_step_sha256"],
            f"Candidate STEP hash mismatch: {path}",
        )
        checks = candidate["deterministic_checks"]
        require(checks, f"Candidate lacks deterministic checks: {path}")
        require(
            all(check["passed"] for check in checks),
            f"Candidate has a failed deterministic check: {path}",
        )


def _verify_html_assets(requests: list[str]) -> None:
    require(REPORT.is_file(), "Compact-variants HTML report is missing")
    text = REPORT.read_text(encoding="utf-8")
    for raw in re.findall(r'(?:src|href)="([^"]+)"', text):
        if raw.startswith(("http://", "https://", "#")):
            continue
        path = REPORT.parent / raw
        require(path.is_file(), f"Report asset is missing: {path}")
    for camera in ("toprightiso", "front", "back", "top", "bottom", "left", "right"):
        require(camera in text, f"Report omits seven-view camera: {camera}")
    require(
        text.count('class="request-block"') == len(requests),
        "Every edit comparison must have one prominent request block",
    )
    for request in requests:
        require(
            html.escape(request) in text,
            f"Report omits the verbatim edit request: {request}",
        )


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")

    recipe = read_json(RECIPE)
    require(not recipe["ground_truth_opened"], "Recipe ceiling opened ground truth")
    require(len(recipe["tasks"]) == 2, "Recipe ceiling must contain two tasks")
    for task in recipe["tasks"]:
        require(task["status"] == "executed", "Recipe ceiling failed an edit")
        require(
            all(check["passed"] for check in task["deterministic_checks"]),
            "Recipe ceiling has a failed deterministic check",
        )

    live = read_json(LIVE)
    require(not live["ground_truth_opened"], "Live run opened ground truth")
    require(not live["reference_edit_opened"], "Live run opened a reference edit")
    require(live["model_calls_made"] == 5, "Unexpected live model-call count")
    require(len(live["tasks"]) == 2, "Live run must contain two tasks")
    by_label = {task["label"]: task for task in live["tasks"]}
    require(by_label["lever-extension"]["status"] == "executed", "Lever failed")
    require(by_label["button-pair"]["status"] == "failed", "Button trace changed")
    require(
        by_label["button-pair"]["review_decisions"] == ["retry"],
        "Original button false-negative evidence changed",
    )
    require(
        by_label["lever-extension"]["prompt_inventory"]["character_reduction_percent"]
        > 97.0,
        "Compact inventory reduction fell below recorded result",
    )
    candidates = [
        candidate for task in live["tasks"] for candidate in task["candidate_variants"]
    ]
    require(len(candidates) == 4, "Expected one lever and three button candidates")
    _check_paths_and_hashes(candidates)
    require(
        sum(len(candidate["deterministic_checks"]) for candidate in candidates) == 50,
        "Expected 50 deterministic checks across frozen candidates",
    )
    for task in live["tasks"]:
        for model_call in task["provider_calls"]:
            call = read_json(Path(model_call))
            image_paths = call.get("image_paths", [])
            require(
                not any(
                    "posthoc" in path or "human_gt" in path for path in image_paths
                ),
                "A provider call exposed post-hoc/reference imagery",
            )

    scores = read_json(SCORES)
    require(
        not scores["ground_truth_exposed_during_candidate_generation"],
        "Post-hoc manifest says references leaked into generation",
    )
    require(
        scores["source_manifest_sha256"] == file_sha256(LIVE),
        "Post-hoc scores do not bind to the frozen live manifest",
    )
    score_by_label = {task["label"]: task for task in scores["tasks"]}
    lever_score = score_by_label["lever-extension"]["candidate_variants"][0]["scores"][
        "diff_f1"
    ]
    require(lever_score > 0.99, "Lever Diff F1 fell below the recorded result")
    button = score_by_label["button-pair"]
    button_scores = {
        variant["variant_id"]: variant["scores"]["diff_f1"]
        for variant in button["candidate_variants"]
    }
    require(
        button["selected_variant_id"] == "V2_spacing_20mm",
        "Button source router selection changed",
    )
    require(
        button_scores["V2_spacing_20mm"] == max(button_scores.values()),
        "Source-selected button variant is no longer best by Diff F1",
    )

    probe = read_json(PROBE)
    require(probe["run_after_posthoc_reference_access"], "Probe timing flag changed")
    require(not probe["human_reference_sent_to_model"], "Probe sent human imagery")
    require(probe["previous_review"]["decision"] == "retry", "Old review changed")
    require(
        probe["policy_probe_review"]["decision"] == "accept",
        "Narrowed reviewer policy did not accept the frozen candidate",
    )
    _verify_html_assets([task["instruction"] for task in live["tasks"]])
    print("compact variants verification passed")


if __name__ == "__main__":
    main()
