#!/usr/bin/env python3
"""Verify the OpenAI-only broader-edit experiment and visual report."""

from __future__ import annotations

from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface  # ty: ignore[unresolved-import]
from OCP.GeomAbs import GeomAbs_Cylinder  # ty: ignore[unresolved-import]
from PIL import Image

from experiments.openai_loop.common import (
    REPO_ROOT,
    TASK_LABELS,
    read_json,
    write_json,
)
from src.harnesses.neuralcad.trace import file_sha256

EXPERIMENT_ROOT = Path("experiments/openai_loop/artifacts")
CEILING = EXPERIMENT_ROOT / "recipe_ceiling_v1/manifest.json"
SCHEMA_FAILURE = EXPERIMENT_ROOT / "terra_terra_v1/manifest.json"
PROMPT_FAILURE = EXPERIMENT_ROOT / "terra_terra_v2/manifest.json"
RUN_DIR = EXPERIMENT_ROOT / "terra_terra_v3"
MANIFEST = RUN_DIR / "manifest.json"
SCORES = RUN_DIR / "posthoc/scores.json"
VERIFICATION = RUN_DIR / "verification.json"
REPORT = Path("reports/openai-loop-v1/index.html")
REPORT_ASSETS = REPORT.parent / "assets"


class ImageCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sources: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "img":
            return
        attributes = dict(attrs)
        source = attributes.get("src")
        if source:
            self.sources.append(source)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def call_records(task: dict[str, Any]) -> list[dict[str, Any]]:
    return [read_json(RUN_DIR / path) for path in task["provider_calls"]]


def cylinder_axis_count(step_path: Path, radius_mm: float) -> int:
    root = cq.importers.importStep(str(step_path)).val()
    if not isinstance(root, cq.Shape):
        raise TypeError(f"Expected CAD shape from {step_path}")
    solid = max(root.Solids(), key=lambda item: float(item.Volume()))
    axes: set[tuple[float, ...]] = set()
    for face in solid.Faces():
        adaptor = BRepAdaptor_Surface(face.wrapped)
        if adaptor.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = adaptor.Cylinder()
        if abs(float(cylinder.Radius()) - radius_mm) > 1e-4:
            continue
        axis = cylinder.Axis()
        location = axis.Location()
        direction = axis.Direction()
        axes.add(
            tuple(
                round(float(value), 4)
                for value in (
                    location.X(),
                    location.Y(),
                    location.Z(),
                    direction.X(),
                    direction.Y(),
                    direction.Z(),
                )
            )
        )
    return len(axes)


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    checks: list[str] = []

    ceiling = read_json(CEILING)
    check(not ceiling["ground_truth_opened"], "Recipe ceiling opened ground truth")
    check(
        [task["label"] for task in ceiling["tasks"]] == list(TASK_LABELS),
        "Recipe ceiling task set drifted",
    )
    check(
        all(task["status"] == "executed" for task in ceiling["tasks"]),
        "A non-fillet recipe ceiling failed",
    )
    checks.append("three non-fillet recipes execute before paid model calls")

    schema_failure = read_json(SCHEMA_FAILURE)
    prompt_failure = read_json(PROMPT_FAILURE)
    check(
        all(task["failure_stage"] == "planner" for task in schema_failure["tasks"]),
        "v1 is not a planner-schema failure",
    )
    check(
        all(task["failure_stage"] == "planner" for task in prompt_failure["tasks"]),
        "v2 is not a planner-prompt failure",
    )
    check(
        all(task["execution"] is None for task in schema_failure["tasks"]),
        "v1 unexpectedly executed geometry",
    )
    check(
        all(task["execution"] is None for task in prompt_failure["tasks"]),
        "v2 unexpectedly executed geometry",
    )
    checks.append(
        "v1/v2 adapter failures are preserved and excluded from model quality"
    )

    manifest = read_json(MANIFEST)
    check(manifest["provider"] == "openai", "Active provider is not OpenAI")
    check(not manifest["ground_truth_opened"], "Generation opened ground truth")
    check(not manifest["reference_edit_opened"], "Generation opened a reference edit")
    check(
        [task["label"] for task in manifest["tasks"]] == list(TASK_LABELS),
        "Active task set drifted",
    )
    for task in manifest["tasks"]:
        check(task["status"] == "executed", f"{task['label']} did not execute")
        check(task["attempts"] == 1, f"{task['label']} required repair")
        check(
            task["review_decisions"] == ["accept"],
            f"{task['label']} was not visually accepted",
        )
        calls = call_records(task)
        check(len(calls) == 2, f"{task['label']} provider-call count")
        check(all(call["provider"] == "openai" for call in calls), "Non-OpenAI call")
        planner = next(call for call in calls if call["purpose"] == "planning")
        reviewer = next(call for call in calls if call["purpose"] == "candidate_review")
        check(not planner["image_paths"], f"{task['label']} planner received images")
        check(
            len(reviewer["image_paths"]) == 14,
            f"{task['label']} reviewer image count",
        )
        check(
            "EDIT INSTRUCTION" not in reviewer["user_prompt"],
            f"{task['label']} visual prompt includes raw numerical instruction",
        )
        check(
            "parameters" not in reviewer["user_prompt"].casefold(),
            f"{task['label']} visual prompt includes plan parameters",
        )
        packet = read_json(RUN_DIR / task["review_packet"])
        check(
            all(item["passed"] for item in packet["deterministic_checks"]),
            f"{task['label']} deterministic check failed",
        )
    checks.append(
        "three one-attempt OpenAI edits pass deterministic then visual review"
    )
    checks.append(
        "visual prompts contain 14 images but no raw dimensions or parameters"
    )

    by_label = {task["label"]: task for task in manifest["tasks"]}
    platform = by_label["platform-hole-pattern"]["execution"]
    spanner = by_label["spanner-slot-depth"]["execution"]
    covers = by_label["central-part-covers"]["execution"]
    check(
        platform["steps"][0]["applied_parameters"]["holes_per_target"] == 24,
        "Platform hole count drifted",
    )
    check(
        spanner["steps"][0]["applied_parameters"]["explicit_depth_reduction_mm"]
        == 10.0,
        "Spanner depth drifted",
    )
    check(
        spanner["steps"][0]["applied_parameters"]["preserve_parallel_gap_mm"] == 20.0,
        "Spanner gap drifted",
    )
    cover_parameters = covers["steps"][0]["applied_parameters"]
    check(cover_parameters["thickness_mm"] == 2.54, "Cover thickness drifted")
    check(len(cover_parameters["covers"]) == 2, "Cover count drifted")
    checks.append("operation-specific numerical and topological evidence is stable")

    scores = read_json(SCORES)
    check(
        scores["source_manifest_sha256"] == file_sha256(MANIFEST),
        "Scores point to another generation manifest",
    )
    check(
        not scores["ground_truth_exposed_during_candidate_generation"],
        "Post-hoc scorer reports leakage",
    )
    score_by_label = {task["label"]: task["scores"] for task in scores["tasks"]}
    check(
        score_by_label["platform-hole-pattern"]["openai_harness"]["diff_f1"]
        == 0.161555,
        "Platform score drifted",
    )
    check(
        score_by_label["spanner-slot-depth"]["openai_harness"]["diff_f1"] == 0.987952,
        "Spanner score drifted",
    )
    check(
        score_by_label["central-part-covers"]["openai_harness"]["diff_f1"] == 1.0,
        "Cover score drifted",
    )
    score_records = {task["label"]: task for task in scores["tasks"]}
    platform_score = score_records["platform-hole-pattern"]
    check(
        cylinder_axis_count(Path(platform_score["candidate_step"]), 3.0) == 24,
        "Candidate platform grid is not 8x3",
    )
    check(
        cylinder_axis_count(Path(platform_score["human_gt_step"]), 4.0) == 15,
        "Human platform grid is not 5x3",
    )
    checks.append("post-hoc competition metrics remain pinned to the frozen candidates")
    checks.append("post-hoc CAD geometry confirms 8x3 versus 5x3 platform choices")

    check(REPORT.is_file(), "HTML report is missing")
    report_text = REPORT.read_text(encoding="utf-8")
    collector = ImageCollector()
    collector.feed(report_text)
    for source in collector.sources:
        check((REPORT.parent / source).is_file(), f"Missing report image {source}")
    assets = list(REPORT_ASSETS.glob("**/*.png"))
    check(len(assets) == 66, f"Expected 66 report images, found {len(assets)}")
    for label in ("platform", "spanner", "covers"):
        board = REPORT_ASSETS / label / "comparison.png"
        with Image.open(board) as image:
            check(
                image.width >= 1800 and image.height >= 1300,
                f"Comparison board is too small: {label}",
            )
    checks.append("report contains three large boards and all 63 seven-view images")

    write_json(
        VERIFICATION,
        {
            "verified_at_utc": datetime.now(UTC).isoformat(),
            "passed": True,
            "checks": checks,
            "manifest_sha256": file_sha256(MANIFEST),
            "scores_sha256": file_sha256(SCORES),
            "report_sha256": file_sha256(REPORT),
        },
    )
    print(VERIFICATION)


if __name__ == "__main__":
    main()
