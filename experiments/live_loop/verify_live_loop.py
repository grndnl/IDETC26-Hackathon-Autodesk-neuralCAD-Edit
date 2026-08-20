#!/usr/bin/env python3
"""Verify frozen Milestone 7B live-model evidence and report assets."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE = Path("experiments/live_loop/artifacts/reviewer_probe_v1")
RUNS = {
    "deepseek-v4-flash": Path(
        "experiments/live_loop/artifacts/closed_loop_deepseek_flash_terra_v1"
    ),
    "deepseek-v4-pro": Path(
        "experiments/live_loop/artifacts/closed_loop_deepseek_pro_terra_v1"
    ),
}
REPORT = Path("reports/live-loop-v1/index.html")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


class AssetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.paths: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        attribute = "src" if tag == "img" else "href" if tag == "a" else None
        if attribute and values.get(attribute):
            self.paths.append(values[attribute] or "")


def verify_probe() -> None:
    manifest = read_json(PROBE / "manifest.json")
    require(not manifest["ground_truth_opened"], "Probe opened ground truth")
    require(not manifest["reference_edit_opened"], "Probe opened reference edit")
    require(manifest["model_calls_made"] == 2, "Probe must contain two calls")
    decisions = {item["label"]: item["decision"] for item in manifest["results"]}
    require(decisions["wheel-slot-fillet"] == "accept", "Wheel probe changed")
    require(decisions["all-edge-rounds"] == "accept", "False accept disappeared")
    for item in manifest["results"]:
        record = read_json(PROBE / item["artifact"])
        require(len(record["model_calls"]) == 1, "Probe call record missing")
        call = record["model_calls"][0]
        require(call["provider"] == "openai", "Probe used wrong provider")
        require(len(call["image_sha256"]) == 14, "Probe must send 14 images")
        require(call["error"] is None, "Probe provider call failed")
        require("api_key" not in call, "Provider record contains an API-key field")


def execution_signature(result: dict[str, Any]) -> dict[str, Any]:
    execution = result["execution"]
    step = execution["steps"][0]
    return {
        "complete": execution["complete"],
        "volume_delta_mm3": execution["volume_delta_mm3"],
        "applied_parameters": step["applied_parameters"],
        "applied_target_handles": step["applied_target_handles"],
        "excluded_target_handles": step["excluded_target_handles"],
    }


def verify_runs() -> None:
    signatures: dict[str, dict[str, dict[str, Any]]] = {}
    for model, root in RUNS.items():
        manifest = read_json(root / "manifest.json")
        require(manifest["planner_model"] == model, f"Wrong model in {root}")
        require(not manifest["ground_truth_opened"], f"{model} opened ground truth")
        require(not manifest["reference_edit_opened"], f"{model} opened reference")
        require(manifest["model_calls_made"] == 4, f"{model} call count changed")
        by_label = {item["label"]: item for item in manifest["tasks"]}
        wheel = by_label["wheel-slot-fillet"]
        partial = by_label["all-edge-rounds"]
        require(wheel["status"] == "executed", f"{model} wheel did not execute")
        require(wheel["review_decisions"] == ["accept"], "Wheel review changed")
        require(wheel["planner_attempts"] == 1, "Wheel should need one plan")
        require(partial["status"] == "failed", "Partial candidate escaped guard")
        require(partial["failure_stage"] == "verification", "Wrong failure stage")
        require(
            partial["review_decisions"] == ["retry", "retry"],
            "Partial guard decisions changed",
        )
        require(partial["planner_attempts"] == 2, "Partial loop retry count changed")

        signatures[model] = {}
        for label, item in by_label.items():
            result = read_json(root / item["result"])
            signatures[model][label] = execution_signature(result)
            for relative in item["provider_calls"]:
                call = read_json(root / relative)
                require(call["error"] is None, f"Failed provider call: {relative}")
                require("api_key" not in call, f"API-key field found: {relative}")
            if label == "all-edge-rounds":
                providers = [
                    read_json(root / relative)["provider"]
                    for relative in item["provider_calls"]
                ]
                require(
                    providers == ["deepseek", "deepseek"],
                    "Terra must not be called for deterministic incompleteness",
                )

    require(
        signatures["deepseek-v4-flash"] == signatures["deepseek-v4-pro"],
        "Flash and Pro execution signatures diverged",
    )
    wheel = signatures["deepseek-v4-flash"]["wheel-slot-fillet"]
    partial = signatures["deepseek-v4-flash"]["all-edge-rounds"]
    require(wheel["applied_parameters"]["applied_edge_count"] == 12, "Wheel count")
    require(wheel["applied_parameters"]["excluded_edge_count"] == 0, "Wheel loss")
    require(partial["applied_parameters"]["applied_edge_count"] == 28, "Partial count")
    require(partial["applied_parameters"]["excluded_edge_count"] == 8, "Excluded count")
    require(partial["applied_parameters"]["radius_mm"] == 0.2, "Radius was relaxed")


def verify_report() -> None:
    parser = AssetParser()
    parser.feed(REPORT.read_text(encoding="utf-8"))
    for raw_path in parser.paths:
        if raw_path.startswith(("http://", "https://", "#")):
            continue
        path = (REPORT.parent / raw_path).resolve()
        require(path.is_file(), f"Missing report link or asset: {raw_path}")
    images = list((REPORT.parent / "assets").glob("**/*.png"))
    require(len(images) == 28, f"Expected 28 report images, found {len(images)}")


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    verify_probe()
    verify_runs()
    verify_report()
    print("live-loop-v1 verification passed")


if __name__ == "__main__":
    main()
