#!/usr/bin/env python3
"""Verify semantic-resolver evidence, visuals, and report links."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from PIL import Image

from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = Path("experiments/semantic_resolver/artifacts/run_v1")
REPORT_PATH = Path("reports/semantic-resolver-v1/index.html")
DIAGRAM_PATH = Path("reports/semantic-resolver-v1/assets/pipeline-boundary.svg")


class LocalLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.paths: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        attribute = "src" if tag in {"img", "script"} else "href"
        raw = values.get(attribute)
        if raw and not raw.startswith(("#", "http://", "https://", "mailto:")):
            self.paths.append(raw)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_report_links() -> int:
    parser = LocalLinkParser()
    parser.feed(REPORT_PATH.read_text(encoding="utf-8"))
    for raw in parser.paths:
        path = (REPORT_PATH.parent / raw).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Broken report link: {raw}")
    return len(parser.paths)


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    manifest = load_json(RUN_DIR / "manifest.json")
    score = load_json(RUN_DIR / "score.json")
    if manifest["oracle_read_during_resolution"]:
        raise AssertionError("Resolver manifest reports oracle leakage")
    if manifest["human_edit_read_during_resolution"]:
        raise AssertionError("Resolver manifest reports human-edit leakage")
    if len(manifest["tasks"]) != 2:
        raise AssertionError("Expected two frozen resolver tasks")

    task_rows = []
    for task in manifest["tasks"]:
        resolution_path = Path(task["resolution_path"])
        packet_path = Path(task["packet_path"])
        if file_sha256(resolution_path) != task["resolution_sha256"]:
            raise AssertionError(f"Resolution hash mismatch: {task['label']}")
        if file_sha256(packet_path) != task["packet_sha256"]:
            raise AssertionError(f"Packet hash mismatch: {task['label']}")
        resolution = load_json(resolution_path)
        packet = load_json(packet_path)
        if resolution["source_sha256"] != task["source_sha256"]:
            raise AssertionError(f"Source hash mismatch: {task['label']}")
        if len(resolution["candidates"]) != 3:
            raise AssertionError(f"Expected three candidates: {task['label']}")
        marker_ids = [candidate["marker_id"] for candidate in packet["candidates"]]
        if marker_ids != ["C01", "C02", "C03"]:
            raise AssertionError(f"Sparse marker IDs changed: {task['label']}")
        candidate_handles = [
            candidate["handle"] for candidate in resolution["candidates"]
        ]
        packet_handles = [candidate["handle"] for candidate in packet["candidates"]]
        if candidate_handles != packet_handles:
            raise AssertionError(f"Packet/resolver handle mismatch: {task['label']}")
        for image_key in ("comparison_board_path", "sparse_contact_sheet_path"):
            image_path = Path(task[image_key])
            with Image.open(image_path) as image:
                if min(image.size) < 1000:
                    raise AssertionError(f"Report image too small: {image_path}")
        task_rows.append(
            {
                "label": task["label"],
                "dense_candidates": task["dense_candidate_count"],
                "sparse_candidates": task["sparse_candidate_count"],
                "markers": marker_ids,
            }
        )

    overall = score["overall"]
    if overall["micro_target_recall"] != 1.0:
        raise AssertionError("Frozen target recall is no longer complete")
    if overall["tasks_with_relevant_targets_ranked_first"] != 2:
        raise AssertionError("A relevant target set is no longer ranked first")
    if score["oracle_used_during_resolution"]:
        raise AssertionError("Score reports oracle leakage")

    runner_source = Path(
        "experiments/semantic_resolver/run_semantic_resolver.py"
    ).read_text(encoding="utf-8")
    forbidden = ("oracle.json", "posthoc_gt", "DatabaseManager")
    leaks = [token for token in forbidden if token in runner_source]
    if leaks:
        raise AssertionError(f"Resolver runner references scoring-only data: {leaks}")

    diagram = DIAGRAM_PATH.read_text(encoding="utf-8")
    if diagram.count("<marker") != 1 or diagram.count("marker-end=") != 3:
        raise AssertionError("Pipeline SVG does not use one shared arrow marker")
    report_links = verify_report_links()
    sources = [
        *Path("src/harnesses/neuralcad").glob("*.py"),
        *Path("experiments/semantic_resolver").glob("*.py"),
        *Path("reports/semantic-resolver-v1").glob("*.py"),
    ]
    max_lines = max(
        len(path.read_text(encoding="utf-8").splitlines()) for path in sources
    )
    if max_lines >= 2000:
        raise AssertionError(f"Source-file line limit exceeded: {max_lines}")

    print(
        json.dumps(
            {
                "tasks": task_rows,
                "target_recall": overall["micro_target_recall"],
                "mean_candidate_reduction_fraction": overall[
                    "mean_candidate_reduction_fraction"
                ],
                "report_local_links": report_links,
                "svg_arrow_markers": 1,
                "source_only_runner_leaks": leaks,
                "max_source_lines": max_lines,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
