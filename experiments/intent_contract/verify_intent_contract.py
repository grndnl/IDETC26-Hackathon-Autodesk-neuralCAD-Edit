#!/usr/bin/env python3
"""Verify frozen intent-contract evidence and its visual report."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
AUDIT_DIR = EXPERIMENT_DIR / "artifacts/audit_v1"
RUN_DIR = EXPERIMENT_DIR / "artifacts/batch_b_v1"
REPORT_DIR = REPO_ROOT / "reports/intent-contract-v1"


class ReportParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.image_sources: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag == "img":
            source = dict(attrs).get("src")
            if source:
                self.image_sources.append(source)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    audit = read_json(AUDIT_DIR / "summary.json")
    require(audit["request_count"] == 48, "Intent audit must contain 48 requests")
    require(audit["ground_truth_opened"] is False, "Audit leaked ground truth")
    require(
        audit["route_counts"]
        == {
            "bounded_variants": 11,
            "concept_branches": 8,
            "direct": 11,
            "geometry_grounded": 18,
        },
        "Frozen audit route counts changed",
    )

    manifest = read_json(RUN_DIR / "manifest.json")
    require(manifest["ground_truth_opened"] is False, "Batch B leaked ground truth")
    require(len(manifest["tasks"]) == 12, "Batch B must contain 12 tasks")
    require(len(manifest["items"]) == 36, "A/B/C design must contain 36 items")
    require(
        set(manifest["conditions"])
        == {
            "raw_single",
            "contract_single",
            "contract_branch",
        },
        "Unexpected condition set",
    )

    by_request: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in manifest["items"]:
        by_request[item["request_id"]].append(item)
        require((REPO_ROOT / item["prompt_path"]).is_file(), "Prompt missing")
        require((REPO_ROOT / item["response_path"]).is_file(), "Response missing")
    for request_id, items in by_request.items():
        require(len(items) == 3, f"{request_id} lacks one condition")
        require(
            len({item["evidence_sha256"] for item in items}) == 1,
            f"Condition evidence differs for {request_id}",
        )
        require(
            len({item["author"] for item in items}) == 3,
            f"Conditions share an author for {request_id}",
        )

    author_counts = Counter(item["author"] for item in manifest["items"])
    require(author_counts == {1: 12, 2: 12, 3: 12}, "Author assignment is unbalanced")
    for task in manifest["tasks"]:
        sheet = REPO_ROOT / task["source_contact_sheet"]
        require(sheet.is_file(), f"Contact sheet missing: {sheet}")
        with Image.open(sheet) as image:
            require(image.width >= 1200, f"Contact sheet too small: {sheet}")
            require(image.height >= 700, f"Contact sheet too small: {sheet}")

    validation = read_json(RUN_DIR / "validation.json")
    require(len(validation["rows"]) == 36, "Validation row count changed")
    require(
        all(row["error"] != "missing response" for row in validation["rows"]),
        "At least one response is missing",
    )
    incident = read_json(RUN_DIR / "generation_incident.json")
    require(
        len(incident["affected_blind_item_ids"]) == 6,
        "Generation incident scope changed",
    )
    require(incident["ground_truth_opened"] is False, "Incident involved ground truth")

    analysis = read_json(RUN_DIR / "analysis.json")
    require(analysis["ground_truth_opened"] is False, "Analysis leaked ground truth")
    require(analysis["review_count"] == 36, "Blinded review must score 36 plans")
    require(
        set(analysis["condition_summary"]) == set(manifest["conditions"]),
        "Condition summary is incomplete",
    )
    require(
        sum(row["provenance_clean"] for row in analysis["response_rows"]) == 30,
        "Clean-provenance response count changed",
    )
    review_scores = read_csv(RUN_DIR / "review_scores.csv")
    require(len(review_scores) == 36, "Review score table must contain 36 rows")
    require(
        len({row["review_id"] for row in review_scores}) == 36,
        "Review identifiers must be unique",
    )

    report_path = REPORT_DIR / "index.html"
    parser = ReportParser()
    parser.feed(report_path.read_text(encoding="utf-8"))
    require(
        len(parser.image_sources) >= 4, "Report needs at least four CAD illustrations"
    )
    for source in parser.image_sources:
        require((REPORT_DIR / source).is_file(), f"Report image missing: {source}")


if __name__ == "__main__":
    main()
