#!/usr/bin/env python3
"""Verify the frozen Batch C intent-repair experiment and report artifacts."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.intent_contract.run_batch_b import ReviewDocument
from experiments.intent_repair.run_batch_c import ContractDraftResponse, PlanDraft
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = REPO_ROOT / "experiments/intent_repair/artifacts/batch_c_v1"
REPORT_DIR = REPO_ROOT / "reports/intent-repair-batch-c-v1"
EXPECTED_ROUTES = {
    "direct": 3,
    "geometry_grounded": 5,
    "bounded_variants": 2,
    "concept_branches": 2,
}


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_manifest() -> dict:
    manifest = read_json(ARTIFACT_DIR / "manifest.json")
    assert manifest["experiment"] == "batch-c-intent-repair-v1"
    assert manifest["ground_truth_opened"] is False
    assert manifest["max_structured_repairs"] == 1
    assert manifest["route_precedence"] == [
        "concept_branches",
        "bounded_variants",
        "geometry_grounded",
        "direct",
    ]
    assert len(manifest["tasks"]) == 12
    assert len(manifest["items"]) == 24
    assert Counter(task["audit_route"] for task in manifest["tasks"]) == EXPECTED_ROUTES

    evidence_by_request: dict[str, set[str]] = defaultdict(set)
    author_counts: Counter[int] = Counter()
    for item in manifest["items"]:
        prompt_path = REPO_ROOT / item["prompt_path"]
        assert file_sha256(prompt_path) == item["prompt_sha256"]
        prompt = read_json(prompt_path)
        lowered = json.dumps(prompt).lower()
        assert "ground_truth" not in lowered
        assert "reference_edit" not in lowered
        assert "audit_route" not in lowered
        assert len(prompt["source_images"]) == 7
        assert all((REPO_ROOT / path).is_file() for path in prompt["source_images"])
        evidence_by_request[item["request_id"]].add(item["evidence_sha256"])
        author_counts[item["author"]] += 1
    assert all(len(values) == 1 for values in evidence_by_request.values())
    assert author_counts == {1: 8, 2: 8, 3: 8}
    return manifest


def verify_responses(manifest: dict) -> None:
    repairs = read_json(ARTIFACT_DIR / "repair_manifest.json")
    assert repairs["max_structured_repairs"] == 1
    repair_by_id = {row["blind_item_id"]: row for row in repairs["repairs"]}
    assert len(repair_by_id) == repairs["repair_count"]
    assert all(
        (REPO_ROOT / row["response_path"]).is_file() for row in repairs["repairs"]
    )

    final_rows = read_json(ARTIFACT_DIR / "final_validation.json")["rows"]
    assert len(final_rows) == 24
    assert all(row["final_valid"] == 1 for row in final_rows)
    assert all(
        row["repair_issued"] == int(row["blind_item_id"] in repair_by_id)
        for row in final_rows
    )
    for item in manifest["items"]:
        first_path = REPO_ROOT / item["response_path"]
        assert first_path.is_file()
        PlanDraft.model_validate_json(first_path.read_text()) if item[
            "condition"
        ] == "raw_single" else None
        selected = next(
            row for row in final_rows if row["blind_item_id"] == item["blind_item_id"]
        )
        selected_path = REPO_ROOT / selected["selected_response_path"]
        if item["condition"] == "routed_repair":
            ContractDraftResponse.model_validate_json(selected_path.read_text())
    assert sum(row["repair_issued"] for row in final_rows) <= 12


def verify_reviews() -> None:
    key = read_json(ARTIFACT_DIR / "review_key.json")
    assert len(key) == 24
    review_ids = {row["review_id"] for row in key}
    seen: set[str] = set()
    for path in sorted((ARTIFACT_DIR / "review/responses").glob("*.json")):
        document = ReviewDocument.model_validate_json(path.read_text())
        assert document.blinded
        seen.update(score.review_id for score in document.items)
    assert seen == review_ids
    scores = read_csv(ARTIFACT_DIR / "review_scores.csv")
    assert len(scores) == 24


def verify_analysis_and_report() -> None:
    analysis = read_json(ARTIFACT_DIR / "analysis.json")
    replay = read_json(ARTIFACT_DIR / "batch_b_replay.json")
    assert analysis["ground_truth_opened"] is False
    assert analysis["review_count"] == 24
    assert set(analysis["condition_summary"]) == {"raw_single", "routed_repair"}
    assert replay["ground_truth_opened"] is False
    assert replay["responses"] == 12
    assert replay["new_checker_contradictions"] == 6
    gate = read_json(
        REPO_ROOT
        / "experiments/intent_repair/artifacts/execution_gate_all_edges_v1/manifest.json"
    )
    diagnostics = read_json(
        REPO_ROOT
        / "experiments/intent_repair/artifacts/execution_gate_all_edges_v1/diagnostics.json"
    )
    assert gate["ground_truth_opened"] is False
    assert gate["status"] == "failed"
    assert gate["compiled_edge_count"] == 36
    assert diagnostics["individual_passed"] == 28
    assert diagnostics["individual_failed"] == 8
    assert next(
        row for row in diagnostics["all_edge_attempts"] if row["radius_mm"] == 0.05
    )["passed"]
    assert (REPORT_DIR / "index.html").is_file()
    html = (REPORT_DIR / "index.html").read_text(encoding="utf-8")
    for phrase in (
        "Batch C",
        "one repair",
        "No ground truth",
        "planning",
        "not geometry",
    ):
        assert phrase.lower() in html.lower()
    assert len(list((REPORT_DIR / "assets").glob("*.jpg"))) >= 4


def main() -> None:
    manifest = verify_manifest()
    verify_responses(manifest)
    verify_reviews()
    verify_analysis_and_report()


if __name__ == "__main__":
    main()
