#!/usr/bin/env python3
"""Replay the frozen Batch B routed responses through the Milestone 5.1 checker."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from experiments.intent_contract.run_batch_b import write_json
from src.harnesses.neuralcad.intent_router import check_intent_structure

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_B = REPO_ROOT / "experiments/intent_contract/artifacts/batch_b_v1"
OUTPUT = (
    REPO_ROOT / "experiments/intent_repair/artifacts/batch_c_v1/batch_b_replay.json"
)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    manifest = json.loads((BATCH_B / "manifest.json").read_text(encoding="utf-8"))
    previous = {
        row["blind_item_id"]: row
        for row in json.loads(
            (BATCH_B / "validation.json").read_text(encoding="utf-8")
        )["rows"]
    }
    rows = []
    issue_counts: Counter[str] = Counter()
    for item in manifest["items"]:
        if item["condition"] != "contract_branch":
            continue
        payload = json.loads(
            (REPO_ROOT / item["response_path"]).read_text(encoding="utf-8")
        )
        issues = check_intent_structure(payload)
        issue_counts.update(issue.code for issue in issues)
        rows.append(
            {
                "blind_item_id": item["blind_item_id"],
                "request_id": item["request_id"],
                "previous_schema_valid": previous[item["blind_item_id"]]["valid"],
                "new_checker_passed": int(not issues),
                "issues": [issue.model_dump(mode="json") for issue in issues],
            }
        )
    write_json(
        OUTPUT,
        {
            "experiment": "batch-b-route-checker-replay-v1",
            "ground_truth_opened": False,
            "responses": len(rows),
            "previous_schema_failures": sum(
                not row["previous_schema_valid"] for row in rows
            ),
            "new_checker_contradictions": sum(
                not row["new_checker_passed"] for row in rows
            ),
            "issue_counts": dict(sorted(issue_counts.items())),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
