#!/usr/bin/env python3
"""Validate the frozen 48-request intent audit and write aggregate evidence."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import IntentRoute

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_REQUESTS = REPO_ROOT / "experiments/bottleneck_study/batches/requests.csv"
DEFAULT_LABELS = EXPERIMENT_DIR / "audit_labels.csv"
DEFAULT_OUTPUT = EXPERIMENT_DIR / "artifacts/audit_v1"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty audit")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def count_by(rows: list[dict[str, str]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(row[key] for row in rows).items()))


def run(requests_path: Path, labels_path: Path, output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite frozen audit: {output_dir}")

    requests = read_csv(requests_path)
    labels = read_csv(labels_path)
    request_ids = [row["request_id"] for row in requests]
    label_ids = [row["request_id"] for row in labels]
    if len(requests) != 48 or len(set(request_ids)) != 48:
        raise ValueError("The source manifest must contain 48 unique requests")
    if len(labels) != 48 or len(set(label_ids)) != 48:
        raise ValueError("The intent audit must contain 48 unique requests")
    if set(request_ids) != set(label_ids):
        missing = sorted(set(request_ids) - set(label_ids))
        extra = sorted(set(label_ids) - set(request_ids))
        raise ValueError(f"Audit identity mismatch; missing={missing}, extra={extra}")

    allowed_routes = {route.value for route in IntentRoute}
    invalid_routes = sorted({row["route"] for row in labels} - allowed_routes)
    if invalid_routes:
        raise ValueError(f"Unknown audit routes: {invalid_routes}")

    labels_by_id = {row["request_id"]: row for row in labels}
    joined = [
        {
            **request,
            **{
                key: value
                for key, value in labels_by_id[request["request_id"]].items()
                if key != "request_id"
            },
        }
        for request in requests
    ]
    write_csv(output_dir / "requests_audited.csv", joined)

    per_batch: dict[str, dict[str, int]] = defaultdict(dict)
    for batch in sorted({row["batch"] for row in joined}):
        per_batch[batch] = count_by(
            [row for row in joined if row["batch"] == batch],
            "route",
        )

    needs_branching = sum(
        row["route"]
        in {IntentRoute.BOUNDED_VARIANTS.value, IntentRoute.CONCEPT_BRANCHES.value}
        for row in joined
    )
    summary = {
        "audit_version": "intent-audit-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "ground_truth_opened": False,
        "audit_basis": "request text and released dataset metadata only",
        "request_count": len(joined),
        "route_counts": count_by(joined, "route"),
        "route_counts_by_batch": dict(per_batch),
        "route_counts_by_difficulty": {
            difficulty: count_by(
                [row for row in joined if row["difficulty"] == difficulty],
                "route",
            )
            for difficulty in ("easy", "medium", "hard")
        },
        "branching_or_concept_count": needs_branching,
        "branching_or_concept_fraction": round(needs_branching / len(joined), 6),
    }
    write_json(output_dir / "summary.json", summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.requests, args.labels, args.output_dir)


if __name__ == "__main__":
    main()
