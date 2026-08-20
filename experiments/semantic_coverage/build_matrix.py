#!/usr/bin/env python3
"""Build the frozen 48-request semantic coverage matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.capabilities import CAPABILITY_REGISTRY

from experiments.semantic_coverage.catalog import GAPS, PREDICATES, readiness_for
from experiments.semantic_coverage.request_ledger import LEDGER

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_DIR = REPO_ROOT / "experiments" / "bottleneck_study" / "batches"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments"
    / "semantic_coverage"
    / "artifacts"
    / "milestone18_semantic_coverage_v1"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing generated audit directory during development.",
    )
    return parser.parse_args()


def _load_rows() -> tuple[list[dict[str, str]], str]:
    rows: list[dict[str, str]] = []
    digest = hashlib.sha256()
    for batch in "ABCD":
        path = BATCH_DIR / f"batch_{batch}.csv"
        payload = path.read_bytes()
        digest.update(path.name.encode("utf-8"))
        digest.update(payload)
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(dict(row) for row in csv.DictReader(handle))
    return rows, digest.hexdigest()


def _validate_ledger(rows: list[dict[str, str]]) -> None:
    request_ids = [row["request_id"] for row in rows]
    if len(request_ids) != 48 or len(set(request_ids)) != 48:
        raise RuntimeError(
            f"Expected 48 unique requests, found {len(request_ids)} rows and "
            f"{len(set(request_ids))} unique IDs"
        )
    missing = set(request_ids) - set(LEDGER)
    extra = set(LEDGER) - set(request_ids)
    if missing or extra:
        raise RuntimeError(
            f"Semantic ledger drift: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    operation_values = {operation.value for operation in CAPABILITY_REGISTRY}
    for request_id, entry in LEDGER.items():
        obligation_ids = [item.obligation_id for item in entry.obligations]
        if len(obligation_ids) != len(set(obligation_ids)):
            raise RuntimeError(f"Duplicate obligation IDs for {request_id}")
        for obligation in entry.obligations:
            unknown_predicates = set(obligation.predicates) - set(PREDICATES)
            unknown_gaps = set(obligation.gaps) - set(GAPS)
            unknown_capabilities = {
                capability
                for capability in obligation.capabilities
                if not capability.startswith("proposed:")
                and capability not in operation_values
            }
            if unknown_predicates or unknown_gaps or unknown_capabilities:
                raise RuntimeError(
                    f"Unknown ledger reference for {request_id}/{obligation.obligation_id}: "
                    f"predicates={sorted(unknown_predicates)}, "
                    f"gaps={sorted(unknown_gaps)}, "
                    f"capabilities={sorted(unknown_capabilities)}"
                )


def _record(row: dict[str, str]) -> dict[str, Any]:
    entry = LEDGER[row["request_id"]]
    grounding = [item.grounding_status for item in entry.obligations]
    hand = [item.hand_status for item in entry.obligations]
    predicates = [item.predicate_status for item in entry.obligations]
    readiness = readiness_for(grounding, hand, predicates)
    return {
        "batch": row["batch"],
        "family": row["family"],
        "request_id": row["request_id"],
        "label": entry.label,
        "difficulty": row["difficulty"],
        "assembly": row["assembly"].lower() == "true",
        "parametric": row["parametric"].lower() == "true",
        "structural_class": row["structural_class"],
        "operation_tags": row["operation_tags"].split(";"),
        "instruction": row["text"].strip(),
        "catalog_readiness": readiness,
        "history_status": entry.history_status,
        "evidence_path": entry.evidence_path,
        "regression_guard": entry.regression_guard,
        "obligation_count": len(entry.obligations),
        "obligations": [item.model_dump(mode="json") for item in entry.obligations],
    }


def _summarize(records: list[dict[str, Any]], corpus_sha256: str) -> dict[str, Any]:
    readiness_counts: Counter[str] = Counter()
    history_counts: Counter[str] = Counter()
    layer_counts: dict[str, Counter[str]] = {
        "grounding": Counter(),
        "hand": Counter(),
        "predicate": Counter(),
    }
    gap_obligation_counts: Counter[str] = Counter()
    gap_request_sets: dict[str, set[str]] = defaultdict(set)
    predicate_counts: Counter[str] = Counter()
    capability_counts: Counter[str] = Counter()
    batch_counts: dict[str, Counter[str]] = defaultdict(Counter)
    obligation_count = 0

    for record in records:
        request_id = str(record["request_id"])
        readiness = str(record["catalog_readiness"])
        readiness_counts[readiness] += 1
        history_counts[str(record["history_status"])] += 1
        batch_counts[str(record["batch"])][readiness] += 1
        obligations = record["obligations"]
        if not isinstance(obligations, list):
            raise TypeError("Record obligations must be a list")
        obligation_count += len(obligations)
        for obligation in obligations:
            if not isinstance(obligation, dict):
                raise TypeError("Obligation must be an object")
            layer_counts["grounding"][str(obligation["grounding_status"])] += 1
            layer_counts["hand"][str(obligation["hand_status"])] += 1
            layer_counts["predicate"][str(obligation["predicate_status"])] += 1
            for gap_id in obligation["gaps"]:
                gap_obligation_counts[str(gap_id)] += 1
                gap_request_sets[str(gap_id)].add(request_id)
            for predicate_id in obligation["predicates"]:
                predicate_counts[str(predicate_id)] += 1
            for capability in obligation["capabilities"]:
                capability_counts[str(capability)] += 1

    gap_priorities = [
        {
            **GAPS[gap_id].model_dump(mode="json"),
            "affected_request_count": len(gap_request_sets[gap_id]),
            "affected_obligation_count": gap_obligation_counts[gap_id],
        }
        for gap_id in sorted(
            gap_request_sets,
            key=lambda item: (
                -len(gap_request_sets[item]),
                -gap_obligation_counts[item],
                item,
            ),
        )
    ]
    return {
        "experiment": "milestone18-semantic-coverage-v1",
        "audit_kind": "request_text_catalog_readiness",
        "request_count": len(records),
        "obligation_count": obligation_count,
        "batch_count": 4,
        "source_request_corpus_sha256": corpus_sha256,
        "ground_truth_opened": False,
        "source_geometry_opened_for_batch_d": False,
        "batch_d_request_text_opened": True,
        "batch_policy_note": (
            "A-D are project-created stratified batches, not organizer-defined splits. "
            "Batch D request text is no longer an unseen-prompt holdout after this audit; "
            "its source CAD and human edit remain closed."
        ),
        "interpretation_limit": (
            "Coverage is a request-text audit of catalog sufficiency, not evidence that "
            "a request was grounded, executed, or benchmark-scored successfully."
        ),
        "readiness_counts": dict(sorted(readiness_counts.items())),
        "history_counts": dict(sorted(history_counts.items())),
        "layer_status_counts": {
            layer: dict(sorted(counts.items()))
            for layer, counts in layer_counts.items()
        },
        "batch_readiness_counts": {
            batch: dict(sorted(counts.items()))
            for batch, counts in sorted(batch_counts.items())
        },
        "gap_priorities": gap_priorities,
        "predicate_demand_counts": dict(
            sorted(predicate_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "capability_demand_counts": dict(
            sorted(capability_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "regression_guard_count": sum(
            1 for record in records if record["regression_guard"]
        ),
    }


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fields = (
        "batch",
        "difficulty",
        "request_id",
        "label",
        "catalog_readiness",
        "history_status",
        "regression_guard",
        "instruction",
        "obligation_id",
        "kind",
        "description",
        "grounding_status",
        "grounding_method",
        "hand_status",
        "capabilities",
        "predicate_status",
        "predicates",
        "gaps",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            obligations = record["obligations"]
            if not isinstance(obligations, list):
                raise TypeError("Record obligations must be a list")
            for obligation in obligations:
                if not isinstance(obligation, dict):
                    raise TypeError("Obligation must be an object")
                writer.writerow(
                    {
                        "batch": record["batch"],
                        "difficulty": record["difficulty"],
                        "request_id": record["request_id"],
                        "label": record["label"],
                        "catalog_readiness": record["catalog_readiness"],
                        "history_status": record["history_status"],
                        "regression_guard": record["regression_guard"],
                        "instruction": record["instruction"],
                        "obligation_id": obligation["obligation_id"],
                        "kind": obligation["kind"],
                        "description": obligation["description"],
                        "grounding_status": obligation["grounding_status"],
                        "grounding_method": obligation["grounding_method"],
                        "hand_status": obligation["hand_status"],
                        "capabilities": ";".join(obligation["capabilities"]),
                        "predicate_status": obligation["predicate_status"],
                        "predicates": ";".join(obligation["predicates"]),
                        "gaps": ";".join(obligation["gaps"]),
                    }
                )


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.replace:
            raise RuntimeError(
                f"Refusing to overwrite frozen audit directory: {output_dir}. "
                "Use --replace only during development."
            )
        shutil.rmtree(output_dir)
    rows, corpus_sha256 = _load_rows()
    _validate_ledger(rows)
    records = [_record(row) for row in rows]
    summary = _summarize(records, corpus_sha256)
    output_dir.mkdir(parents=True)
    payload = {
        **summary,
        "predicate_catalog": {
            key: value.model_dump(mode="json") for key, value in PREDICATES.items()
        },
        "gap_catalog": {
            key: value.model_dump(mode="json") for key, value in GAPS.items()
        },
        "records": records,
    }
    (output_dir / "coverage.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(output_dir / "coverage.csv", records)
    regression_manifest = {
        "experiment": summary["experiment"],
        "purpose": "Freeze previously informative cases for post-change replay.",
        "cases": [
            {
                "batch": record["batch"],
                "request_id": record["request_id"],
                "label": record["label"],
                "history_status": record["history_status"],
                "evidence_path": record["evidence_path"],
            }
            for record in records
            if record["regression_guard"]
        ],
    }
    (output_dir / "regression_guard_manifest.json").write_text(
        json.dumps(regression_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["readiness_counts"], sort_keys=True))
    print(output_dir)


if __name__ == "__main__":
    main()
