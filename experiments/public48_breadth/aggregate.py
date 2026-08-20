#!/usr/bin/env python3
"""Aggregate four streamlined batch summaries into one causal breadth audit."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "experiments/public48_breadth/artifacts"
OUTPUT = ARTIFACTS / "m28_all48_v1"
BATCH_PATHS = {
    batch: ARTIFACTS / f"m28_batch_{batch}_v1/summary.json" for batch in "ABCD"
}


def main() -> None:
    output = OUTPUT / "aggregate.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace aggregate: {output}")
    summaries = {batch: _read(path) for batch, path in BATCH_PATHS.items()}
    records = []
    for batch, summary in summaries.items():
        if summary["case_count"] != 12:
            raise ValueError(f"Batch {batch} does not contain 12 completed records")
        for raw in summary["results"]:
            record = dict(raw)
            record["reported_causal_class"] = record.get("causal_class")
            record["causal_class"] = normalized_causal_class(record)
            records.append(record)
    if len(records) != 48:
        raise ValueError(f"Expected 48 records, received {len(records)}")
    status_counts = Counter(str(record["status"]) for record in records)
    causal_counts = Counter(str(record["causal_class"]) for record in records)
    operation_counts = Counter(
        operation
        for record in records
        for operation in record.get("plan_operations", [])
    )
    model_calls = {
        key: sum(int(record.get("model_calls", {}).get(key, 0)) for record in records)
        for key in ("count", "errors", "duration_ms", "input_tokens", "output_tokens")
    }
    batch_summaries = {}
    for batch in "ABCD":
        batch_records = [record for record in records if record["batch"] == batch]
        batch_summaries[batch] = {
            "status_counts": _counts(batch_records, "status"),
            "causal_counts": _counts(batch_records, "causal_class"),
            "candidate_count": sum(
                record.get("execution_valid") is True for record in batch_records
            ),
        }
    candidates = [record for record in records if record.get("execution_valid") is True]
    failures = [
        record for record in records if record.get("execution_valid") is not True
    ]
    payload: dict[str, Any] = {
        "experiment": "milestone28_public48_breadth_v1",
        "phase": "source_only_streamlined_current_harness",
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "batch_summary_sha256": {
            batch: file_sha256(path) for batch, path in BATCH_PATHS.items()
        },
        "request_count": len(records),
        "candidate_count": len(candidates),
        "candidate_rate": round(len(candidates) / len(records), 6),
        "status_counts": dict(sorted(status_counts.items())),
        "causal_counts": dict(sorted(causal_counts.items())),
        "operation_counts": dict(sorted(operation_counts.items())),
        "model_calls": model_calls,
        "batch_summaries": batch_summaries,
        "candidates": candidates,
        "failures": failures,
        "records": records,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "requests": 48,
                "candidates": len(candidates),
                "causal_counts": dict(sorted(causal_counts.items())),
                "output": str(output),
            },
            indent=2,
        )
    )


def normalized_causal_class(record: dict[str, Any]) -> str:
    if record.get("execution_valid") is True:
        if record.get("request_complete") is True:
            return "request_complete"
        return "candidate_produced_uncertified"
    stage = str(record.get("failure_stage") or "")
    error = str(record.get("error") or "").casefold()
    if stage in {"semantic_discovery", "perception"}:
        return "semantic_candidate_recall"
    if stage == "obligation":
        if any(
            phrase in error
            for phrase in (
                "candidate target",
                "identify the existing",
                "selectable component",
            )
        ):
            return "semantic_target_coverage"
        return "design_choice_or_missing_request_detail"
    if stage == "grounding":
        if "incompatible with candidate groups" in error:
            return "planner_target_operation_mismatch"
        if "feature contract" in error:
            return "planner_feature_contract"
        return "semantic_target_relation"
    if stage == "preflight":
        if "focused perception requires" in error:
            return "planner_target_lock_mismatch"
        return "planner_preflight"
    if stage == "feature_binding":
        return "semantic_candidate_recall"
    if stage in {"planner", "routing", "parameter_binding", "compilation"}:
        if any(
            phrase in error
            for phrase in (
                "no catalog executor",
                "no executable",
                "unsupported operation",
            )
        ):
            return "missing_typed_hand"
        return "planner_schema_or_parameter_contract"
    if stage == "execution":
        if any(
            phrase in error
            for phrase in ("fillet failed", "kernel", "stdfail", "notdone")
        ):
            return "kernel_feasibility"
        if any(
            phrase in error
            for phrase in (
                "not outward-facing",
                "crosses the bounded host",
                "no projection-matched",
            )
        ):
            return "geometric_precondition"
        if "overlap" in error or "disconnected" in error:
            return "execution_safety_guard"
        if "no catalog executor" in error or "unsupported" in error:
            return "missing_typed_hand"
        return "typed_hand_execution"
    if stage == "orchestration":
        return "orchestration"
    return "unknown_terminal_cause"


def _counts(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts = Counter(str(record.get(key) or "none") for record in records)
    return dict(sorted(counts.items()))


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
