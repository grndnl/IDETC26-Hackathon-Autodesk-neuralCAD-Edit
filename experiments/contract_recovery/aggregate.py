#!/usr/bin/env python3
"""Aggregate the public contract-recovery runs and their causal transitions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/contract_recovery/artifacts/m29_contract_recovery_v1"
RECOVERY_SUMMARIES = (
    ROOT
    / "experiments/public48_breadth/artifacts/m29_contract_recovery_A_v1/summary.json",
    ROOT
    / "experiments/public48_breadth/artifacts/m29_contract_recovery_B_v1/summary.json",
    ROOT
    / "experiments/public48_breadth/artifacts/m29_contract_recovery_C_v1/summary.json",
    ROOT
    / "experiments/public48_breadth/artifacts/m29_contract_recovery_D_v1/summary.json",
    ROOT
    / "experiments/public48_breadth/artifacts/m29_contract_recovery_A_v2/summary.json",
    ROOT
    / "experiments/public48_breadth/artifacts/m29_contract_recovery_C_v2/summary.json",
    ROOT
    / "experiments/public48_breadth/artifacts/m29_contract_recovery_D_v2/summary.json",
)
SWITCH_REPLAY = (
    ROOT / "experiments/contract_recovery/artifacts/m29_contract_recovery_v2/"
    "switch_margin_replay.json"
)
BASELINE_CAUSES = {
    "planner_feature_contract",
    "planner_schema_or_parameter_contract",
    "planner_target_lock_mismatch",
    "planner_target_operation_mismatch",
}
STAGE_RANK = {
    "semantic_discovery": 0,
    "perception": 1,
    "planner": 2,
    "schema": 3,
    "obligation": 4,
    "grounding": 5,
    "feature_binding": 6,
    "preflight": 7,
    "execution": 8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--experiment-name", default="milestone29_contract_recovery_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve() / "summary.json"
    if output.exists():
        raise FileExistsError(f"Refusing to replace aggregate: {output}")
    baseline_path = args.baseline.resolve()
    baseline = _read(baseline_path)
    original = {
        record["request_id"]: record
        for record in baseline["failures"]
        if record["causal_class"] in BASELINE_CAUSES
    }
    if len(original) != 12:
        raise ValueError(f"Expected twelve contract stops, received {len(original)}")
    recovery_runs: dict[str, list[dict[str, Any]]] = {key: [] for key in original}
    summary_hashes = {}
    for path in RECOVERY_SUMMARIES:
        if not path.is_file():
            raise FileNotFoundError(path)
        summary_hashes[str(path)] = file_sha256(path)
        summary = _read(path)
        for record in summary["results"]:
            request_id = record["request_id"]
            if request_id not in recovery_runs:
                raise ValueError(f"Unexpected recovery request: {request_id}")
            enriched = dict(record)
            enriched["recovery_summary"] = str(path)
            enriched["attempt_count"] = len(
                list(Path(str(record["trace_dir"])).glob("attempt_*_result.json"))
            )
            recovery_runs[request_id].append(enriched)
    records = []
    for request_id, baseline_record in original.items():
        runs = recovery_runs[request_id]
        if not runs:
            raise ValueError(f"No recovery run for {request_id}")
        best = max(runs, key=_progress_key)
        cause = _recovery_cause(best)
        cleared = cause not in {
            "planner_schema",
            "planner_feature_contract",
            "semantic_operation_compatibility",
            "compiler_plural_lowering",
            "target_lock",
            "perception_provider",
        }
        records.append(
            {
                "batch": baseline_record["batch"],
                "request_id": request_id,
                "instruction": baseline_record["instruction"],
                "baseline_cause": baseline_record["causal_class"],
                "baseline_stage": baseline_record["failure_stage"],
                "recovery_run_count": len(runs),
                "recovery_attempt_count": sum(run["attempt_count"] for run in runs),
                "best_status": best["status"],
                "best_stage": best["failure_stage"],
                "best_error": best["error"],
                "best_cause": cause,
                "original_contract_gate_cleared": cleared,
                "candidate_produced": best.get("execution_valid") is True,
                "candidate_step": best.get("candidate_step"),
                "candidate_volume_delta_mm3": best.get("volume_delta_mm3"),
                "plan_operations": best.get("plan_operations", []),
                "best_trace_dir": best["trace_dir"],
                "runs": [
                    {
                        "status": run["status"],
                        "stage": run["failure_stage"],
                        "error": run["error"],
                        "attempt_count": run["attempt_count"],
                        "trace_dir": run["trace_dir"],
                    }
                    for run in runs
                ],
            }
        )
    if SWITCH_REPLAY.is_file():
        switch = _read(SWITCH_REPLAY)
        record = next(
            item for item in records if item["request_id"] == switch["request_id"]
        )
        if (
            switch.get("canonical_margin_policy") == "none"
            and switch.get("failure_stage") == "execution"
        ):
            record.update(
                {
                    "best_status": switch["status"],
                    "best_stage": switch["failure_stage"],
                    "best_error": switch["error"],
                    "best_cause": "host_view_alignment",
                    "original_contract_gate_cleared": True,
                    "supplemental_replay": str(SWITCH_REPLAY),
                }
            )
    cause_counts = Counter(record["best_cause"] for record in records)
    payload: dict[str, Any] = {
        "experiment": args.experiment_name,
        "phase": "source_only_recovery_before_candidate_scoring",
        "ground_truth_opened": False,
        "human_reference_opened": False,
        "baseline_sha256": file_sha256(baseline_path),
        "recovery_summary_sha256": summary_hashes,
        "supplemental_replay_sha256": (
            file_sha256(SWITCH_REPLAY) if SWITCH_REPLAY.is_file() else None
        ),
        "request_count": len(records),
        "original_contract_gate_cleared_count": sum(
            record["original_contract_gate_cleared"] for record in records
        ),
        "candidate_count": sum(record["candidate_produced"] for record in records),
        "best_cause_counts": dict(sorted(cause_counts.items())),
        "records": sorted(
            records, key=lambda item: (item["batch"], item["request_id"])
        ),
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
                "requests": payload["request_count"],
                "contract_gate_cleared": payload[
                    "original_contract_gate_cleared_count"
                ],
                "candidates": payload["candidate_count"],
                "causes": payload["best_cause_counts"],
                "output": str(output),
            },
            indent=2,
        )
    )


def _progress_key(record: dict[str, Any]) -> tuple[int, int, int, str]:
    candidate = 1 if record.get("execution_valid") is True else 0
    stage = 9 if candidate else STAGE_RANK.get(str(record.get("failure_stage")), -1)
    return (
        candidate,
        stage,
        int(record["attempt_count"]),
        str(record["recovery_summary"]),
    )


def _recovery_cause(record: dict[str, Any]) -> str:
    if record.get("execution_valid") is True:
        return "candidate_produced_uncertified"
    stage = str(record.get("failure_stage") or "")
    error = str(record.get("error") or "").casefold()
    trace = Path(str(record["trace_dir"]))
    issue_text = " ".join(
        path.read_text(encoding="utf-8").casefold()
        for path in trace.glob("attempt_*_result.json")
    )
    all_text = error + " " + issue_text
    if stage == "perception":
        return "perception_provider"
    if stage == "execution":
        if "not outward-facing" in error:
            return "host_view_alignment"
        if "no hard-valid ambiguity branch" in error:
            return "variant_geometry"
        if "invalid replace_profile parameters" in error:
            return "typed_hand_parameter_contract"
        return "typed_hand_execution"
    if "operation 'mirror' is incompatible" in all_text:
        return "semantic_operation_compatibility"
    if "requires one target, selector resolved 2" in all_text:
        return "compiler_plural_lowering"
    if stage == "planner":
        return "planner_schema"
    if "featurecontract" in all_text or "feature contract" in all_text:
        return "planner_feature_contract"
    if stage == "preflight":
        return "target_lock"
    if stage == "obligation":
        return "semantic_target_coverage"
    return "unclassified_recovery_stop"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
