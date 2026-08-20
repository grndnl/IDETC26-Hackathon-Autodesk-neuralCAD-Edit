#!/usr/bin/env python3
"""Fail when a historically executed frozen plan no longer executes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.frozen_plan_regression.replay import (
    DEFAULT_OUTPUT,
    LEVER_ENTRY,
    MANIFEST,
    REPO_ROOT,
    discover_contract_fixtures,
    discover_frozen_plans,
)


def regression_failures(
    manifest: dict[str, Any],
    replay: dict[str, Any],
    *,
    check_discovery: bool = True,
) -> tuple[str, ...]:
    """Return deterministic gate failures without raising on the first row."""

    failures: list[str] = []
    manifest_entries = _object_rows(manifest.get("entries"), "manifest")
    replay_rows = _object_rows(replay.get("rows"), "replay table")
    manifest_by_id = _by_id(manifest_entries, "manifest", failures)
    replay_by_id = _by_id(replay_rows, "replay table", failures)

    missing = sorted(set(manifest_by_id) - set(replay_by_id))
    extra = sorted(set(replay_by_id) - set(manifest_by_id))
    failures.extend(f"Missing replay row: {entry_id}" for entry_id in missing)
    failures.extend(f"Unexpected replay row: {entry_id}" for entry_id in extra)

    for entry_id, entry in manifest_by_id.items():
        row = replay_by_id.get(entry_id)
        if row is None or entry.get("must_reach_executed") is not True:
            continue
        if row.get("status") != "executed":
            terminal = str(row.get("status"))
            if row.get("failure_stage"):
                terminal += "@" + str(row["failure_stage"])
            failures.append(
                f"Historically executed response regressed: {entry_id} -> {terminal}"
            )

    lever = replay_by_id.get(LEVER_ENTRY)
    if lever is None:
        failures.append(f"Lever regression row is missing: {LEVER_ENTRY}")
    else:
        if lever.get("status") != "executed":
            failures.append("Lever extension did not reach executed")
        rules = lever.get("normalization_rules")
        if not isinstance(rules, list) or "route_from_fields" not in rules:
            failures.append(
                "Lever extension lacks recorded route_from_fields normalization"
            )

    if check_discovery:
        discovered = {entry.entry_id: entry for entry in discover_frozen_plans()}
        if set(discovered) != set(manifest_by_id):
            absent = sorted(set(discovered) - set(manifest_by_id))
            stale = sorted(set(manifest_by_id) - set(discovered))
            failures.extend(
                f"Manifest is missing discovered response: {item}" for item in absent
            )
            failures.extend(
                f"Manifest contains stale response: {item}" for item in stale
            )
        for entry_id in sorted(set(discovered) & set(manifest_by_id)):
            recorded = manifest_by_id[entry_id]
            current = discovered[entry_id]
            if recorded.get("raw_sha256") != current.raw_sha256:
                failures.append(f"Frozen raw hash changed: {entry_id}")
            if recorded.get("task_sha256") != current.task_sha256:
                failures.append(f"Frozen task hash changed: {entry_id}")
        failures.extend(_contract_fixture_failures(replay))
    return tuple(failures)


def _contract_fixture_failures(replay: dict[str, Any]) -> tuple[str, ...]:
    fixtures = {
        fixture["fixture_id"]: fixture for fixture in discover_contract_fixtures()
    }
    rows = replay.get("contract_fixture_rows")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return ("Contract-normalization fixture replay rows are missing",)
    by_id = {row.get("fixture_id"): row for row in rows}
    failures: list[str] = []
    missing = sorted(set(fixtures) - set(by_id))
    extra = sorted(set(by_id) - set(fixtures))
    failures.extend(
        f"Missing contract-normalization fixture row: {fixture_id}"
        for fixture_id in missing
    )
    failures.extend(
        f"Unexpected contract-normalization fixture row: {fixture_id}"
        for fixture_id in extra
    )
    for fixture_id, fixture in fixtures.items():
        row = by_id.get(fixture_id)
        if row is None:
            continue
        if row.get("rejected_before") is not True:
            failures.append(f"{fixture_id} was not rejected before normalization")
        before_error = row.get("before_error")
        expected_error = fixture.get("expected_before_error")
        if not isinstance(before_error, str) or expected_error not in before_error:
            failures.append(f"{fixture_id} lacks its recorded pre-normalization error")
        if row.get("parsed_after") is not True:
            failures.append(f"{fixture_id} did not parse after normalization")
        if row.get("normalized_route") != fixture.get("expected_route"):
            failures.append(f"{fixture_id} normalized to the wrong route")
        if row.get("normalization_rules") != fixture.get("expected_rules"):
            failures.append(f"{fixture_id} recorded unexpected normalization rules")
    return tuple(failures)


def _object_rows(value: Any, label: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise TypeError(f"{label} rows must be a list of objects")
    return value


def _by_id(
    rows: list[dict[str, Any]],
    label: str,
    failures: list[str],
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry_id = row.get("entry_id")
        if not isinstance(entry_id, str):
            failures.append(f"{label} row lacks a string entry_id")
            continue
        if entry_id in indexed:
            failures.append(f"Duplicate {label} entry_id: {entry_id}")
        indexed[entry_id] = row
    return indexed


def _trace_failures(replay: dict[str, Any], output_dir: Path) -> tuple[str, ...]:
    failures: list[str] = []
    if replay.get("model_calls") != 0:
        failures.append("Replay summary does not report zero model calls")
    model_calls = sorted(output_dir.rglob("*_model_call_*.json"))
    if model_calls:
        failures.append(f"Replay wrote {len(model_calls)} model-call artifact(s)")
    rows = _object_rows(replay.get("rows"), "replay table")
    lever = next((row for row in rows if row.get("entry_id") == LEVER_ENTRY), None)
    if lever is not None:
        trace = lever.get("trace_dir")
        if isinstance(trace, str):
            normalization_path = REPO_ROOT / trace / "attempt_01_normalization.json"
            if not normalization_path.is_file():
                failures.append("Lever normalization trace artifact is missing")
            else:
                payload = _read_json(normalization_path)
                records = payload.get("normalizations")
                if not isinstance(records, list) or not any(
                    isinstance(item, dict) and item.get("rule") == "route_from_fields"
                    for item in records
                ):
                    failures.append(
                        "Lever normalization trace lacks route_from_fields evidence"
                    )
    return tuple(failures)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--replay-table",
        type=Path,
        default=DEFAULT_OUTPUT / "replay_table.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = _read_json(args.manifest)
    replay = _read_json(args.replay_table)
    failures = [
        *regression_failures(manifest, replay),
        *_trace_failures(replay, args.replay_table.parent),
    ]
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(1)
    executed = sum(
        entry.get("must_reach_executed") is True for entry in manifest["entries"]
    )
    print(
        f"PASS: {len(manifest['entries'])} frozen responses replayed; "
        f"{executed} expected-executed baseline responses remain executed; "
        "lever and contract route normalizations are traced; model calls=0."
    )


if __name__ == "__main__":
    main()
