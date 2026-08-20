#!/usr/bin/env python3
"""Replay original tracked planner responses through the current typed harness."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.harnesses.neuralcad import EditTask, Harness, PlannerMetadata
from src.harnesses.neuralcad.models import CheckIssue, EditContract, SceneSnapshot
from src.harnesses.neuralcad.plan_normalization import normalize_contract
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("manifest.json")
DEFAULT_OUTPUT = Path(__file__).with_name("artifacts") / "contract_v1"
CONTRACT_FIXTURE_DIR = Path(__file__).with_name("fixtures") / "contract_v1"
RAW_PATTERN = re.compile(r"attempt_(\d{2})_raw\.json$")
LEVER_ENTRY = "compact_variants/live_terra_v1/lever-extension/attempt_01"
REQUIRED_RECOVERIES = {
    LEVER_ENTRY: {"status": "failed", "failure_stage": "schema"},
}

# Phase-3 pre-normalizer measurements supplied with the experiment protocol.
MEASURED_BASELINES: dict[str, dict[str, Any]] = {
    "experiments/openai_loop/artifacts/terra_terra_v3/runs/central-part-covers/attempt_01_raw.json": {
        "status": "executed",
        "diff_f1": 0.998739,
    },
    "experiments/openai_loop/artifacts/terra_terra_v3/runs/platform-hole-pattern/attempt_01_raw.json": {
        "status": "executed",
        "diff_f1": 0.160654,
    },
    "experiments/openai_loop/artifacts/terra_terra_v3/runs/spanner-slot-depth/attempt_01_raw.json": {
        "status": "executed",
        "diff_f1": 0.982036,
    },
    "experiments/compact_variants/artifacts/live_terra_v1/runs/button-pair/attempt_02_raw.json": {
        "status": "executed",
        "diff_f1": 0.037975,
    },
    "experiments/compact_variants/artifacts/live_terra_v1/runs/lever-extension/attempt_01_raw.json": {
        "status": "failed",
        "failure_stage": "schema",
        "diff_f1": None,
    },
}


@dataclass(frozen=True)
class FrozenPlan:
    """One original response and its immutable historical evidence."""

    entry_id: str
    raw_path: str
    task_path: str
    raw_sha256: str
    task_sha256: str
    attempt: int
    historical_terminal_status: str
    historical_failure_stage: str | None
    expected_terminal_status: str
    must_reach_executed: bool
    published_diff_f1: float | None
    measured_baseline_status: str | None
    measured_baseline_failure_stage: str | None
    measured_baseline_diff_f1: float | None


class ReplayPlanner:
    """Serve one immutable stored response without any provider connection."""

    name = "frozen-plan-regression-replay"
    metadata = PlannerMetadata(model="stored-planner-response")

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = copy.deepcopy(payload)

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> dict[str, Any]:
        del task, snapshot, feedback
        return copy.deepcopy(self._payload)


def discover_contract_fixtures(
    fixture_dir: Path = CONTRACT_FIXTURE_DIR,
) -> tuple[dict[str, Any], ...]:
    """Load the five immutable public-48 contract failures without model calls."""

    fixtures: list[dict[str, Any]] = []
    for path in sorted(fixture_dir.glob("*.json")):
        fixture = _read_json(path)
        fixture_id = fixture.get("fixture_id")
        contract = fixture.get("contract")
        recorded_hash = fixture.get("contract_sha256")
        if not isinstance(fixture_id, str) or not isinstance(contract, dict):
            raise TypeError(f"Invalid contract fixture: {path}")
        if recorded_hash != _contract_sha256(contract):
            raise ValueError(f"Contract fixture hash mismatch: {path}")
        fixture["fixture_path"] = _trace_reference(path)
        fixtures.append(fixture)
    identifiers = [str(fixture["fixture_id"]) for fixture in fixtures]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Contract fixture discovery produced duplicate identifiers")
    return tuple(fixtures)


def discover_frozen_plans(repo_root: Path = REPO_ROOT) -> tuple[FrozenPlan, ...]:
    """Discover tracked original model responses with sibling task evidence."""

    tracked = _tracked_paths(repo_root)
    raw_paths = sorted(
        path
        for path in tracked
        if path.startswith("experiments/")
        and "/artifacts/" in path
        and RAW_PATTERN.search(path)
    )
    discovered: list[FrozenPlan] = []
    for raw_path in raw_paths:
        raw_rel = Path(raw_path)
        task_rel = raw_rel.with_name("task.json")
        if task_rel.as_posix() not in tracked:
            continue
        attempt_match = RAW_PATTERN.search(raw_path)
        assert attempt_match is not None
        attempt = int(attempt_match.group(1))
        historical_status, historical_stage = _historical_terminal(
            repo_root / raw_rel,
            attempt,
        )
        baseline = MEASURED_BASELINES.get(raw_path, {})
        measured_status = baseline.get("status")
        must_reach_executed = (
            historical_status == "executed" or measured_status == "executed"
        )
        discovered.append(
            FrozenPlan(
                entry_id=_entry_id(raw_rel, attempt),
                raw_path=raw_path,
                task_path=task_rel.as_posix(),
                raw_sha256=file_sha256(repo_root / raw_rel),
                task_sha256=file_sha256(repo_root / task_rel),
                attempt=attempt,
                historical_terminal_status=historical_status,
                historical_failure_stage=historical_stage,
                expected_terminal_status=(
                    "executed" if must_reach_executed else historical_status
                ),
                must_reach_executed=must_reach_executed,
                published_diff_f1=_published_diff_f1(repo_root / raw_rel),
                measured_baseline_status=measured_status,
                measured_baseline_failure_stage=baseline.get("failure_stage"),
                measured_baseline_diff_f1=baseline.get("diff_f1"),
            )
        )
    identifiers = [entry.entry_id for entry in discovered]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Frozen-plan discovery produced duplicate entry identifiers")
    return tuple(discovered)


def _tracked_paths(repo_root: Path) -> frozenset[str]:
    completed = subprocess.run(
        ["git", "ls-files", "experiments"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return frozenset(completed.stdout.splitlines())


def _historical_terminal(raw_path: Path, attempt: int) -> tuple[str, str | None]:
    run_dir = raw_path.parent
    attempt_result_path = run_dir / f"attempt_{attempt:02d}_result.json"
    attempt_result = (
        _read_json(attempt_result_path) if attempt_result_path.is_file() else {}
    )
    stage = attempt_result.get("terminal_stage")
    if isinstance(stage, str) and stage != "success":
        return "failed", stage

    attempts = [
        int(match.group(1))
        for candidate in run_dir.glob("attempt_*_raw.json")
        if (match := RAW_PATTERN.search(candidate.name)) is not None
    ]
    result_path = run_dir / "result.json"
    if attempt == max(attempts, default=attempt) and result_path.is_file():
        result = _read_json(result_path)
        status = result.get("status")
        if isinstance(status, str):
            failure_stage = result.get("failure_stage")
            return status, failure_stage if isinstance(failure_stage, str) else None

    execution_failure = run_dir / f"execution_attempt_{attempt:02d}" / "failure.json"
    if execution_failure.is_file():
        return "failed", "execution"

    review_path = run_dir / f"review_attempt_{attempt:02d}" / "review.json"
    if review_path.is_file():
        review = _read_json(review_path)
        if review.get("decision") != "accept":
            return "failed", "verification"

    execution_paths = (
        run_dir / f"execution_attempt_{attempt:02d}" / "execution.json",
        run_dir / "execution.json",
    )
    for execution_path in execution_paths:
        if not execution_path.is_file():
            continue
        execution = _read_json(execution_path)
        return ("executed" if execution.get("complete") is True else "partial"), None

    if stage == "success":
        return "plan_ready", None
    return "failed", "unknown"


def _published_diff_f1(raw_path: Path) -> float | None:
    label = raw_path.parent.name
    for ancestor in raw_path.parents:
        score_path = ancestor / "posthoc" / "scores.json"
        if score_path.is_file():
            score = _task_diff_f1(_read_json(score_path), label)
            if score is not None:
                return score
        if ancestor.name == "artifacts":
            break
    return None


def _task_diff_f1(payload: dict[str, Any], label: str) -> float | None:
    tasks = payload.get("tasks")
    if not isinstance(tasks, list):
        return None
    task = next(
        (
            item
            for item in tasks
            if isinstance(item, dict) and item.get("label") == label
        ),
        None,
    )
    if task is None:
        return None
    variants = task.get("candidate_variants")
    if isinstance(variants, list):
        selected = next(
            (
                item
                for item in variants
                if isinstance(item, dict)
                and item.get("selected_by_source_router") is True
            ),
            None,
        )
        if isinstance(selected, dict):
            return _direct_diff_f1(selected.get("scores"))
    scores = task.get("scores")
    direct = _direct_diff_f1(scores)
    if direct is not None:
        return direct
    if isinstance(scores, dict):
        for name, score in scores.items():
            if any(token in name for token in ("no_edit", "start", "rejected")):
                continue
            direct = _direct_diff_f1(score)
            if direct is not None:
                return direct
    return None


def _direct_diff_f1(value: Any) -> float | None:
    if not isinstance(value, dict):
        return None
    score = value.get("diff_f1")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    return float(score)


def _entry_id(raw_path: Path, attempt: int) -> str:
    parts = raw_path.parts
    experiment = parts[1]
    artifact_index = parts.index("artifacts")
    artifact = parts[artifact_index + 1]
    relative_parent = raw_path.parent.relative_to(Path(*parts[: artifact_index + 2]))
    relative_parts = relative_parent.parts
    if relative_parts[:1] == ("runs",):
        relative_parts = relative_parts[1:]
    suffix = "/".join(relative_parts)
    return f"{experiment}/{artifact}/{suffix}/attempt_{attempt:02d}"


def manifest_payload(entries: tuple[FrozenPlan, ...]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "deterministic-plan-normalization-frozen-regression",
        "discovery_policy": (
            "every tracked experiments/*/artifacts/**/attempt_NN_raw.json with a "
            "tracked sibling task.json"
        ),
        "entry_count": len(entries),
        "entries": [asdict(entry) for entry in entries],
    }


def apply_measured_baseline(
    entries: tuple[FrozenPlan, ...],
    replay: dict[str, Any],
) -> tuple[FrozenPlan, ...]:
    """Bind pre-normalizer replay outcomes while preserving required recoveries."""

    raw_rows = replay.get("rows")
    if not isinstance(raw_rows, list):
        raise TypeError("Baseline replay rows must be a list")
    rows = {
        row["entry_id"]: row
        for row in raw_rows
        if isinstance(row, dict) and isinstance(row.get("entry_id"), str)
    }
    if set(rows) != {entry.entry_id for entry in entries}:
        raise ValueError(
            "Baseline replay rows do not match discovered manifest entries"
        )
    updated: list[FrozenPlan] = []
    for entry in entries:
        row = rows[entry.entry_id]
        recovery = REQUIRED_RECOVERIES.get(entry.entry_id)
        rules = row.get("normalization_rules")
        if rules and recovery is None:
            raise ValueError(
                "A normalized row cannot define the pre-normalizer baseline: "
                + entry.entry_id
            )
        status = row.get("status")
        if not isinstance(status, str):
            raise TypeError(f"Baseline row lacks status: {entry.entry_id}")
        failure_stage = row.get("failure_stage")
        if failure_stage is not None and not isinstance(failure_stage, str):
            raise TypeError(f"Baseline row has invalid failure_stage: {entry.entry_id}")
        if recovery is not None:
            status = str(recovery["status"])
            failure_stage = str(recovery["failure_stage"])
        expected = (
            "executed" if status == "executed" or recovery is not None else status
        )
        updated.append(
            replace(
                entry,
                measured_baseline_status=status,
                measured_baseline_failure_stage=failure_stage,
                expected_terminal_status=expected,
                must_reach_executed=expected == "executed",
            )
        )
    return tuple(updated)


def replay_manifest(
    manifest: dict[str, Any],
    output_dir: Path,
    *,
    only: tuple[str, ...] = (),
    normalize_plans: bool = True,
) -> list[dict[str, Any]]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Replay output must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    raw_entries = manifest.get("entries")
    if not isinstance(raw_entries, list):
        raise TypeError("Manifest entries must be a list")
    selected = [
        entry
        for entry in raw_entries
        if isinstance(entry, dict)
        and (not only or any(token in str(entry.get("entry_id")) for token in only))
    ]
    for index, entry in enumerate(selected, start=1):
        row = _replay_entry(
            entry,
            index,
            output_dir,
            normalize_plans=normalize_plans,
        )
        rows.append(row)
        _write_json(output_dir / "replay_table.json", {"rows": rows})
    rule_counts = Counter(
        rule for row in rows for rule in row.get("normalization_rules", [])
    )
    summary = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model_calls": 0,
        "normalizer_enabled": normalize_plans,
        "entry_count": len(rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "normalization_rule_counts": dict(sorted(rule_counts.items())),
        "rows": rows,
    }
    _write_json(output_dir / "replay_table.json", summary)
    (output_dir / "replay_table.md").write_text(
        _markdown_table(rows) + "\n",
        encoding="utf-8",
    )
    _write_json(output_dir / "summary.json", summary)
    return rows


def replay_contract_fixtures(output_dir: Path) -> list[dict[str, Any]]:
    """Parse each frozen contract before and after pure bookkeeping normalization."""

    rows: list[dict[str, Any]] = []
    for index, fixture in enumerate(discover_contract_fixtures(), start=1):
        fixture_id = str(fixture["fixture_id"])
        contract = fixture["contract"]
        assert isinstance(contract, dict)
        trace_dir = output_dir / "contract_fixtures" / f"{index:03d}-{fixture_id}"
        trace_dir.mkdir(parents=True, exist_ok=True)
        _write_json(trace_dir / "before_contract.json", contract)

        before_error: str | None = None
        try:
            EditContract.model_validate(contract)
        except ValidationError as exc:
            before_error = str(exc)

        normalized = normalize_contract(contract)
        _write_json(
            trace_dir / "normalization.json",
            normalized.model_dump(mode="json"),
        )
        _write_json(trace_dir / "after_contract.json", normalized.contract)

        after_error: str | None = None
        parsed_contract: EditContract | None = None
        try:
            parsed_contract = EditContract.model_validate(normalized.contract)
        except ValidationError as exc:
            after_error = str(exc)
        if parsed_contract is not None:
            _write_json(
                trace_dir / "parsed_contract.json",
                parsed_contract.model_dump(mode="json"),
            )

        rows.append(
            {
                "index": index,
                "fixture_id": fixture_id,
                "fixture_path": fixture["fixture_path"],
                "capture_path": fixture.get("capture_path"),
                "capture_sha256": fixture.get("capture_sha256"),
                "contract_sha256": fixture.get("contract_sha256"),
                "expected_before_error": fixture.get("expected_before_error"),
                "expected_route": fixture.get("expected_route"),
                "expected_rules": fixture.get("expected_rules"),
                "rejected_before": before_error is not None,
                "before_error": before_error,
                "parsed_after": after_error is None,
                "after_error": after_error,
                "normalized_route": normalized.contract.get("route"),
                "normalization_rules": [
                    item.rule for item in normalized.normalizations
                ],
                "trace_dir": _trace_reference(trace_dir),
            }
        )
    return rows


def _replay_entry(
    entry: dict[str, Any],
    index: int,
    output_dir: Path,
    *,
    normalize_plans: bool,
) -> dict[str, Any]:
    raw_path = REPO_ROOT / str(entry["raw_path"])
    task_path = REPO_ROOT / str(entry["task_path"])
    raw = _read_json(raw_path)
    task_payload = _read_json(task_path)
    source_path = _resolve_recorded_path(
        task_payload.get("step_path"), task_path.parent
    )
    task_payload["step_path"] = str(source_path)
    task_payload["source_views"] = {}
    metadata = task_payload.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    metadata = copy.deepcopy(metadata)
    metadata.update(
        {
            "frozen_plan_regression": True,
            "render_target_audit": False,
        }
    )
    task_payload["metadata"] = metadata
    task = EditTask.model_validate(task_payload)
    trace_dir = output_dir / f"{index:03d}-{_slug(str(entry['entry_id']))}"
    result = Harness(
        planner=ReplayPlanner(raw),
        max_attempts=1,
        execute=True,
        normalize_plans=normalize_plans,
    ).run(task, trace_dir)
    rules = [item.rule for item in result.plan_normalizations]
    return {
        "index": index,
        "entry_id": entry["entry_id"],
        "case": raw_path.parent.name,
        "attempt": entry["attempt"],
        "historical_terminal_status": entry["historical_terminal_status"],
        "expected_terminal_status": entry["expected_terminal_status"],
        "must_reach_executed": entry["must_reach_executed"],
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "published_diff_f1": entry.get("published_diff_f1"),
        "measured_baseline_status": entry.get("measured_baseline_status"),
        "measured_baseline_failure_stage": entry.get("measured_baseline_failure_stage"),
        "measured_baseline_diff_f1": entry.get("measured_baseline_diff_f1"),
        "normalization_rules": rules,
        "normalization_count": len(rules),
        "trace_dir": _trace_reference(trace_dir),
    }


def _resolve_recorded_path(raw: Any, sibling_dir: Path) -> Path:
    if not isinstance(raw, str):
        return sibling_dir / "missing-source.step"
    path = Path(raw)
    if path.is_file():
        return path.resolve()
    if not path.is_absolute():
        candidates = (REPO_ROOT / path, sibling_dir / path)
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
    for anchor in ("data", "experiments"):
        positions = [index for index, part in enumerate(path.parts) if part == anchor]
        for position in reversed(positions):
            candidate = REPO_ROOT.joinpath(*path.parts[position:])
            if candidate.is_file():
                return candidate.resolve()
    return path


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _trace_reference(trace_dir: Path) -> str:
    resolved = trace_dir.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| # | Frozen response | Historical | Replay | Diff F1 | Normalizations |",
        "|---:|---|---|---|---:|---|",
    ]
    for row in rows:
        replay_status = str(row["status"])
        if row.get("failure_stage"):
            replay_status += "@" + str(row["failure_stage"])
        diff = row.get("measured_baseline_diff_f1")
        if diff is None:
            diff = row.get("published_diff_f1")
        diff_text = "-" if diff is None else f"{float(diff):.6f}"
        rules = Counter(row.get("normalization_rules", []))
        rules_text = (
            ", ".join(f"{rule} x{count}" for rule, count in sorted(rules.items()))
            or "-"
        )
        lines.append(
            f"| {row['index']} | `{row['entry_id']}` | "
            f"{row['historical_terminal_status']} | {replay_status} | "
            f"{diff_text} | {rules_text} |"
        )
    return "\n".join(lines)


def _contract_fixture_markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| # | Frozen contract | Before | After | Route | Normalizations |",
        "|---:|---|---|---|---|---|",
    ]
    for row in rows:
        before = "rejected" if row["rejected_before"] else "parsed"
        after = "parsed" if row["parsed_after"] else "rejected"
        rules = Counter(row.get("normalization_rules", []))
        rules_text = (
            ", ".join(f"{rule} x{count}" for rule, count in sorted(rules.items()))
            or "-"
        )
        lines.append(
            f"| {row['index']} | `{row['fixture_id']}` | {before} | {after} | "
            f"{row['normalized_route']} | {rules_text} |"
        )
    return "\n".join(lines)


def _contract_sha256(contract: dict[str, Any]) -> str:
    encoded = json.dumps(
        contract,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--refresh-manifest", action="store_true")
    parser.add_argument("--baseline-table", type=Path)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--disable-normalizer", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.refresh_manifest:
        entries = discover_frozen_plans()
        if args.baseline_table is not None:
            entries = apply_measured_baseline(
                entries,
                _read_json(args.baseline_table),
            )
        _write_json(args.manifest, manifest_payload(entries))
    if args.manifest_only:
        return
    manifest = _read_json(args.manifest)
    rows = replay_manifest(
        manifest,
        args.out,
        only=tuple(args.only),
        normalize_plans=not args.disable_normalizer,
    )
    contract_fixture_rows = replay_contract_fixtures(args.out)
    summary = _read_json(args.out / "replay_table.json")
    summary["contract_fixture_rows"] = contract_fixture_rows
    summary["contract_fixture_count"] = len(contract_fixture_rows)
    summary["contract_fixture_parsed_count"] = sum(
        row["parsed_after"] for row in contract_fixture_rows
    )
    _write_json(args.out / "replay_table.json", summary)
    _write_json(args.out / "summary.json", summary)
    (args.out / "replay_table.md").write_text(
        _markdown_table(rows)
        + "\n\n## Contract-normalization fixtures\n\n"
        + _contract_fixture_markdown_table(contract_fixture_rows)
        + "\n",
        encoding="utf-8",
    )
    print(_markdown_table(rows))
    print("\nContract-normalization fixtures:")
    print(_contract_fixture_markdown_table(contract_fixture_rows))
    rules = Counter(rule for row in rows for rule in row["normalization_rules"])
    print("\nNormalization rules:")
    if rules:
        for rule, count in sorted(rules.items()):
            print(f"- {rule}: {count}")
    else:
        print("- none: 0")


if __name__ == "__main__":
    main()
