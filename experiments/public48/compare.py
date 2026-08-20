#!/usr/bin/env python3
"""Compare Public-48 reference conditions with one or more scored runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

REFERENCE_PRIORITY = {
    "no_edit_source": 0,
    "gpt-5.2_cadquery-script": 1,
    "gemini-3-pro_cadquery-script": 2,
    "claude-sonnet-4.5_cadquery-script": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scores", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--per-request", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_path = args.reference.resolve()
    reference = _read_object(reference_path)
    scores = [_read_object(path.resolve()) for path in args.scores]
    markdown = build_comparison(reference, scores, per_request=args.per_request)
    output = (
        args.out.resolve()
        if args.out is not None
        else reference_path.parent / "comparison.md"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


def build_comparison(
    reference: dict[str, Any],
    scores: list[dict[str, Any]],
    *,
    per_request: bool = False,
) -> str:
    conditions = _condition_summaries(reference, scores)
    lines = [
        "| Condition | Diff F1 | Volume F1 | Chamfer | produced/48 |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in conditions:
        means = condition["means"]
        lines.append(
            "| "
            + " | ".join(
                (
                    _markdown(str(condition["condition"])),
                    _format_metric(means.get("diff_f1")),
                    _format_metric(means.get("vol_f1")),
                    _format_metric(means.get("chamfer")),
                    f"{int(condition['n_produced'])}/48",
                )
            )
            + " |"
        )
    if per_request:
        lines.extend(("", "## Per-request Diff F1", ""))
        lines.extend(_per_request_table(reference, scores, conditions))
    return "\n".join(lines)


def _condition_summaries(
    reference: dict[str, Any], scores: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    means = reference.get("means")
    if not isinstance(means, dict):
        raise TypeError("Reference JSON is missing its means object")
    raw_order = reference.get("condition_order")
    order = [str(value) for value in raw_order] if isinstance(raw_order, list) else []
    reference_names = sorted(
        (str(name) for name in means),
        key=lambda name: (REFERENCE_PRIORITY.get(name, 100), order.index(name)),
    )
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in reference_names:
        value = means[name]
        if not isinstance(value, dict):
            raise TypeError(f"Reference means for {name} must be an object")
        output.append(
            {
                "condition": name,
                "means": value,
                "n_produced": int(value.get("n_produced", 0)),
                "reference": True,
            }
        )
        seen.add(name)
    for score in scores:
        name = str(score.get("condition") or "unknown")
        if name in seen:
            raise ValueError(f"Duplicate condition in comparison: {name}")
        value = score.get("means")
        if not isinstance(value, dict):
            raise TypeError(f"Scores for {name} are missing their means object")
        output.append(
            {
                "condition": name,
                "means": value,
                "n_produced": int(score.get("n_produced", 0)),
                "reference": False,
            }
        )
        seen.add(name)
    return output


def _per_request_table(
    reference: dict[str, Any],
    scores: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
) -> list[str]:
    reference_rows = reference.get("rows")
    if not isinstance(reference_rows, list):
        raise TypeError("Reference JSON is missing per-request rows")
    all_rows = [row for row in reference_rows if isinstance(row, dict)]
    for score in scores:
        rows = score.get("rows")
        if not isinstance(rows, list):
            raise TypeError(f"Scores for {score.get('condition')} are missing rows")
        condition = str(score.get("condition") or "unknown")
        for raw in rows:
            if isinstance(raw, dict):
                all_rows.append({**raw, "condition": condition})

    condition_names = [str(value["condition"]) for value in conditions]
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    request_metadata: dict[str, tuple[int, str]] = {}
    for row in all_rows:
        request_id = row.get("request_id")
        condition = row.get("condition")
        if not isinstance(request_id, str) or not isinstance(condition, str):
            continue
        by_key[(request_id, condition)] = row
        request_metadata.setdefault(
            request_id,
            (int(row.get("index", 0)), str(row.get("title") or request_id)),
        )
    if len(request_metadata) != 48:
        raise ValueError(
            f"Per-request comparison requires 48 requests, got {len(request_metadata)}"
        )

    header = ["#", "Request", "Winner", *condition_names]
    lines = [
        "| " + " | ".join(_markdown(value) for value in header) + " |",
        "|---:|---|---|" + "---:|" * len(condition_names),
    ]
    for request_id, (index, title) in sorted(
        request_metadata.items(), key=lambda item: item[1][0]
    ):
        candidates = [
            (condition, by_key.get((request_id, condition), {}))
            for condition in condition_names
        ]
        winner = max(candidates, key=lambda item: _winner_key(item[1]))[0]
        values = [
            str(index),
            title,
            winner,
            *(
                _format_metric(by_key.get((request_id, condition), {}).get("diff_f1"))
                for condition in condition_names
            ),
        ]
        lines.append("| " + " | ".join(_markdown(value) for value in values) + " |")
    return lines


def _winner_key(row: dict[str, Any]) -> tuple[float, float, float]:
    return (
        _zero(row.get("diff_f1")),
        _zero(row.get("vol_f1")),
        _zero(row.get("chamfer")),
    )


def _format_metric(value: Any) -> str:
    return f"{_zero(value):.4f}"


def _zero(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _markdown(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


if __name__ == "__main__":
    main()
