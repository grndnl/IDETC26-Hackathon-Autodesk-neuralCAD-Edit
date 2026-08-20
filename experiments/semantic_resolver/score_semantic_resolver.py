#!/usr/bin/env python3
"""Score frozen resolver output against the post-hoc target oracle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = Path("experiments/semantic_resolver/artifacts/run_v1")
ORACLE_PATH = Path("experiments/semantic_resolver/oracle.json")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    output_path = RUN_DIR / "score.json"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite score evidence: {output_path}")

    manifest = json.loads((RUN_DIR / "manifest.json").read_text(encoding="utf-8"))
    oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    oracle_by_label = {task["label"]: task for task in oracle["tasks"]}
    rows = []
    all_relevant: set[str] = set()
    all_selected: set[str] = set()
    for task in manifest["tasks"]:
        resolution = json.loads(
            Path(task["resolution_path"]).read_text(encoding="utf-8")
        )
        selected = [candidate["handle"] for candidate in resolution["candidates"]]
        relevant = oracle_by_label[task["label"]]["relevant_handles"]
        failures = oracle_by_label[task["label"]]["known_dense_failure_handles"]
        selected_set = set(selected)
        relevant_set = set(relevant)
        ranks = [
            selected.index(handle) + 1 for handle in relevant if handle in selected_set
        ]
        all_relevant.update(relevant_set)
        all_selected.update(selected_set)
        rows.append(
            {
                "label": task["label"],
                "selected_handles": selected,
                "relevant_handles": relevant,
                "relevant_ranks": ranks,
                "target_recall": round(
                    len(relevant_set & selected_set) / len(relevant_set), 6
                ),
                "candidate_precision": round(
                    len(relevant_set & selected_set) / len(selected_set), 6
                ),
                "all_relevant_ranked_before_distractors": (
                    bool(ranks)
                    and max(ranks) == len(relevant)
                    and set(selected[: len(relevant)]) == relevant_set
                ),
                "known_dense_failure_handles_removed": not bool(
                    selected_set & set(failures)
                ),
                "dense_candidate_count": task["dense_candidate_count"],
                "sparse_candidate_count": task["sparse_candidate_count"],
                "candidate_reduction_fraction": round(
                    1 - task["sparse_candidate_count"] / task["dense_candidate_count"],
                    6,
                ),
            }
        )

    write_json(
        output_path,
        {
            "scope": "post-hoc candidate retrieval; not CAD benchmark performance",
            "oracle_path": str(ORACLE_PATH),
            "oracle_used_during_resolution": manifest["oracle_read_during_resolution"],
            "human_edit_used_during_resolution": manifest[
                "human_edit_read_during_resolution"
            ],
            "tasks": rows,
            "overall": {
                "relevant_handles_recalled": len(all_relevant & all_selected),
                "relevant_handles_total": len(all_relevant),
                "micro_target_recall": round(
                    len(all_relevant & all_selected) / len(all_relevant), 6
                ),
                "micro_candidate_precision": round(
                    len(all_relevant & all_selected) / len(all_selected), 6
                ),
                "mean_candidate_reduction_fraction": round(
                    sum(row["candidate_reduction_fraction"] for row in rows)
                    / len(rows),
                    6,
                ),
                "tasks_with_relevant_targets_ranked_first": sum(
                    row["all_relevant_ranked_before_distractors"] for row in rows
                ),
                "task_count": len(rows),
            },
        },
    )
    print(output_path)


if __name__ == "__main__":
    main()
