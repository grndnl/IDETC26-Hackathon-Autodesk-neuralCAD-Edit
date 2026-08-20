"""Score the frozen complete candidate against the correct human edit post-hoc."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.finish_obligation_pipeline.run_experiment import (
    REBUILD_REQUEST,
    REPOSITORY,
    REQUEST_ID,
    _portable,
    _render,
    _shape_facts,
    _write_json,
)
from experiments.typed_execution.score_posthoc import export_step_to_stl, metric_scores
from src.harnesses.neuralcad.trace import file_sha256

ARTIFACTS = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "milestone12d_finish_obligation_pipeline_v6"
)
POSTHOC = ARTIFACTS / "posthoc"
HUMAN_REFERENCE = (
    REPOSITORY / "data/edit_192_external/breps/F332D3FXML85WLR2_1770211006.30196.step"
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPOSITORY / candidate


def main() -> None:
    summary = _load(ARTIFACTS / "summary.json")
    frozen = summary["frozen_candidate"]
    final = _resolve(frozen["step_path"])
    if file_sha256(final) != frozen["sha256"]:
        raise RuntimeError("Frozen candidate changed before post-hoc reference access")
    if not HUMAN_REFERENCE.is_file():
        raise FileNotFoundError(HUMAN_REFERENCE)

    candidates = {
        "source": _resolve(summary["source_path"]),
        "retired_m12c": _resolve(summary["views"]["retired_m12c"]["step_path"]),
        "sharp": _resolve(summary["views"]["sharp"]["step_path"]),
        "levelled": _resolve(summary["views"]["levelled"]["step_path"]),
        "r20": _resolve(summary["views"]["r20"]["step_path"]),
        "final": final,
    }
    meshes: dict[str, Path] = {}
    mesh_dir = POSTHOC / "meshes"
    for label, step_path in {**candidates, "human_reference": HUMAN_REFERENCE}.items():
        mesh = mesh_dir / f"{label}.stl"
        export_step_to_stl(step_path, mesh)
        meshes[label] = mesh

    scores = {
        label: metric_scores(
            meshes["human_reference"],
            meshes[label],
            meshes["source"],
        )
        for label in candidates
    }
    record = {
        "experiment": "milestone12d_finish_obligation_pipeline_v6_posthoc",
        "request_id": REQUEST_ID,
        "instruction": REBUILD_REQUEST,
        "candidate_frozen_before_reference_access": True,
        "candidate_policy_devised_after_human_reference_diagnosis": True,
        "fair_holdout_evaluation": False,
        "result_role": "mechanism_and_metric_diagnostic_not_holdout_estimate",
        "metric_direction": "higher_is_better",
        "correct_human_reference_path": _portable(HUMAN_REFERENCE),
        "correct_human_reference_sha256": file_sha256(HUMAN_REFERENCE),
        "human_reference_mapping": {
            "requestor_user_id": "F332D3FXML85WLR2",
            "requestor_edit_record_id": "F332D3FXML85WLR2_1770210572.46644",
            "edit_start_timestamp": 1770210572.467367,
            "brep_end_timestamp": 1770211006.30196,
            "edit_latency_seconds": 433.834593,
            "brep_end_file": HUMAN_REFERENCE.name,
            "mapping_source": (
                "Mongita edits record cross-checked against existing_edits.csv row 82"
            ),
        },
        "candidate_paths": {
            label: _portable(path) for label, path in candidates.items()
        },
        "scores": scores,
        "human_reference_facts": _shape_facts(HUMAN_REFERENCE),
        "human_reference_views": _render(
            "human-reference-posthoc",
            HUMAN_REFERENCE,
            POSTHOC / "views/human-reference",
        ),
    }
    _write_json(POSTHOC / "scores.json", record)
    print(json.dumps(record, indent=2, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
