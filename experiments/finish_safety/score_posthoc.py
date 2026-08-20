"""Score the frozen rounding diagnostic against the human reference post-hoc."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq

from experiments.camera_ablation.posthoc_verify_targets import gt_step_paths
from experiments.typed_execution.score_posthoc import export_step_to_stl, metric_scores
from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)

REPOSITORY = Path(__file__).resolve().parents[2]
ARTIFACTS = (
    Path(__file__).resolve().parent / "artifacts" / "milestone12c_finish_transition_v1"
)
POSTHOC = ARTIFACTS / "posthoc"
LEGACY_CANDIDATE = (
    REPOSITORY
    / "experiments/operation_breadth/artifacts/milestone11a_offline_replay_v1"
    / "obligation_execute/runs/whistle-rounding/candidate.step"
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPOSITORY / candidate


def _portable(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPOSITORY))
    except ValueError:
        return str(resolved)


def _shape_facts(path: Path) -> dict[str, Any]:
    shape = cq.importers.importStep(str(path)).val()
    if not isinstance(shape, cq.Shape):
        raise TypeError(f"Expected shape from {path}")
    return {
        "valid": shape.isValid(),
        "solids": len(shape.Solids()),
        "faces": len(shape.Faces()),
        "edges": len(shape.Edges()),
        "volume_mm3": round(float(shape.Volume()), 6),
    }


def _render_reference(
    request_id: str,
    instruction: str,
    step_path: Path,
) -> list[str]:
    packet = build_grounded_view_packet(
        EditTask(
            request_id=f"{request_id}:human-reference-posthoc",
            instruction=instruction,
            step_path=step_path,
        ),
        canonical_camera_set(),
        POSTHOC / "human_reference_views",
        marker_mode="none",
        width=1100,
        height=1100,
    )
    _write(
        POSTHOC / "human_reference_views/packet.json",
        packet.model_dump(mode="json"),
    )
    return [_portable(Path(view.plain_path)) for view in packet.views]


def main() -> None:
    if POSTHOC.exists():
        raise FileExistsError(f"Refusing to overwrite post-hoc evidence: {POSTHOC}")
    summary = _load(ARTIFACTS / "summary.json")
    if summary["experiment"] != "milestone12c_finish_transition_v1":
        raise RuntimeError("Unexpected source experiment")
    rounding = next(
        record
        for record in summary["cases"]
        if record["label"] == "whistle-rounding-symmetry-copy"
    )
    source = _resolve(rounding["source_path"])
    candidate = _resolve(rounding["output_step_path"])
    request_id = rounding["request_id"]
    human_reference = gt_step_paths([request_id])[request_id]

    mesh_dir = POSTHOC / "meshes"
    paths = {
        "source": source,
        "legacy_5mm_candidate": LEGACY_CANDIDATE,
        "symmetry_copy_candidate": candidate,
        "human_reference": human_reference,
    }
    meshes = {}
    for label, step_path in paths.items():
        mesh = mesh_dir / f"{label}.stl"
        export_step_to_stl(step_path, mesh)
        meshes[label] = mesh

    no_edit = metric_scores(
        meshes["human_reference"],
        meshes["source"],
        meshes["source"],
    )
    legacy = metric_scores(
        meshes["human_reference"],
        meshes["legacy_5mm_candidate"],
        meshes["source"],
    )
    symmetry = metric_scores(
        meshes["human_reference"],
        meshes["symmetry_copy_candidate"],
        meshes["source"],
    )
    record = {
        "experiment": "milestone12c_finish_transition_v1_posthoc",
        "source_summary": _portable(ARTIFACTS / "summary.json"),
        "request_id": request_id,
        "instruction": rounding["instruction"],
        "candidate_policy_devised_after_reference_diagnosis": True,
        "fair_holdout_evaluation": False,
        "result_role": "mechanism_diagnostic_not_unbiased_benchmark_result",
        "metric_direction": "higher_is_better",
        "paths": {label: _portable(path) for label, path in paths.items()},
        "shape_facts": {label: _shape_facts(path) for label, path in paths.items()},
        "scores": {
            "no_edit": no_edit,
            "legacy_5mm_candidate": legacy,
            "symmetry_copy_candidate": symmetry,
        },
        "human_reference_views": _render_reference(
            request_id,
            rounding["instruction"],
            human_reference,
        ),
    }
    _write(POSTHOC / "scores.json", record)
    print(json.dumps(record, indent=2, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
