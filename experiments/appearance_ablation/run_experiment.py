#!/usr/bin/env python3
"""Run grey, color, and dual-view source-only target-grounding ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.harnesses.neuralcad.active_perception import ActivePerception
from src.harnesses.neuralcad.active_perception_models import OpenAIFocusJudge
from src.harnesses.neuralcad.focused_views import TargetFitFocusRenderer
from src.harnesses.neuralcad.grounded_views import (
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.live_models import OpenAIModel, load_env_value
from src.harnesses.neuralcad.models import EditTask, StrictModel
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
    SemanticTargetDiscovery,
)
from src.harnesses.neuralcad.semantic_interpretation_models import (
    OpenAISemanticInterpreter,
)
from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/edit_192_external"
BATCHES = ROOT / "experiments/bottleneck_study/batches"
DEFAULT_OUTPUT = (
    ROOT / "experiments/appearance_ablation/artifacts/m29_appearance_ablation_v1"
)
VIEW_NAMES = ("toprightiso", "front", "back", "top", "bottom", "left", "right")
APPEARANCE_SOURCE_NAME = {
    "toprightiso": "toprightiso",
    "front": "top",
    "back": "bottom",
    "top": "back",
    "bottom": "front",
    "left": "left",
    "right": "right",
}
CONDITIONS = ("grey", "color", "dual")
CASES = (
    ("lever", "B", "B7A2N74ZJBF9MZHU_1770174133.012106"),
    ("red-platform", "A", "3YH2WFSRM22W7DKT_1769773134.1453462"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--experiment-name",
        default="milestone29_appearance_ablation_v1",
    )
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument(
        "--case", action="append", choices=tuple(item[0] for item in CASES)
    )
    parser.add_argument("--condition", action="append", choices=CONDITIONS)
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.allow_live_models:
        raise RuntimeError("Live model calls require --allow-live-models")
    output = args.output_dir.resolve()
    summary_path = output / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to replace frozen evidence: {summary_path}")
    output.mkdir(parents=True, exist_ok=True)
    api_key = load_env_value(args.env_file.resolve(), "GPT_API_KEY", "OPENAI_API_KEY")
    selected_cases = [case for case in CASES if not args.case or case[0] in args.case]
    selected_conditions = [
        condition
        for condition in CONDITIONS
        if not args.condition or condition in args.condition
    ]
    results = []
    for label, batch, request_id in selected_cases:
        case = _load_case(label, batch, request_id)
        case_dir = output / label
        base_task = EditTask(
            request_id=request_id,
            instruction=case["instruction"],
            step_path=Path(case["source_step"]),
            metadata={"experiment": args.experiment_name, "source_only": True},
        )
        appearance = _appearance_views(base_task.step_path)
        neutral = _neutral_views(base_task, case_dir / "neutral_views")
        semantic_inputs = {
            "grey": neutral,
            "color": appearance,
            "dual": _compose_views(
                appearance,
                neutral,
                case_dir / "semantic_dual_views",
                right_label="NEUTRAL GEOMETRY",
            ),
        }
        for condition in selected_conditions:
            print(f"{label} · {condition}", flush=True)
            condition_dir = case_dir / condition
            result = _run_condition(
                base_task,
                semantic_inputs[condition],
                appearance,
                condition,
                condition_dir,
                api_key,
                args.model,
            )
            results.append({**case, "condition": condition, **result})
    payload: dict[str, Any] = {
        "experiment": args.experiment_name,
        "phase": "source_only_before_target_label",
        "ground_truth_opened": False,
        "human_reference_opened": False,
        "model": args.model,
        "conditions": selected_conditions,
        "appearance_camera_mapping": APPEARANCE_SOURCE_NAME,
        "case_count": len(selected_cases),
        "run_count": len(results),
        "results": results,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    _write(summary_path, payload)
    print(summary_path)


def _run_condition(
    base_task: EditTask,
    semantic_views: dict[str, Path],
    appearance_views: dict[str, Path],
    condition: str,
    output_dir: Path,
    api_key: str,
    model: OpenAIModel,
) -> dict[str, Any]:
    task = base_task.model_copy(update={"source_views": semantic_views})
    snapshot = inspect_step(task)
    interpreter = OpenAISemanticInterpreter(
        api_key,
        model=model,
        reasoning_effort="medium",
    )
    discovery = SemanticTargetDiscovery(
        interpreter,
        GenericSemanticCandidateExpander(),
        render_width_px=700,
        render_height_px=700,
    )
    semantic_task = discovery.prepare(task, snapshot, output_dir / "semantic")
    _write_calls(output_dir / "semantic_calls", discovery.drain_call_records())
    handles = {name: Path(path) for name, path in semantic_task.source_views.items()}
    if condition == "grey":
        active_views = handles
    elif condition == "color":
        active_views = appearance_views
    else:
        active_views = _compose_views(
            appearance_views,
            handles,
            output_dir / "active_dual_views",
            right_label="HANDLE-GROUNDED GEOMETRY",
        )
    active_task = semantic_task.model_copy(update={"source_views": active_views})
    active_snapshot = inspect_step(active_task)
    perception = ActivePerception(
        OpenAIFocusJudge(
            api_key,
            model=model,
            reasoning_effort="medium",
            stage="scout",
        ),
        TargetFitFocusRenderer(max_views=3),
        confirmation_judge=OpenAIFocusJudge(
            api_key,
            model=model,
            reasoning_effort="medium",
            stage="confirmation",
        ),
        max_hypotheses=3,
        max_focus_views=3,
        scout_samples=1,
        confirmation_samples=1,
    )
    packet = perception.perceive(
        active_task,
        active_snapshot,
        output_dir / "active",
    )
    _write_calls(output_dir / "perception_calls", perception.drain_call_records())
    interpretation = _read(output_dir / "semantic/02_interpretation.json")
    groups = _read_list(output_dir / "semantic/03_candidate_groups_private.json")
    group_by_id = {group["group_id"]: group for group in groups}
    selected = [group_by_id[group_id] for group_id in packet.selected_group_ids]
    scout = _read_optional(output_dir / "active/02_focus_decision.json")
    confirmation = _read_optional(output_dir / "active/04_confirmation_decision.json")
    return {
        "source_sha256": active_snapshot.source_sha256,
        "semantic_view_paths": [str(path) for path in semantic_views.values()],
        "active_view_paths": [str(path) for path in active_views.values()],
        "interpretation": interpretation,
        "candidate_group_count": len(groups),
        "candidate_groups": [_public_group(group) for group in groups],
        "scout_decision": scout,
        "confirmation_decision": confirmation,
        "perception_outcome": packet.outcome.value,
        "selected_group_ids": list(packet.selected_group_ids),
        "selected_groups": [_public_group(group) for group in selected],
        "focus_view_paths": [view.image_path for view in packet.focus_views],
    }


def _neutral_views(task: EditTask, output: Path) -> dict[str, Path]:
    packet = build_grounded_view_packet(
        task,
        canonical_camera_set(),
        output,
        marker_mode="none",
        width=700,
        height=700,
    )
    return {
        f"{view.camera.spec.sequence_index:02d}_{view.camera.spec.name}": Path(
            view.plain_path
        )
        for view in packet.views
    }


def _appearance_views(source_step: Path) -> dict[str, Path]:
    views = {}
    for index, name in enumerate(VIEW_NAMES):
        source_name = APPEARANCE_SOURCE_NAME[name]
        path = source_step.with_name(f"{source_step.stem}_{source_name}.jpg")
        if not path.is_file():
            raise FileNotFoundError(path)
        views[f"{index:02d}_{name}"] = path
    return views


def _compose_views(
    left: dict[str, Path],
    right: dict[str, Path],
    output: Path,
    *,
    right_label: str,
) -> dict[str, Path]:
    if set(left) != set(right):
        raise ValueError("Dual evidence requires the same seven named views")
    output.mkdir(parents=True, exist_ok=True)
    composed = {}
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        24,
    )
    for name in left:
        destination = output / f"{name}.png"
        if not destination.is_file():
            canvas = Image.new("RGB", (1440, 760), "white")
            draw = ImageDraw.Draw(canvas)
            for index, (path, label) in enumerate(
                ((left[name], "ORIGINAL APPEARANCE"), (right[name], right_label))
            ):
                image = Image.open(path).convert("RGB")
                image = ImageOps.contain(image, (700, 700))
                x = index * 720 + (700 - image.width) // 2
                y = 52 + (700 - image.height) // 2
                canvas.paste(image, (x, y))
                draw.text((index * 720 + 20, 13), label, fill="#172b3a", font=font)
            draw.line((719, 0, 719, 760), fill="#8091a2", width=2)
            canvas.save(destination)
        composed[name] = destination
    return composed


def _load_case(label: str, batch: str, request_id: str) -> dict[str, str]:
    csv = pd.read_csv(BATCHES / f"batch_{batch}.csv")
    parquet = pd.read_parquet(BATCHES / f"batch_{batch}.parquet")
    row = csv[csv["request_id"] == request_id].iloc[0]
    frame = parquet[parquet["request"] == request_id].iloc[0]
    step_relative = next(
        value for value in _flatten(frame["brep_start_path"]) if value.endswith(".step")
    )
    source = (DATA / step_relative).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    return {
        "label": label,
        "batch": batch,
        "request_id": request_id,
        "instruction": str(row["text"]),
        "source_step": str(source),
        "source_step_sha256": file_sha256(source),
    }


def _flatten(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if hasattr(value, "tolist"):
        return _flatten(value.tolist())
    if isinstance(value, (list, tuple)):
        return [item for nested in value for item in _flatten(nested)]
    return []


def _public_group(group: dict[str, Any]) -> dict[str, Any]:
    return {
        "group_id": group["group_id"],
        "member_handles": group.get("member_handles", []),
        "context_handles": group.get("context_handles", []),
        "semantic_summary": group.get("semantic_summary"),
        "source_evidence": group.get("source_evidence", {}),
    }


def _write_calls(output: Path, records: tuple[object, ...]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(records, start=1):
        data = (
            record.model_dump(mode="json")
            if isinstance(record, StrictModel)
            else record
        )
        _write(output / f"call_{index:02d}.json", data)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


def _read_list(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(path)
    return value


def _read_optional(path: Path) -> dict[str, Any] | None:
    return _read(path) if path.is_file() else None


if __name__ == "__main__":
    main()
