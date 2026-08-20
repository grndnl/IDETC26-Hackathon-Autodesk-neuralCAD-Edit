#!/usr/bin/env python3
"""Run image-capable reviewers over frozen source/candidate evidence."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import (
    CandidateReviewPacket,
    OpenAIVisualReviewer,
    load_env_value,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("experiments/live_loop/artifacts/reviewer_probe_v1")
PACKETS = {
    "wheel-slot-fillet": Path(
        "experiments/closed_loop/artifacts/run_v1/runs/wheel-slot-fillet/"
        "review_attempt_01/packet.json"
    ),
    "all-edge-rounds": Path(
        "experiments/closed_loop/artifacts/run_v1/runs/all-edge-rounds/"
        "review_attempt_01/packet.json"
    ),
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--models",
        default="gpt-5.6-terra",
        help="Comma-separated reviewer model IDs.",
    )
    parser.add_argument("--allow-live-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if not args.allow_live_models:
        raise RuntimeError("Refusing paid calls without --allow-live-models")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evidence: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    api_key = load_env_value(
        args.env_file.expanduser().resolve(),
        "OPENAI_API_KEY",
        "GPT_API_KEY",
    )
    models = tuple(model.strip() for model in args.models.split(",") if model.strip())
    if not models:
        raise ValueError("At least one reviewer model is required")

    results: list[dict[str, Any]] = []
    for model in models:
        if model not in {"gpt-5.6-terra", "gpt-5.6-luna"}:
            raise ValueError(f"Unsupported reviewer model: {model}")
        reviewer = OpenAIVisualReviewer(api_key=api_key, model=model)
        for label, packet_path in PACKETS.items():
            packet = CandidateReviewPacket.model_validate(read_json(packet_path))
            record: dict[str, Any] = {
                "label": label,
                "model": model,
                "packet": str(packet_path),
                "ground_truth_opened": False,
                "reference_edit_opened": False,
            }
            try:
                review = reviewer.review(packet)
                record["review"] = review.model_dump(mode="json")
                record["error"] = None
            except Exception as exc:  # noqa: BLE001 - preserve remote failure evidence
                record["review"] = None
                record["error"] = f"{type(exc).__name__}: {exc}"
            call_records = reviewer.drain_call_records()
            record["model_calls"] = [
                call.model_dump(mode="json") for call in call_records
            ]
            write_json(output_dir / model / f"{label}.json", record)
            results.append(record)

    manifest = {
        "experiment": "live-visual-reviewer-probe-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "models": models,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "model_calls_made": sum(len(item["model_calls"]) for item in results),
        "results": [
            {
                "label": item["label"],
                "model": item["model"],
                "decision": (item["review"]["decision"] if item["review"] else None),
                "summary": item["review"]["summary"] if item["review"] else None,
                "error": item["error"],
                "artifact": str(Path(item["model"]) / f"{item['label']}.json"),
            }
            for item in results
        ],
    }
    write_json(output_dir / "manifest.json", manifest)
    print(output_dir / "manifest.json")


if __name__ == "__main__":
    main()
