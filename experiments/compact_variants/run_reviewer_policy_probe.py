#!/usr/bin/env python3
"""Replay the button reviewer after narrowing its visual responsibility."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from experiments.compact_variants.common import (
    REPO_ROOT,
    read_json,
    relative,
    write_json,
)
from src.harnesses.neuralcad import CandidateReviewPacket, OpenAIVisualReviewer
from src.harnesses.neuralcad.live_models import load_env_value
from src.harnesses.neuralcad.trace import file_sha256

SOURCE_PACKET = Path(
    "experiments/compact_variants/artifacts/live_terra_v1/runs/button-pair/"
    "review_attempt_02/packet.json"
)
SOURCE_RESULT = Path(
    "experiments/compact_variants/artifacts/live_terra_v1/runs/button-pair/result.json"
)
DEFAULT_OUTPUT = Path("experiments/compact_variants/artifacts/reviewer_policy_probe_v1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--model",
        choices=("gpt-5.6-terra", "gpt-5.6-luna"),
        default="gpt-5.6-terra",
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

    packet = CandidateReviewPacket.model_validate(read_json(SOURCE_PACKET))
    old_result = read_json(SOURCE_RESULT)
    reviewer = OpenAIVisualReviewer(
        api_key=load_env_value(
            args.env_file.expanduser().resolve(),
            "OPENAI_API_KEY",
            "GPT_API_KEY",
        ),
        model=args.model,
        image_detail="high",
    )
    review = reviewer.review(packet)
    records = reviewer.drain_call_records()
    for index, record in enumerate(records, start=1):
        write_json(
            output_dir / f"reviewer_model_call_{index:02d}.json",
            record.model_dump(mode="json"),
        )
    write_json(
        output_dir / "manifest.json",
        {
            "experiment": "deterministic-authority-reviewer-policy-probe-v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "model": args.model,
            "source_packet": relative(SOURCE_PACKET),
            "source_packet_sha256": file_sha256(SOURCE_PACKET),
            "previous_review": old_result["candidate_reviews"][-1],
            "policy_probe_review": review.model_dump(mode="json"),
            "run_after_posthoc_reference_access": True,
            "human_reference_sent_to_model": False,
            "model_call_count": len(records),
        },
    )
    print(output_dir / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
