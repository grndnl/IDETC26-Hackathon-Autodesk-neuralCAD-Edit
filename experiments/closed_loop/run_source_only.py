#!/usr/bin/env python3
"""Replay two frozen plans through execution, review, and output packaging."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.executable_editing.run_vertical_slice import StoredRecipePlanner
from src.harnesses.neuralcad import (
    CandidateReview,
    CandidateReviewPacket,
    CheckIssue,
    EditTask,
    Harness,
    HarnessResult,
    HarnessStatus,
    ReviewDecision,
)
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_MANIFEST = Path("experiments/executable_editing/artifacts/run_v1/manifest.json")
OUTPUT_DIR = Path("experiments/closed_loop/artifacts/run_v1")
MODEL_USER_ID = "neuralcad-closed-loop-v1"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def relative(path: Path) -> str:
    return str(path.absolute().relative_to(REPO_ROOT))


class CompleteOnlyReviewer:
    """Deterministic gate proving the review seam without claiming visual judgment."""

    name = "deterministic-completeness-gate-v1"

    def review(self, packet: CandidateReviewPacket) -> CandidateReview:
        if packet.execution.complete:
            return CandidateReview(
                decision=ReviewDecision.ACCEPT,
                summary=(
                    "The fresh STEP is valid and the executor reports every requested "
                    "typed target applied."
                ),
            )
        return CandidateReview(
            decision=ReviewDecision.REJECT,
            summary="The executor reports unmet requested targets.",
            issues=(
                CheckIssue(
                    code="partial_execution_rejected",
                    message="Do not publish a candidate with unmet explicit targets.",
                ),
            ),
        )


def package_candidate(
    record: dict[str, Any],
    result: HarnessResult,
    trace_dir: Path,
) -> Path | None:
    if result.status != HarnessStatus.EXECUTED or result.execution is None:
        return None
    if not result.candidate_reviews:
        raise RuntimeError("An executable loop candidate must have a review")
    if result.candidate_reviews[-1].decision != ReviewDecision.ACCEPT:
        return None

    packet_paths = sorted(trace_dir.glob("review_attempt_*/packet.json"))
    if not packet_paths:
        raise RuntimeError("Accepted candidate is missing its review packet")
    packet = read_json(packet_paths[-1])
    deterministic_time = int(record["stored_response_sha256"][:12], 16)
    edit_id = f"{MODEL_USER_ID}_{record['request_id']}"
    package_dir = (
        OUTPUT_DIR
        / "benchmark_package"
        / edit_id
        / "brep_end"
        / str(deterministic_time)
    )
    package_dir.mkdir(parents=True, exist_ok=False)

    step_path = package_dir / "tmp.step"
    stl_path = package_dir / "tmp.stl"
    shutil.copy2(result.execution.output_step_path, step_path)
    shutil.copy2(result.execution.output_stl_path, stl_path)
    for view in packet["candidate_views"]["views"]:
        camera_name = view["camera"]["spec"]["name"]
        shutil.copy2(view["plain_path"], package_dir / f"tmp_{camera_name}.png")

    write_json(
        package_dir / "settings.json",
        {
            "edit_request_id": record["request_id"],
            "edit_id": edit_id,
            "start_time": deterministic_time - 1,
            "end_time": deterministic_time,
            "isHuman": False,
            "userId": MODEL_USER_ID,
            "filename": str(step_path.resolve()),
            "failed_run": False,
            "token_counts": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
            "candidate_step_sha256": file_sha256(step_path),
            "harness_result": relative(trace_dir / "result.json"),
        },
    )
    return package_dir


def run_task(record: dict[str, Any]) -> dict[str, Any]:
    response_path = Path(record["stored_response"])
    source_step = Path(record["source_step"])
    task = EditTask(
        request_id=record["request_id"],
        instruction=record["instruction"],
        step_path=source_step,
    )
    trace_dir = OUTPUT_DIR / "runs" / record["label"]
    planner = StoredRecipePlanner(read_json(response_path), response_path)
    result = Harness(
        planner=planner,
        reviewer=CompleteOnlyReviewer(),
        max_attempts=2,
        execute=True,
    ).run(task, trace_dir)
    package_dir = package_candidate(record, result, trace_dir)
    review_packet_paths = sorted(trace_dir.glob("review_attempt_*/packet.json"))
    candidate_step = (
        Path(result.execution.output_step_path)
        if result.execution is not None
        else None
    )
    return {
        "label": record["label"],
        "request_id": record["request_id"],
        "instruction": record["instruction"],
        "source_step": relative(source_step),
        "source_step_sha256": file_sha256(source_step),
        "stored_response": relative(response_path),
        "stored_response_sha256": file_sha256(response_path),
        "trace_dir": relative(trace_dir),
        "result": relative(trace_dir / "result.json"),
        "status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "planner_attempts": len(result.attempts),
        "review_decisions": [
            review.decision.value for review in result.candidate_reviews
        ],
        "review_summaries": [review.summary for review in result.candidate_reviews],
        "candidate_step": relative(candidate_step) if candidate_step else None,
        "candidate_step_sha256": (
            file_sha256(candidate_step) if candidate_step else None
        ),
        "candidate_complete": (
            result.execution.complete if result.execution is not None else None
        ),
        "review_packet": (
            relative(review_packet_paths[-1]) if review_packet_paths else None
        ),
        "benchmark_package": relative(package_dir) if package_dir else None,
        "official_submission_eligible": package_dir is not None,
    }


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite frozen evidence: {OUTPUT_DIR}")
    source = read_json(INPUT_MANIFEST)
    if source["ground_truth_opened"] or source["reference_edit_opened"]:
        raise RuntimeError("Frozen replay input is not source-only")

    task_records = [run_task(record) for record in source["tasks"]]
    manifest_path = OUTPUT_DIR / "source_only_manifest.json"
    write_json(
        manifest_path,
        {
            "experiment": "closed-loop-replay-v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "input_manifest": str(INPUT_MANIFEST),
            "input_manifest_sha256": file_sha256(INPUT_MANIFEST),
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "model_calls_made": 0,
            "candidate_policy_frozen_before_posthoc": True,
            "reviewer": CompleteOnlyReviewer.name,
            "tasks": task_records,
        },
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
