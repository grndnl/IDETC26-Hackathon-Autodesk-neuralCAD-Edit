#!/usr/bin/env python3
"""Run the frozen Batch C route-precedence and one-repair confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
from pydantic import ValidationError

from experiments.intent_contract.run_batch_b import (
    ContractDraftResponse,
    PlanDraft,
    ReviewDocument,
    compact_inventory,
    flatten,
    read_csv,
    source_sheet,
    write_csv,
    write_json,
)
from src.harnesses.neuralcad import EditTask
from src.harnesses.neuralcad.intent_router import check_intent_structure
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_PARQUET = REPO_ROOT / "experiments/bottleneck_study/batches/batch_C.parquet"
DEFAULT_BATCH = REPO_ROOT / "experiments/bottleneck_study/batches/batch_C.csv"
DEFAULT_AUDIT = REPO_ROOT / "experiments/intent_contract/audit_labels.csv"
DEFAULT_DATA_ROOT = REPO_ROOT / "data/edit_192_external"
DEFAULT_OUTPUT = EXPERIMENT_DIR / "artifacts/batch_c_v1"
MODEL_NAME = "gpt-5.6-sol"
REASONING_EFFORT = "high"
CONDITIONS = ("raw_single", "routed_repair")
VIEWS = ("toprightiso", "front", "back", "top", "bottom", "left", "right")

TASK_LABELS = {
    "4S7JQK6ZQMAD25GL_1758863141.735564": "wheel-slot-fillet",
    "4S7JQK6ZQMAD25GL_1758863286.214549": "mouse-buttons",
    "4S7JQK6ZQMAD25GL_1758863403.376244": "sliding-switch",
    "SUJ2G2UMJQR7PMBX_1759209917.917027": "fillet-to-chamfer",
    "SUJ2G2UMJQR7PMBX_1759209987.785593": "spur-teeth",
    "SUJ2G2UMJQR7PMBX_1759210049.432666": "hex-profile",
    "3YH2WFSRM22W7DKT_1769174947.8063738": "mirror-merge",
    "3YH2WFSRM22W7DKT_1769175216.745646": "bearing-pattern",
    "3YH2WFSRM22W7DKT_1769175629.871246": "plant-pot-support",
    "F332D3FXML85WLR2_1769424096.996583": "all-edge-rounds",
    "F332D3FXML85WLR2_1770205912.1187751": "flange-holes",
    "F332D3FXML85WLR2_1770206307.074256": "scaled-drafted-part",
}

RAW_INSTRUCTIONS = """You are a mechanical CAD planning model in a blinded confirmation experiment.
Inspect all seven source images and the compact source inventory. Return exactly one
handle-free PlanDraft JSON object matching response_schema. Make the best single
interpretation of the instruction. Preserve stated dimensions and constraints. Record
assumptions and uncertainties, but do not ask questions. Do not write code or claim
execution. Do not inspect any manifest, audit label, reference edit, or ground truth."""

ROUTED_INSTRUCTIONS = """You are a mechanical CAD planning model in a blinded confirmation experiment.
Inspect all seven source images and the compact source inventory. Return one
EditContract and its handle-free plan variants matching response_schema.

Choose the first applicable route in this strict precedence order:
1. concept_branches: an unresolved decision changes topology, mechanism, attachment,
   load path, or design architecture. Put each such choice in missing_decisions and
   return 2-3 materially different concepts.
2. bounded_variants: the concept is fixed, but a small numerical or layout choice is
   still delegated or unresolved. Put each choice in free_parameters with a
   design_policy or unresolved parameter record, and return 2-3 variants that bind
   every free parameter in varied_parameters.
3. geometry_grounded: all choices can be measured or copied from the source CAD.
   Geometry-derived parameters are not free. Return exactly one variant.
4. direct: the instruction explicitly determines the edit without source-derived
   dimensions or unresolved choices. Return exactly one variant.

Missing design decisions take precedence over free parameters. Never use direct or
geometry_grounded when free_parameters, missing_decisions, or unresolved parameter
records remain. Every concept variant must state its design assumptions. Before
returning, recompute the route from the contract and verify the required variant count.
Do not ask questions, write code, claim execution, or inspect any manifest, audit label,
reference edit, or ground truth."""

REPAIR_INSTRUCTIONS = """Repair one previously generated routed-contract response.
Return a complete replacement JSON object matching response_schema. Use only the
source evidence, original response, and structured_feedback supplied here. Apply the
route precedence literally and make the variant count agree with the derived route.
Do not inspect any manifest, audit label, reference edit, or ground truth. This is the
only repair turn."""


def item_id(request_id: str, condition: str) -> str:
    payload = f"intent-repair-c-v1|{request_id}|{condition}".encode()
    return "item-" + hashlib.sha256(payload).hexdigest()[:12]


def review_id(request_id: str, condition: str) -> str:
    payload = f"intent-repair-review-c-v1|{request_id}|{condition}".encode()
    return "review-" + hashlib.sha256(payload).hexdigest()[:12]


def response_path(output_dir: Path, item: dict[str, Any], attempt: int) -> Path:
    return (
        output_dir
        / "responses"
        / item["condition"]
        / item["blind_item_id"]
        / f"attempt_{attempt:02d}.json"
    )


def parse_response(condition: str, path: Path) -> PlanDraft | ContractDraftResponse:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if condition == "raw_single":
        return PlanDraft.model_validate(payload)
    if not isinstance(payload, dict):
        raise TypeError("Routed response must be a JSON object")
    issues = check_intent_structure(payload)
    if issues:
        raise ValueError(
            "; ".join(f"{issue.code}: {issue.message}" for issue in issues)
        )
    return ContractDraftResponse.model_validate(payload)


def response_summary(
    condition: str,
    path: Path,
) -> tuple[bool, str, int, str]:
    if not path.is_file():
        return False, "", 0, "missing response"
    route = ""
    variant_count = 0
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if condition == "routed_repair" and isinstance(raw, dict):
            contract = raw.get("contract")
            variants = raw.get("variants")
            if isinstance(contract, dict):
                route = str(contract.get("route", ""))
            if isinstance(variants, list):
                variant_count = len(variants)
        parsed = parse_response(condition, path)
        if isinstance(parsed, ContractDraftResponse):
            route = parsed.contract.route.value
            variant_count = len(parsed.variants)
        else:
            variant_count = 1
        return True, route, variant_count, ""
    except (ValueError, TypeError, ValidationError, json.JSONDecodeError) as exc:
        return False, route, variant_count, f"{type(exc).__name__}: {exc}"


def repairable_issues(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict):
        return []
    return [issue.model_dump(mode="json") for issue in check_intent_structure(payload)]


def prepare(
    parquet_path: Path,
    batch_path: Path,
    audit_path: Path,
    data_root: Path,
    output_dir: Path,
) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite frozen run: {output_dir}")

    frame = pd.read_parquet(parquet_path)
    batch = read_csv(batch_path)
    audit = {row["request_id"]: row for row in read_csv(audit_path)}
    frame_by_id = {str(row["request"]): row for _, row in frame.iterrows()}
    if len(batch) != 12 or set(frame_by_id) != {row["request_id"] for row in batch}:
        raise ValueError("Batch C parquet and CSV must contain the same 12 requests")

    tasks: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    author_batches: dict[int, list[dict[str, str]]] = defaultdict(list)
    for task_index, record in enumerate(batch):
        request_id = record["request_id"]
        row = frame_by_id[request_id]
        step_relative = next(
            path for path in flatten(row["brep_start_path"]) if path.endswith(".step")
        )
        step_path = data_root / step_relative
        if not step_path.is_file():
            raise FileNotFoundError(step_path)
        stem = Path(step_relative).stem
        view_paths = [data_root / "breps" / f"{stem}_{view}.jpg" for view in VIEWS]
        if not all(path.is_file() for path in view_paths):
            raise FileNotFoundError(f"Seven-view packet incomplete for {request_id}")

        task = EditTask(
            request_id=request_id,
            instruction=record["text"],
            step_path=step_path,
            source_views={
                name: path for name, path in zip(VIEWS, view_paths, strict=True)
            },
        )
        evidence = {
            "instruction": record["text"],
            "source_images": [str(path.relative_to(REPO_ROOT)) for path in view_paths],
            "source_image_sha256": [file_sha256(path) for path in view_paths],
            "source_inventory": compact_inventory(inspect_step(task)),
        }
        sheet_path = (
            output_dir / "source_contact_sheets" / f"{TASK_LABELS[request_id]}.jpg"
        )
        source_sheet(view_paths, VIEWS, sheet_path)
        tasks.append(
            {
                "request_id": request_id,
                "label": TASK_LABELS[request_id],
                "difficulty": record["difficulty"],
                "structural_class": record["structural_class"],
                "audit_route": audit[request_id]["route"],
                "source_step": str(step_path.relative_to(REPO_ROOT)),
                "source_contact_sheet": str(sheet_path.relative_to(REPO_ROOT)),
                "evidence_sha256": canonical_sha256(evidence),
            }
        )

        for condition_index, condition in enumerate(CONDITIONS):
            blind_id = item_id(request_id, condition)
            prompt_path = output_dir / "prompts" / condition / f"{blind_id}.json"
            first_path = (
                output_dir / "responses" / condition / blind_id / "attempt_01.json"
            )
            prompt = {
                "blind_item_id": blind_id,
                "model_instructions": (
                    RAW_INSTRUCTIONS
                    if condition == "raw_single"
                    else ROUTED_INSTRUCTIONS
                ),
                **evidence,
                "response_schema": (
                    PlanDraft.model_json_schema()
                    if condition == "raw_single"
                    else ContractDraftResponse.model_json_schema()
                ),
            }
            write_json(prompt_path, prompt)
            author = (task_index + condition_index) % 3 + 1
            schedule = {
                "blind_item_id": blind_id,
                "prompt_path": str(prompt_path.relative_to(REPO_ROOT)),
                "response_path": str(first_path.relative_to(REPO_ROOT)),
            }
            author_batches[author].append(schedule)
            items.append(
                {
                    **schedule,
                    "request_id": request_id,
                    "condition": condition,
                    "author": author,
                    "prompt_sha256": file_sha256(prompt_path),
                    "evidence_sha256": canonical_sha256(evidence),
                }
            )

    for author, schedule in sorted(author_batches.items()):
        random.Random(5700 + author).shuffle(schedule)
        write_json(
            output_dir / "author_batches" / f"author_{author:02d}.json",
            {
                "model": MODEL_NAME,
                "reasoning_effort": REASONING_EFFORT,
                "items": schedule,
            },
        )
    write_json(
        output_dir / "manifest.json",
        {
            "experiment": "batch-c-intent-repair-v1",
            "created_utc": datetime.now(UTC).isoformat(),
            "model": MODEL_NAME,
            "reasoning_effort": REASONING_EFFORT,
            "ground_truth_opened": False,
            "conditions": list(CONDITIONS),
            "route_precedence": [
                "concept_branches",
                "bounded_variants",
                "geometry_grounded",
                "direct",
            ],
            "max_structured_repairs": 1,
            "tasks": tasks,
            "items": items,
        },
    )


def validate_initial(output_dir: Path) -> None:
    repair_manifest_path = output_dir / "repair_manifest.json"
    if repair_manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite {repair_manifest_path}")
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    repair_batches: dict[int, list[dict[str, str]]] = defaultdict(list)
    repairs: list[dict[str, Any]] = []
    for item in manifest["items"]:
        first_path = REPO_ROOT / item["response_path"]
        valid, route, count, error = response_summary(item["condition"], first_path)
        issues = (
            repairable_issues(first_path)
            if item["condition"] == "routed_repair" and not valid
            else []
        )
        repair_issued = bool(issues)
        rows.append(
            {
                "blind_item_id": item["blind_item_id"],
                "request_id": item["request_id"],
                "condition": item["condition"],
                "author": item["author"],
                "first_valid": int(valid),
                "declared_route": route,
                "variant_count": count,
                "repair_issued": int(repair_issued),
                "error": error,
            }
        )
        if not repair_issued:
            continue
        original_prompt = json.loads(
            (REPO_ROOT / item["prompt_path"]).read_text(encoding="utf-8")
        )
        original_response = json.loads(first_path.read_text(encoding="utf-8"))
        repair_prompt_path = (
            output_dir / "repair_prompts" / f"{item['blind_item_id']}.json"
        )
        second_path = response_path(output_dir, item, 2)
        write_json(
            repair_prompt_path,
            {
                "blind_item_id": item["blind_item_id"],
                "model_instructions": REPAIR_INSTRUCTIONS,
                "source_evidence": {
                    key: original_prompt[key]
                    for key in (
                        "instruction",
                        "source_images",
                        "source_image_sha256",
                        "source_inventory",
                    )
                },
                "original_response": original_response,
                "structured_feedback": issues,
                "response_schema": ContractDraftResponse.model_json_schema(),
            },
        )
        schedule = {
            "blind_item_id": item["blind_item_id"],
            "prompt_path": str(repair_prompt_path.relative_to(REPO_ROOT)),
            "response_path": str(second_path.relative_to(REPO_ROOT)),
        }
        repair_batches[item["author"]].append(schedule)
        repairs.append({**schedule, "author": item["author"], "issues": issues})

    write_csv(output_dir / "initial_validation.csv", rows)
    write_json(output_dir / "initial_validation.json", {"rows": rows})
    for author, schedule in sorted(repair_batches.items()):
        write_json(
            output_dir / "repair_batches" / f"author_{author:02d}.json",
            {
                "model": MODEL_NAME,
                "reasoning_effort": REASONING_EFFORT,
                "items": schedule,
            },
        )
    write_json(
        repair_manifest_path,
        {
            "max_structured_repairs": 1,
            "repair_count": len(repairs),
            "repairs": repairs,
        },
    )


def validate_final(output_dir: Path) -> None:
    final_path = output_dir / "final_validation.json"
    if final_path.exists():
        raise FileExistsError(f"Refusing to overwrite {final_path}")
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    repairs = {
        row["blind_item_id"]: row
        for row in json.loads(
            (output_dir / "repair_manifest.json").read_text(encoding="utf-8")
        )["repairs"]
    }
    tasks = {task["request_id"]: task for task in manifest["tasks"]}
    rows: list[dict[str, Any]] = []
    for item in manifest["items"]:
        first_path = REPO_ROOT / item["response_path"]
        first_valid, _, _, first_error = response_summary(item["condition"], first_path)
        repair = repairs.get(item["blind_item_id"])
        selected_path = (
            REPO_ROOT / repair["response_path"] if repair is not None else first_path
        )
        final_valid, route, count, final_error = response_summary(
            item["condition"], selected_path
        )
        audit_route = tasks[item["request_id"]]["audit_route"]
        branching_expected = audit_route in {
            "bounded_variants",
            "concept_branches",
        }
        rows.append(
            {
                "blind_item_id": item["blind_item_id"],
                "request_id": item["request_id"],
                "condition": item["condition"],
                "author": item["author"],
                "first_valid": int(first_valid),
                "final_valid": int(final_valid),
                "repair_issued": int(repair is not None),
                "repair_succeeded": int(
                    repair is not None and not first_valid and final_valid
                ),
                "declared_route": route,
                "audit_route": audit_route,
                "route_exact": int(bool(route) and route == audit_route),
                "variant_count": count,
                "branch_decision_correct": int(
                    (count > 1) == branching_expected
                    if item["condition"] == "routed_repair"
                    else count == 1
                ),
                "first_error": first_error,
                "final_error": final_error,
                "selected_response_path": str(selected_path.relative_to(REPO_ROOT)),
            }
        )
    write_csv(output_dir / "final_validation.csv", rows)
    write_json(final_path, {"rows": rows})


def blind(output_dir: Path) -> None:
    key_path = output_dir / "review_key.json"
    if key_path.exists():
        raise FileExistsError(f"Refusing to overwrite {key_path}")
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads(
        (output_dir / "final_validation.json").read_text(encoding="utf-8")
    )["rows"]
    tasks = {task["request_id"]: task for task in manifest["tasks"]}
    items = {item["blind_item_id"]: item for item in manifest["items"]}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    key: list[dict[str, str]] = []
    for row in validation:
        identifier = review_id(row["request_id"], row["condition"])
        path = REPO_ROOT / row["selected_response_path"]
        grouped[row["request_id"]].append(
            {
                "review_id": identifier,
                "response": json.loads(path.read_text(encoding="utf-8")),
            }
        )
        key.append(
            {
                "review_id": identifier,
                "request_id": row["request_id"],
                "condition": row["condition"],
            }
        )

    reviewer_batches: dict[int, list[dict[str, str]]] = defaultdict(list)
    for task_index, request_id in enumerate(TASK_LABELS):
        task = tasks[request_id]
        candidates = grouped[request_id]
        random.Random(
            int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16)
        ).shuffle(candidates)
        prompt_path = output_dir / "review" / "prompts" / f"{task['label']}.json"
        review_response = output_dir / "review" / "responses" / f"{task['label']}.json"
        prompt_item = next(
            item for item in items.values() if item["request_id"] == request_id
        )
        source_prompt = json.loads(
            (REPO_ROOT / prompt_item["prompt_path"]).read_text(encoding="utf-8")
        )
        write_json(
            prompt_path,
            {
                "review_instructions": (
                    "Review both anonymous CAD plans against the request and all seven "
                    "source views. Score each item 0-2 for intent_capture, "
                    "constraint_preservation, ambiguity_disclosure, plan_specificity, "
                    "and variant_usefulness. Precise requests should not branch; "
                    "materially ambiguous requests should expose useful alternatives. "
                    "Mark fatal_error only for a wrong operation, wrong target, or a plan "
                    "that cannot satisfy the request. Return ReviewDocument JSON. Do not "
                    "inspect the manifest, review key, audit labels, ground truth, or "
                    "reference edit."
                ),
                "request_id": request_id,
                "instruction": source_prompt["instruction"],
                "source_images": source_prompt["source_images"],
                "source_contact_sheet": task["source_contact_sheet"],
                "anonymous_candidates": candidates,
                "response_schema": ReviewDocument.model_json_schema(),
            },
        )
        reviewer = task_index % 3 + 1
        reviewer_batches[reviewer].append(
            {
                "prompt_path": str(prompt_path.relative_to(REPO_ROOT)),
                "response_path": str(review_response.relative_to(REPO_ROOT)),
            }
        )
    for reviewer, schedule in sorted(reviewer_batches.items()):
        write_json(
            output_dir
            / "review"
            / "reviewer_batches"
            / f"reviewer_{reviewer:02d}.json",
            {
                "model": MODEL_NAME,
                "reasoning_effort": REASONING_EFFORT,
                "items": schedule,
            },
        )
    write_json(key_path, key)


def analyze(output_dir: Path) -> None:
    analysis_path = output_dir / "analysis.json"
    if analysis_path.exists():
        raise FileExistsError(f"Refusing to overwrite {analysis_path}")
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads(
        (output_dir / "final_validation.json").read_text(encoding="utf-8")
    )["rows"]
    key = {
        row["review_id"]: row
        for row in json.loads(
            (output_dir / "review_key.json").read_text(encoding="utf-8")
        )
    }
    review_rows: list[dict[str, Any]] = []
    for path in sorted((output_dir / "review" / "responses").glob("*.json")):
        document = ReviewDocument.model_validate_json(path.read_text(encoding="utf-8"))
        if not document.blinded:
            raise ValueError(f"Reviewer was not blinded: {path}")
        for score in document.items:
            identity = key[score.review_id]
            values = [
                score.intent_capture,
                score.constraint_preservation,
                score.ambiguity_disclosure,
                score.plan_specificity,
                score.variant_usefulness,
            ]
            review_rows.append(
                {
                    **identity,
                    **score.model_dump(mode="json"),
                    "total": sum(values),
                    "reviewer_name": document.reviewer_name,
                }
            )
    if len(review_rows) != 24:
        raise ValueError(f"Expected 24 blinded review scores, found {len(review_rows)}")
    write_csv(output_dir / "review_scores.csv", review_rows)

    summaries: dict[str, Any] = {}
    for condition in CONDITIONS:
        rows = [row for row in validation if row["condition"] == condition]
        reviews = [row for row in review_rows if row["condition"] == condition]
        summaries[condition] = {
            "requests": len(rows),
            "first_schema_valid": sum(row["first_valid"] for row in rows),
            "final_schema_valid": sum(row["final_valid"] for row in rows),
            "repairs_issued": sum(row["repair_issued"] for row in rows),
            "repairs_succeeded": sum(row["repair_succeeded"] for row in rows),
            "route_exact": sum(row["route_exact"] for row in rows),
            "branch_decision_correct": sum(
                row["branch_decision_correct"] for row in rows
            ),
            "mean_blind_review_total": round(mean(row["total"] for row in reviews), 3),
            "fatal_errors": sum(row["fatal_error"] for row in reviews),
        }
    write_json(
        analysis_path,
        {
            "experiment": manifest["experiment"],
            "ground_truth_opened": False,
            "condition_summary": summaries,
            "validation_rows": validation,
            "review_count": len(review_rows),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("prepare", "validate-initial", "validate-final", "blind", "analyze"),
    )
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        prepare(args.parquet, args.batch, args.audit, args.data_root, args.output_dir)
    elif args.command == "validate-initial":
        validate_initial(args.output_dir)
    elif args.command == "validate-final":
        validate_final(args.output_dir)
    elif args.command == "blind":
        blind(args.output_dir)
    else:
        analyze(args.output_dir)


if __name__ == "__main__":
    main()
