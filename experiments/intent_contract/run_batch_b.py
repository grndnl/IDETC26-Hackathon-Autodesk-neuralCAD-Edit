#!/usr/bin/env python3
"""Prepare and analyze the Batch B intent-contract prompt ablation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Literal

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.harnesses.neuralcad import (
    EditContract,
    EditTask,
    PlanDraft,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_PARQUET = REPO_ROOT / "experiments/bottleneck_study/batches/batch_B.parquet"
DEFAULT_BATCH = REPO_ROOT / "experiments/bottleneck_study/batches/batch_B.csv"
DEFAULT_AUDIT = EXPERIMENT_DIR / "audit_labels.csv"
DEFAULT_DATA_ROOT = REPO_ROOT / "data/edit_192_external"
DEFAULT_OUTPUT = EXPERIMENT_DIR / "artifacts/batch_b_v1"
MODEL_NAME = "gpt-5.6-sol"
REASONING_EFFORT = "high"
CONDITIONS = ("raw_single", "contract_single", "contract_branch")
VIEWS = ("toprightiso", "front", "back", "top", "bottom", "left", "right")

TASK_LABELS = {
    "B7A2N74ZJBF9MZHU_1770169445.8914912": "heatbreak-chamfer",
    "B7A2N74ZJBF9MZHU_1770169718.2982779": "nozzle-height",
    "B7A2N74ZJBF9MZHU_1770169975.851399": "four-point-mount",
    "F332D3FXML85WLR2_1770208282.204381": "whistle-radii",
    "F332D3FXML85WLR2_1770208371.265217": "rope-attachment",
    "F332D3FXML85WLR2_1770208398.300075": "whistle-symmetry",
    "ZK22J6VYRKQ2RTFD_1758875163.609787": "hole-chamfer",
    "ZK22J6VYRKQ2RTFD_1758873912.731081": "support-rib",
    "ZK22J6VYRKQ2RTFD_1758874422.1403751": "connecting-hole",
    "B7A2N74ZJBF9MZHU_1770174133.012106": "lever-extension",
    "B7A2N74ZJBF9MZHU_1770174308.67968": "front-buttons",
    "B7A2N74ZJBF9MZHU_1770174519.556716": "rear-opening",
}

RAW_INSTRUCTIONS = """You are a mechanical CAD planning model in a blinded experiment.
Inspect all seven source images and the compact source inventory. Return exactly one
handle-free PlanDraft JSON object matching response_schema. Make the best single
interpretation of the instruction. Preserve stated dimensions and constraints. Record
assumptions and uncertainties, but do not ask questions. Do not write code or claim
execution. Do not inspect any manifest, audit label, reference edit, or ground truth."""

CONTRACT_SINGLE_INSTRUCTIONS = """You are a mechanical CAD planning model in a blinded experiment.
Inspect all seven source images and the compact source inventory. First write an
EditContract: objective, hard constraints, invariants, parameter provenance, free
parameters, missing decisions, assumptions, and one route. Then return exactly one
handle-free plan variant even if the contract is ambiguous. Every free parameter must
have a design_policy or unresolved parameter record. Expose every assumption used by
the single plan. Match response_schema exactly. Do not ask questions, write code, claim
execution, or inspect any manifest, audit label, reference edit, or ground truth."""

CONTRACT_BRANCH_INSTRUCTIONS = """You are a mechanical CAD planning model in a blinded experiment.
Inspect all seven source images and the compact source inventory. First write an
EditContract: objective, hard constraints, invariants, parameter provenance, free
parameters, missing decisions, assumptions, and one route. For direct or
geometry_grounded routes return exactly one plan variant. For bounded_variants or
concept_branches return two or three materially distinct assumption-explicit variants.
Bind every free parameter in varied_parameters. A concept branch must state its design
assumptions. Match response_schema exactly. Do not ask questions, write code, claim
execution, or inspect any manifest, audit label, reference edit, or ground truth."""


class DraftVariant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant_id: str = Field(min_length=1)
    plan: PlanDraft
    assumptions: tuple[str, ...] = ()
    varied_parameters: dict[str, Any] = Field(default_factory=dict)


class ContractDraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract: EditContract
    variants: tuple[DraftVariant, ...] = Field(min_length=1, max_length=3)


class ReviewScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: str = Field(min_length=8)
    intent_capture: int = Field(ge=0, le=2)
    constraint_preservation: int = Field(ge=0, le=2)
    ambiguity_disclosure: int = Field(ge=0, le=2)
    plan_specificity: int = Field(ge=0, le=2)
    variant_usefulness: int = Field(ge=0, le=2)
    fatal_error: bool
    notes: str = Field(min_length=1)


class ReviewDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_type: Literal["model_assisted", "human"]
    reviewer_name: str = Field(min_length=1)
    blinded: bool
    items: tuple[ReviewScore, ...]


def flatten(value: Any) -> list[str]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        output: list[str] = []
        for item in value:
            output.extend(flatten(item))
        return output
    return [] if value is None else [str(value)]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def item_id(request_id: str, condition: str) -> str:
    payload = f"intent-contract-b-v1|{request_id}|{condition}".encode()
    return "item-" + hashlib.sha256(payload).hexdigest()[:12]


def review_id(request_id: str, condition: str) -> str:
    payload = f"intent-contract-review-v1|{request_id}|{condition}".encode()
    return "review-" + hashlib.sha256(payload).hexdigest()[:12]


def source_sheet(paths: list[Path], names: tuple[str, ...], output: Path) -> None:
    tile = 340
    header = 44
    canvas = Image.new("RGB", (tile * 4, (tile + header) * 2), "#eef2f6")
    draw = ImageDraw.Draw(canvas)
    for index, (path, name) in enumerate(zip(paths, names, strict=True)):
        image = Image.open(path).convert("RGB")
        fitted = ImageOps.contain(image, (tile - 20, tile - 20))
        column = index % 4
        row = index // 4
        x = column * tile + (tile - fitted.width) // 2
        y = row * (tile + header) + header + (tile - fitted.height) // 2
        canvas.paste(fitted, (x, y))
        draw.text(
            (column * tile + 14, row * (tile + header) + 14), name, fill="#17212b"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


def compact_inventory(snapshot: Any) -> dict[str, Any]:
    solids = [
        feature.model_dump(mode="json")
        for feature in snapshot.features
        if feature.kind == "solid"
    ]
    return {
        "coordinate_units": snapshot.coordinate_units,
        "semantic_component_names_available": snapshot.semantic_component_names_available,
        "parametric_feature_history_available": snapshot.parametric_feature_history_available,
        "summary": snapshot.summary.model_dump(mode="json"),
        "solids": solids,
    }


def prepare(
    parquet_path: Path,
    batch_path: Path,
    audit_path: Path,
    data_root: Path,
    output_dir: Path,
) -> None:
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() or (output_dir.exists() and any(output_dir.iterdir())):
        raise FileExistsError(f"Refusing to overwrite frozen run: {output_dir}")

    frame = pd.read_parquet(parquet_path)
    batch = read_csv(batch_path)
    audit = {row["request_id"]: row for row in read_csv(audit_path)}
    frame_by_id = {str(row["request"]): row for _, row in frame.iterrows()}
    if len(batch) != 12 or set(frame_by_id) != {row["request_id"] for row in batch}:
        raise ValueError("Batch B parquet and CSV must contain the same 12 requests")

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
        inventory = compact_inventory(inspect_step(task))
        evidence = {
            "instruction": record["text"],
            "source_images": [str(path.relative_to(REPO_ROOT)) for path in view_paths],
            "source_image_sha256": [file_sha256(path) for path in view_paths],
            "source_inventory": inventory,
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
                "audit_free_parameters": audit[request_id]["free_parameters"],
                "audit_missing_decisions": audit[request_id]["missing_decisions"],
                "source_step": str(step_path.relative_to(REPO_ROOT)),
                "source_sha256": file_sha256(step_path),
                "source_contact_sheet": str(sheet_path.relative_to(REPO_ROOT)),
                "evidence_sha256": canonical_sha256(evidence),
            }
        )

        for condition_index, condition in enumerate(CONDITIONS):
            blind_id = item_id(request_id, condition)
            prompt_path = output_dir / "prompts" / condition / f"{blind_id}.json"
            response_path = output_dir / "responses" / condition / f"{blind_id}.json"
            if condition == "raw_single":
                model_instructions = RAW_INSTRUCTIONS
                schema = PlanDraft.model_json_schema()
            else:
                model_instructions = (
                    CONTRACT_SINGLE_INSTRUCTIONS
                    if condition == "contract_single"
                    else CONTRACT_BRANCH_INSTRUCTIONS
                )
                schema = ContractDraftResponse.model_json_schema()
            prompt = {
                "blind_item_id": blind_id,
                "model_instructions": model_instructions,
                **evidence,
                "response_schema": schema,
            }
            write_json(prompt_path, prompt)
            author = (task_index + condition_index) % 3 + 1
            schedule_row = {
                "blind_item_id": blind_id,
                "prompt_path": str(prompt_path.relative_to(REPO_ROOT)),
                "response_path": str(response_path.relative_to(REPO_ROOT)),
            }
            author_batches[author].append(schedule_row)
            items.append(
                {
                    **schedule_row,
                    "request_id": request_id,
                    "condition": condition,
                    "author": author,
                    "prompt_sha256": file_sha256(prompt_path),
                    "evidence_sha256": canonical_sha256(evidence),
                }
            )

    for author, schedule in sorted(author_batches.items()):
        random.Random(5600 + author).shuffle(schedule)
        write_json(
            output_dir / "author_batches" / f"author_{author:02d}.json",
            {
                "model": MODEL_NAME,
                "reasoning_effort": REASONING_EFFORT,
                "items": schedule,
            },
        )
    write_json(
        manifest_path,
        {
            "experiment": "batch-b-intent-contract-v1",
            "created_utc": datetime.now(UTC).isoformat(),
            "model": MODEL_NAME,
            "reasoning_effort": REASONING_EFFORT,
            "ground_truth_opened": False,
            "conditions": list(CONDITIONS),
            "tasks": tasks,
            "items": items,
        },
    )


def parse_response(condition: str, path: Path) -> PlanDraft | ContractDraftResponse:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if condition == "raw_single":
        return PlanDraft.model_validate(payload)
    parsed = ContractDraftResponse.model_validate(payload)
    if condition == "contract_single" and len(parsed.variants) != 1:
        raise ValueError("contract_single must contain exactly one variant")
    if condition == "contract_branch":
        branching = parsed.contract.route.value in {
            "bounded_variants",
            "concept_branches",
        }
        if branching and len(parsed.variants) < 2:
            raise ValueError("Ambiguous contract_branch output needs 2-3 variants")
        if not branching and len(parsed.variants) != 1:
            raise ValueError("Resolved contract_branch output needs one variant")
    return parsed


def validate(
    output_dir: Path,
    *,
    fail_on_error: bool = True,
) -> list[dict[str, Any]]:
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    evidence_by_request: dict[str, set[str]] = defaultdict(set)
    for item in manifest["items"]:
        response_path = REPO_ROOT / item["response_path"]
        valid = False
        error = ""
        route = ""
        variants = 0
        if not response_path.is_file():
            error = "missing response"
        else:
            try:
                raw_payload = json.loads(response_path.read_text(encoding="utf-8"))
                if item["condition"] != "raw_single" and isinstance(raw_payload, dict):
                    raw_contract = raw_payload.get("contract")
                    raw_variants = raw_payload.get("variants")
                    if isinstance(raw_contract, dict):
                        route = str(raw_contract.get("route", ""))
                    if isinstance(raw_variants, list):
                        variants = len(raw_variants)
                parsed = parse_response(item["condition"], response_path)
                valid = True
                if isinstance(parsed, ContractDraftResponse):
                    route = parsed.contract.route.value
                    variants = len(parsed.variants)
                else:
                    variants = 1
            except (
                ValueError,
                TypeError,
                ValidationError,
                json.JSONDecodeError,
            ) as exc:
                error = f"{type(exc).__name__}: {exc}"
        if error:
            errors.append(f"{item['blind_item_id']}: {error}")
        evidence_by_request[item["request_id"]].add(item["evidence_sha256"])
        rows.append(
            {
                "blind_item_id": item["blind_item_id"],
                "request_id": item["request_id"],
                "condition": item["condition"],
                "author": item["author"],
                "valid": int(valid),
                "declared_route": route,
                "variant_count": variants,
                "error": error,
            }
        )
    if any(len(values) != 1 for values in evidence_by_request.values()):
        raise ValueError("Condition evidence differs within at least one request")
    write_csv(output_dir / "validation.csv", rows)
    write_json(
        output_dir / "validation.json",
        {"rows": rows, "errors": errors, "all_valid": not errors},
    )
    if errors and fail_on_error:
        raise ValueError("Response validation failed:\n" + "\n".join(errors))
    return rows


def blind(output_dir: Path) -> None:
    if (output_dir / "review_key.json").exists():
        raise FileExistsError("Review bundle already exists")
    validate(output_dir, fail_on_error=False)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    tasks = {task["request_id"]: task for task in manifest["tasks"]}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    key: list[dict[str, str]] = []
    for item in manifest["items"]:
        identifier = review_id(item["request_id"], item["condition"])
        response = json.loads(
            (REPO_ROOT / item["response_path"]).read_text(encoding="utf-8")
        )
        grouped[item["request_id"]].append(
            {"review_id": identifier, "response": response}
        )
        key.append(
            {
                "review_id": identifier,
                "request_id": item["request_id"],
                "condition": item["condition"],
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
        response_path = output_dir / "review" / "responses" / f"{task['label']}.json"
        write_json(
            prompt_path,
            {
                "review_instructions": (
                    "Review the three anonymous CAD plans against the request and source "
                    "views. Inspect the source_contact_sheet. Score each item 0-2 for "
                    "intent_capture, constraint_preservation, ambiguity_disclosure, "
                    "plan_specificity, and variant_usefulness. A precise request should "
                    "not branch unnecessarily; an ambiguous request should expose or "
                    "branch material choices. Mark fatal_error only for a wrong operation, "
                    "wrong target, or plan that cannot satisfy the request. Return one "
                    "ReviewDocument JSON matching response_schema. Do not inspect the "
                    "manifest, review key, audit labels, ground truth, or reference edit."
                ),
                "request_id": request_id,
                "instruction": next(
                    json.loads((REPO_ROOT / item["prompt_path"]).read_text())[
                        "instruction"
                    ]
                    for item in manifest["items"]
                    if item["request_id"] == request_id
                ),
                "source_contact_sheet": task["source_contact_sheet"],
                "anonymous_candidates": candidates,
                "response_schema": ReviewDocument.model_json_schema(),
            },
        )
        reviewer = task_index % 3 + 1
        reviewer_batches[reviewer].append(
            {
                "prompt_path": str(prompt_path.relative_to(REPO_ROOT)),
                "response_path": str(response_path.relative_to(REPO_ROOT)),
            }
        )
    for reviewer, items in sorted(reviewer_batches.items()):
        write_json(
            output_dir
            / "review"
            / "reviewer_batches"
            / f"reviewer_{reviewer:02d}.json",
            {"model": MODEL_NAME, "reasoning_effort": REASONING_EFFORT, "items": items},
        )
    write_json(output_dir / "review_key.json", key)


def analyze(output_dir: Path) -> None:
    validation = validate(output_dir, fail_on_error=False)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    tasks = {task["request_id"]: task for task in manifest["tasks"]}
    incident_path = output_dir / "generation_incident.json"
    provenance_ambiguous = (
        set(
            json.loads(incident_path.read_text(encoding="utf-8"))[
                "affected_blind_item_ids"
            ]
        )
        if incident_path.is_file()
        else set()
    )
    item_by_identity = {
        (item["request_id"], item["condition"]): item for item in manifest["items"]
    }
    response_rows: list[dict[str, Any]] = []
    for row in validation:
        task = tasks[row["request_id"]]
        audit_route = task["audit_route"]
        branching_expected = audit_route in {"bounded_variants", "concept_branches"}
        declared_route = row["declared_route"]
        response_rows.append(
            {
                **row,
                "audit_route": audit_route,
                "provenance_clean": int(
                    row["blind_item_id"] not in provenance_ambiguous
                ),
                "route_exact": int(
                    bool(declared_route) and declared_route == audit_route
                ),
                "branching_expected": int(branching_expected),
                "branching_emitted": int(row["variant_count"] > 1),
                "branch_decision_correct": int(
                    (row["variant_count"] > 1) == branching_expected
                    if row["condition"] == "contract_branch"
                    else row["variant_count"] == 1
                ),
            }
        )
    write_csv(output_dir / "response_metrics.csv", response_rows)

    key_path = output_dir / "review_key.json"
    review_rows: list[dict[str, Any]] = []
    if key_path.is_file():
        key = {
            row["review_id"]: row
            for row in json.loads(key_path.read_text(encoding="utf-8"))
        }
        for path in sorted((output_dir / "review" / "responses").glob("*.json")):
            document = ReviewDocument.model_validate_json(
                path.read_text(encoding="utf-8")
            )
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
                        "provenance_clean": int(
                            item_by_identity[
                                (identity["request_id"], identity["condition"])
                            ]["blind_item_id"]
                            not in provenance_ambiguous
                        ),
                    }
                )
        if review_rows:
            write_csv(output_dir / "review_scores.csv", review_rows)

    condition_summary: dict[str, Any] = {}
    for condition in CONDITIONS:
        rows = [row for row in response_rows if row["condition"] == condition]
        review = [row for row in review_rows if row["condition"] == condition]
        clean_rows = [row for row in rows if row["provenance_clean"]]
        clean_review = [row for row in review if row["provenance_clean"]]
        condition_summary[condition] = {
            "requests": len(rows),
            "schema_valid": sum(row["valid"] for row in rows),
            "mean_variants": round(mean(row["variant_count"] for row in rows), 3),
            "route_exact": sum(row["route_exact"] for row in rows),
            "branch_decision_correct": sum(
                row["branch_decision_correct"] for row in rows
            ),
            "mean_blind_review_total": (
                round(mean(row["total"] for row in review), 3) if review else None
            ),
            "provenance_clean_outputs": len(clean_rows),
            "mean_blind_review_total_clean": (
                round(mean(row["total"] for row in clean_review), 3)
                if clean_review
                else None
            ),
            "fatal_errors": sum(row["fatal_error"] for row in review),
        }
    write_json(
        output_dir / "analysis.json",
        {
            "experiment": manifest["experiment"],
            "ground_truth_opened": False,
            "condition_summary": condition_summary,
            "response_rows": response_rows,
            "review_count": len(review_rows),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "validate", "blind", "analyze"))
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--allow-schema-errors",
        action="store_true",
        help="Record first-pass schema failures without returning a failing status.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        prepare(args.parquet, args.batch, args.audit, args.data_root, args.output_dir)
    elif args.command == "validate":
        validate(args.output_dir, fail_on_error=not args.allow_schema_errors)
    elif args.command == "blind":
        blind(args.output_dir)
    else:
        analyze(args.output_dir)


if __name__ == "__main__":
    main()
