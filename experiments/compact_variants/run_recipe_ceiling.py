#!/usr/bin/env python3
"""Verify the two new typed recipes on real Batch B source geometry."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from experiments.compact_variants.common import (
    REPO_ROOT,
    edit_task,
    relative,
    source_records,
    write_json,
)
from src.harnesses.neuralcad import (
    Harness,
    IntentDraftProposal,
    PlanDraft,
    PlannerMetadata,
    verify_execution_contract,
)

DEFAULT_OUTPUT = Path("experiments/compact_variants/artifacts/recipe_ceiling_v1")


class FrozenPlanner:
    name = "frozen-recipe-ceiling"
    metadata = PlannerMetadata(model="frozen-recipe-ceiling")

    def __init__(self, payload: PlanDraft | IntentDraftProposal) -> None:
        self._payload = payload

    def propose(self, task, snapshot, feedback):
        return self._payload


def _lever_draft() -> PlanDraft:
    return PlanDraft.model_validate(
        {
            "task_summary": "Extend the protruding axial lever by 50 mm.",
            "steps": [
                {
                    "step_id": "extend-lever",
                    "operation": "boolean_add",
                    "target_description": "The black axial control lever.",
                    "parameters": {
                        "primitive": "face_extrusion",
                        "target_scope": "axial_lever_away_from_body",
                        "extension_mm": 50.0,
                    },
                    "rationale": "The extension is explicit in the request.",
                }
            ],
            "constraints": [
                "Preserve the lever axis and cross-section.",
                "Preserve all unrelated assembly solids.",
            ],
            "success_criteria": ["The lever axial extent increases by 50 mm."],
        }
    )


def _button_proposal() -> IntentDraftProposal:
    variants = []
    for identifier, spacing in (("tight", 20.0), ("medium", 30.0), ("wide", 40.0)):
        variants.append(
            {
                "variant_id": identifier,
                "plan": {
                    "task_summary": (
                        "Copy the existing horizontal front-panel button symmetrically."
                    ),
                    "steps": [
                        {
                            "step_id": "copy-buttons",
                            "operation": "copy",
                            "target_description": (
                                "The unique horizontal button on the front control panel."
                            ),
                            "parameters": {
                                "copy_kind": "symmetric_button_pair",
                                "target_scope": "unique_horizontal_panel_button",
                                "copy_count": 2,
                                "spacing_mm": spacing,
                            },
                            "rationale": (
                                "The request fixes count and symmetry but delegates spacing."
                            ),
                        }
                    ],
                    "constraints": [
                        "Keep the original button.",
                        "Preserve all unrelated assembly solids.",
                    ],
                    "success_criteria": [
                        "Two matching copies lie symmetrically around the original."
                    ],
                    "assumptions": [f"Use symmetric {spacing:g} mm spacing."],
                },
                "assumptions": [f"Use symmetric {spacing:g} mm spacing."],
                "varied_parameters": {"spacing_mm": spacing},
            }
        )
    return IntentDraftProposal.model_validate(
        {
            "contract": {
                "objective": "Add two horizontal copies around the existing button.",
                "hard_constraints": ["Create exactly two copies."],
                "invariants": ["Keep the original button and panel."],
                "parameters": [
                    {
                        "name": "spacing_mm",
                        "source": "design_policy",
                        "value": None,
                        "units": "mm",
                        "rationale": "The request specifies approximate equal spacing only.",
                    }
                ],
                "free_parameters": ["spacing_mm"],
                "route": "bounded_variants",
            },
            "variants": variants,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evidence: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    payloads = {
        "lever-extension": _lever_draft(),
        "button-pair": _button_proposal(),
    }
    tasks = []
    for record in source_records():
        task = edit_task(record)
        trace_dir = args.output_dir / "runs" / record["label"]
        result = Harness(
            planner=FrozenPlanner(payloads[record["label"]]),
            max_attempts=1,
            execute=True,
        ).run(task, trace_dir)
        checks = (
            verify_execution_contract(result.plan, result.execution)
            if result.plan is not None and result.execution is not None
            else ()
        )
        tasks.append(
            {
                "label": record["label"],
                "request_id": task.request_id,
                "instruction": task.instruction,
                "source_step": relative(task.step_path),
                "status": result.status.value,
                "selected_variant_id": result.selected_variant_id,
                "variant_ids": [item.variant_id for item in result.plan_variants],
                "deterministic_checks": [
                    check.model_dump(mode="json") for check in checks
                ],
                "execution": (
                    result.execution.model_dump(mode="json")
                    if result.execution is not None
                    else None
                ),
                "trace_dir": relative(trace_dir),
            }
        )

    write_json(
        args.output_dir / "manifest.json",
        {
            "experiment": "compact-variants-recipe-ceiling-v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "ground_truth_opened": False,
            "reference_edit_opened": False,
            "model_calls_made": 0,
            "tasks": tasks,
        },
    )
    print(args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
