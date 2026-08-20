#!/usr/bin/env python3
"""Replay four live-confirmed semantic targets through the current typed hands."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import verify_execution_contract
from src.harnesses.neuralcad.hole_pattern_replacement import (
    discover_hole_pattern_relations,
)
from src.harnesses.neuralcad.models import (
    CandidateTargetGroup,
    EditTask,
    HarnessStatus,
    Operation,
    PlannerMetadata,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
)
from src.harnesses.neuralcad.semantic_interpretation import (
    SemanticGeometryQuery,
    SemanticHypothesis,
)
from src.harnesses.neuralcad.target_group_discovery import discover_target_groups
from src.harnesses.neuralcad.trace import canonical_sha256

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/edit_192_external/breps"
OUTPUT = (
    ROOT / "experiments/public48_semantic_repair/artifacts/"
    "milestone27_public48_semantic_repair_v2"
)


@dataclass(frozen=True)
class _Case:
    label: str
    request_id: str
    instruction: str
    source_name: str
    operation: Operation
    parameters: dict[str, Any]


CASES = (
    _Case(
        label="front-center-finish",
        request_id="SUJ2G2UMJQR7PMBX_1759209917.917027",
        instruction=(
            "Hi , Please remove the fillet at the front center and add a 1 "
            "millimeter chamfer instead"
        ),
        source_name="SUJ2G2UMJQR7PMBX_1759209969.3178794.step",
        operation=Operation.REPLACE_EDGE_FINISH,
        parameters={
            "source_finish_kind": "fillet",
            "replacement_kind": "chamfer",
            "distance_mm": 1.0,
        },
    ),
    _Case(
        label="flower-to-hex",
        request_id="SUJ2G2UMJQR7PMBX_1759210049.432666",
        instruction=(
            "Hi , Please change the center flower type profile into a hexagonal "
            "profile for better torque transfer"
        ),
        source_name="SUJ2G2UMJQR7PMBX_1759210102.574659.step",
        operation=Operation.REPLACE_PROFILE,
        parameters={
            "profile_kind": "polygon",
            "sides": 6,
            "fit_policy": "inscribed_source_envelope",
            "orientation": "flat_horizontal",
            "extent_policy": "nearest_parallel_interface",
            "preserve_inner_profiles": True,
        },
    ),
    _Case(
        label="perimeter-flange",
        request_id="F332D3FXML85WLR2_1770205912.1187751",
        instruction=(
            "Add flange with thickness of 0,5mm and width of 2mm that starts on "
            "the flat bottom surface. Do not fill the central part. Add four "
            "mounting holes with D=0,5mm which are spaced 0,6mm from outer edges "
            "of the flange"
        ),
        source_name="F332D3FXML85WLR2_1770205919.6615195.step",
        operation=Operation.CONSTRUCT_PERIMETER_FLANGE,
        parameters={
            "width_mm": 2.0,
            "thickness_mm": 0.5,
            "hole_count": 4,
            "hole_diameter_mm": 0.5,
            "hole_edge_offset_mm": 0.6,
            "preserve_inner_openings": True,
        },
    ),
    _Case(
        label="cyclops-four-point",
        request_id="B7A2N74ZJBF9MZHU_1770169975.851399",
        instruction=(
            "Change mounting system at the back of Cyclops Plus Heatsink from "
            "3-point mounting version to 4-points, similar to that which is found "
            "at the back of Cyclops Aqua Block."
        ),
        source_name="B7A2N74ZJBF9MZHU_1770170092.2686632.step",
        operation=Operation.REPLACE_HOLE_PATTERN,
        parameters={},
    ),
)


class _Planner:
    name = "milestone27-deterministic-replay"
    metadata = PlannerMetadata(model="deterministic-milestone27-replay")

    def __init__(self, case: _Case, group_id: str) -> None:
        self._case = case
        self._group_id = group_id

    def propose(self, task, snapshot, feedback):
        if feedback:
            raise RuntimeError("Milestone 27 replay permits no planner repair")
        return {
            "task_summary": self._case.instruction,
            "steps": [
                {
                    "step_id": "execute-live-confirmed-target",
                    "operation": self._case.operation.value,
                    "target_description": "The source-frozen, live-confirmed group.",
                    "target_selector": {
                        "kind": "face",
                        "candidate_group_ids": [self._group_id],
                    },
                    "parameters": self._case.parameters,
                    "rationale": (
                        "Replay the live-confirmed semantic target through the "
                        "current typed capability."
                    ),
                }
            ],
            "constraints": ["Preserve unrelated source geometry."],
            "success_criteria": ["Every operation-specific postcondition passes."],
        }


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Replay artifact must be new or empty: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for index, case in enumerate(CASES, start=1):
        source = DATA / case.source_name
        task = EditTask(
            request_id=case.request_id,
            instruction=case.instruction,
            step_path=source,
            metadata={"source_only": True, "experiment": "milestone27_replay"},
        )
        snapshot = inspect_step(task)
        group = _group(case, task, snapshot)
        task = task.model_copy(
            update={
                "metadata": {
                    **task.metadata,
                    "candidate_target_groups": [group.model_dump(mode="json")],
                }
            }
        )
        run_dir = OUTPUT / "runs" / f"{index:02d}-{case.label}"
        result = Harness(
            planner=_Planner(case, group.group_id),
            max_attempts=1,
            execute=True,
            certification_repair=False,
        ).run(task, run_dir)
        if result.status != HarnessStatus.EXECUTED or result.execution is None:
            raise RuntimeError(f"{case.label}: {result.error or result.status.value}")
        if result.plan is None:
            raise RuntimeError(f"{case.label}: execution has no plan")
        checks = verify_execution_contract(result.plan, result.execution)
        failed = [check for check in checks if not check.passed]
        if failed:
            raise RuntimeError(
                f"{case.label}: deterministic checks failed: "
                + ", ".join(check.code for check in failed)
            )
        execution = result.execution
        records.append(
            {
                "label": case.label,
                "request_id": case.request_id,
                "instruction": case.instruction,
                "source_step": str(source),
                "source_sha256": snapshot.source_sha256,
                "selected_group": group.model_dump(mode="json"),
                "operation": case.operation.value,
                "candidate_step": execution.output_step_path,
                "candidate_sha256": execution.output_step_sha256,
                "valid": execution.valid,
                "complete": execution.complete,
                "source_solids": execution.source_solids,
                "output_solids": execution.output_solids,
                "volume_delta_mm3": execution.volume_delta_mm3,
                "roundtrip_volume_drift_mm3": execution.roundtrip_volume_drift_mm3,
                "applied_parameters": execution.steps[0].applied_parameters,
                "deterministic_checks": [
                    check.model_dump(mode="json") for check in checks
                ],
                "all_deterministic_checks_passed": True,
            }
        )
    payload: dict[str, Any] = {
        "experiment": "milestone27_public48_semantic_repair_v2",
        "created_utc": datetime.now(UTC).isoformat(),
        "phase": "source_only_replay_after_live_target_confirmation",
        "model_calls": 0,
        "ground_truth_opened": False,
        "case_count": len(records),
        "cases": records,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    (OUTPUT / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(OUTPUT / "summary.json")


def _group(case: _Case, task: EditTask, snapshot) -> CandidateTargetGroup:
    if case.label == "front-center-finish":
        groups = discover_target_groups(task, snapshot)
        return next(
            group
            for group in groups
            if group.source_evidence.get("surface_type") == "TORUS"
        )
    if case.label == "flower-to-hex":
        hypothesis = SemanticHypothesis(
            hypothesis_id="SH01",
            target_kind="face_region",
            target_role="exposed center flower profile",
            geometry_query=SemanticGeometryQuery.PROFILE_REPLACEMENT,
            visual_cues=("flower-shaped exposed insert",),
            focus_instruction="Inspect the exposed center insert.",
            confidence=1.0,
        )
        groups = GenericSemanticCandidateExpander().expand(task, snapshot, hypothesis)
        return next(
            group
            for group in groups
            if group.member_handles == ("face:0534:73f364cf65",)
        )
    if case.label == "perimeter-flange":
        hypothesis = SemanticHypothesis(
            hypothesis_id="SH01",
            target_kind="face_region",
            target_role="open flat bottom flange host",
            geometry_query=SemanticGeometryQuery.FLANGE_HOST,
            visual_cues=("support footprint with central opening",),
            focus_instruction="Inspect the open support footprint.",
            confidence=1.0,
        )
        return GenericSemanticCandidateExpander().expand(task, snapshot, hypothesis)[0]
    drafts = discover_hole_pattern_relations(task, snapshot)
    return CandidateTargetGroup(
        group_id="TG01",
        source_sha256=snapshot.source_sha256,
        **drafts[0],
    )


if __name__ == "__main__":
    main()
