#!/usr/bin/env python3
"""Run Milestone 19 semantic-certification controls through ``Harness.run``."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cadquery as cq

from experiments.failure_root_cause.run_experiment import COFFEE_CASE
from experiments.semantic_contract_hand.run_experiment import _task_and_groups
from src.harnesses.neuralcad import (
    CandidateTargetGroup,
    EditTask,
    Harness,
    HarnessResult,
    HarnessStatus,
    Operation,
    PlannerMetadata,
)
from src.harnesses.neuralcad.candidate_review import build_candidate_review_packet

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPO_ROOT / "experiments/semantic_certification/artifacts/"
    "milestone19_semantic_certification_v1"
)


class FrozenPlanner:
    name = "milestone19-frozen-certification-planner"
    metadata = PlannerMetadata(model="deterministic-milestone19")

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def propose(self, task, snapshot, feedback):
        return self.payload


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _relative(path: Path | str) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _review_images(
    task: EditTask,
    result: HarnessResult,
    output: Path,
) -> tuple[str, str, str]:
    assert result.snapshot is not None
    assert result.plan is not None
    assert result.execution is not None
    packet = build_candidate_review_packet(
        task,
        result.snapshot,
        result.plan,
        result.execution,
        output,
    )
    return (
        _relative(packet.source_views.views[0].plain_path),
        _relative(packet.candidate_views.views[0].plain_path),
        packet.camera_policy,
    )


def _run(
    *,
    label: str,
    task: EditTask,
    payload: dict[str, Any],
    expected_complete: bool,
    render: bool = True,
) -> dict[str, Any]:
    run_dir = OUTPUT / label / "run"
    started = time.monotonic()
    result = Harness(planner=FrozenPlanner(payload), execute=True).run(task, run_dir)
    elapsed = time.monotonic() - started
    if result.status != HarnessStatus.EXECUTED:
        raise RuntimeError(result.error or f"{label} did not execute")
    if result.certification is None:
        raise RuntimeError(f"{label} did not emit certification evidence")
    if result.certification.request_complete != expected_complete:
        raise RuntimeError(
            f"{label} certification={result.certification.request_complete}; "
            f"expected {expected_complete}"
        )
    assert result.execution is not None
    source_image = candidate_image = camera_policy = None
    if render:
        source_image, candidate_image, camera_policy = _review_images(
            task,
            result,
            OUTPUT / label / "review",
        )
    return {
        "label": label,
        "request_id": task.request_id,
        "instruction": task.instruction,
        "source_step": _relative(task.step_path),
        "source_sha256": result.snapshot.source_sha256 if result.snapshot else None,
        "candidate_step": _relative(result.execution.output_step_path),
        "candidate_sha256": result.execution.output_step_sha256,
        "elapsed_seconds": round(elapsed, 3),
        "source_solids": result.execution.source_solids,
        "output_solids": result.execution.output_solids,
        "volume_delta_mm3": result.execution.volume_delta_mm3,
        "roundtrip_volume_drift_mm3": result.execution.roundtrip_volume_drift_mm3,
        "execution_complete": result.execution.complete,
        "harness_status": result.status.value,
        "certification": result.certification.model_dump(mode="json"),
        "source_image": source_image,
        "candidate_image": candidate_image,
        "camera_policy": camera_policy,
    }


def _obligation(
    requirement: str,
    predicates: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "obligation_id": "O1",
        "requirement": requirement,
        "required_predicates": predicates,
    }


def _coffee_payload(group: CandidateTargetGroup) -> dict[str, Any]:
    return {
        "task_summary": COFFEE_CASE.instruction,
        "obligations": [
            _obligation(
                (
                    "Create the specified rounded rectangular lower-back opening "
                    "on the locked rear host."
                ),
                [
                    {
                        "predicate_id": "coffee-opening-exists",
                        "predicate": "feature_exists_in_region",
                        "parameters": {
                            "feature_kind": "opening",
                            "minimum_volume_mm3": 500000.0,
                        },
                    }
                ],
            )
        ],
        "steps": [
            {
                "step_id": "construct-coffee-opening",
                "operation": Operation.CONSTRUCT_FEATURE.value,
                "target_description": "The source-frozen visible rear casing host.",
                "target_selector": {
                    "kind": group.member_kind,
                    "candidate_group_ids": [group.group_id],
                },
                "parameters": {},
                "obligation_ids": ["O1"],
                "rationale": (
                    "Use the locked rear host and its bound request-relative feature "
                    "contract."
                ),
            }
        ],
        "constraints": ["Preserve every unrelated assembly owner."],
        "success_criteria": [
            "The exact feature contract and fresh opening predicate pass."
        ],
    }


def _coffee_control() -> dict[str, Any]:
    task, _snapshot, groups = _task_and_groups(COFFEE_CASE)
    group = next(item for item in groups if item.group_id == "TG01")
    task = task.model_copy(
        update={
            "metadata": {
                **task.metadata,
                "require_obligation_ledger": True,
            }
        }
    )
    record = _run(
        label="coffee-opening",
        task=task,
        payload=_coffee_payload(group),
        expected_complete=True,
    )
    record["protocol"] = (
        "source-only postdiagnosis mechanism replay; rear TG01 was analyst-frozen "
        "before Milestone 19"
    )
    record["ground_truth_opened"] = False
    return record


def _opening_payload() -> dict[str, Any]:
    region = {
        "min_xyz_mm": [-21.0, -16.0, -6.0],
        "max_xyz_mm": [21.0, 16.0, 6.0],
    }
    return {
        "task_summary": "Create a rounded rectangular opening in the lower back.",
        "obligations": [
            _obligation(
                "Create one lower-back rounded opening without collateral change.",
                [
                    {
                        "predicate_id": "feature",
                        "predicate": "feature_exists_in_region",
                        "parameters": {
                            "feature_kind": "opening",
                            "region": region,
                        },
                    },
                    {
                        "predicate_id": "locality",
                        "predicate": "bounded_semantic_diff",
                        "parameters": {"region": region},
                    },
                ],
            )
        ],
        "steps": [
            {
                "step_id": "construct-opening",
                "operation": "construct_feature",
                "target_description": "The back exterior face.",
                "target_selector": {
                    "kind": "face",
                    "scope": "single",
                    "geometry_type": "PLANE",
                    "rank_by": "min_z",
                },
                "parameters": {
                    "feature_contract": {
                        "feature_kind": "opening",
                        "profile": {
                            "kind": "rounded_rectangle",
                            "width_mm": 20.0,
                            "height_mm": 10.0,
                            "corner_radius_mm": 2.0,
                        },
                        "placement": {
                            "reference_view": "back",
                            "horizontal": "center",
                            "vertical": "lower",
                            "margin_policy": "equal_side_and_vertical",
                        },
                        "extent": {
                            "policy": "through_host",
                            "affected_owner_scope": "host",
                        },
                    }
                },
                "obligation_ids": ["O1"],
                "rationale": "Exercise feature existence and global diff locality.",
            }
        ],
        "constraints": ["Preserve material outside the declared region."],
        "success_criteria": ["Both semantic predicates pass."],
    }


def _level_payload() -> dict[str, Any]:
    return {
        "task_summary": "Level the recessed face with its adjacent reference face.",
        "obligations": [
            _obligation(
                "Level the recessed face to its same-owner source reference face.",
                [
                    {
                        "predicate_id": "relation",
                        "predicate": "reference_relation",
                        "parameters": {
                            "relation": "reference_plane_reached",
                            "require_source_relation": True,
                        },
                    }
                ],
            )
        ],
        "steps": [
            {
                "step_id": "level-recess",
                "operation": "level_region_to_reference",
                "target_description": "The planar floor of the side recess.",
                "target_selector": {
                    "kind": "face",
                    "geometry_type": "PLANE",
                    "center_near_xyz_mm": [3.0, 0.0, 0.0],
                    "center_tolerance_mm": 0.1,
                    "rank_by": "nearest_center",
                },
                "parameters": {
                    "reference_face_selector": {
                        "kind": "face",
                        "geometry_type": "PLANE",
                        "center_near_xyz_mm": [5.0, 0.0, 0.0],
                        "center_tolerance_mm": 0.1,
                        "rank_by": "nearest_center",
                    }
                },
                "obligation_ids": ["O1"],
                "rationale": "Derive an immutable plane from the adjacent source face.",
            }
        ],
        "constraints": ["Preserve the through-bore and connected host."],
        "success_criteria": ["The fresh target footprint reaches the reference plane."],
    }


def _copy_payload(expected_count: int) -> dict[str, Any]:
    return {
        "task_summary": "Create one translated copy of the component.",
        "obligations": [
            _obligation(
                f"Create {expected_count} translated component copy/copies.",
                [
                    {
                        "predicate_id": "identity",
                        "predicate": "component_identity",
                        "parameters": {
                            "action": "copy",
                            "expected_count": expected_count,
                        },
                    }
                ],
            )
        ],
        "steps": [
            {
                "step_id": "copy-component",
                "operation": "copy",
                "target_description": "The only source component.",
                "target_selector": {
                    "kind": "solid",
                    "scope": "single",
                    "rank_by": "largest_volume",
                },
                "parameters": {"translations_xyz_mm": [[20.0, 0.0, 0.0]]},
                "obligation_ids": ["O1"],
                "rationale": "A rigid translation must preserve component geometry.",
            }
        ],
        "constraints": ["Keep the source component."],
        "success_criteria": ["The declared identity/count predicate passes."],
    }


def _synthetic_controls() -> list[dict[str, Any]]:
    source_dir = OUTPUT / "sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"require_obligation_ledger": True, "source_only": True}

    opening_source = source_dir / "opening.step"
    cq.exporters.export(cq.Workplane("XY").box(40, 30, 10), str(opening_source))
    opening = _run(
        label="bounded-opening",
        task=EditTask(
            request_id="synthetic-bounded-opening",
            instruction="Create a rounded rectangular opening in the lower back.",
            step_path=opening_source,
            metadata=metadata,
        ),
        payload=_opening_payload(),
        expected_complete=True,
    )

    level_source = source_dir / "level.step"
    base = cq.Solid.makeBox(10, 20, 10, cq.Vector(-5, -10, -5))
    recess = cq.Solid.makeBox(2, 8, 6, cq.Vector(3, -4, -3))
    bore = cq.Solid.makeCylinder(
        1,
        12,
        cq.Vector(-6, 0, 0),
        cq.Vector(1, 0, 0),
    )
    cq.exporters.export(base.cut(recess).cut(bore), str(level_source))
    level = _run(
        label="reference-level",
        task=EditTask(
            request_id="synthetic-reference-level",
            instruction="Level the recessed face with its adjacent reference face.",
            step_path=level_source,
            metadata=metadata,
        ),
        payload=_level_payload(),
        expected_complete=True,
    )

    copy_source = source_dir / "copy.step"
    cq.exporters.export(
        cq.Solid.makeBox(4, 6, 8, cq.Vector(-2, -3, -4)),
        str(copy_source),
    )
    copy = _run(
        label="component-copy",
        task=EditTask(
            request_id="synthetic-component-copy",
            instruction="Create one translated copy of the component.",
            step_path=copy_source,
            metadata=metadata,
        ),
        payload=_copy_payload(1),
        expected_complete=True,
    )
    mismatch = _run(
        label="component-count-mismatch",
        task=EditTask(
            request_id="synthetic-component-count-mismatch",
            instruction="Create two translated copies of the component.",
            step_path=copy_source,
            metadata=metadata,
        ),
        payload=_copy_payload(2),
        expected_complete=False,
        render=False,
    )
    mismatch["negative_control"] = True
    mismatch["expected_behavior"] = (
        "valid execution retained; request_complete false; predicate_failed recorded"
    )
    return [opening, level, copy, mismatch]


def main() -> None:
    summary_path = OUTPUT / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to replace frozen summary: {summary_path}")
    payload = {
        "experiment": "milestone19_semantic_certification_v1",
        "protocol": (
            "one source-only real mechanism replay plus synthetic causal controls; "
            "no ground-truth geometry"
        ),
        "candidate_freeze_precedes_any_reference_access": True,
        "ground_truth_opened": False,
        "public_interface": "Harness.run(EditTask, output_dir) -> HarnessResult",
        "decision_rule": (
            "request_complete iff execution is complete, every plan step is claimed, "
            "every obligation is executed, deterministic checks pass, and every hard "
            "semantic predicate passes"
        ),
        "predicate_families": [
            "feature_exists_in_region",
            "reference_relation",
            "bounded_semantic_diff",
            "component_identity",
        ],
        "coffee": _coffee_control(),
        "controls": _synthetic_controls(),
    }
    _write_json(summary_path, payload)
    print(summary_path)


if __name__ == "__main__":
    main()
