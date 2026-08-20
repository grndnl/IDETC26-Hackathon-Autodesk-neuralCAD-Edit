"""Run one bounded repair control and normalize the 16 frozen guard traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad import (
    CertificationStatus,
    EditTask,
    Harness,
    HarnessStatus,
    PlannerMetadata,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256, harness_code_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT
    / "experiments/certification_repair_replay/artifacts"
    / "milestone20_certification_repair_replay_v1"
)
GUARDS = (
    REPO_ROOT
    / "experiments/semantic_coverage/artifacts"
    / "milestone18_semantic_coverage_v1/regression_guard_manifest.json"
)
COVERAGE = (
    REPO_ROOT
    / "experiments/semantic_coverage/artifacts"
    / "milestone18_semantic_coverage_v1/coverage.json"
)
ROPE_REQUEST_ID = "F332D3FXML85WLR2_1770208371.265217"
KERNEL_REQUEST_ID = "F332D3FXML85WLR2_1769424096.996583"
ROPE_SOURCE = (
    REPO_ROOT
    / "data/edit_192_external/breps"
    / "F332D3FXML85WLR2_1770208378.8323517.step"
)

SEMANTIC_PREDICATE_ALIASES = {
    "created_feature_present": "feature_exists_in_region",
    "reference_plane_reached": "reference_relation",
    "no_collateral_change": "bounded_semantic_diff",
    "component_presence": "component_identity",
    "repeat_count_and_transform": "component_identity",
}


class RepairControlPlanner:
    name = "deterministic-certification-repair-control"
    metadata = PlannerMetadata(model=name)

    def __init__(self) -> None:
        self.calls = 0

    def propose(self, task, snapshot, feedback):
        self.calls += 1
        translations = (
            [[20.0, 0.0, 0.0], [40.0, 0.0, 0.0]] if feedback else [[20.0, 0.0, 0.0]]
        )
        return {
            "task_summary": task.instruction,
            "obligations": [
                {
                    "obligation_id": "O1",
                    "requirement": "Create exactly two translated copies.",
                    "required_predicates": [
                        {
                            "predicate_id": "identity-count",
                            "predicate": "component_identity",
                            "parameters": {"action": "copy", "expected_count": 2},
                        }
                    ],
                }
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
                    "parameters": {"translations_xyz_mm": translations},
                    "obligation_ids": ["O1"],
                    "rationale": "Use deterministic translated copies.",
                }
            ],
            "constraints": ["Preserve the source component."],
            "success_criteria": ["Exactly two identical copies exist."],
        }


class RopeRingPlanner:
    name = "analyst-frozen-rope-ring-certification-replay"
    metadata = PlannerMetadata(model=name)

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": task.instruction,
            "obligations": [
                {
                    "obligation_id": "O1",
                    "requirement": (
                        "Construct the dimensioned open rope ring, attach it to the "
                        "large whistle body, and preserve its opening."
                    ),
                    "required_predicates": [
                        {
                            "predicate_id": "attached-ring-exists",
                            "predicate": "feature_exists_in_region",
                            "parameters": {"feature_kind": "attached_ring"},
                        }
                    ],
                }
            ],
            "steps": [
                {
                    "step_id": "attach-rope-ring",
                    "operation": "construct_and_attach",
                    "target_description": (
                        "Previously analyst-frozen rear planar end face of the "
                        "larger whistle body."
                    ),
                    "target_selector": {
                        "kind": "face",
                        "scope": "single",
                        "geometry_type": "PLANE",
                        "center_near_xyz_mm": [0.0, 260.0, -380.0],
                        "center_tolerance_mm": 0.1,
                    },
                    "parameters": {
                        "feature": {
                            "kind": "ring",
                            "outer_diameter_mm": 40.0,
                            "inner_diameter_mm": 20.0,
                            "thickness_mm": 30.0,
                        },
                        "placement": {
                            "anchor": "face_center",
                            "axis": "global_y",
                            "contact": "embedded",
                            "embed_depth_mm": 1.0,
                            "offset_uv_mm": [0.0, 0.0],
                            "side": "outward",
                        },
                    },
                    "obligation_ids": ["O1"],
                    "rationale": (
                        "Replay the existing attached-feature mechanism with an "
                        "explicit request-level predicate."
                    ),
                }
            ],
            "constraints": [
                "Preserve the 40/20/30 mm request dimensions.",
                "Preserve the concentric opening and one connected whistle solid.",
            ],
            "success_criteria": [
                "The ring is attached, open, dimensionally exact, and source-bound."
            ],
            "assumptions": [
                "A declared 1 mm embed realizes attachment instead of zero-volume tangency."
            ],
        }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected object in {path}")
    return value


def _canonical_sha(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _repo_relative_paths(value: Any) -> Any:
    """Make repository-owned paths portable before freezing the summary."""
    if isinstance(value, dict):
        return {key: _repo_relative_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_repo_relative_paths(item) for item in value]
    if not isinstance(value, str):
        return value
    path = Path(value)
    if not path.is_absolute():
        return value
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        pass
    data_root = (REPO_ROOT / "data").resolve()
    try:
        return str(Path("data") / path.resolve().relative_to(data_root))
    except ValueError:
        return value


def _run_repair_control() -> dict[str, Any]:
    root = ARTIFACT / "repair-control"
    source = root / "source.step"
    root.mkdir(parents=True)
    cq.exporters.export(
        cq.Solid.makeBox(4, 6, 8, cq.Vector(-2, -3, -4)),
        str(source),
    )
    planner = RepairControlPlanner()
    task = EditTask(
        request_id="m20-two-copy-repair-control",
        instruction="Create exactly two translated copies of the component.",
        step_path=source,
        metadata={"require_obligation_ledger": True},
    )
    result = Harness(
        planner=planner,
        execute=True,
        certification_repair=True,
        max_attempts=3,
    ).run(task, root / "run")
    if result.status != HarnessStatus.EXECUTED or result.certification is None:
        raise RuntimeError(result.error or "Repair control did not execute")
    if result.certification.status != CertificationStatus.CERTIFIED:
        raise RuntimeError("Repair control did not become certified")
    if len(result.certification_attempts) != 2:
        raise RuntimeError("Repair control did not preserve exactly two candidates")

    first, second = result.certification_attempts
    render_paths = {
        "source": source,
        "first": Path(first.candidate_step_path),
        "second": Path(second.candidate_step_path),
    }
    views: dict[str, dict[str, str]] = {}
    for label, path in render_paths.items():
        packet = build_grounded_view_packet(
            EditTask(
                request_id=f"repair-{label}",
                instruction=task.instruction,
                step_path=path,
            ),
            canonical_camera_set(),
            root / f"views/{label}",
            marker_mode="none",
            width=800,
            height=800,
        )
        views[label] = {
            "iso": packet.views[0].plain_path,
            "top": packet.views[3].plain_path,
        }

    feedback = first.repair_feedback[0]
    return {
        "request": task.instruction,
        "planner_calls": planner.calls,
        "first": first.model_dump(mode="json"),
        "second": second.model_dump(mode="json"),
        "feedback": feedback.model_dump(mode="json"),
        "views": views,
        "final_output_solids": result.execution.output_solids
        if result.execution is not None
        else None,
    }


def _run_rope_guard(instruction: str) -> dict[str, Any]:
    root = ARTIFACT / "rope-ring-fresh"
    task = EditTask(
        request_id=ROPE_REQUEST_ID,
        instruction=instruction,
        step_path=ROPE_SOURCE,
        metadata={"require_obligation_ledger": True},
    )
    result = Harness(
        planner=RopeRingPlanner(),
        execute=True,
        max_attempts=1,
    ).run(task, root / "run")
    if result.status != HarnessStatus.EXECUTED or result.certification is None:
        raise RuntimeError(result.error or "Rope-ring guard did not execute")
    if result.certification.status != CertificationStatus.CERTIFIED:
        raise RuntimeError("Rope-ring guard did not certify")
    if result.execution is None:
        raise RuntimeError("Rope-ring guard lacks execution evidence")

    views: dict[str, dict[str, str]] = {}
    for label, path in {
        "source": ROPE_SOURCE,
        "candidate": Path(result.execution.output_step_path),
    }.items():
        packet = build_grounded_view_packet(
            EditTask(
                request_id=f"rope-{label}",
                instruction=instruction,
                step_path=path,
            ),
            canonical_camera_set(),
            root / f"views/{label}",
            marker_mode="none",
            width=900,
            height=900,
        )
        views[label] = {
            "iso": packet.views[0].plain_path,
            "top": packet.views[3].plain_path,
        }

    return {
        "status": result.status.value,
        "certification": result.certification.model_dump(mode="json"),
        "execution": result.execution.model_dump(mode="json"),
        "views": views,
        "target_policy": "prior_analyst_frozen_postdiagnosis",
        "ground_truth_opened": False,
    }


def _classify_guards(
    guard_manifest: dict[str, Any],
    coverage: dict[str, Any],
    rope_run: dict[str, Any],
) -> list[dict[str, Any]]:
    records = {item["request_id"]: item for item in coverage["records"]}
    normalized: list[dict[str, Any]] = []
    for guard in guard_manifest["cases"]:
        record = records[guard["request_id"]]
        blocking = [
            {
                "obligation_id": obligation["obligation_id"],
                "grounding_status": obligation["grounding_status"],
                "hand_status": obligation["hand_status"],
                "grounding_method": obligation["grounding_method"],
            }
            for obligation in record["obligations"]
            if obligation["grounding_status"] != "available"
            or obligation["hand_status"] != "available"
        ]
        semantic_paths = {
            obligation["obligation_id"]: sorted(
                {
                    SEMANTIC_PREDICATE_ALIASES[predicate]
                    for predicate in obligation["predicates"]
                    if predicate in SEMANTIC_PREDICATE_ALIASES
                }
            )
            for obligation in record["obligations"]
        }
        obligations_without_semantic_path = sorted(
            obligation_id
            for obligation_id, predicates in semantic_paths.items()
            if not predicates
        )

        if blocking:
            category = "planner_grounding"
            reason = (
                "At least one frozen obligation still lacks stable target grounding, "
                "a complete hand, or a bounded design choice."
            )
            evidence_mode = "normalized_frozen_trace"
        elif guard["request_id"] == KERNEL_REQUEST_ID:
            category = "kernel_failure"
            reason = (
                "The complete exact all-edge plan reaches OpenCascade and fails before "
                "a candidate can be certified."
            )
            evidence_mode = "normalized_frozen_trace"
        elif guard["request_id"] == ROPE_REQUEST_ID:
            if rope_run["certification"]["status"] != "certified":
                raise RuntimeError(
                    "Fresh rope-ring evidence disagrees with classification"
                )
            category = "certified_completion"
            reason = (
                "A fresh current-harness replay executes the analyst-frozen target and "
                "passes feature plus deterministic attachment checks."
            )
            evidence_mode = "fresh_current_harness_execution"
        else:
            category = "predicate_hold"
            reason = (
                "Grounding and typed execution exist, but at least one obligation has "
                "no current obligation-addressable semantic predicate."
            )
            evidence_mode = "normalized_frozen_trace"

        evidence_path = REPO_ROOT / guard["evidence_path"]
        normalized.append(
            {
                **guard,
                "instruction": record["instruction"],
                "catalog_readiness": record["catalog_readiness"],
                "obligations": record["obligations"],
                "current_terminal_category": category,
                "classification_reason": reason,
                "blocking_obligations": blocking,
                "semantic_paths": semantic_paths,
                "obligations_without_semantic_path": obligations_without_semantic_path,
                "evidence_mode": evidence_mode,
                "evidence_exists": evidence_path.is_file(),
                "evidence_sha256": file_sha256(evidence_path),
            }
        )
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if ARTIFACT.exists():
        if not args.replace:
            raise FileExistsError(f"Refusing to replace frozen artifact: {ARTIFACT}")
        shutil.rmtree(ARTIFACT)
    ARTIFACT.mkdir(parents=True)

    guard_manifest = _read_json(GUARDS)
    coverage = _read_json(COVERAGE)
    rope_instruction = next(
        case["instruction"]
        for case in coverage["records"]
        if case["request_id"] == ROPE_REQUEST_ID
    )
    repair = _run_repair_control()
    rope = _run_rope_guard(rope_instruction)
    guards = _classify_guards(guard_manifest, coverage, rope)
    counts = dict(Counter(item["current_terminal_category"] for item in guards))
    summary = _repo_relative_paths(
        {
            "experiment": "milestone20-certification-repair-replay-v1",
            "run_kind": "one_fresh_repair_control_plus_16_case_trace_replay",
            "interpretation_limit": (
                "Only the repair control and rope-ring guard are fresh CAD executions. "
                "The remaining 15 guard rows normalize frozen historical evidence; they "
                "are not regenerated model outputs."
            ),
            "ground_truth_opened": False,
            "model_calls_made": 0,
            "harness_code_sha256": harness_code_sha256(),
            "guard_manifest_sha256": _canonical_sha(guard_manifest),
            "guard_manifest_file_sha256": file_sha256(GUARDS),
            "coverage_file_sha256": file_sha256(COVERAGE),
            "repair_control": repair,
            "rope_ring_fresh_guard": rope,
            "guard_count": len(guards),
            "category_counts": counts,
            "guards": guards,
        }
    )
    (ARTIFACT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"artifact": str(ARTIFACT), **counts}, indent=2))


if __name__ == "__main__":
    main()
