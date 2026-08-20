"""Split the eleven holds and freshly probe the all-edge fillet failure."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessStatus,
    PlannerMetadata,
)
from src.harnesses.neuralcad.executor import _import_root
from src.harnesses.neuralcad.trace import file_sha256, harness_code_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT
    / "experiments/guard_hold_diagnosis/artifacts"
    / "milestone20b_guard_hold_fillet_diagnosis_v1"
)
M20_SUMMARY = (
    REPO_ROOT
    / "experiments/certification_repair_replay/artifacts"
    / "milestone20_certification_repair_replay_v1/summary.json"
)
FILLET_SOURCE = (
    REPO_ROOT
    / "data/edit_192_external/breps"
    / "F332D3FXML85WLR2_1769424114.3880424.step"
)
FILLET_REQUEST = "Add rounds to all edges of the part. R=0,2mm"
RADIUS_SWEEP = (
    0.2001,
    0.20001,
    0.200001,
    0.2,
    0.199999,
    0.19999,
    0.1999,
    0.199,
    0.198,
    0.15,
    0.1,
    0.075,
    0.05,
)


HOLD_EXPLANATIONS: dict[str, dict[str, str]] = {
    "Platform lightening-hole pattern": {
        "group": "design_choice",
        "system_knows": (
            "The cylindrical-cut and pattern hands exist, and the platform region "
            "is broadly visible."
        ),
        "specific_blocker": (
            "The request delegates count and distribution to the editor; geometry "
            "does not determine one pattern, spacing, or boundary margin."
        ),
        "unlock": (
            "Route two or three bounded layouts or ask once, then certify count, "
            "spacing, coverage, and margins."
        ),
        "image_source": (
            "reports/openai-loop-v1/assets/platform/source_views/00_toprightiso.png"
        ),
    },
    "Spanner cutout shallowing": {
        "group": "semantic_grounding",
        "system_knows": (
            "The 10 mm change, 20 mm jaw spacing, and offset/level hands are explicit."
        ),
        "specific_blocker": (
            "The system has not robustly bound 'main cutout' to the editable face "
            "and paired that face with the two jaw-spacing reference surfaces."
        ),
        "unlock": (
            "Focus the cutout, bind the face pair as one spacing relation, and check "
            "both the 10 mm move and retained 20 mm opening."
        ),
        "image_source": (
            "reports/openai-loop-v1/assets/spanner/source_views/00_toprightiso.png"
        ),
    },
    "Bearing pin": {
        "group": "design_choice",
        "system_knows": (
            "The coaxial bearing bores are detectable and the typed pin hand executes."
        ),
        "specific_blocker": (
            "Pin protrusion, running clearance, and retention are not specified; "
            "several mechanically different pins satisfy 'able to rotate'."
        ),
        "unlock": (
            "Ask for the fit policy or route bounded pin-length/clearance variants, "
            "then verify rotational clearance and retention."
        ),
        "image_source": (
            "experiments/typed_execution/artifacts/run_v1/views/"
            "bearing-pin/source/00_toprightiso.png"
        ),
    },
    "Missing blade-edge radius": {
        "group": "semantic_grounding",
        "system_knows": (
            "R6.35 mm is explicit and the fillet hand can execute once an edge is bound."
        ),
        "specific_blocker": (
            "The intended edge is defined relationally: the one long blade edge that "
            "does not match already rounded peers. That target partition is not stable."
        ),
        "unlock": (
            "Compare the long-edge family against rounded counterparts and lock the "
            "single unmatched edge before execution."
        ),
        "image_source": (
            "experiments/typed_execution/artifacts/run_v1/views/"
            "blade-fillet/source/00_toprightiso.png"
        ),
    },
    "Opposite contour-matched covers": {
        "group": "missing_hand",
        "system_knows": (
            "The central part, opposite sides, flush relation, and 2.54 mm thickness "
            "are described."
        ),
        "specific_blocker": (
            "The catalog cannot yet extract an arbitrary history-free outer contour "
            "from the solid and reconstruct two matching cover profiles."
        ),
        "unlock": (
            "Add one history-free contour-extraction/reconstruction hand, then reuse "
            "existing extrusion, copy, opposite-side, and flush relations."
        ),
        "image_source": (
            "reports/openai-loop-v1/assets/covers/source_views/00_toprightiso.png"
        ),
    },
    "Nozzle threaded-end shortening": {
        "group": "semantic_grounding",
        "system_knows": (
            "The 1 mm amount and terminal-face offset hand are already available."
        ),
        "specific_blocker": (
            "The neutral assembly geometry does not reliably identify which component "
            "is the Volcano nozzle and which terminal face belongs to its threaded area."
        ),
        "unlock": (
            "Bind component identity plus the threaded terminal region with a focused "
            "view or assembly metadata, then offset only that face."
        ),
        "image_source": "reports/milestone11a-offline-replay/assets/nozzle-source-top.png",
    },
    "Whistle opposite-side rounding": {
        "group": "semantic_grounding",
        "system_knows": (
            "The finish-copy hand exists and the request explicitly says to match the "
            "already rounded side."
        ),
        "specific_blocker": (
            "The missing-side edge family is not yet paired deterministically with its "
            "finished-side radius family across the whistle body."
        ),
        "unlock": (
            "Create a bounded opposite-side correspondence between support faces and "
            "edge families, then copy and verify the matched radii."
        ),
        "image_source": "reports/finish-obligation-pipeline-v6/assets/source-iso.png",
    },
    "Bracket hole-edge chamfers": {
        "group": "semantic_grounding",
        "system_knows": (
            "The 0.2 mm chamfer amount and chamfer hand are both available."
        ),
        "specific_blocker": (
            "The target means every boundary edge of the fitting holes, not every "
            "circular edge; the complete hole-edge set has not been locked."
        ),
        "unlock": (
            "Classify cylindrical through-hole faces, derive their boundary-edge "
            "partition, and require zero missed or extra edges."
        ),
        "image_source": (
            "reports/active-perception-round3-grounded-planning-v1/assets/"
            "bracket-hole-chamfer-r3-focus-01.png"
        ),
    },
    "Front black-lever extension": {
        "group": "semantic_grounding",
        "system_knows": ("The 50 mm extension and face-offset hand are explicit."),
        "specific_blocker": (
            "Neutral STEP renders omit the black appearance cue, so the lever component "
            "and its front-projecting terminal face are not reliably identified."
        ),
        "unlock": (
            "Use component/appearance metadata when present or focus and confirm the "
            "front-projecting lever by spatial role."
        ),
        "image_source": "reports/milestone11a-offline-replay/assets/lever-source-top.png",
    },
    "Front-panel button pair": {
        "group": "design_choice",
        "system_knows": (
            "The copy/translate hands exist and the request requires exactly two copies."
        ),
        "specific_blocker": (
            "The existing button and front-panel frame need semantic identity, while "
            "'approximately equally distanced' does not specify one exact spacing."
        ),
        "unlock": (
            "Lock the source button and panel, then inherit measured spacing or route a "
            "small set of symmetric spacing variants."
        ),
        "image_source": "reports/milestone11a-offline-replay/assets/button-source-front.png",
    },
    "Coffee-machine lower-back opening": {
        "group": "design_choice",
        "system_knows": (
            "The rear plate can now be localized and the 200 x 100 x 30 mm rounded cut "
            "with R10 corners is executable."
        ),
        "specific_blocker": (
            "'More or less equally distanced from bottom and sides' has no unique anchor; "
            "the earlier certified opening omitted this second request clause."
        ),
        "unlock": (
            "Freeze the margin clause in the obligation ledger, route bounded placement "
            "variants, and certify measured bottom/side margins."
        ),
        "image_source": "reports/edit-failure-root-cause-v1/assets/coffee-source-back.png",
    },
}


class AllEdgeRetryPlanner:
    """Bind the explicit all-edge request to the immutable source inventory."""

    name = "fresh-all-edge-r02-retry-probe"
    metadata = PlannerMetadata(model=name)

    def propose(self, task, snapshot, feedback):
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Apply R0.2 mm to every source edge.",
            "steps": [
                {
                    "step_id": "fillet-all",
                    "operation": "fillet_edges",
                    "target_handles": [
                        feature.handle
                        for feature in snapshot.features
                        if feature.kind == "edge"
                    ],
                    "parameters": {"radius_mm": 0.2},
                }
            ],
            "invariants": ["Keep one valid source solid."],
            "success_criteria": ["Every source edge has the requested R0.2 mm."],
        }


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected object in {path}")
    return value


def _attempt_fillet(owner: Any, radius: float, edges: list[Any]) -> dict[str, Any]:
    try:
        candidate = owner.fillet(radius, edges)
        valid = bool(candidate.isValid())
        return {
            "radius_mm": radius,
            "valid": valid,
            "face_count": len(candidate.Faces()),
            "error": None if valid else "kernel_returned_invalid_shape",
        }
    except Exception as exc:  # noqa: BLE001 - raw kernel evidence is the result
        return {
            "radius_mm": radius,
            "valid": False,
            "face_count": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _run_fillet_diagnostic() -> dict[str, Any]:
    run_dir = ARTIFACT / "all-edge-retry"
    task = EditTask(
        request_id="F332D3FXML85WLR2_1769424096.996583",
        instruction=FILLET_REQUEST,
        step_path=FILLET_SOURCE,
    )
    result = Harness(
        planner=AllEdgeRetryPlanner(),
        execute=True,
        max_attempts=1,
    ).run(task, run_dir)
    if result.status != HarnessStatus.FAILED or result.failure_stage != "execution":
        raise RuntimeError(
            "The all-edge control no longer reproduces its kernel failure"
        )
    failure = _read(run_dir / "execution_failure.json")
    attempts = failure.get("kernel_attempts")
    if not isinstance(attempts, list):
        raise RuntimeError("Fresh failure did not preserve kernel attempts")

    imported = _import_root(FILLET_SOURCE)
    solids = list(imported.Solids())
    if len(solids) != 1:
        raise RuntimeError(f"Expected one source solid, found {len(solids)}")
    owner = solids[0]
    edges = list(owner.Edges())
    radius_sweep = [_attempt_fillet(owner, radius, edges) for radius in RADIUS_SWEEP]
    individual = [_attempt_fillet(owner, 0.2, [edge]) for edge in edges]
    failed_individual = sum(not item["valid"] for item in individual)

    return {
        "instruction": FILLET_REQUEST,
        "source_step": str(FILLET_SOURCE.relative_to(REPO_ROOT)),
        "source_sha256": file_sha256(FILLET_SOURCE),
        "source_edge_count": len(edges),
        "fresh_harness_status": result.status.value,
        "failure_stage": result.failure_stage,
        "error": result.error,
        "kernel_attempts": attempts,
        "radius_sweep": radius_sweep,
        "individually_failed_at_requested_radius": failed_individual,
        "individually_passed_at_requested_radius": len(edges) - failed_individual,
        "retry_policy": (
            "The executor already tries the requested radius plus four downward "
            "perturbations bounded to 1%. Every attempt is validated and traced."
        ),
        "diagnosis": (
            "Small numerical jitter does not repair this topology. A much smaller "
            "radius succeeds, but silently substituting it would violate R0.2 mm."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if ARTIFACT.exists():
        if not args.replace:
            raise FileExistsError(f"Refusing to replace frozen artifact: {ARTIFACT}")
        shutil.rmtree(ARTIFACT)
    ARTIFACT.mkdir(parents=True)

    m20 = _read(M20_SUMMARY)
    frozen_holds = [
        item
        for item in m20["guards"]
        if item["current_terminal_category"] == "planner_grounding"
    ]
    holds: list[dict[str, Any]] = []
    for item in frozen_holds:
        explanation = HOLD_EXPLANATIONS.get(item["label"])
        if explanation is None:
            raise RuntimeError(f"Missing explicit explanation for {item['label']}")
        holds.append(
            {
                "batch": item["batch"],
                "request_id": item["request_id"],
                "label": item["label"],
                "instruction": item["instruction"],
                "historical_status": item["history_status"],
                "blocking_obligations": item["blocking_obligations"],
                **explanation,
            }
        )
    counts = dict(Counter(item["group"] for item in holds))
    summary = {
        "experiment": "milestone20b-guard-hold-fillet-diagnosis-v1",
        "ground_truth_opened": False,
        "model_calls_made": 0,
        "harness_code_sha256": harness_code_sha256(),
        "source_m20_summary_sha256": file_sha256(M20_SUMMARY),
        "hold_count": len(holds),
        "hold_group_counts": counts,
        "holds": holds,
        "fillet_diagnostic": _run_fillet_diagnostic(),
        "conclusion": (
            "Ten of eleven holds occur before the hand: four require a bounded human "
            "or variant choice and six require semantic target/reference grounding. "
            "Only contour-matched covers currently lack the core CAD hand."
        ),
    }
    (ARTIFACT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "artifact": str(ARTIFACT),
                "holds": len(holds),
                "groups": counts,
                "fillet_attempts": len(summary["fillet_diagnostic"]["kernel_attempts"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
