#!/usr/bin/env python3
"""Consolidate the frozen M28 breadth run with M29-M30 targeted evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any


BASE_LAYER = {
    "candidate_produced_uncertified": "completed",
    "design_choice_or_missing_request_detail": "intent",
    "execution_safety_guard": "hand",
    "geometric_precondition": "hand",
    "kernel_feasibility": "hand",
    "planner_feature_contract": "compiler",
    "planner_schema_or_parameter_contract": "compiler",
    "planner_target_lock_mismatch": "compiler",
    "planner_target_operation_mismatch": "compiler",
    "semantic_candidate_recall": "eye",
    "semantic_target_coverage": "eye",
}

LAYER_OVERRIDES = {
    "3YH2WFSRM22W7DKT_1769773134.1453462": "completed",
    "3YH2WFSRM22W7DKT_1769177020.525719": "hand",
    "F332D3FXML85WLR2_1769607142.566352": "eye",
    "F332D3FXML85WLR2_1770204696.542443": "hand",
    "F332D3FXML85WLR2_1770208371.265217": "eye",
    "4S7JQK6ZQMAD25GL_1758863286.214549": "hand",
    "4S7JQK6ZQMAD25GL_1758863403.376244": "hand",
    "SUJ2G2UMJQR7PMBX_1759209987.785593": "hand",
    "3YH2WFSRM22W7DKT_1769779150.98797": "eye",
    "SUJ2G2UMJQR7PMBX_1759203600.26663": "hand",
}

TITLES = {
    "1769773134.1453462": "Red-platform relief holes",
    "1769773335.525203": "Retaining heads on long pins",
    "1769773481.491738": "Link-arm long-hole profile",
    "1770166308.11235": "Spanner cutout depth",
    "1770166901.871316": "Cylindrical hole to hex through-cut",
    "1770167800.9857888": "Symmetric plateau and TOP text",
    "1769176912.388391": "Bearing pin",
    "1769177020.525719": "Weight-reduction cutouts",
    "1769177116.6129558": "Hook locking mechanism",
    "1770204558.429523": "Blade missing-edge radius",
    "1770204696.542443": "Two contour-matched covers",
    "1769607142.566352": "Third rotor blade",
    "1770169445.8914912": "Heatbreak lower chamfer",
    "1770169718.2982779": "Nozzle height reduction",
    "1770169975.851399": "Cyclops four-point mount",
    "1770208282.204381": "Whistle missing-side rounding",
    "1770208371.265217": "Whistle rope ring",
    "1770208398.300075": "Whistle symmetric refinish",
    "1758875163.609787": "Bracket hole chamfers",
    "1758873912.731081": "Bracket support rib",
    "1758874422.1403751": "Bracket connecting hole and grooves",
    "1770174133.012106": "Coffee-machine black lever",
    "1770174308.67968": "Coffee-machine button pair",
    "1770174519.556716": "Coffee-machine lower-back opening",
    "1758863141.735564": "Mouse wheel-slot fillet",
    "1758863286.214549": "Mouse click-button pair",
    "1758863403.376244": "Mouse sliding switch",
    "1759209917.917027": "Front-center fillet to chamfer",
    "1759209987.785593": "Round gear edges to spur teeth",
    "1759210049.432666": "Flower drive to hex drive",
    "1769174947.8063738": "Mirror and merge",
    "1769175216.745646": "Bearing plus seven radial copies",
    "1769175629.871246": "Four pot cylinders and supports",
    "1769424096.996583": "All-edge R0.2 rounding",
    "1770205912.1187751": "Perimeter flange and four holes",
    "1770206307.074256": "Scale, draft, rounds, and bosses",
    "1759203600.26663": "Radiator inlet and outlet ports",
    "1759203664.9815512": "Radiator top/bottom slot pattern",
    "1759203739.2515829": "Radiator filling system and cap",
    "1758737060.465216": "Vertical slot through-cut",
    "1758737118.288898": "Insert screws in both holes",
    "1758737238.499021": "Top-mounted fixation rod",
    "1770171470.1448698": "Frame height increase",
    "1770171700.697783": "Replace largest frame radius",
    "1770172545.5244548": "Bottom support step",
    "1769779150.98797": "Copy stand, remove cordholder, trim feet",
    "1769783385.069543": "Remove handle-coffeepot collision",
    "1769782403.586036": "Europlug replacement",
}

QUALITY = {
    "B7A2N74ZJBF9MZHU_1770169445.8914912": "plausible",
    "B7A2N74ZJBF9MZHU_1770169718.2982779": "plausible",
    "B7A2N74ZJBF9MZHU_1770169975.851399": "strong",
    "ZK22J6VYRKQ2RTFD_1758875163.609787": "alternate",
    "B7A2N74ZJBF9MZHU_1770174133.012106": "strong",
    "4S7JQK6ZQMAD25GL_1758863141.735564": "strong",
    "SUJ2G2UMJQR7PMBX_1759209917.917027": "strong",
    "SUJ2G2UMJQR7PMBX_1759210049.432666": "strong",
    "F332D3FXML85WLR2_1769424096.996583": "strong",
    "F332D3FXML85WLR2_1770205912.1187751": "strong",
    "B7A2N74ZJBF9MZHU_1770171470.1448698": "strong",
    "3YH2WFSRM22W7DKT_1769773134.1453462": "alternate",
    "F332D3FXML85WLR2_1770208371.265217": "unresolved",
    "F332D3FXML85WLR2_1770204696.542443": "reject",
}

OUTCOME_NOTES = {
    "3YH2WFSRM22W7DKT_1769773134.1453462": (
        "Valid two-solid candidate with four through-holes per platform. The request "
        "delegates count; the human reference chose a denser pattern."
    ),
    "3YH2WFSRM22W7DKT_1769177020.525719": (
        "Three bounded cutout variants reached execution; none produced hard-valid geometry."
    ),
    "3YH2WFSRM22W7DKT_1769773481.491738": (
        "The planner still oscillates between geometry-grounded and unresolved-choice contracts."
    ),
    "F332D3FXML85WLR2_1769607142.566352": (
        "Planning cleared, but the central 0.42 mm overlap region was not source-grounded."
    ),
    "F332D3FXML85WLR2_1770204696.542443": (
        "A valid STEP was produced, but the offsets do not close the requested outer contour; "
        "post-hoc visual review rejects it."
    ),
    "F332D3FXML85WLR2_1770208371.265217": (
        "A connected ring was built on the broad side face. The human edit uses the tail face, "
        "so target grounding remains unresolved."
    ),
    "3YH2WFSRM22W7DKT_1769174947.8063738": (
        "The eye locked a face while the mirror hand requires the owning solid/plane relation."
    ),
    "4S7JQK6ZQMAD25GL_1758863286.214549": (
        "Host-frame alignment is fixed; the declared button footprint does not fit the selected host."
    ),
    "4S7JQK6ZQMAD25GL_1758863403.376244": (
        "Host-frame alignment is fixed; the declared switch footprint does not fit the selected host."
    ),
    "SUJ2G2UMJQR7PMBX_1759209987.785593": (
        "The generic polygon-profile hand cannot express a many-tooth spur-gear replacement."
    ),
    "3YH2WFSRM22W7DKT_1769779150.98797": (
        "The cordholder and removable owning component were not grounded, so the multi-step edit stops."
    ),
    "SUJ2G2UMJQR7PMBX_1759203600.26663": (
        "Host-frame alignment is fixed; the ring-like port does not connect to the selected host."
    ),
    "B7A2N74ZJBF9MZHU_1770169445.8914912": (
        "Exact 0.2 mm lower chamfer executes; the edit is too small for whole-assembly visuals and metrics."
    ),
    "B7A2N74ZJBF9MZHU_1770169718.2982779": (
        "The selected threaded terminal shortens exactly 1 mm; global metrics remain nearly blind."
    ),
    "B7A2N74ZJBF9MZHU_1770169975.851399": (
        "The in-scene Aqua reference supplies the four-point pattern; the missing hole is added."
    ),
    "ZK22J6VYRKQ2RTFD_1758875163.609787": (
        "Twelve circular boundaries across six holes are chamfered; the human chose a narrower subset."
    ),
    "B7A2N74ZJBF9MZHU_1770174133.012106": (
        "Appearance-aware grounding selects the black lever and extends its exposed end exactly 50 mm."
    ),
    "4S7JQK6ZQMAD25GL_1758863141.735564": (
        "Twelve wheel-slot edges receive R2 and visually match the requested rounded slot."
    ),
    "SUJ2G2UMJQR7PMBX_1759209917.917027": (
        "The toroidal front-center finish is replaced by a verified 1 mm chamfer; Diff F1 is contradictory."
    ),
    "SUJ2G2UMJQR7PMBX_1759210049.432666": (
        "The flower socket is replaced by six flats while the surrounding spline is preserved."
    ),
    "F332D3FXML85WLR2_1769424096.996583": (
        "Twenty-eight direct and eight induced edges resolve at approximately R0.2; global volume scoring is unstable."
    ),
    "F332D3FXML85WLR2_1770205912.1187751": (
        "The open perimeter flange and four mounting holes execute and match the human reference metrics."
    ),
    "B7A2N74ZJBF9MZHU_1770171470.1448698": (
        "Opposite terminal faces move 2.5 mm each, increasing total height exactly 5 mm."
    ),
}

GENERIC_OUTCOME = {
    "eye": "No acceptable candidate: the existing target, reference, component, or functional region is not reliably grounded.",
    "intent": "No acceptable candidate: the request leaves a design decision that autonomous bounded variants have not resolved.",
    "compiler": "No acceptable candidate: an interpretation exists, but it is not lowered through the typed plan/target contract.",
    "hand": "No acceptable candidate: execution geometry, attachment, feature feasibility, or semantic postcondition fails.",
}

ROUND_BY_LAYER = {"completed": 0, "eye": 1, "hand": 2, "intent": 3, "compiler": 4}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m28-aggregate", type=Path, required=True)
    parser.add_argument("--m28-posthoc", type=Path, required=True)
    parser.add_argument("--m29-contract", type=Path, required=True)
    parser.add_argument("--m29-lever", type=Path, required=True)
    parser.add_argument("--m29-covers-posthoc", type=Path, required=True)
    parser.add_argument("--m30-host", type=Path, required=True)
    parser.add_argument("--m30-plural", type=Path, required=True)
    parser.add_argument("--m30-posthoc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = {
        "m28_aggregate": args.m28_aggregate,
        "m28_posthoc": args.m28_posthoc,
        "m29_contract": args.m29_contract,
        "m29_lever": args.m29_lever,
        "m29_covers_posthoc": args.m29_covers_posthoc,
        "m30_host": args.m30_host,
        "m30_plural": args.m30_plural,
        "m30_posthoc": args.m30_posthoc,
    }
    documents = {name: _read(path) for name, path in inputs.items()}
    records = {
        item["request_id"]: item for item in documents["m28_aggregate"]["records"]
    }
    scores = {item["request_id"]: item for item in documents["m28_posthoc"]["cases"]}
    current = {
        request_id: _baseline_record(item, scores.get(request_id))
        for request_id, item in records.items()
    }

    _apply_contract_overlay(current, documents["m29_contract"])
    _apply_lever_overlay(current, documents["m29_lever"])
    _apply_covers_scores(current, documents["m29_covers_posthoc"])
    _apply_host_overlay(current, documents["m30_host"])
    _apply_plural_overlay(current, documents["m30_plural"])
    _apply_m30_scores(current, documents["m30_posthoc"])

    ordered = list(current.values())
    for index, item in enumerate(ordered, 1):
        item["index"] = index
        item["title"] = TITLES[_suffix(item["request_id"])]
        item["quality"] = QUALITY.get(item["request_id"], "none")
        item["current_layer"] = LAYER_OVERRIDES.get(
            item["request_id"], item["current_layer"]
        )
        item["strategy_round"] = ROUND_BY_LAYER[item["current_layer"]]
        item["outcome"] = OUTCOME_NOTES.get(
            item["request_id"],
            GENERIC_OUTCOME.get(item["current_layer"], "Credible candidate available."),
        )
        item["acceptable_candidate"] = item["quality"] in {
            "strong",
            "plausible",
            "alternate",
        }

    layer_counts = Counter(item["current_layer"] for item in ordered)
    quality_counts = Counter(item["quality"] for item in ordered)
    candidate_count = sum(item["candidate_available"] for item in ordered)
    output: dict[str, Any] = {
        "title": "Public-48 current status and strategy ledger",
        "scope": (
            "M28 full-run baseline plus source-only M29-M30 targeted overlays; not a fresh "
            "single-protocol run of the latest harness"
        ),
        "request_count": len(ordered),
        "candidate_available_count": candidate_count,
        "acceptable_candidate_count": sum(
            item["acceptable_candidate"] for item in ordered
        ),
        "layer_counts": dict(sorted(layer_counts.items())),
        "quality_counts": dict(sorted(quality_counts.items())),
        "source_artifacts": {
            name: {"path": str(path), "sha256": _file_sha256(path)}
            for name, path in inputs.items()
        },
        "records": ordered,
    }
    output["ledger_sha256"] = _canonical_sha256(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _baseline_record(
    record: dict[str, Any], score: dict[str, Any] | None
) -> dict[str, Any]:
    current_layer = BASE_LAYER[record["causal_class"]]
    candidate_available = bool(record.get("candidate_step"))
    return {
        "batch": record["batch"],
        "request_id": record["request_id"],
        "instruction": record["instruction"],
        "baseline": {
            "causal_class": record["causal_class"],
            "failure_stage": record.get("failure_stage"),
            "status": record["status"],
            "candidate_available": candidate_available,
        },
        "current_layer": current_layer,
        "current_stage": record.get("failure_stage")
        or ("candidate" if candidate_available else None),
        "current_status": record["status"],
        "current_error": record.get("error"),
        "candidate_available": candidate_available,
        "evidence_revision": "M28 full 48-case pass",
        "operations": score.get("operations", [])
        if score
        else record.get("plan_operations", []),
        "scores": _score_block(score),
    }


def _apply_contract_overlay(
    current: dict[str, dict[str, Any]], summary: dict[str, Any]
) -> None:
    for overlay in summary["records"]:
        item = current[overlay["request_id"]]
        item.update(
            current_stage=overlay["best_stage"],
            current_status=overlay["best_status"],
            current_error=overlay["best_error"],
            candidate_available=overlay["candidate_produced"],
            evidence_revision="M29 contract-recovery replay",
            operations=overlay["plan_operations"],
        )
        item["current_layer"] = BASE_LAYER.get(
            overlay["best_cause"], item["current_layer"]
        )


def _apply_lever_overlay(
    current: dict[str, dict[str, Any]], posthoc: dict[str, Any]
) -> None:
    item = current[posthoc["request_id"]]
    item.update(
        current_layer="completed",
        current_stage="candidate",
        current_status="executed",
        current_error=None,
        candidate_available=True,
        evidence_revision="M29 appearance-aware lever replay",
        operations=["offset_face"],
        scores={
            "candidate": posthoc["candidate_scores"],
            "source": posthoc["source_scores"],
        },
    )


def _apply_covers_scores(
    current: dict[str, dict[str, Any]], posthoc: dict[str, Any]
) -> None:
    for score in posthoc["cases"]:
        item = current[score["request_id"]]
        item["scores"] = {
            "candidate": score["candidate_scores"],
            "source": score["source_scores"],
        }


def _apply_host_overlay(
    current: dict[str, dict[str, Any]], summary: dict[str, Any]
) -> None:
    for overlay in summary["records"]:
        item = current[overlay["request_id"]]
        item.update(
            current_stage="candidate"
            if overlay["status"] == "executed"
            else "execution",
            current_status=overlay["status"],
            current_error=overlay.get("error"),
            candidate_available=overlay["status"] == "executed",
            evidence_revision="M30 host-frame frozen-plan replay",
        )


def _apply_plural_overlay(
    current: dict[str, dict[str, Any]], summary: dict[str, Any]
) -> None:
    item = current[summary["request_id"]]
    item.update(
        current_layer="completed",
        current_stage="candidate",
        current_status=summary["status"],
        current_error=None,
        candidate_available=True,
        evidence_revision="M30 plural-feature frozen-plan replay",
        operations=[step["operation"] for step in summary["applied_steps"]],
    )


def _apply_m30_scores(
    current: dict[str, dict[str, Any]], posthoc: dict[str, Any]
) -> None:
    for score in posthoc["cases"]:
        item = current[score["request_id"]]
        item["scores"] = {
            "candidate": score["candidate_scores"],
            "source": score["source_scores"],
        }


def _score_block(score: dict[str, Any] | None) -> dict[str, Any] | None:
    if score is None:
        return None
    return {"candidate": score["candidate_scores"], "source": score["source_scores"]}


def _suffix(request_id: str) -> str:
    return request_id.split("_", maxsplit=1)[1]


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return sha256(payload.encode()).hexdigest()


if __name__ == "__main__":
    main()
