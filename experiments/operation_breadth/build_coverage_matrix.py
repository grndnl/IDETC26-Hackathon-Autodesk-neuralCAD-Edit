#!/usr/bin/env python3
"""Map all development requests to typed primitives or the explicit fallback."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_DIR = Path("experiments/bottleneck_study/batches")
OUTPUT = Path("experiments/operation_breadth/artifacts/coverage_matrix.json")


def _entry(
    mode: str,
    operations: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "coverage_mode": mode,
        "operations": operations.split(),
        "reason": reason,
    }


MAPPING: dict[str, dict[str, Any]] = {
    # Batch A
    "3YH2WFSRM22W7DKT_1769773134.1453462": _entry(
        "typed_with_policy",
        "extrude_profile pattern boolean_cut",
        "Hole size, count, and layout need an explicit editor policy.",
    ),
    "3YH2WFSRM22W7DKT_1769773335.525203": _entry(
        "typed",
        "create_primitive boolean_add",
        "Cylindrical heads are standard placed primitives.",
    ),
    "3YH2WFSRM22W7DKT_1769773481.491738": _entry(
        "typed_with_policy",
        "extrude_profile boolean_cut offset_face",
        "Profile replacement is composable, but stiffness-preserving shape is a design choice.",
    ),
    "B7A2N74ZJBF9MZHU_1770166308.11235": _entry(
        "typed",
        "boolean_add",
        "The existing slot can be filled by the explicit 10 mm amount.",
    ),
    "B7A2N74ZJBF9MZHU_1770166901.871316": _entry(
        "typed",
        "extrude_profile boolean_cut",
        "A regular hexagonal through-cut is in the standard profile vocabulary.",
    ),
    "B7A2N74ZJBF9MZHU_1770167800.9857888": _entry(
        "typed",
        "mirror boolean_add extrude_profile",
        "Mirror/merge plus raised standard-font text is a composable sequence.",
    ),
    "3YH2WFSRM22W7DKT_1769176912.388391": _entry(
        "typed",
        "add_coaxial_pin",
        "Paired cylindrical bore geometry determines the pin axis.",
    ),
    "3YH2WFSRM22W7DKT_1769177020.525719": _entry(
        "typed_with_policy",
        "extrude_profile pattern boolean_cut",
        "The request delegates cutout count, size, and layout.",
    ),
    "3YH2WFSRM22W7DKT_1769177116.6129558": _entry(
        "fallback_concept",
        "python_fallback",
        "Locking-mechanism topology is an unresolved design concept.",
    ),
    "F332D3FXML85WLR2_1770204558.429523": _entry(
        "typed",
        "fillet_edges",
        "One explicit long-edge radius is a direct edge finish.",
    ),
    "F332D3FXML85WLR2_1770204696.542443": _entry(
        "typed",
        "extrude_profile",
        "Two face-relative contour prisms form separate covers.",
    ),
    "F332D3FXML85WLR2_1769607142.566352": _entry(
        "typed",
        "copy rotate fillet_edges offset_face",
        "The third blade and thickness adjustment compose existing operations.",
    ),
    # Batch B
    "B7A2N74ZJBF9MZHU_1770169445.8914912": _entry(
        "typed",
        "chamfer_edges",
        "Existing matching chamfer geometry supplies the distance.",
    ),
    "B7A2N74ZJBF9MZHU_1770169718.2982779": _entry(
        "typed",
        "offset_face",
        "One planar threaded-end extent is shortened by an explicit millimetre.",
    ),
    "B7A2N74ZJBF9MZHU_1770169975.851399": _entry(
        "fallback_concept",
        "python_fallback",
        "The requested reference mounting design is not present in supplied source evidence.",
    ),
    "F332D3FXML85WLR2_1770208282.204381": _entry(
        "typed",
        "fillet_edges",
        "Opposite-side source radii ground the missing edge finish.",
    ),
    "F332D3FXML85WLR2_1770208371.265217": _entry(
        "typed",
        "create_primitive rotate translate boolean_add",
        "A dimensioned tube can be placed tangentially with deterministic geometry.",
    ),
    "F332D3FXML85WLR2_1770208398.300075": _entry(
        "fallback_topology",
        "python_fallback",
        "Removing existing blends robustly requires B-rep defeaturing not in Tier 1.",
    ),
    "ZK22J6VYRKQ2RTFD_1758875163.609787": _entry(
        "typed",
        "chamfer_edges",
        "Circular hole-boundary edges accept the explicit 0.2 mm chamfer.",
    ),
    "ZK22J6VYRKQ2RTFD_1758873912.731081": _entry(
        "typed_with_policy",
        "extrude_profile boolean_add",
        "Rib thickness is explicit; its exact support path still needs source grounding.",
    ),
    "ZK22J6VYRKQ2RTFD_1758874422.1403751": _entry(
        "typed_with_policy",
        "extrude_profile boolean_cut pattern",
        "The hole is explicit but groove count and distribution are delegated.",
    ),
    "B7A2N74ZJBF9MZHU_1770174133.012106": _entry(
        "typed",
        "offset_face",
        "The lever terminal face can be pushed outward by 50 mm.",
    ),
    "B7A2N74ZJBF9MZHU_1770174308.67968": _entry(
        "typed_with_policy",
        "copy translate",
        "Copy count and symmetry are explicit; spacing is delegated.",
    ),
    "B7A2N74ZJBF9MZHU_1770174519.556716": _entry(
        "typed_with_policy",
        "extrude_profile boolean_cut",
        "A rounded-rectangle cut is typed; approximate panel placement is a policy choice.",
    ),
    # Batch C
    "4S7JQK6ZQMAD25GL_1758863141.735564": _entry(
        "typed",
        "fillet_edges",
        "The wheel-slot perimeter and 2 mm radius are explicit.",
    ),
    "4S7JQK6ZQMAD25GL_1758863286.214549": _entry(
        "typed_with_policy",
        "extrude_profile copy translate",
        "Button height is explicit; footprint and placement need design policy.",
    ),
    "4S7JQK6ZQMAD25GL_1758863403.376244": _entry(
        "fallback_concept",
        "python_fallback",
        "A functional sliding switch requires unspecified mechanism topology.",
    ),
    "SUJ2G2UMJQR7PMBX_1759209917.917027": _entry(
        "fallback_topology",
        "python_fallback",
        "Removing an existing fillet requires robust defeaturing before chamfering.",
    ),
    "SUJ2G2UMJQR7PMBX_1759209987.785593": _entry(
        "fallback_topology",
        "python_fallback",
        "Reconstructing rounded gear teeth as straight spur teeth is profile synthesis.",
    ),
    "SUJ2G2UMJQR7PMBX_1759210049.432666": _entry(
        "typed",
        "extrude_profile boolean_add boolean_cut",
        "A regular hexagonal replacement profile is expressible with standard prisms.",
    ),
    "3YH2WFSRM22W7DKT_1769174947.8063738": _entry(
        "typed",
        "mirror boolean_add",
        "Mirror and merge is a direct two-operation sequence.",
    ),
    "3YH2WFSRM22W7DKT_1769175216.745646": _entry(
        "typed",
        "create_primitive pattern",
        "One bearing plus seven circular copies is directly parameterized.",
    ),
    "3YH2WFSRM22W7DKT_1769175629.871246": _entry(
        "typed_with_policy",
        "copy pattern extrude_profile",
        "Four pots are countable; stabilizing ribs need a bounded design policy.",
    ),
    "F332D3FXML85WLR2_1769424096.996583": _entry(
        "typed",
        "fillet_edges",
        "All source edges and the 0.2 mm radius are explicit.",
    ),
    "F332D3FXML85WLR2_1770205912.1187751": _entry(
        "typed",
        "extrude_profile pattern boolean_cut",
        "A ring flange plus four dimensioned holes is composable.",
    ),
    "F332D3FXML85WLR2_1770206307.074256": _entry(
        "fallback_topology",
        "scale fillet_edges create_primitive python_fallback",
        "Scaling and additions are typed, but the requested global draft is not Tier 1.",
    ),
}


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    rows: list[dict[str, str]] = []
    for batch in "ABC":
        with (BATCH_DIR / f"batch_{batch}.csv").open(
            newline="",
            encoding="utf-8",
        ) as handle:
            rows.extend(csv.DictReader(handle))
    request_ids = {row["request_id"] for row in rows}
    missing = request_ids - set(MAPPING)
    extra = set(MAPPING) - request_ids
    if missing or extra:
        raise RuntimeError(
            f"Coverage mapping drift: missing={sorted(missing)}, extra={sorted(extra)}"
        )

    records = [
        {
            "batch": row["batch"],
            "request_id": row["request_id"],
            "difficulty": row["difficulty"],
            "structural_class": row["structural_class"],
            "operation_tags": row["operation_tags"].split(";"),
            "instruction": row["text"],
            **MAPPING[row["request_id"]],
        }
        for row in rows
    ]
    mode_counts: Counter[str] = Counter(
        str(record["coverage_mode"]) for record in records
    )
    operation_counts: Counter[str] = Counter(
        str(operation) for record in records for operation in record["operations"]
    )
    typed_count = sum(
        count for mode, count in mode_counts.items() if mode.startswith("typed")
    )
    payload = {
        "experiment": "operation-breadth-coverage-matrix-v1",
        "ground_truth_opened": False,
        "scope": "Batches A-C request text and metadata; Batch D remains closed",
        "request_count": len(records),
        "typed_path_count": typed_count,
        "fallback_path_count": len(records) - typed_count,
        "coverage_mode_counts": dict(sorted(mode_counts.items())),
        "operation_counts": dict(sorted(operation_counts.items())),
        "records": records,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
