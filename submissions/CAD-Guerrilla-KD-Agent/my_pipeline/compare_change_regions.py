import argparse
import json
from pathlib import Path

import cadquery as cq


EPS = 1.0e-5


# ============================================================
# STEP loading
# ============================================================

def load_step_solids(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"STEP not found: {path}"
        )

    wp = cq.importers.importStep(
        str(path)
    )

    objects = wp.vals()

    solids = []

    for obj in objects:
        try:
            obj_solids = obj.Solids()

            if obj_solids:
                solids.extend(
                    obj_solids
                )
                continue

        except Exception:
            pass

        try:
            if (
                obj.ShapeType()
                == "Solid"
            ):
                solids.append(
                    obj
                )

        except Exception:
            pass

    if not solids:
        raise RuntimeError(
            f"No solids found in STEP: {path}"
        )

    return solids


# ============================================================
# Basic geometry
# ============================================================

def safe_volume(shape):
    if shape is None:
        return 0.0

    try:
        return float(
            shape.Volume()
        )

    except Exception:
        return 0.0


def safe_center(shape):
    if (
        shape is None
        or safe_volume(shape) <= EPS
    ):
        return None

    try:
        c = shape.Center()

        return [
            round(float(c.x), 6),
            round(float(c.y), 6),
            round(float(c.z), 6),
        ]

    except Exception:
        return None


def safe_bbox(shape):
    if (
        shape is None
        or safe_volume(shape) <= EPS
    ):
        return None

    try:
        bb = shape.BoundingBox()

        return {
            "xmin":
                round(float(bb.xmin), 6),

            "xmax":
                round(float(bb.xmax), 6),

            "ymin":
                round(float(bb.ymin), 6),

            "ymax":
                round(float(bb.ymax), 6),

            "zmin":
                round(float(bb.zmin), 6),

            "zmax":
                round(float(bb.zmax), 6),

            "xlen":
                round(float(bb.xlen), 6),

            "ylen":
                round(float(bb.ylen), 6),

            "zlen":
                round(float(bb.zlen), 6),
        }

    except Exception:
        return None


def describe_shape(shape):
    return {
        "volume_mm3":
            round(
                safe_volume(shape),
                6,
            ),

        "center_mm":
            safe_center(shape),

        "bbox":
            safe_bbox(shape),
    }


# ============================================================
# Boolean helpers
# ============================================================

def sequential_cut(
    original,
    cutters,
):
    """
    Compute:

        original - union(cutters)

    without first making a compound-level subtraction.

    This is much safer for multi-solid STEP files.
    """

    result = original

    for cutter in cutters:
        if safe_volume(result) <= EPS:
            break

        try:
            result = result.cut(
                cutter
            )

        except Exception:
            # A non-intersecting / problematic body should not
            # destroy the entire diagnostic.
            continue

    return result


def safe_intersection(
    a,
    b,
):
    if (
        a is None
        or b is None
        or safe_volume(a) <= EPS
        or safe_volume(b) <= EPS
    ):
        return None

    try:
        return a.intersect(
            b
        )

    except Exception:
        return None


# ============================================================
# Export helper
# ============================================================

def export_shape(
    shape,
    path,
):
    if (
        shape is None
        or safe_volume(shape) <= EPS
    ):
        return False

    try:
        cq.exporters.export(
            shape,
            str(path),
        )

        return True

    except Exception:
        return False


# ============================================================
# Per-start-solid change analysis
# ============================================================

def analyze_removed_regions(
    start_solids,
    result_solids,
):
    records = []

    for start_index, start_solid in enumerate(
        start_solids
    ):
        original_volume = safe_volume(
            start_solid
        )

        removed = sequential_cut(
            start_solid,
            result_solids,
        )

        removed_volume = safe_volume(
            removed
        )

        # Numerical noise filter.
        if removed_volume <= EPS:
            removed = None
            removed_volume = 0.0

        fraction = (
            removed_volume
            / original_volume
            if original_volume > EPS
            else 0.0
        )

        records.append(
            {
                "start_solid_index":
                    start_index,

                "start_volume_mm3":
                    round(
                        original_volume,
                        6,
                    ),

                "removed_fraction":
                    round(
                        fraction,
                        8,
                    ),

                "removed":
                    removed,

                "removed_info":
                    describe_shape(
                        removed
                    ),
            }
        )

    return records


def analyze_added_regions(
    result_solids,
    start_solids,
):
    records = []

    for result_index, result_solid in enumerate(
        result_solids
    ):
        result_volume = safe_volume(
            result_solid
        )

        added = sequential_cut(
            result_solid,
            start_solids,
        )

        added_volume = safe_volume(
            added
        )

        if added_volume <= EPS:
            added = None
            added_volume = 0.0

        fraction = (
            added_volume
            / result_volume
            if result_volume > EPS
            else 0.0
        )

        records.append(
            {
                "result_solid_index":
                    result_index,

                "result_volume_mm3":
                    round(
                        result_volume,
                        6,
                    ),

                "added_fraction":
                    round(
                        fraction,
                        8,
                    ),

                "added":
                    added,

                "added_info":
                    describe_shape(
                        added
                    ),
            }
        )

    return records


# ============================================================
# Compare GT vs prediction on same START solid
# ============================================================

def compare_removed_on_start_solids(
    gt_records,
    pred_records,
):
    comparisons = []

    count = min(
        len(gt_records),
        len(pred_records),
    )

    for i in range(
        count
    ):
        gt_shape = (
            gt_records[i][
                "removed"
            ]
        )

        pred_shape = (
            pred_records[i][
                "removed"
            ]
        )

        gt_volume = safe_volume(
            gt_shape
        )

        pred_volume = safe_volume(
            pred_shape
        )

        overlap = safe_intersection(
            gt_shape,
            pred_shape,
        )

        overlap_volume = safe_volume(
            overlap
        )

        gt_coverage = (
            overlap_volume
            / gt_volume
            if gt_volume > EPS
            else 0.0
        )

        pred_precision = (
            overlap_volume
            / pred_volume
            if pred_volume > EPS
            else 0.0
        )

        if (
            gt_volume <= EPS
            and pred_volume <= EPS
        ):
            continue

        comparisons.append(
            {
                "start_solid_index":
                    i,

                "gt_removed":
                    describe_shape(
                        gt_shape
                    ),

                "pred_removed":
                    describe_shape(
                        pred_shape
                    ),

                "overlap":
                    describe_shape(
                        overlap
                    ),

                "gt_coverage":
                    round(
                        gt_coverage,
                        6,
                    ),

                "pred_precision":
                    round(
                        pred_precision,
                        6,
                    ),

                "_gt_shape":
                    gt_shape,

                "_pred_shape":
                    pred_shape,

                "_overlap_shape":
                    overlap,
            }
        )

    return comparisons


# ============================================================
# Solid inventory
# ============================================================

def make_inventory(
    solids,
):
    inventory = []

    for i, solid in enumerate(
        solids
    ):
        info = describe_shape(
            solid
        )

        info[
            "solid_index"
        ] = i

        inventory.append(
            info
        )

    return inventory


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start",
        required=True,
    )

    parser.add_argument(
        "--gt",
        required=True,
    )

    parser.add_argument(
        "--pred",
        required=True,
    )

    parser.add_argument(
        "--out",
        default=(
            "my_outputs/"
            "change_region_compare"
        ),
    )

    args = parser.parse_args()

    start_path = Path(
        args.start
    )

    gt_path = Path(
        args.gt
    )

    pred_path = Path(
        args.pred
    )

    output_dir = Path(
        args.out
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\n========================================"
    )

    print(
        "SOLID-WISE CHANGE REGION COMPARISON"
    )

    print(
        "========================================"
    )

    print(
        "START:",
        start_path
    )

    print(
        "GT:",
        gt_path
    )

    print(
        "PRED:",
        pred_path
    )

    # ========================================================
    # Load
    # ========================================================

    print(
        "\nLOADING SOLIDS..."
    )

    start_solids = load_step_solids(
        start_path
    )

    gt_solids = load_step_solids(
        gt_path
    )

    pred_solids = load_step_solids(
        pred_path
    )

    print(
        "START SOLIDS:",
        len(
            start_solids
        )
    )

    print(
        "GT SOLIDS:",
        len(
            gt_solids
        )
    )

    print(
        "PRED SOLIDS:",
        len(
            pred_solids
        )
    )

    # ========================================================
    # Inventories
    # ========================================================

    start_inventory = (
        make_inventory(
            start_solids
        )
    )

    gt_inventory = (
        make_inventory(
            gt_solids
        )
    )

    pred_inventory = (
        make_inventory(
            pred_solids
        )
    )

    # ========================================================
    # Removed regions
    # ========================================================

    print(
        "\nANALYZING GT REMOVED REGIONS..."
    )

    gt_removed_records = (
        analyze_removed_regions(
            start_solids,
            gt_solids,
        )
    )

    print(
        "ANALYZING PRED REMOVED REGIONS..."
    )

    pred_removed_records = (
        analyze_removed_regions(
            start_solids,
            pred_solids,
        )
    )

    # ========================================================
    # Added regions
    # ========================================================

    print(
        "ANALYZING GT ADDED REGIONS..."
    )

    gt_added_records = (
        analyze_added_regions(
            gt_solids,
            start_solids,
        )
    )

    print(
        "ANALYZING PRED ADDED REGIONS..."
    )

    pred_added_records = (
        analyze_added_regions(
            pred_solids,
            start_solids,
        )
    )

    # ========================================================
    # Compare removed region body-by-body
    # ========================================================

    comparisons = (
        compare_removed_on_start_solids(
            gt_removed_records,
            pred_removed_records,
        )
    )

    comparisons.sort(
        key=lambda x:
            max(
                x[
                    "gt_removed"
                ][
                    "volume_mm3"
                ],
                x[
                    "pred_removed"
                ][
                    "volume_mm3"
                ],
            ),
        reverse=True,
    )

    # ========================================================
    # Export local change geometry
    # ========================================================

    for comparison in comparisons:
        i = comparison[
            "start_solid_index"
        ]

        export_shape(
            comparison[
                "_gt_shape"
            ],
            output_dir
            / f"solid_{i}_gt_removed.step",
        )

        export_shape(
            comparison[
                "_pred_shape"
            ],
            output_dir
            / f"solid_{i}_pred_removed.step",
        )

        export_shape(
            comparison[
                "_overlap_shape"
            ],
            output_dir
            / f"solid_{i}_overlap.step",
        )

    # ========================================================
    # Console output
    # ========================================================

    print(
        "\n"
        "========================================"
    )

    print(
        "START SOLID INVENTORY"
    )

    print(
        "========================================"
    )

    for item in start_inventory:
        print(
            "\nSOLID",
            item[
                "solid_index"
            ]
        )

        print(
            json.dumps(
                item,
                indent=2,
            )
        )

    print(
        "\n"
        "========================================"
    )

    print(
        "LOCAL REMOVED REGION COMPARISON"
    )

    print(
        "========================================"
    )

    if not comparisons:
        print(
            "No meaningful removed regions detected."
        )

    for rank, comparison in enumerate(
        comparisons,
        start=1,
    ):
        print(
            "\n"
            "========================================"
        )

        print(
            f"CHANGE RANK {rank}"
        )

        print(
            "START SOLID:",
            comparison[
                "start_solid_index"
            ]
        )

        print(
            "========================================"
        )

        print(
            "\nGT REMOVED:"
        )

        print(
            json.dumps(
                comparison[
                    "gt_removed"
                ],
                indent=2,
            )
        )

        print(
            "\nPRED REMOVED:"
        )

        print(
            json.dumps(
                comparison[
                    "pred_removed"
                ],
                indent=2,
            )
        )

        print(
            "\nOVERLAP:"
        )

        print(
            json.dumps(
                comparison[
                    "overlap"
                ],
                indent=2,
            )
        )

        print(
            "\nGT COVERAGE:",
            comparison[
                "gt_coverage"
            ]
        )

        print(
            "PRED PRECISION:",
            comparison[
                "pred_precision"
            ]
        )

    # ========================================================
    # Added region summary
    # ========================================================

    gt_added_summary = []

    for record in gt_added_records:
        if (
            record[
                "added_info"
            ][
                "volume_mm3"
            ]
            <= EPS
        ):
            continue

        gt_added_summary.append(
            {
                "result_solid_index":
                    record[
                        "result_solid_index"
                    ],

                "result_volume_mm3":
                    record[
                        "result_volume_mm3"
                    ],

                "added_fraction":
                    record[
                        "added_fraction"
                    ],

                "added_info":
                    record[
                        "added_info"
                    ],
            }
        )

    pred_added_summary = []

    for record in pred_added_records:
        if (
            record[
                "added_info"
            ][
                "volume_mm3"
            ]
            <= EPS
        ):
            continue

        pred_added_summary.append(
            {
                "result_solid_index":
                    record[
                        "result_solid_index"
                    ],

                "result_volume_mm3":
                    record[
                        "result_volume_mm3"
                    ],

                "added_fraction":
                    record[
                        "added_fraction"
                    ],

                "added_info":
                    record[
                        "added_info"
                    ],
            }
        )

    # ========================================================
    # Clean JSON report
    # ========================================================

    clean_comparisons = []

    for comparison in comparisons:
        clean_comparisons.append(
            {
                key:
                    value
                for key, value
                in comparison.items()
                if not key.startswith(
                    "_"
                )
            }
        )

    report = {
        "start":
            str(
                start_path
            ),

        "gt":
            str(
                gt_path
            ),

        "pred":
            str(
                pred_path
            ),

        "solid_counts": {
            "start":
                len(
                    start_solids
                ),

            "gt":
                len(
                    gt_solids
                ),

            "pred":
                len(
                    pred_solids
                ),
        },

        "start_inventory":
            start_inventory,

        "gt_inventory":
            gt_inventory,

        "pred_inventory":
            pred_inventory,

        "removed_region_comparisons":
            clean_comparisons,

        "gt_added_regions":
            gt_added_summary,

        "pred_added_regions":
            pred_added_summary,
    }

    report_file = (
        output_dir
        / "report_solidwise.json"
    )

    report_file.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n"
        "========================================"
    )

    print(
        "DONE"
    )

    print(
        "========================================"
    )

    print(
        "REPORT:",
        report_file
    )

    print(
        "LOCAL STEP FILES:",
        output_dir
    )


if __name__ == "__main__":
    main()