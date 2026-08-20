import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PARQUET = Path(
    "data/edit_192_external/parquets/val_edit_text.parquet"
)

DATA_ROOT = Path(
    "data/edit_192_external"
)

OUTPUT_DIR = Path(
    "my_outputs/router"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def flatten(value):
    if isinstance(
        value,
        np.ndarray,
    ):
        for item in value.flat:
            yield from flatten(item)

    elif isinstance(
        value,
        (list, tuple),
    ):
        for item in value:
            yield from flatten(item)

    else:
        yield value


def get_step_path(row):
    for item in flatten(
        row["brep_start_path"]
    ):
        if not isinstance(
            item,
            str,
        ):
            continue

        if not item.lower().endswith(
            (".step", ".stp")
        ):
            continue

        path = Path(item)

        if path.exists():
            return str(path)

        path = (
            DATA_ROOT
            / item
        )

        if path.exists():
            return str(path)

    raise FileNotFoundError(
        "Could not resolve input STEP."
    )


def route_instruction(instruction):
    import re

    text = (
        str(instruction)
        .lower()
        .replace(",", ".")
        .strip()
    )

    # ========================================================
    # 1. Polygonal / hexagonal hole replacement
    # ========================================================

    polygonal_hole = (
        (
            "hexagonal" in text
            or "polygonal" in text
            or "hexagon" in text
        )
        and "hole" in text
        and (
            "instead" in text
            or "replace" in text
            or "cutout" in text
            or "inscribed" in text
        )
    )

    if polygonal_hole:
        return {
            "route": "POLYGONAL_HOLE_REPLACEMENT",
            "solver": "polygonal_hole_solver",
            "confidence": 0.98,
        }

    # ========================================================
    # 2. Hole-edge chamfer
    # ========================================================

    hole_edge_chamfer = (
        "chamfer" in text
        and "hole" in text
        and (
            "edge" in text
            or "edges" in text
        )
        and "remove the fillet" not in text
    )

    if hole_edge_chamfer:
        return {
            "route": "HOLE_EDGE_CHAMFER",
            "solver": "hole_chamfer_solver",
            "confidence": 0.98,
        }

    # ========================================================
    # 3. Detect real FILLET / ROUND-EDGE operations
    #
    # Important:
    #
    # "round pins"        != fillet
    # "rotate around"     != fillet
    # "not rounded end"   != fillet
    # "without fillet"    != fillet request
    #
    # But:
    #
    # "Add rounds to all edges. R=0.2mm"
    # "Add a 2 mm fillet to the edges..."
    #
    # ARE fillet operations.
    # ========================================================

    explicit_fillet = bool(
        re.search(
            r"\bfillets?\b",
            text,
        )
    )

    # References to an existing fillet, not a request to add one.
    negative_fillet_reference = bool(
        re.search(
            r"\bwithout\s+(?:a\s+)?fillet\b",
            text,
        )
        or re.search(
            r"\bnot\s+rounded\b",
            text,
        )
    )

    if negative_fillet_reference:
        explicit_fillet = False

    # Examples:
    # Add rounds to all edges
    # Apply rounds R=1mm to inner edges
    # Make rounded corners
    round_edge_operation = bool(
        (
            re.search(
                r"\b(?:add|apply|make|create)\b"
                r".{0,100}"
                r"\brounds?\b",
                text,
            )
            and re.search(
                r"\b(?:edges?|corners?)\b",
                text,
            )
        )
        or
        (
            re.search(
                r"\brounds?\b"
                r".{0,30}"
                r"\br\s*=",
                text,
            )
            and re.search(
                r"\b(?:edges?|corners?)\b",
                text,
            )
        )
    )

    fillet_operation = (
        explicit_fillet
        or round_edge_operation
    )

    # ========================================================
    # 4. Do not send a big compound edit to the FILLET solver
    #
    # Example Case 16:
    #
    # Scale + drafts + multiple round radii + cylinders + holes
    #
    # That belongs to the general Codex pipeline.
    # ========================================================

    if fillet_operation:

        compound_markers = [
            r"\bscale\b",
            r"\bdrafts?\b",
            r"\bcylinder features?\b",
            r"\badd two cylinders?\b",
            r"\bmounting holes?\b",
            r"\badd flange\b",
            r"\bsliding switch\b",
            r"\bmirror\b",
        ]

        compound_count = sum(
            1
            for pattern in compound_markers
            if re.search(
                pattern,
                text,
            )
        )

        # Special composite operation:
        # remove fillet + add chamfer
        remove_fillet_then_chamfer = (
            "remove" in text
            and "fillet" in text
            and "chamfer" in text
        )

        if (
            compound_count > 0
            or remove_fillet_then_chamfer
        ):
            return {
                "route": "CODEX_FALLBACK",
                "solver": "codex_fallback",
                "confidence": 0.75,
            }

        return {
            "route": "FILLET",
            "solver": "fillet_solver",
            "confidence": 0.95,
        }

    # ========================================================
    # 5. Everything else
    # ========================================================

    return {
        "route": "CODEX_FALLBACK",
        "solver": "codex_fallback",
        "confidence": 0.50,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    df = pd.read_parquet(
        PARQUET
    )

    if not (
        0 <= args.case < len(df)
    ):
        raise ValueError(
            f"Invalid case: {args.case}"
        )

    row = df.iloc[
        args.case
    ]

    instruction = str(
        row["request_text"]
    )

    step_path = get_step_path(
        row
    )

    decision = route_instruction(
        instruction
    )

    result = {
        "case":
            args.case,

        "request":
            str(row["request"]),

        "instruction":
            instruction,

        "step_path":
            step_path,

        **decision,
    }

    output = (
        OUTPUT_DIR
        / f"case_{args.case}.json"
    )

    output.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n=============================="
    )

    print(
        "OPERATION ROUTER"
    )

    print(
        "=============================="
    )

    print(
        "CASE:",
        result["case"]
    )

    print(
        "INSTRUCTION:",
        result["instruction"]
    )

    print(
        "STEP:",
        result["step_path"]
    )

    print(
        "ROUTE:",
        result["route"]
    )

    print(
        "SOLVER:",
        result["solver"]
    )

    print(
        "CONFIDENCE:",
        result["confidence"]
    )

    print(
        "SAVED:",
        output
    )


if __name__ == "__main__":
    main()