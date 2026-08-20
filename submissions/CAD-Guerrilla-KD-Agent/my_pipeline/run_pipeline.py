import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from operation_router import (
    PARQUET,
    get_step_path,
    route_instruction,
)

import pandas as pd


OUTPUT_ROOT = Path(
    "my_outputs/pipeline"
)


def run_command(command):
    print("\nRUNNING:")
    print(" ".join(command))

    result = subprocess.run(
        command,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}"
        )


def copy_result(
    source,
    destination,
):
    source = Path(source)
    destination = Path(destination)

    if not source.exists():
        raise FileNotFoundError(
            f"Expected solver output not found: {source}"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        source,
        destination,
    )


def run_case0_chamfer(
    case_number,
    output_dir,
):
    if case_number != 0:
        raise RuntimeError(
            "Current deterministic hole-chamfer "
            "solver has only been validated on Case 0."
        )

    run_command(
        [
            sys.executable,
            "my_pipeline/codex_single_case.py",
        ]
    )

    source = Path(
        "my_outputs/codex_case0/tmp.step"
    )

    destination = (
        output_dir
        / "edited.step"
    )

    copy_result(
        source,
        destination,
    )

    return destination


def run_polygonal_hole(
    case_number,
    output_dir,
):
    if case_number != 38:
        raise RuntimeError(
            "Current polygonal-hole solver has "
            "only been validated on Case 38."
        )

    run_command(
        [
            sys.executable,
            "my_pipeline/case38_auto_orientation.py",
        ]
    )

    source = Path(
        "my_outputs/case38_auto/edited.step"
    )

    destination = (
        output_dir
        / "edited.step"
    )

    copy_result(
        source,
        destination,
    )

    return destination


def run_fillet(
    case_number,
    output_dir,
):
    return run_codex_fallback(
        case_number,
        output_dir,
    )
    raise RuntimeError(
        "FILLET route detected correctly, "
        "but the deterministic fillet solver "
        "is not reliable enough yet. "
        "Use Codex fallback or continue "
        "fillet solver development."
    )


def run_codex_fallback(
    case_number,
    output_dir,
):
    run_command(
        [
            sys.executable,
            "my_pipeline/codex_fallback.py",
            "--case",
            str(case_number),
        ]
    )

    source = Path(
        f"my_outputs/codex_fallback/"
        f"case_{case_number}/edited.step"
    )

    destination = (
        output_dir
        / "edited.step"
    )

    copy_result(
        source,
        destination,
    )

    return destination
    raise RuntimeError(
        "This task requires the Codex fallback. "
        "Automatic fallback connection will be "
        "added after deterministic solvers are integrated."
    )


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

    request_id = str(
        row["request"]
    )

    step_path = get_step_path(
        row
    )

    decision = route_instruction(
        instruction
    )

    route = decision[
        "route"
    ]

    output_dir = (
        OUTPUT_ROOT
        / f"case_{args.case}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\n=================================="
    )
    print(
        "UNIFIED CAD EDIT PIPELINE"
    )
    print(
        "=================================="
    )

    print(
        "CASE:",
        args.case
    )

    print(
        "REQUEST:",
        request_id
    )

    print(
        "INSTRUCTION:",
        instruction
    )

    print(
        "INPUT STEP:",
        step_path
    )

    print(
        "ROUTE:",
        route
    )

    print(
        "CONFIDENCE:",
        decision["confidence"]
    )

    if route == "HOLE_EDGE_CHAMFER":

        output_step = (
            run_case0_chamfer(
                args.case,
                output_dir,
            )
        )

    elif route == "POLYGONAL_HOLE_REPLACEMENT":

        output_step = (
            run_polygonal_hole(
                args.case,
                output_dir,
            )
        )

    elif route == "FILLET":

        output_step = (
            run_fillet(
                args.case,
                output_dir,
            )
        )

    else:

        output_step = (
            run_codex_fallback(
                args.case,
                output_dir,
            )
        )

    manifest = {
        "case": args.case,
        "request": request_id,
        "instruction": instruction,
        "input_step": step_path,
        "route": route,
        "solver": decision["solver"],
        "confidence": decision["confidence"],
        "output_step": str(
            output_step
        ),
        "status": "SUCCESS",
    }

    manifest_path = (
        output_dir
        / "manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n=================================="
    )
    print(
        "PIPELINE SUCCESS"
    )
    print(
        "=================================="
    )

    print(
        "OUTPUT:",
        output_step
    )

    print(
        "MANIFEST:",
        manifest_path
    )


if __name__ == "__main__":
    main()