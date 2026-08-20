import json
import shutil
import time
from pathlib import Path

import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

MODEL_ID = "CAD-Guerrilla-KD-Agent"

PARQUET = Path(
    "data/edit_192_external/parquets/val_edit_text.parquet"
)

MASTER_CSV = Path(
    "my_outputs/batch_results.csv"
)

SOURCE_CONFIG = Path(
    "src/config/edit_192_external.json"
)

OUTPUT_ROOT = Path(
    f"data/model_outputs/{MODEL_ID}"
)

SUBMISSION_CONFIG = Path(
    "my_pipeline/edit_192_submission.json"
)

MAPPING_CSV = Path(
    "my_outputs/official_benchmark_mapping.csv"
)


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Load benchmark requests
    # --------------------------------------------------------

    benchmark = pd.read_parquet(
        PARQUET
    )

    results = pd.read_csv(
        MASTER_CSV
    )

    results["case"] = pd.to_numeric(
        results["case"],
        errors="coerce",
    )

    results = results[
        results["case"].notna()
    ].copy()

    results["case"] = (
        results["case"]
        .astype(int)
    )

    results["diff_f1_numeric"] = pd.to_numeric(
        results["diff_f1"],
        errors="coerce",
    )

    # --------------------------------------------------------
    # Only package cases that have a valid score/result.
    #
    # Missing cases remain absent.
    # Official benchmark will count those as zero.
    # --------------------------------------------------------

    scored = results[
        results["diff_f1_numeric"].notna()
    ].copy()

    print(
        "\n========================================"
    )

    print(
        "PREPARING OFFICIAL BENCHMARK OUTPUT"
    )

    print(
        "========================================"
    )

    print(
        "MODEL ID:",
        MODEL_ID
    )

    print(
        "SCORED CASES:",
        len(scored),
        "/",
        len(benchmark),
    )

    # --------------------------------------------------------
    # Create fresh benchmark package.
    #
    # Safe because this is ONLY our generated official-output
    # folder, not my_outputs/pipeline.
    # --------------------------------------------------------

    if OUTPUT_ROOT.exists():

        print(
            "\nRemoving previous official benchmark "
            "package only:"
        )

        print(
            OUTPUT_ROOT
        )

        shutil.rmtree(
            OUTPUT_ROOT
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    mapping_rows = []

    base_time = time.time()

    packaged = 0
    missing_step = []

    # --------------------------------------------------------
    # Package each best prediction
    # --------------------------------------------------------

    for _, result_row in scored.iterrows():

        case = int(
            result_row["case"]
        )

        if (
            case < 0
            or
            case >= len(benchmark)
        ):
            continue

        benchmark_row = benchmark.iloc[
            case
        ]

        request_id = str(
            benchmark_row["request"]
        )

        instruction = str(
            benchmark_row["request_text"]
        )

        source_step = Path(
            f"my_outputs/pipeline/"
            f"case_{case}/edited.step"
        )

        if not source_step.exists():

            print(
                "WARNING: scored case has no STEP:",
                case
            )

            missing_step.append(
                case
            )

            continue

        # ----------------------------------------------------
        # Unique edit time/id.
        # ----------------------------------------------------

        end_time = round(
            base_time
            + case * 0.001,
            6,
        )

        start_time = round(
            end_time
            - 1.0,
            6,
        )

        edit_id = (
            f"{MODEL_ID}_"
            f"case{case:02d}_"
            f"{end_time}"
        )

        edit_root = (
            OUTPUT_ROOT
            / edit_id
        )

        timestamp_dir = (
            edit_root
            / "brep_end"
            / str(end_time)
        )

        timestamp_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        destination_step = (
            timestamp_dir
            / "tmp.step"
        )

        shutil.copyfile(
            source_step,
            destination_step,
        )

        # ----------------------------------------------------
        # settings.json follows official example fields.
        # ----------------------------------------------------

        settings = {
            "edit_request_id":
                request_id,

            "edit_id":
                edit_id,

            "start_time":
                start_time,

            "end_time":
                end_time,

            "filename":
                str(
                    destination_step.resolve()
                ),

            "isHuman":
                False,

            "userId":
                MODEL_ID,

            "failed_run":
                False,
        }

        settings_path = (
            timestamp_dir
            / "settings.json"
        )

        settings_path.write_text(
            json.dumps(
                settings,
                indent=2,
            ),
            encoding="utf-8",
        )

        packaged += 1

        mapping_rows.append(
            {
                "case":
                    case,

                "request_id":
                    request_id,

                "instruction":
                    instruction,

                "local_diff_f1":
                    result_row[
                        "diff_f1_numeric"
                    ],

                "source_step":
                    str(
                        source_step
                    ),

                "official_step":
                    str(
                        destination_step
                    ),

                "edit_id":
                    edit_id,
            }
        )

        print(
            f"CASE {case:02d} -> packaged"
        )

    # --------------------------------------------------------
    # Save mapping
    # --------------------------------------------------------

    pd.DataFrame(
        mapping_rows
    ).sort_values(
        "case"
    ).to_csv(
        MAPPING_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Create a COPY of official config.
    #
    # We DO NOT overwrite src/config/edit_192_external.json.
    # --------------------------------------------------------

    with open(
        SOURCE_CONFIG,
        "r",
        encoding="utf-8",
    ) as f:

        config = json.load(
            f
        )

    config[
        "models_dir"
    ][
        "paths"
    ] = [
        str(
            OUTPUT_ROOT
        )
    ]

    benchmark_users = config[
        "benchmark_eval_users"
    ][
        "edit"
    ]

    if MODEL_ID not in benchmark_users:

        benchmark_users.append(
            MODEL_ID
        )

    # Force official metrics to recompute.
    config[
        "recompute_metrics"
    ] = True

    SUBMISSION_CONFIG.write_text(
        json.dumps(
            config,
            indent=4,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print(
        "\n========================================"
    )

    print(
        "PACKAGE COMPLETE"
    )

    print(
        "========================================"
    )

    print(
        "PACKAGED:",
        packaged,
        "/",
        len(benchmark),
    )

    print(
        "MISSING CASES:",
        len(benchmark)
        - packaged,
    )

    if missing_step:

        print(
            "SCORED BUT STEP MISSING:",
            missing_step,
        )

    print(
        "\nOUTPUT ROOT:"
    )

    print(
        OUTPUT_ROOT
    )

    print(
        "\nCONFIG:"
    )

    print(
        SUBMISSION_CONFIG
    )

    print(
        "\nMAPPING:"
    )

    print(
        MAPPING_CSV
    )

    print(
        "\nNEXT COMMAND:"
    )

    print(
        "uv run python "
        "src/scripts_preprocess/cadquery_convert.py "
        f"{OUTPUT_ROOT}"
    )


if __name__ == "__main__":
    main()