import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


# ============================================================
# Paths
# ============================================================

PARQUET = Path(
    "data/edit_192_external/parquets/val_edit_text.parquet"
)

RESULT_CSV = Path(
    "my_outputs/batch_results.csv"
)

CODEX_FILE = Path(
    "my_pipeline/codex_fallback.py"
)

BACKUP_FILE = Path(
    "my_outputs/codex_fallback_full_backup.py"
)


# ============================================================
# Command runner
# ============================================================

def run_command(
    cmd,
    timeout,
):
    try:
        result = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

        return (
            result.returncode,
            result.stdout,
            result.stderr,
        )

    except subprocess.TimeoutExpired as e:
        stdout = (
            e.stdout
            if isinstance(
                e.stdout,
                str,
            )
            else ""
        )

        stderr = (
            e.stderr
            if isinstance(
                e.stderr,
                str,
            )
            else ""
        )

        return (
            -999,
            stdout,
            stderr + "\nTIMEOUT",
        )


# ============================================================
# Score parser
# ============================================================

def parse_score(text):
    values = {
        "chamfer": None,
        "volume_f1": None,
        "diff_f1": None,
    }

    for line in text.splitlines():

        s = line.strip()

        if s.startswith(
            "Chamfer similarity"
        ):
            try:
                values[
                    "chamfer"
                ] = float(
                    s.split(
                        ":"
                    )[-1].strip()
                )
            except Exception:
                pass

        elif s.startswith(
            "Volume F1"
        ):
            try:
                values[
                    "volume_f1"
                ] = float(
                    s.split(
                        ":"
                    )[-1].strip()
                )
            except Exception:
                pass

        elif s.startswith(
            "Diff F1"
        ):
            try:
                values[
                    "diff_f1"
                ] = float(
                    s.split(
                        ":"
                    )[-1].strip()
                )
            except Exception:
                pass

    return values


# ============================================================
# Save results immediately
# ============================================================

def save_results(rows):
    RESULT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        rows
    ).sort_values(
        "case"
    ).to_csv(
        RESULT_CSV,
        index=False,
    )


# ============================================================
# Load existing completed cases
# ============================================================

def load_existing_results():
    if not RESULT_CSV.exists():
        return []

    try:
        df = pd.read_csv(
            RESULT_CSV
        )

    except Exception:
        return []

    if "case" not in df.columns:
        return []

    records = (
        df.to_dict(
            orient="records"
        )
    )

    return records


# ============================================================
# Temporarily convert Codex from 3 attempts -> 1 attempt
# ============================================================

def enable_fast_codex():
    if not CODEX_FILE.exists():
        raise FileNotFoundError(
            f"Could not find "
            f"{CODEX_FILE}"
        )

    original = CODEX_FILE.read_text(
        encoding="utf-8"
    )

    BACKUP_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    BACKUP_FILE.write_text(
        original,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Current full codex_fallback.py uses:
    #
    # for attempt in range(
    #     1,
    #     4,
    # ):
    #
    # Convert ONLY that autonomous attempt loop to 1 attempt.
    # --------------------------------------------------------

    pattern = re.compile(
        r"for\s+attempt\s+in\s+range\(\s*"
        r"1\s*,\s*"
        r"4\s*,?\s*"
        r"\)\s*:",
        flags=re.MULTILINE,
    )

    replacement = (
        "for attempt in range(\n"
        "        1,\n"
        "        2,\n"
        "    ):"
    )

    patched, count = pattern.subn(
        replacement,
        original,
        count=1,
    )

    if count != 1:
        raise RuntimeError(
            "Could not identify the Codex "
            "3-attempt loop safely. "
            "No file was modified."
        )

    CODEX_FILE.write_text(
        patched,
        encoding="utf-8",
    )

    print(
        "\nFAST MODE ENABLED:"
    )

    print(
        "Codex attempts per fallback case: 1"
    )

    print(
        "Original backup:",
        BACKUP_FILE
    )


def restore_full_codex():
    if not BACKUP_FILE.exists():
        return

    try:
        original = (
            BACKUP_FILE.read_text(
                encoding="utf-8"
            )
        )

        CODEX_FILE.write_text(
            original,
            encoding="utf-8",
        )

        print(
            "\nFULL CODEX RESTORED."
        )

    except Exception as e:
        print(
            "\nWARNING:"
        )

        print(
            "Automatic Codex restoration failed:"
        )

        print(
            type(e).__name__,
            str(e),
        )

        print(
            "Backup remains at:"
        )

        print(
            BACKUP_FILE
        )


# ============================================================
# Check if pipeline STEP already exists
# ============================================================

def existing_prediction(
    case,
):
    path = Path(
        f"my_outputs/pipeline/"
        f"case_{case}/edited.step"
    )

    return (
        path
        if path.exists()
        else None
    )


# ============================================================
# Score a case
# ============================================================

def score_case(
    case,
):
    cmd = [
        sys.executable,
        "my_pipeline/score_case.py",
        "--case",
        str(case),
    ]

    rc, stdout, stderr = (
        run_command(
            cmd,
            timeout=240,
        )
    )

    if rc != 0:
        return (
            None,
            "SCORING FAILED:\n"
            + stderr[-1500:]
            + "\n"
            + stdout[-1000:],
        )

    scores = parse_score(
        stdout
    )

    if (
        scores[
            "diff_f1"
        ]
        is None
    ):
        return (
            None,
            "Could not parse score output.",
        )

    return (
        scores,
        "",
    )


# ============================================================
# Print live summary
# ============================================================

def print_summary(
    rows,
    total,
):
    current = pd.DataFrame(
        rows
    )

    completed = (
        len(
            current[
                "case"
            ].dropna()
        )
        if len(current)
        else 0
    )

    success_count = 0

    if (
        len(current)
        and
        "pipeline_success"
        in current.columns
    ):
        success_count = int(
            current[
                "pipeline_success"
            ]
            .fillna(False)
            .astype(bool)
            .sum()
        )

    scores = pd.Series(
        dtype=float
    )

    if (
        len(current)
        and
        "diff_f1"
        in current.columns
    ):
        scores = pd.to_numeric(
            current[
                "diff_f1"
            ],
            errors="coerce",
        ).dropna()

    print(
        "\nRUNNING SUMMARY"
    )

    print(
        "Completed:",
        completed,
        "/",
        total,
    )

    print(
        "Pipeline success:",
        success_count,
    )

    if len(scores):

        print(
            "Mean Diff F1:",
            round(
                float(
                    scores.mean()
                ),
                4,
            ),
        )

        print(
            "Median Diff F1:",
            round(
                float(
                    scores.median()
                ),
                4,
            ),
        )

        print(
            "Diff >= 0.1:",
            int(
                (
                    scores >= 0.1
                ).sum()
            ),
        )

        print(
            "Diff >= 0.25:",
            int(
                (
                    scores >= 0.25
                ).sum()
            ),
        )

        print(
            "Diff >= 0.5:",
            int(
                (
                    scores >= 0.5
                ).sum()
            ),
        )

        print(
            "Diff >= 0.9:",
            int(
                (
                    scores >= 0.9
                ).sum()
            ),
        )


# ============================================================
# Main
# ============================================================

def main():
    df = pd.read_parquet(
        PARQUET
    )

    total = len(
        df
    )

    existing_rows = (
        load_existing_results()
    )

    completed_cases = set()

    for row in existing_rows:
        try:
            completed_cases.add(
                int(
                    row[
                        "case"
                    ]
                )
            )
        except Exception:
            pass

    rows = list(
        existing_rows
    )

    print(
        "\n"
        "========================================"
    )

    print(
        "FAST 48-CASE SCREENING"
    )

    print(
        "========================================"
    )

    print(
        "TOTAL CASES:",
        total
    )

    print(
        "ALREADY RECORDED:",
        sorted(
            completed_cases
        )
    )

    print(
        "RESULT FILE:",
        RESULT_CSV
    )

    # ========================================================
    # First reuse any already-generated pipeline outputs.
    # ========================================================

    print(
        "\nCHECKING EXISTING PIPELINE OUTPUTS..."
    )

    for case in range(
        total
    ):

        if case in completed_cases:
            continue

        prediction = (
            existing_prediction(
                case
            )
        )

        if prediction is None:
            continue

        instruction = str(
            df.iloc[
                case
            ][
                "request_text"
            ]
        )

        print(
            "\nREUSING EXISTING CASE",
            case,
        )

        print(
            instruction
        )

        scores, error = (
            score_case(
                case
            )
        )

        row = {
            "case":
                case,

            "instruction":
                instruction,

            "pipeline_success":
                scores is not None,

            "seconds":
                0.0,

            "chamfer":
                None,

            "volume_f1":
                None,

            "diff_f1":
                None,

            "error":
                error,

            "source":
                "existing_output",
        }

        if scores is not None:
            row.update(
                scores
            )

            print(
                "SCORE:",
                scores
            )

        rows.append(
            row
        )

        completed_cases.add(
            case
        )

        save_results(
            rows
        )

    print_summary(
        rows,
        total,
    )

    # ========================================================
    # Temporarily switch Codex to one attempt.
    # ========================================================

    enable_fast_codex()

    try:

        for case in range(
            total
        ):

            if case in completed_cases:
                continue

            instruction = str(
                df.iloc[
                    case
                ][
                    "request_text"
                ]
            )

            print(
                "\n\n"
                "========================================"
            )

            print(
                f"CASE {case}/{total - 1}"
            )

            print(
                instruction
            )

            print(
                "========================================"
            )

            t0 = time.time()

            pipeline_cmd = [
                sys.executable,
                "my_pipeline/run_pipeline.py",
                "--case",
                str(case),
            ]

            # One Codex attempt can still take a few minutes,
            # but this prevents a pathological case from
            # consuming the entire remaining submission window.
            rc, stdout, stderr = (
                run_command(
                    pipeline_cmd,
                    timeout=420,
                )
            )

            elapsed = (
                time.time()
                - t0
            )

            pipeline_success = (
                rc == 0
                and
                "PIPELINE SUCCESS"
                in stdout
            )

            row = {
                "case":
                    case,

                "instruction":
                    instruction,

                "pipeline_success":
                    pipeline_success,

                "seconds":
                    round(
                        elapsed,
                        1,
                    ),

                "chamfer":
                    None,

                "volume_f1":
                    None,

                "diff_f1":
                    None,

                "error":
                    "",

                "source":
                    "fast_one_attempt",
            }

            if pipeline_success:

                print(
                    "PIPELINE: SUCCESS"
                )

                scores, score_error = (
                    score_case(
                        case
                    )
                )

                if scores is not None:

                    row.update(
                        scores
                    )

                    print(
                        "SCORE:",
                        scores
                    )

                else:

                    row[
                        "error"
                    ] = score_error

                    print(
                        "SCORING FAILED"
                    )

            else:

                error_text = (
                    stderr
                    if stderr
                    else stdout
                )

                row[
                    "error"
                ] = (
                    error_text[
                        -2000:
                    ]
                )

                print(
                    "PIPELINE: FAILED"
                )

                if rc == -999:
                    print(
                        "REASON: TIMEOUT"
                    )

            rows.append(
                row
            )

            completed_cases.add(
                case
            )

            # Save after EVERY case.
            save_results(
                rows
            )

            print_summary(
                rows,
                total,
            )

    except KeyboardInterrupt:

        print(
            "\n\nBATCH INTERRUPTED."
        )

        print(
            "Completed results have already "
            "been saved."
        )

    finally:

        restore_full_codex()

        save_results(
            rows
        )

    # ========================================================
    # Final summary
    # ========================================================

    result = pd.DataFrame(
        rows
    ).sort_values(
        "case"
    )

    print(
        "\n\n"
        "========================================"
    )

    print(
        "FAST SCREEN COMPLETE"
    )

    print(
        "========================================"
    )

    print_summary(
        rows,
        total,
    )

    scores = pd.to_numeric(
        result[
            "diff_f1"
        ],
        errors="coerce",
    )

    ranked = (
        result.assign(
            diff_numeric=scores
        )
        .sort_values(
            "diff_numeric",
            ascending=False,
        )
    )

    print(
        "\nTOP CASES:"
    )

    for _, item in (
        ranked.head(
            10
        ).iterrows()
    ):
        print(
            "CASE",
            int(
                item[
                    "case"
                ]
            ),
            "DIFF=",
            item[
                "diff_f1"
            ],
        )

    print(
        "\nLOW / MID CASES TO REVIEW:"
    )

    review = result[
        (
            scores.notna()
        )
        &
        (
            scores < 0.5
        )
    ].copy()

    review[
        "diff_numeric"
    ] = pd.to_numeric(
        review[
            "diff_f1"
        ],
        errors="coerce",
    )

    review = review.sort_values(
        "diff_numeric",
        ascending=False,
    )

    for _, item in (
        review.head(
            15
        ).iterrows()
    ):
        print(
            "CASE",
            int(
                item[
                    "case"
                ]
            ),
            "DIFF=",
            item[
                "diff_f1"
            ],
            "|",
            str(
                item[
                    "instruction"
                ]
            )[
                :100
            ],
        )

    print(
        "\nSAVED:",
        RESULT_CSV
    )


if __name__ == "__main__":
    main()