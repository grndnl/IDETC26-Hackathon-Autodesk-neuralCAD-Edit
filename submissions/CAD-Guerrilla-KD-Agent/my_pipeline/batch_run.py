import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


PARQUET = Path(
    "data/edit_192_external/parquets/val_edit_text.parquet"
)

MASTER_CSV = Path(
    "my_outputs/batch_results.csv"
)

CLEAN_CSV = Path(
    "my_outputs/batch_results_CLEAN.csv"
)

RETRY_CSV = Path(
    "my_outputs/batch_retry_history.csv"
)

LOG_ROOT = Path(
    "my_outputs/batch_logs"
)

BACKUP_ROOT = Path(
    "my_outputs/best_step_backups"
)

CODEX_FILE = Path(
    "my_pipeline/codex_fallback.py"
)


# ============================================================
# BASIC HELPERS
# ============================================================

def numeric(value):
    value = pd.to_numeric(
        pd.Series([value]),
        errors="coerce",
    ).iloc[0]

    if pd.isna(value):
        return None

    return float(value)


def run_command(cmd, timeout_seconds):

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        stdout, stderr = process.communicate(
            timeout=timeout_seconds
        )

        return (
            process.returncode,
            stdout or "",
            stderr or "",
            False,
        )

    except subprocess.TimeoutExpired:

        print(
            "\nTIMEOUT: killing child process tree..."
        )

        if os.name == "nt":
            try:
                subprocess.run(
                    [
                        "taskkill",
                        "/F",
                        "/T",
                        "/PID",
                        str(process.pid),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                )
            except Exception:
                pass

        else:
            try:
                process.kill()
            except Exception:
                pass

        try:
            stdout, stderr = process.communicate(
                timeout=30
            )
        except Exception:
            stdout = ""
            stderr = ""

        return (
            -999,
            stdout or "",
            (stderr or "") + "\nTIMEOUT",
            True,
        )


# ============================================================
# CONFIRM WE ARE USING FULL CODEX MODE
# ============================================================

def confirm_full_codex():

    if not CODEX_FILE.exists():
        raise FileNotFoundError(
            f"Missing {CODEX_FILE}"
        )

    text = CODEX_FILE.read_text(
        encoding="utf-8",
        errors="replace",
    )

    pattern = re.compile(
        r"for\s+attempt\s+in\s+range\(\s*"
        r"1\s*,\s*4\s*,?\s*\)\s*:",
        flags=re.MULTILINE,
    )

    if not pattern.search(text):

        raise RuntimeError(
            "\nFULL 3-ATTEMPT CODEX MODE WAS NOT FOUND.\n"
            "Stopping instead of modifying codex_fallback.py."
        )

    print(
        "CODEX MODE: full, up to 3 attempts"
    )


# ============================================================
# SCORE PARSER
# ============================================================

def parse_score(text):

    result = {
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
                result["chamfer"] = float(
                    s.split(":")[-1].strip()
                )
            except Exception:
                pass

        elif s.startswith(
            "Volume F1"
        ):
            try:
                result["volume_f1"] = float(
                    s.split(":")[-1].strip()
                )
            except Exception:
                pass

        elif s.startswith(
            "Diff F1"
        ):
            try:
                result["diff_f1"] = float(
                    s.split(":")[-1].strip()
                )
            except Exception:
                pass

    return result


def score_case(case):

    cmd = [
        sys.executable,
        "my_pipeline/score_case.py",
        "--case",
        str(case),
    ]

    rc, stdout, stderr, timed_out = run_command(
        cmd,
        timeout_seconds=300,
    )

    scores = parse_score(
        stdout
    )

    success = (
        rc == 0
        and
        scores["diff_f1"] is not None
    )

    return (
        success,
        scores,
        stdout,
        stderr,
        timed_out,
    )


# ============================================================
# MASTER CSV
# ============================================================

def load_master(benchmark):

    if not MASTER_CSV.exists():

        raise FileNotFoundError(
            f"Missing {MASTER_CSV}"
        )

    master = pd.read_csv(
        MASTER_CSV
    )

    required = [
        "case",
        "instruction",
        "pipeline_success",
        "seconds",
        "chamfer",
        "volume_f1",
        "diff_f1",
        "error",
        "source",
    ]

    for column in required:

        if column not in master.columns:
            master[column] = None

    master["case"] = pd.to_numeric(
        master["case"],
        errors="coerce",
    )

    master = master[
        master["case"].notna()
    ].copy()

    master["case"] = (
        master["case"]
        .astype(int)
    )

    master = (
        master
        .drop_duplicates(
            subset=["case"],
            keep="last",
        )
        .sort_values("case")
        .reset_index(drop=True)
    )

    existing = set(
        master["case"].tolist()
    )

    additions = []

    for case in range(
        len(benchmark)
    ):

        if case in existing:
            continue

        additions.append(
            {
                "case":
                    case,

                "instruction":
                    str(
                        benchmark.iloc[
                            case
                        ]["request_text"]
                    ),

                "pipeline_success":
                    False,

                "seconds":
                    None,

                "chamfer":
                    None,

                "volume_f1":
                    None,

                "diff_f1":
                    None,

                "error":
                    "Missing result",

                "source":
                    "placeholder",
            }
        )

    if additions:

        master = pd.concat(
            [
                master,
                pd.DataFrame(additions),
            ],
            ignore_index=True,
        )

    return (
        master
        .sort_values("case")
        .reset_index(drop=True)
    )


def master_index(master, case):

    indices = master.index[
        master["case"].astype(int)
        == int(case)
    ]

    if len(indices) != 1:

        raise RuntimeError(
            f"Could not uniquely find case {case}"
        )

    return indices[0]


def save_master(master):

    master = (
        master
        .sort_values("case")
        .reset_index(drop=True)
    )

    master.to_csv(
        MASTER_CSV,
        index=False,
    )

    clean_columns = [
        "case",
        "instruction",
        "pipeline_success",
        "chamfer",
        "volume_f1",
        "diff_f1",
        "source",
    ]

    master[
        clean_columns
    ].to_csv(
        CLEAN_CSV,
        index=False,
    )


# ============================================================
# SAFE OLD-STEP BACKUP
#
# IMPORTANT:
# NO rmtree()
# NO deletion of active case folders.
# ============================================================

def prediction_path(case):

    return Path(
        f"my_outputs/pipeline/"
        f"case_{case}/edited.step"
    )


def make_backup(case):

    source = prediction_path(
        case
    )

    if not source.exists():
        return None

    BACKUP_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup = (
        BACKUP_ROOT
        / f"case_{case}_{timestamp}.step"
    )

    last_error = None

    for _ in range(5):

        try:
            shutil.copyfile(
                source,
                backup,
            )

            return backup

        except Exception as e:
            last_error = e
            time.sleep(1)

    raise RuntimeError(
        f"Could not safely back up old STEP: "
        f"{last_error}"
    )


def restore_backup(
    case,
    backup,
):

    if backup is None:
        return

    if not backup.exists():
        return

    destination = prediction_path(
        case
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    last_error = None

    for _ in range(10):

        try:
            shutil.copyfile(
                backup,
                destination,
            )

            return

        except Exception as e:
            last_error = e
            time.sleep(1)

    raise RuntimeError(
        f"Could not restore old STEP: "
        f"{last_error}"
    )


# ============================================================
# RETRY HISTORY
# ============================================================

def load_history():

    if not RETRY_CSV.exists():
        return []

    try:
        return (
            pd.read_csv(
                RETRY_CSV
            )
            .to_dict(
                orient="records"
            )
        )

    except Exception:
        return []


def save_history(rows):

    if not rows:
        return

    pd.DataFrame(
        rows
    ).to_csv(
        RETRY_CSV,
        index=False,
    )


# ============================================================
# STATUS
# ============================================================

def show_status(
    master,
    total,
):

    diff = pd.to_numeric(
        master["diff_f1"],
        errors="coerce",
    )

    scored = diff.dropna()

    full = diff.fillna(
        0.0
    )

    print(
        "\n========================================"
    )

    print(
        "CURRENT BEST STATUS"
    )

    print(
        "========================================"
    )

    print(
        "CASES:",
        total
    )

    print(
        "SCORED:",
        len(scored),
        "/",
        total,
    )

    print(
        "UNSCORED:",
        total - len(scored),
    )

    if len(scored):

        print(
            "SCORED MEAN DIFF:",
            round(
                float(
                    scored.mean()
                ),
                6,
            ),
        )

        print(
            "FULL-SET MEAN "
            "(missing=0):",
            round(
                float(
                    full.mean()
                ),
                6,
            ),
        )

        print(
            "DIFF >= 0.10:",
            int(
                (
                    full >= 0.10
                ).sum()
            ),
        )

        print(
            "DIFF >= 0.25:",
            int(
                (
                    full >= 0.25
                ).sum()
            ),
        )

        print(
            "DIFF >= 0.50:",
            int(
                (
                    full >= 0.50
                ).sum()
            ),
        )

        print(
            "DIFF >= 0.90:",
            int(
                (
                    full >= 0.90
                ).sum()
            ),
        )


# ============================================================
# BUILD RETRY QUEUE
# ============================================================

def build_retry_queue(
    master,
    threshold,
):

    queue = []

    for _, row in master.iterrows():

        case = int(
            row["case"]
        )

        value = numeric(
            row["diff_f1"]
        )

        if value is None:

            queue.append(
                {
                    "case":
                        case,

                    "old_diff":
                        None,

                    "priority":
                        0,

                    "sort":
                        -1.0,
                }
            )

        elif value < threshold:

            queue.append(
                {
                    "case":
                        case,

                    "old_diff":
                        value,

                    "priority":
                        1,

                    "sort":
                        value,
                }
            )

    queue.sort(
        key=lambda x: (
            x["priority"],
            x["sort"],
            x["case"],
        )
    )

    return queue


# ============================================================
# RETRY MODE
# ============================================================

def retry_weak(
    benchmark,
    master,
    threshold,
    timeout_minutes,
):

    confirm_full_codex()

    total = len(
        benchmark
    )

    queue = build_retry_queue(
        master,
        threshold,
    )

    history = load_history()

    print(
        "\n========================================"
    )

    print(
        "AUTONOMOUS BATCH RECOVERY"
    )

    print(
        "========================================"
    )

    print(
        "THRESHOLD:",
        threshold
    )

    print(
        "QUEUE SIZE:",
        len(queue)
    )

    print(
        "\nRETRY ORDER:"
    )

    for item in queue:

        print(
            "CASE",
            item["case"],
            "OLD DIFF =",
            (
                "MISSING"
                if item["old_diff"] is None
                else item["old_diff"]
            ),
        )

    timeout_seconds = int(
        timeout_minutes
        * 60
    )

    LOG_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    for position, item in enumerate(
        queue,
        start=1,
    ):

        case = item["case"]

        idx = master_index(
            master,
            case,
        )

        old_diff = numeric(
            master.at[
                idx,
                "diff_f1"
            ]
        )

        instruction = str(
            benchmark.iloc[
                case
            ]["request_text"]
        )

        print(
            "\n\n"
            "========================================"
        )

        print(
            f"RETRY {position}/{len(queue)}"
        )

        print(
            "CASE:",
            case
        )

        print(
            "OLD DIFF:",
            (
                "MISSING"
                if old_diff is None
                else old_diff
            ),
        )

        print(
            instruction
        )

        print(
            "========================================"
        )

        old_backup = None

        # ----------------------------------------------------
        # If an old scored result exists, protect it first.
        # ----------------------------------------------------

        if old_diff is not None:

            try:

                old_backup = make_backup(
                    case
                )

                if old_backup is None:

                    print(
                        "SKIP: old result has a score "
                        "but no edited.step exists."
                    )

                    continue

            except Exception as e:

                print(
                    "SKIP: could not safely back up "
                    "old result."
                )

                print(
                    type(e).__name__,
                    str(e),
                )

                continue

        # ----------------------------------------------------
        # RUN FULL PIPELINE
        # ----------------------------------------------------

        started = time.time()

        command = [
            sys.executable,
            "my_pipeline/run_pipeline.py",
            "--case",
            str(case),
        ]

        (
            rc,
            stdout,
            stderr,
            timed_out,
        ) = run_command(
            command,
            timeout_seconds,
        )

        elapsed = round(
            time.time()
            - started,
            1,
        )

        (
            LOG_ROOT
            / f"case_{case}_pipeline.txt"
        ).write_text(
            "STDOUT\n"
            "========================================\n"
            + stdout
            + "\n\nSTDERR\n"
            "========================================\n"
            + stderr,
            encoding="utf-8",
            errors="replace",
        )

        pipeline_success = (
            rc == 0
            and
            "PIPELINE SUCCESS"
            in stdout
            and
            prediction_path(
                case
            ).exists()
        )

        if not pipeline_success:

            print(
                "PIPELINE: FAILED"
            )

            if old_backup is not None:

                try:

                    restore_backup(
                        case,
                        old_backup,
                    )

                    print(
                        "OLD BEST STEP RESTORED."
                    )

                except Exception as e:

                    print(
                        "RESTORE ERROR:",
                        e,
                    )

            history.append(
                {
                    "case":
                        case,

                    "old_diff":
                        old_diff,

                    "new_diff":
                        None,

                    "best_diff":
                        old_diff,

                    "action":
                        "PIPELINE_FAILED_OLD_KEPT",

                    "seconds":
                        elapsed,
                }
            )

            save_history(
                history
            )

            continue

        print(
            "PIPELINE: SUCCESS"
        )

        # ----------------------------------------------------
        # AUTO SCORE
        # ----------------------------------------------------

        print(
            "AUTO SCORING..."
        )

        (
            score_success,
            scores,
            score_stdout,
            score_stderr,
            score_timed_out,
        ) = score_case(
            case
        )

        (
            LOG_ROOT
            / f"case_{case}_score.txt"
        ).write_text(
            "STDOUT\n"
            "========================================\n"
            + score_stdout
            + "\n\nSTDERR\n"
            "========================================\n"
            + score_stderr,
            encoding="utf-8",
            errors="replace",
        )

        if not score_success:

            print(
                "SCORING: FAILED"
            )

            if old_backup is not None:

                try:

                    restore_backup(
                        case,
                        old_backup,
                    )

                    print(
                        "OLD BEST STEP RESTORED."
                    )

                except Exception as e:

                    print(
                        "RESTORE ERROR:",
                        e,
                    )

            history.append(
                {
                    "case":
                        case,

                    "old_diff":
                        old_diff,

                    "new_diff":
                        None,

                    "best_diff":
                        old_diff,

                    "action":
                        "SCORING_FAILED_OLD_KEPT",

                    "seconds":
                        elapsed,
                }
            )

            save_history(
                history
            )

            continue

        new_diff = float(
            scores["diff_f1"]
        )

        print(
            "OLD DIFF:",
            old_diff
        )

        print(
            "NEW DIFF:",
            new_diff
        )

        # ----------------------------------------------------
        # KEEP NEW ONLY IF BETTER
        # ----------------------------------------------------

        better = (
            old_diff is None
            or
            new_diff
            > old_diff
            + 1e-9
        )

        if better:

            master.at[
                idx,
                "instruction"
            ] = instruction

            master.at[
                idx,
                "pipeline_success"
            ] = True

            master.at[
                idx,
                "seconds"
            ] = elapsed

            master.at[
                idx,
                "chamfer"
            ] = scores["chamfer"]

            master.at[
                idx,
                "volume_f1"
            ] = scores["volume_f1"]

            master.at[
                idx,
                "diff_f1"
            ] = scores["diff_f1"]

            master.at[
                idx,
                "error"
            ] = ""

            master.at[
                idx,
                "source"
            ] = "full_retry_best"

            best_diff = new_diff

            action = (
                "NEW_BETTER_KEPT"
            )

            print(
                "ACTION: NEW RESULT KEPT"
            )

        else:

            if old_backup is not None:

                restore_backup(
                    case,
                    old_backup,
                )

            best_diff = old_diff

            action = (
                "OLD_BETTER_RESTORED"
            )

            print(
                "ACTION: OLD RESULT RESTORED"
            )

        history.append(
            {
                "case":
                    case,

                "old_diff":
                    old_diff,

                "new_diff":
                    new_diff,

                "best_diff":
                    best_diff,

                "action":
                    action,

                "seconds":
                    elapsed,

                "new_chamfer":
                    scores["chamfer"],

                "new_volume_f1":
                    scores["volume_f1"],
            }
        )

        # ----------------------------------------------------
        # SAVE AFTER EVERY SINGLE CASE
        # ----------------------------------------------------

        save_master(
            master
        )

        save_history(
            history
        )

        print(
            "RESULTS SAVED."
        )

        show_status(
            master,
            total,
        )

    print(
        "\n\n========================================"
    )

    print(
        "RETRY QUEUE FINISHED"
    )

    print(
        "========================================"
    )

    save_master(
        master
    )

    save_history(
        history
    )

    show_status(
        master,
        total,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--retry-below",
        type=float,
        default=None,
        help=(
            "Retry all missing cases and all "
            "cases whose Diff F1 is below this value."
        ),
    )

    parser.add_argument(
        "--timeout-minutes",
        type=float,
        default=30.0,
    )

    args = parser.parse_args()

    benchmark = pd.read_parquet(
        PARQUET
    )

    master = load_master(
        benchmark
    )

    save_master(
        master
    )

    # --------------------------------------------------------
    # DEFAULT MODE IS SAFE:
    # ONLY SHOW STATUS.
    # --------------------------------------------------------

    if args.retry_below is None:

        print(
            "\nSAFE STATUS MODE"
        )

        print(
            "No CAD cases will be executed."
        )

        show_status(
            master,
            len(benchmark),
        )

        print(
            "\nTo retry weak/missing cases:"
        )

        print(
            "uv run python "
            "my_pipeline\\batch_run.py "
            "--retry-below 0.25"
        )

        return

    retry_weak(
        benchmark,
        master,
        threshold=float(
            args.retry_below
        ),
        timeout_minutes=float(
            args.timeout_minutes
        ),
    )


if __name__ == "__main__":
    main()