#!/usr/bin/env python3
"""Run the public HuskyForge production profile on neuralCAD-Edit."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import BinaryIO


TEAM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
FRAMEWORK_ROOT = TEAM_ROOT / "framework" / "huskyforge"
BENCHMARK_RUNNER = FRAMEWORK_ROOT / "src" / "scripts" / "huskyforge_benchmark.py"
PUBLIC_USER_ID = "Parametric-Husky_HuskyForge"


def command_environment() -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = [str(FRAMEWORK_ROOT), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=6)
    parser.add_argument("--config", default="src/config/edit_192_external.json")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()

    if args.shards < 1:
        raise ValueError("--shards must be at least 1")

    relative_output = Path(
        "data/model_outputs/edit_v2/cadquery_script/"
        f"{PUBLIC_USER_ID}/val_edit_text"
    )
    output_dir = REPO_ROOT / relative_output
    if output_dir.exists():
        if not args.replace:
            raise FileExistsError(
                f"{output_dir} already exists; pass --replace to rerun deliberately"
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    env = command_environment()
    processes: list[tuple[int, subprocess.Popen[bytes], BinaryIO]] = []
    started = time.monotonic()
    for shard_index in range(args.shards):
        log_handle = (output_dir / f"shard_{shard_index}.log").open("wb")
        command = [
            sys.executable,
            str(BENCHMARK_RUNNER),
            "--config",
            args.config,
            "--output-dir",
            str(relative_output),
            "--user-id",
            PUBLIC_USER_ID,
            "--arm",
            "huskyforge-production",
            "--shard",
            f"{shard_index}/{args.shards}",
            "--keep-existing",
        ]
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        processes.append((shard_index, process, log_handle))

    failures: list[int] = []
    for shard_index, process, log_handle in processes:
        return_code = process.wait()
        log_handle.close()
        if return_code:
            failures.append(shard_index)
    if failures:
        raise RuntimeError(f"HuskyForge shards failed: {failures}")

    if not args.skip_evaluation:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.scripts.prepare_v2_outputs",
                str(relative_output.parent),
                "--views",
            ],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "src/scripts/build_instructions_db.py", "--config", args.config],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "src/scripts/run_all_benchmarks.py", "--config", args.config],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )

    elapsed = time.monotonic() - started
    print(f"HuskyForge completed in {elapsed / 60:.1f} minutes: {output_dir}")


if __name__ == "__main__":
    main()
