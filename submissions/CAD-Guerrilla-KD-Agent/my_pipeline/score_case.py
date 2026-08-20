import argparse
import glob
import os
from pathlib import Path

import cadquery as cq
import pandas as pd

from src.utils.process_config import load_config
from src.utils.db import DatabaseManager
from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.evals_diff import volumetric_f1, diff_f1


PARQUET = Path(
    "data/edit_192_external/parquets/val_edit_text.parquet"
)

CONFIG = "src/config/edit_192_external.json"
DATA_ROOT = "data/edit_192_external"

SCORE_ROOT = Path(
    "my_outputs/pipeline_scores"
)


def find_step(brep_id):
    pattern = os.path.join(
        DATA_ROOT,
        "breps",
        f"{brep_id}.step",
    )

    matches = glob.glob(pattern)

    if not matches:
        raise FileNotFoundError(
            f"STEP not found for BREP: {brep_id}"
        )

    return matches[0]


def step_to_stl(
    step_path,
    stl_path,
):
    model = cq.importers.importStep(
        str(step_path)
    )

    cq.exporters.export(
        model,
        str(stl_path),
        exportType="STL",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--pred",
        type=str,
        default=None,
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

    request_id = str(
        row["request"]
    )

    if args.pred is None:
        pred_step = Path(
            f"my_outputs/pipeline/"
            f"case_{args.case}/edited.step"
        )
    else:
        pred_step = Path(
            args.pred
        )

    if not pred_step.exists():
        raise FileNotFoundError(
            f"Prediction STEP not found: {pred_step}"
        )

    config = load_config(
        CONFIG
    )

    dbm = DatabaseManager(
        config
    )

    request = dbm.requests.find_one({
        "_id": request_id
    })

    if request is None:
        raise RuntimeError(
            f"Request not found: {request_id}"
        )

    gt_edit = dbm.edits.find_one({
        "request": request_id,
        "user": request["user"],
    })

    if gt_edit is None:
        raise RuntimeError(
            "Requestor human GT edit not found."
        )

    start_step = find_step(
        request["brep_start"]
    )

    gt_step = find_step(
        gt_edit["brep_end"]
    )

    score_dir = (
        SCORE_ROOT
        / f"case_{args.case}"
    )

    score_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    start_stl = (
        score_dir
        / "start.stl"
    )

    gt_stl = (
        score_dir
        / "gt.stl"
    )

    pred_stl = (
        score_dir
        / "pred.stl"
    )

    print(
        "\n=================================="
    )
    print(
        f"CASE {args.case} SCORING"
    )
    print(
        "=================================="
    )

    print(
        "REQUEST:",
        request_id
    )

    print(
        "START:",
        start_step
    )

    print(
        "GT:",
        gt_step
    )

    print(
        "PRED:",
        pred_step
    )

    step_to_stl(
        start_step,
        start_stl,
    )

    step_to_stl(
        gt_step,
        gt_stl,
    )

    step_to_stl(
        pred_step,
        pred_stl,
    )

    root = os.getcwd()

    start_rel = os.path.relpath(
        start_stl,
        root,
    )

    gt_rel = os.path.relpath(
        gt_stl,
        root,
    )

    pred_rel = os.path.relpath(
        pred_stl,
        root,
    )

    class DummyDB:
        root_dir = root

    score_db = DummyDB()

    chamfer = chamfer_similarity_norm(
        gt_rel,
        pred_rel,
        score_db,
    )

    volume = volumetric_f1(
        gt_rel,
        pred_rel,
        score_db,
    )

    diff = diff_f1(
        gt_rel,
        pred_rel,
        score_db,
        start_rel=start_rel,
    )

    print(
        "\n=================================="
    )
    print(
        f"CASE {args.case} SCORE"
    )
    print(
        "=================================="
    )

    print(
        f"Chamfer similarity : {chamfer:.6f}"
    )

    print(
        f"Volume F1          : {volume:.6f}"
    )

    print(
        f"Diff F1            : {diff:.6f}"
    )

    print(
        "=================================="
    )


if __name__ == "__main__":
    main()