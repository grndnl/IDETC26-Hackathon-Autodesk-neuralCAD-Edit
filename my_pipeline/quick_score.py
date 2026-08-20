import os
import glob
import cadquery as cq

from src.utils.process_config import load_config
from src.utils.db import DatabaseManager

from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.evals_diff import volumetric_f1, diff_f1


REQUEST_ID = "ZK22J6VYRKQ2RTFD_1758875163.609787"

CONFIG = "src/config/edit_192_external.json"
DATA_ROOT = "data/edit_192_external"
PRED_STEP = "my_outputs/case_0/edited.step"

TMP_DIR = "my_outputs/case_0/score_tmp"


def find_step(brep_id):
    pattern = os.path.join(
        DATA_ROOT,
        "breps",
        f"{brep_id}.step"
    )

    matches = glob.glob(pattern)

    if not matches:
        raise FileNotFoundError(
            f"STEP not found for BREP {brep_id}"
        )

    return matches[0]


def step_to_stl(step_path, stl_path):
    model = cq.importers.importStep(step_path)

    cq.exporters.export(
        model,
        stl_path,
        exportType="STL"
    )


# --------------------------------------------------
# Get start + Human GT from database
# --------------------------------------------------

config = load_config(CONFIG)
dbm = DatabaseManager(config)

request = dbm.requests.find_one({
    "_id": REQUEST_ID
})

gt_edit = dbm.edits.find_one({
    "request": REQUEST_ID,
    "user": request["user"]
})

start_brep_id = request["brep_start"]
gt_brep_id = gt_edit["brep_end"]

start_step = find_step(start_brep_id)
gt_step = find_step(gt_brep_id)

print("START:", start_step)
print("GT:", gt_step)
print("PRED:", PRED_STEP)


# --------------------------------------------------
# STEP -> STL
# --------------------------------------------------

os.makedirs(TMP_DIR, exist_ok=True)

start_stl = os.path.join(TMP_DIR, "start.stl")
gt_stl = os.path.join(TMP_DIR, "gt.stl")
pred_stl = os.path.join(TMP_DIR, "pred.stl")

step_to_stl(start_step, start_stl)
step_to_stl(gt_step, gt_stl)
step_to_stl(PRED_STEP, pred_stl)


# Metric functions expect paths relative to db.root_dir
root = os.getcwd()

start_rel = os.path.relpath(start_stl, root)
gt_rel = os.path.relpath(gt_stl, root)
pred_rel = os.path.relpath(pred_stl, root)


class DummyDB:
    root_dir = root


score_db = DummyDB()


# --------------------------------------------------
# Official metrics
# --------------------------------------------------

chamfer = chamfer_similarity_norm(
    gt_rel,
    pred_rel,
    score_db
)

volume = volumetric_f1(
    gt_rel,
    pred_rel,
    score_db
)

diff = diff_f1(
    gt_rel,
    pred_rel,
    score_db,
    start_rel=start_rel
)


print("\n==============================")
print("CASE 0 SCORE")
print("==============================")
print(f"Chamfer similarity : {chamfer:.6f}")
print(f"Volume F1          : {volume:.6f}")
print(f"Diff F1            : {diff:.6f}")
print("==============================")