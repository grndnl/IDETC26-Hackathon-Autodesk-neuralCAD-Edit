import os
import glob
import cadquery as cq

from src.utils.process_config import load_config
from src.utils.db import DatabaseManager

from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.evals_diff import volumetric_f1, diff_f1


REQUEST_ID = "B7A2N74ZJBF9MZHU_1770166901.871316"

CONFIG = "src/config/edit_192_external.json"
DATA_ROOT = "data/edit_192_external"

OUTPUT_DIR = "my_outputs/case38_score"

PREDICTIONS = {
    "HEX_0_DEG":
        "my_outputs/case38_hex/hex_0deg.step",

    "HEX_30_DEG":
        "my_outputs/case38_hex/hex_30deg.step",
}


def find_step(brep_id):
    pattern = os.path.join(
        DATA_ROOT,
        "breps",
        f"{brep_id}.step",
    )

    matches = glob.glob(pattern)

    if not matches:
        raise FileNotFoundError(
            f"STEP not found for BREP {brep_id}"
        )

    return matches[0]


def step_to_stl(
    step_path,
    stl_path,
):
    model = cq.importers.importStep(
        step_path
    )

    cq.exporters.export(
        model,
        stl_path,
        exportType="STL",
    )


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


config = load_config(CONFIG)
dbm = DatabaseManager(config)

request = dbm.requests.find_one({
    "_id": REQUEST_ID
})

if request is None:
    raise RuntimeError(
        f"Request not found: {REQUEST_ID}"
    )


gt_edit = dbm.edits.find_one({
    "request": REQUEST_ID,
    "user": request["user"],
})

if gt_edit is None:
    raise RuntimeError(
        "Requestor GT edit not found."
    )


start_brep_id = request[
    "brep_start"
]

gt_brep_id = gt_edit[
    "brep_end"
]


start_step = find_step(
    start_brep_id
)

gt_step = find_step(
    gt_brep_id
)


print(
    "\nREQUEST:",
    REQUEST_ID
)

print(
    "START:",
    start_step
)

print(
    "GT:",
    gt_step
)


start_stl = os.path.join(
    OUTPUT_DIR,
    "start.stl",
)

gt_stl = os.path.join(
    OUTPUT_DIR,
    "gt.stl",
)


step_to_stl(
    start_step,
    start_stl,
)

step_to_stl(
    gt_step,
    gt_stl,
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


class DummyDB:
    root_dir = root


score_db = DummyDB()

results = []


for name, pred_step in PREDICTIONS.items():

    print(
        "\n=================================="
    )

    print(name)

    print(
        "PRED:",
        pred_step
    )

    if not os.path.exists(
        pred_step
    ):
        print(
            "MISSING STEP"
        )

        continue


    pred_stl = os.path.join(
        OUTPUT_DIR,
        f"{name}.stl",
    )


    step_to_stl(
        pred_step,
        pred_stl,
    )


    pred_rel = os.path.relpath(
        pred_stl,
        root,
    )


    chamfer = (
        chamfer_similarity_norm(
            gt_rel,
            pred_rel,
            score_db,
        )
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


    results.append({
        "name": name,
        "step": pred_step,
        "chamfer": chamfer,
        "volume": volume,
        "diff": diff,
    })


    print(
        f"Chamfer similarity : {chamfer:.6f}"
    )

    print(
        f"Volume F1          : {volume:.6f}"
    )

    print(
        f"Diff F1            : {diff:.6f}"
    )


results.sort(
    key=lambda x: x["diff"],
    reverse=True,
)


print(
    "\n=================================="
)

print(
    "CASE 38 RANKING"
)

print(
    "=================================="
)


for rank, item in enumerate(
    results,
    start=1,
):

    print(
        f"{rank}. "
        f"{item['name']} "
        f"Diff={item['diff']:.6f} "
        f"Chamfer={item['chamfer']:.6f} "
        f"Volume={item['volume']:.6f}"
    )