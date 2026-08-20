import os
import glob
import cadquery as cq

from src.utils.process_config import load_config
from src.utils.db import DatabaseManager
from src.utils.evals_feature_geometric import chamfer_similarity_norm
from src.utils.evals_diff import volumetric_f1, diff_f1


REQUEST_ID = "4S7JQK6ZQMAD25GL_1758863141.735564"

CONFIG = "src/config/edit_192_external.json"
DATA_ROOT = "data/edit_192_external"

OUTPUT_DIR = "my_outputs/case12_topology_variants"

FILLET_SIZE = 2.0


VARIANTS = {
    "BOTH_LOOPS": [
        0, 2, 4, 5, 7, 8, 10, 11
    ],

    "LOOP1_PLUS_BRIDGE": [
        0, 1, 4, 7, 10
    ],

    "LOOP2_PLUS_BRIDGE": [
        1, 2, 5, 8, 11
    ],

    "ALL_FG1": [
        0, 1, 2, 4, 5, 7, 8, 10, 11
    ],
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


def step_to_stl(step_path, stl_path):
    model = cq.importers.importStep(
        step_path
    )

    cq.exporters.export(
        model,
        stl_path,
        exportType="STL",
    )


config = load_config(CONFIG)
dbm = DatabaseManager(config)

request = dbm.requests.find_one({
    "_id": REQUEST_ID
})

gt_edit = dbm.edits.find_one({
    "request": REQUEST_ID,
    "user": request["user"],
})

start_step = find_step(
    request["brep_start"]
)

gt_step = find_step(
    gt_edit["brep_end"]
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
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

shape = (
    cq.importers
    .importStep(
        start_step
    )
    .val()
)

all_edges = shape.Edges()

results = []


for name, edge_indices in VARIANTS.items():

    print(
        "\n=================================="
    )

    print(name)

    print(
        "EDGES:",
        edge_indices
    )

    selected_edges = [
        all_edges[index]
        for index in edge_indices
    ]

    try:
        result = (
            cq.Workplane("XY")
            .newObject([shape])
            .newObject(selected_edges)
            .fillet(FILLET_SIZE)
            .val()
        )

        if result is None:
            raise RuntimeError(
                "No result"
            )

        if result.isNull():
            raise RuntimeError(
                "Null result"
            )

        if not result.isValid():
            raise RuntimeError(
                "Invalid result"
            )

    except Exception as e:

        print(
            "FILLET FAILED:",
            type(e).__name__,
            e,
        )

        continue

    pred_step = os.path.join(
        OUTPUT_DIR,
        f"{name}.step",
    )

    pred_stl = os.path.join(
        OUTPUT_DIR,
        f"{name}.stl",
    )

    cq.exporters.export(
        result,
        pred_step,
    )

    cq.exporters.export(
        result,
        pred_stl,
        exportType="STL",
    )

    pred_rel = os.path.relpath(
        pred_stl,
        root,
    )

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

    results.append({
        "name": name,
        "edges": edge_indices,
        "chamfer": chamfer,
        "volume": volume,
        "diff": diff,
        "step": pred_step,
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
    "TOPOLOGY VARIANT RANKING"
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
        f"edges={item['edges']} "
        f"Diff={item['diff']:.6f} "
        f"Chamfer={item['chamfer']:.6f} "
        f"Volume={item['volume']:.6f}"
    )