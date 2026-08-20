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

OUTPUT_DIR = "my_outputs/case12_subset_diagnostic"

FILLET_SIZE = 2.0

FG1 = [
    0,
    1,
    2,
    4,
    5,
    7,
    8,
    10,
    11,
]


def find_step(brep_id):
    path = os.path.join(
        DATA_ROOT,
        "breps",
        f"{brep_id}.step",
    )

    matches = glob.glob(path)

    if not matches:
        raise FileNotFoundError(
            f"STEP not found: {brep_id}"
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

request = dbm.requests.find_one(
    {
        "_id": REQUEST_ID
    }
)

gt_edit = dbm.edits.find_one(
    {
        "request": REQUEST_ID,
        "user": request["user"],
    }
)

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

edges = shape.Edges()

results = []

print("\nCASE 12 FG1 SINGLE-EDGE DIAGNOSTIC")
print("START:", start_step)
print("GT:", gt_step)

for edge_index in FG1:
    print(
        "\n=============================="
    )

    print(
        "EDGE",
        edge_index
    )

    edge = edges[
        edge_index
    ]

    center = edge.Center()

    print(
        "TYPE:",
        edge.geomType()
    )

    print(
        "CENTER:",
        [
            round(center.x, 4),
            round(center.y, 4),
            round(center.z, 4),
        ]
    )

    print(
        "LENGTH:",
        round(
            edge.Length(),
            4,
        )
    )

    try:
        result = (
            cq.Workplane("XY")
            .newObject(
                [shape]
            )
            .newObject(
                [edge]
            )
            .fillet(
                FILLET_SIZE
            )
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
            "FAILED:",
            type(e).__name__,
            e,
        )

        continue

    pred_step = os.path.join(
        OUTPUT_DIR,
        f"edge_{edge_index}.step",
    )

    pred_stl = os.path.join(
        OUTPUT_DIR,
        f"edge_{edge_index}.stl",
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

    item = {
        "edge": edge_index,
        "type": edge.geomType(),
        "center": [
            round(center.x, 4),
            round(center.y, 4),
            round(center.z, 4),
        ],
        "length": round(
            edge.Length(),
            4,
        ),
        "chamfer": chamfer,
        "volume": volume,
        "diff": diff,
    }

    results.append(
        item
    )

    print(
        f"Chamfer : {chamfer:.6f}"
    )

    print(
        f"Volume  : {volume:.6f}"
    )

    print(
        f"Diff F1 : {diff:.6f}"
    )


results.sort(
    key=lambda x: x["diff"],
    reverse=True,
)

print(
    "\n======================================"
)

print(
    "RANKED BY DIFF F1"
)

print(
    "======================================"
)

for rank, item in enumerate(
    results,
    start=1,
):
    print(
        f"{rank:2d}. "
        f"EDGE {item['edge']:2d} "
        f"{item['type']:8s} "
        f"Diff={item['diff']:.6f} "
        f"Chamfer={item['chamfer']:.6f} "
        f"Volume={item['volume']:.6f} "
        f"center={item['center']}"
    )