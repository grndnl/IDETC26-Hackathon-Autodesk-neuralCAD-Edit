import json
import math
from pathlib import Path

import cadquery as cq
import pandas as pd


PARQUET = Path(
    "data/edit_192_external/parquets/val_edit_text.parquet"
)

DATA_ROOT = Path(
    "data/edit_192_external"
)

FEATURE_FILE = Path(
    "my_outputs/fillet_candidates/case_3.json"
)

INTERMEDIATE_STEP = Path(
    "my_outputs/case3_remove_fillet/tmp.step"
)

OUTPUT_DIR = Path(
    "my_outputs/case3_edge_probe"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHAMFER_SIZE = 1.0
BBOX_PADDING = 3.0
CENTER_TOLERANCE = 0.15
LENGTH_TOLERANCE = 0.10


def flatten(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten(item)

    elif hasattr(value, "tolist"):
        yield from flatten(
            value.tolist()
        )

    else:
        yield value


def find_step_path(value):
    for item in flatten(value):
        if not isinstance(item, str):
            continue

        if not item.lower().endswith(
            (".step", ".stp")
        ):
            continue

        path = Path(item)

        if path.exists():
            return path.resolve()

        path = DATA_ROOT / path

        if path.exists():
            return path.resolve()

    raise FileNotFoundError(
        "Could not find original STEP."
    )


def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def edge_info(edge, index):
    center = edge.Center()
    bbox = edge.BoundingBox()

    info = {
        "edge_index": index,
        "geom_type": edge.geomType(),
        "length_mm": round(
            edge.Length(),
            5,
        ),
        "center_mm": [
            round(center.x, 5),
            round(center.y, 5),
            round(center.z, 5),
        ],
        "bbox_mm": {
            "x": [
                round(bbox.xmin, 5),
                round(bbox.xmax, 5),
            ],
            "y": [
                round(bbox.ymin, 5),
                round(bbox.ymax, 5),
            ],
            "z": [
                round(bbox.zmin, 5),
                round(bbox.zmax, 5),
            ],
        },
    }

    try:
        if edge.geomType() == "CIRCLE":
            info["radius_mm"] = round(
                edge.radius(),
                5,
            )
    except Exception:
        pass

    return info


def inside_feature_region(
    edge,
    feature_bbox,
):
    bbox = edge.BoundingBox()

    xmin = (
        feature_bbox["x"][0]
        - BBOX_PADDING
    )

    xmax = (
        feature_bbox["x"][1]
        + BBOX_PADDING
    )

    ymin = (
        feature_bbox["y"][0]
        - BBOX_PADDING
    )

    ymax = (
        feature_bbox["y"][1]
        + BBOX_PADDING
    )

    zmin = (
        feature_bbox["z"][0]
        - BBOX_PADDING
    )

    zmax = (
        feature_bbox["z"][1]
        + BBOX_PADDING
    )

    return (
        bbox.xmax >= xmin
        and bbox.xmin <= xmax
        and bbox.ymax >= ymin
        and bbox.ymin <= ymax
        and bbox.zmax >= zmin
        and bbox.zmin <= zmax
    )


def edges_match(a, b):
    if (
        a.geomType()
        != b.geomType()
    ):
        return False

    if distance(
        a.Center(),
        b.Center(),
    ) > CENTER_TOLERANCE:
        return False

    length_difference = abs(
        a.Length()
        - b.Length()
    )

    length_limit = max(
        LENGTH_TOLERANCE,
        max(
            a.Length(),
            b.Length(),
        ) * 0.02,
    )

    if (
        length_difference
        > length_limit
    ):
        return False

    return True


def find_local_new_edges(
    original_shape,
    intermediate_shape,
    feature_bbox,
):
    original_edges = [
        edge
        for edge
        in original_shape.Edges()
        if inside_feature_region(
            edge,
            feature_bbox,
        )
    ]

    intermediate_edges = [
        edge
        for edge
        in intermediate_shape.Edges()
        if inside_feature_region(
            edge,
            feature_bbox,
        )
    ]

    new_edges = []

    for index, edge in enumerate(
        intermediate_edges
    ):
        matched = False

        for old_edge in original_edges:
            if edges_match(
                edge,
                old_edge,
            ):
                matched = True
                break

        if not matched:
            new_edges.append(
                (
                    index,
                    edge,
                )
            )

    return new_edges


def probe_chamfer(
    shape,
    edge,
):
    try:
        base = (
            cq.Workplane("XY")
            .newObject(
                [shape]
            )
        )

        selected = base.newObject(
            [edge]
        )

        result = (
            selected
            .chamfer(
                CHAMFER_SIZE
            )
            .val()
        )

        if result is None:
            return False, None

        if result.isNull():
            return False, None

        if not result.isValid():
            return False, None

        before_volume = abs(
            shape.Volume()
        )

        after_volume = abs(
            result.Volume()
        )

        volume_change = abs(
            after_volume
            - before_volume
        )

        if volume_change < 1.0e-8:
            return False, None

        return True, result

    except Exception:
        return False, None


df = pd.read_parquet(
    PARQUET
)

row = df.iloc[3]

original_step = find_step_path(
    row["brep_start_path"]
)

feature_data = json.loads(
    FEATURE_FILE.read_text(
        encoding="utf-8"
    )
)

ff249 = None

for feature in feature_data[
    "features"
]:
    if (
        feature["feature_id"]
        == "FF249"
    ):
        ff249 = feature
        break

if ff249 is None:
    raise RuntimeError(
        "FF249 not found."
    )

original_shape = (
    cq.importers
    .importStep(
        str(original_step)
    )
    .val()
)

intermediate_shape = (
    cq.importers
    .importStep(
        str(
            INTERMEDIATE_STEP
        )
    )
    .val()
)

new_edges = (
    find_local_new_edges(
        original_shape,
        intermediate_shape,
        ff249["bbox_mm"],
    )
)

print(
    "\nLOCAL NEW EDGES:",
    len(new_edges),
)

results = []

for number, (
    edge_index,
    edge,
) in enumerate(
    new_edges,
    start=1,
):
    info = edge_info(
        edge,
        edge_index,
    )

    print(
        "\nCANDIDATE",
        number,
    )

    print(
        json.dumps(
            info,
            indent=2,
        )
    )

    success, result = (
        probe_chamfer(
            intermediate_shape,
            edge,
        )
    )

    info[
        "chamfer_1mm_feasible"
    ] = success

    if success:
        output_step = (
            OUTPUT_DIR
            / (
                f"candidate_"
                f"{number}.step"
            )
        )

        cq.exporters.export(
            result,
            str(output_step),
        )

        info[
            "output_step"
        ] = str(
            output_step
        )

        print(
            "1 MM CHAMFER: SUCCESS"
        )

    else:
        print(
            "1 MM CHAMFER: FAILED"
        )

    results.append(
        info
    )

report_file = (
    OUTPUT_DIR
    / "report.json"
)

report_file.write_text(
    json.dumps(
        results,
        indent=2,
    ),
    encoding="utf-8",
)

feasible = [
    item
    for item in results
    if item[
        "chamfer_1mm_feasible"
    ]
]

print(
    "\n============================"
)

print(
    "LOCAL NEW EDGES:",
    len(results),
)

print(
    "1 MM FEASIBLE:",
    len(feasible),
)

print(
    "============================"
)

for item in feasible:
    print(
        item["edge_index"],
        item["geom_type"],
        item["center_mm"],
        item["length_mm"],
    )