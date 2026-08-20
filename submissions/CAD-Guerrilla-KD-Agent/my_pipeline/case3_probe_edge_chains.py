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
    "my_outputs/case3_chain_probe"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHAMFER_SIZE = 1.0
BBOX_PADDING = 3.0
CENTER_TOLERANCE = 0.15
LENGTH_TOLERANCE = 0.10
VERTEX_TOLERANCE = 0.02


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


def point_distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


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

    if (
        point_distance(
            a.Center(),
            b.Center(),
        )
        > CENTER_TOLERANCE
    ):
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

    return (
        length_difference
        <= length_limit
    )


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

    for edge in intermediate_edges:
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
                edge
            )

    return new_edges


def get_edge_points(edge):
    vertices = edge.Vertices()

    if len(vertices) >= 2:
        return [
            vertex.Center()
            for vertex in vertices
        ]

    try:
        return [
            edge.positionAt(0.0),
            edge.positionAt(1.0),
        ]

    except Exception:
        return [
            edge.Center()
        ]


def edges_connected(a, b):
    points_a = get_edge_points(a)
    points_b = get_edge_points(b)

    for point_a in points_a:
        for point_b in points_b:
            if (
                point_distance(
                    point_a,
                    point_b,
                )
                <= VERTEX_TOLERANCE
            ):
                return True

    return False


def build_chains(edges):
    parent = list(
        range(len(edges))
    )

    def find(x):
        while parent[x] != x:
            parent[x] = parent[
                parent[x]
            ]

            x = parent[x]

        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for i in range(len(edges)):
        for j in range(
            i + 1,
            len(edges),
        ):
            if edges_connected(
                edges[i],
                edges[j],
            ):
                union(i, j)

    groups = {}

    for i, edge in enumerate(edges):
        root = find(i)

        groups.setdefault(
            root,
            [],
        ).append(edge)

    return list(
        groups.values()
    )


def chain_info(
    chain,
    chain_number,
):
    centers = []

    total_length = 0.0

    geom_types = []

    for edge in chain:
        center = edge.Center()

        centers.append(
            [
                round(center.x, 4),
                round(center.y, 4),
                round(center.z, 4),
            ]
        )

        total_length += (
            edge.Length()
        )

        geom_types.append(
            edge.geomType()
        )

    return {
        "chain_id": (
            f"C{chain_number}"
        ),
        "edge_count": len(
            chain
        ),
        "total_length_mm": round(
            total_length,
            4,
        ),
        "geom_types": sorted(
            set(geom_types)
        ),
        "centers_mm": centers,
    }


def probe_chain(
    shape,
    chain,
):
    try:
        base = (
            cq.Workplane("XY")
            .newObject(
                [shape]
            )
        )

        selected = (
            base.newObject(
                chain
            )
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

        volume_change = abs(
            abs(result.Volume())
            - abs(shape.Volume())
        )

        area_change = abs(
            abs(result.Area())
            - abs(shape.Area())
        )

        changed = (
            volume_change > 1.0e-8
            or area_change > 1.0e-8
            or len(result.Faces())
            != len(shape.Faces())
            or len(result.Edges())
            != len(shape.Edges())
        )

        if not changed:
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

new_edges = find_local_new_edges(
    original_shape,
    intermediate_shape,
    ff249["bbox_mm"],
)

print(
    "\nLOCAL NEW EDGES:",
    len(new_edges),
)

chains = build_chains(
    new_edges
)

print(
    "CONNECTED CHAINS:",
    len(chains),
)

reports = []

for index, chain in enumerate(
    chains,
    start=1,
):
    info = chain_info(
        chain,
        index,
    )

    print(
        "\n=============================="
    )

    print(
        info["chain_id"]
    )

    print(
        "EDGE COUNT:",
        info["edge_count"]
    )

    print(
        "TOTAL LENGTH:",
        info["total_length_mm"]
    )

    print(
        "TYPES:",
        info["geom_types"]
    )

    print(
        "CENTERS:"
    )

    for center in info[
        "centers_mm"
    ]:
        print(center)

    success, result = (
        probe_chain(
            intermediate_shape,
            chain,
        )
    )

    info[
        "chamfer_1mm_feasible"
    ] = success

    if success:
        output_step = (
            OUTPUT_DIR
            / (
                f"{info['chain_id']}"
                ".step"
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

    reports.append(
        info
    )


report_file = (
    OUTPUT_DIR
    / "report.json"
)

report_file.write_text(
    json.dumps(
        reports,
        indent=2,
    ),
    encoding="utf-8",
)

feasible = [
    report
    for report
    in reports
    if report[
        "chamfer_1mm_feasible"
    ]
]

print(
    "\n=============================="
)

print(
    "LOCAL NEW EDGES:",
    len(new_edges),
)

print(
    "CONNECTED CHAINS:",
    len(chains),
)

print(
    "1 MM FEASIBLE CHAINS:",
    len(feasible),
)

print(
    "=============================="
)

for report in feasible:
    print(
        report[
            "chain_id"
        ],
        "edges=",
        report[
            "edge_count"
        ],
        "length=",
        report[
            "total_length_mm"
        ],
    )