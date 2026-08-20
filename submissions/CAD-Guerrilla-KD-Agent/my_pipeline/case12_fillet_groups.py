import json
import math
from pathlib import Path

import cadquery as cq


INPUT_REPORT = Path(
    "my_outputs/case12_fillet_probe/report.json"
)

OUTPUT_DIR = Path(
    "my_outputs/case12_fillet_groups"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FILLET_SIZE = 2.0
VERTEX_TOLERANCE = 0.05


def point_distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def edge_points(edge):
    vertices = edge.Vertices()

    if len(vertices) >= 2:
        return [
            vertex.Center()
            for vertex in vertices
        ]

    if len(vertices) == 1:
        return [
            vertices[0].Center()
        ]

    return []


def connected(edge_a, edge_b):
    points_a = edge_points(edge_a)
    points_b = edge_points(edge_b)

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


def build_groups(edges):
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
            if connected(
                edges[i][1],
                edges[j][1],
            ):
                union(i, j)

    groups = {}

    for i, item in enumerate(edges):
        root = find(i)

        groups.setdefault(
            root,
            [],
        ).append(item)

    return list(
        groups.values()
    )


def probe_group(shape, group):
    selected_edges = [
        edge
        for _, edge
        in group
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


report = json.loads(
    INPUT_REPORT.read_text(
        encoding="utf-8"
    )
)

step_path = Path(
    report["step_path"]
)

shape = (
    cq.importers
    .importStep(
        str(step_path)
    )
    .val()
)

all_edges = shape.Edges()

feasible_edges = []

for item in report[
    "feasible_edges"
]:
    edge_index = item[
        "edge_index"
    ]

    feasible_edges.append(
        (
            edge_index,
            all_edges[edge_index],
        )
    )

groups = build_groups(
    feasible_edges
)

print(
    "\nFEASIBLE INDIVIDUAL EDGES:",
    len(feasible_edges),
)

print(
    "CONNECTED GROUPS:",
    len(groups),
)

results = []

for group_number, group in enumerate(
    groups,
    start=1,
):
    edge_indices = [
        edge_index
        for edge_index, _
        in group
    ]

    centers = []

    total_length = 0.0

    geom_types = []

    for edge_index, edge in group:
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

    info = {
        "group_id": f"FG{group_number}",
        "edge_indices": edge_indices,
        "edge_count": len(group),
        "geom_types": sorted(
            set(geom_types)
        ),
        "total_length_mm": round(
            total_length,
            4,
        ),
        "centers_mm": centers,
    }

    print(
        "\n=============================="
    )

    print(
        info["group_id"]
    )

    print(
        "EDGES:",
        edge_indices,
    )

    print(
        "COUNT:",
        info["edge_count"],
    )

    print(
        "TYPES:",
        info["geom_types"],
    )

    print(
        "TOTAL LENGTH:",
        info["total_length_mm"],
    )

    success, result = probe_group(
        shape,
        group,
    )

    info[
        "fillet_2mm_feasible"
    ] = success

    if success:
        output_step = (
            OUTPUT_DIR
            / (
                f"{info['group_id']}"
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
            "2 MM FILLET: SUCCESS"
        )

    else:
        print(
            "2 MM FILLET: FAILED"
        )

    results.append(
        info
    )

output_report = {
    "instruction": report[
        "instruction"
    ],
    "step_path": report[
        "step_path"
    ],
    "individual_feasible_count": len(
        feasible_edges
    ),
    "group_count": len(
        groups
    ),
    "groups": results,
}

(
    OUTPUT_DIR
    / "report.json"
).write_text(
    json.dumps(
        output_report,
        indent=2,
    ),
    encoding="utf-8",
)

successful = [
    group
    for group in results
    if group[
        "fillet_2mm_feasible"
    ]
]

print(
    "\n=============================="
)

print(
    "INDIVIDUAL FEASIBLE:",
    len(feasible_edges),
)

print(
    "CONNECTED GROUPS:",
    len(groups),
)

print(
    "2 MM FEASIBLE GROUPS:",
    len(successful),
)

print(
    "=============================="
)

for group in successful:
    print(
        group["group_id"],
        "edges=",
        group["edge_indices"],
        "count=",
        group["edge_count"],
        "types=",
        group["geom_types"],
    )