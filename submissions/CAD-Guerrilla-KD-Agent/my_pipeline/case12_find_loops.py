import json
import math
from pathlib import Path

import cadquery as cq


REPORT = Path(
    "my_outputs/case12_fillet_groups/report.json"
)

FG1_ID = "FG1"
POINT_TOL = 0.05


def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def get_endpoints(edge):
    vertices = edge.Vertices()

    if len(vertices) >= 2:
        return (
            vertices[0].Center(),
            vertices[-1].Center(),
        )

    try:
        return (
            edge.positionAt(0.0),
            edge.positionAt(1.0),
        )
    except Exception:
        return None


def same_point(a, b):
    return distance(a, b) <= POINT_TOL


def node_for_point(nodes, point):
    for i, existing in enumerate(nodes):
        if same_point(existing, point):
            return i

    nodes.append(point)
    return len(nodes) - 1


data = json.loads(
    REPORT.read_text(
        encoding="utf-8"
    )
)

group = next(
    g
    for g in data["groups"]
    if g["group_id"] == FG1_ID
)

shape = (
    cq.importers
    .importStep(
        data["step_path"]
    )
    .val()
)

all_edges = shape.Edges()

nodes = []
graph_edges = []

for edge_index in group["edge_indices"]:
    edge = all_edges[edge_index]

    endpoints = get_endpoints(edge)

    if endpoints is None:
        continue

    a, b = endpoints

    na = node_for_point(
        nodes,
        a
    )

    nb = node_for_point(
        nodes,
        b
    )

    graph_edges.append(
        {
            "edge_index": edge_index,
            "a": na,
            "b": nb,
            "geom_type": edge.geomType(),
            "length_mm": round(
                edge.Length(),
                4
            ),
        }
    )


adj = {
    i: []
    for i in range(len(nodes))
}

for item in graph_edges:
    adj[item["a"]].append(
        (
            item["b"],
            item["edge_index"]
        )
    )

    adj[item["b"]].append(
        (
            item["a"],
            item["edge_index"]
        )
    )


edge_lookup = {
    item["edge_index"]: item
    for item in graph_edges
}


cycles = set()


def canonical_cycle(edges):
    return tuple(
        sorted(edges)
    )


def dfs(
    start,
    current,
    visited_nodes,
    used_edges,
):
    for neighbor, edge_index in adj[current]:

        if edge_index in used_edges:
            continue

        if neighbor == start and len(used_edges) >= 2:
            cycle = canonical_cycle(
                used_edges
                + [edge_index]
            )

            cycles.add(
                cycle
            )

            continue

        if neighbor in visited_nodes:
            continue

        dfs(
            start,
            neighbor,
            visited_nodes | {neighbor},
            used_edges + [edge_index],
        )


for start in range(
    len(nodes)
):
    dfs(
        start,
        start,
        {start},
        [],
    )


print("\nFG1 TOPOLOGY")
print("==============================")

for i, node in enumerate(nodes):
    print(
        f"NODE {i}:",
        [
            round(node.x, 4),
            round(node.y, 4),
            round(node.z, 4),
        ],
        "degree=",
        len(adj[i]),
    )


print("\nEDGES")
print("==============================")

for item in graph_edges:
    print(
        "EDGE",
        item["edge_index"],
        item["geom_type"],
        f"N{item['a']} -> N{item['b']}",
        "length=",
        item["length_mm"],
    )


print("\nCLOSED LOOPS")
print("==============================")

sorted_cycles = sorted(
    cycles,
    key=lambda x: (
        len(x),
        x
    )
)

if not sorted_cycles:
    print(
        "NO CLOSED LOOP FOUND"
    )

for i, cycle in enumerate(
    sorted_cycles,
    start=1,
):
    total_length = sum(
        edge_lookup[e][
            "length_mm"
        ]
        for e in cycle
    )

    types = [
        edge_lookup[e][
            "geom_type"
        ]
        for e in cycle
    ]

    print(
        f"LOOP {i}:",
        list(cycle),
        "count=",
        len(cycle),
        "types=",
        types,
        "length=",
        round(
            total_length,
            4
        ),
    )