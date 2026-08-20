import argparse
import json
import multiprocessing as mp
import queue
import re
from collections import defaultdict
from pathlib import Path

import cadquery as cq
import pandas as pd

from operation_router import PARQUET, get_step_path


OUTPUT_ROOT = Path(
    "my_outputs/fillet_context"
)


# ============================================================
# Parse requested fillet / round radius
# ============================================================

def parse_fillet_radius(text):
    t = (
        str(text)
        .lower()
        .replace(",", ".")
    )

    patterns = [
        # R=0.2mm
        # R = 0.2 mm
        # R=1
        r"\br\s*=\s*(\d+(?:\.\d+)?)"
        r"\s*(?:mm|millimeters?|millimetres?)?",

        # radius=0.2 mm
        r"\bradius\s*=\s*(\d+(?:\.\d+)?)"
        r"\s*(?:mm|millimeters?|millimetres?)?",

        # 2 mm fillet
        # 0.2 mm round
        # 3 millimetre rounds
        r"(\d+(?:\.\d+)?)\s*"
        r"(?:mm|millimeters?|millimetres?)\s*"
        r"(?:fillets?|rounds?)",

        # fillet ... 2 mm
        # rounds ... 0.2 mm
        r"(?:fillets?|rounds?)"
        r"[^0-9]{0,60}"
        r"(\d+(?:\.\d+)?)\s*"
        r"(?:mm|millimeters?|millimetres?)",

        # fillet R=2
        # rounds R=0.2
        r"(?:fillets?|rounds?)"
        r"[^0-9]{0,60}"
        r"\br\s*=\s*"
        r"(\d+(?:\.\d+)?)",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            t,
            re.I,
        )

        if not match:
            continue

        radius = float(
            match.group(1)
        )

        if radius <= 0:
            raise RuntimeError(
                f"Invalid fillet radius: {radius}"
            )

        return radius

    raise RuntimeError(
        "Could not parse requested fillet/round radius "
        f"from instruction: {text}"
    )


# ============================================================
# Individual feasibility probe
# ============================================================

def probe_worker(
    step_path,
    edge_index,
    radius,
    result_queue,
):
    try:
        shape = (
            cq.importers
            .importStep(
                step_path
            )
            .val()
        )

        edges = shape.Edges()

        if not (
            0 <= edge_index < len(edges)
        ):
            result_queue.put(
                {
                    "success": False,
                    "error":
                        "invalid edge index",
                }
            )
            return

        edge = edges[
            edge_index
        ]

        result = (
            cq.Workplane("XY")
            .newObject(
                [shape]
            )
            .newObject(
                [edge]
            )
            .fillet(
                radius
            )
            .val()
        )

        result_queue.put(
            {
                "success":
                    bool(
                        result.isValid()
                    ),

                "error":
                    "",
            }
        )

    except Exception as e:
        result_queue.put(
            {
                "success": False,

                "error":
                    f"{type(e).__name__}: {e}",
            }
        )


def probe_edge(
    step_path,
    edge_index,
    radius,
    timeout_seconds,
):
    ctx = mp.get_context(
        "spawn"
    )

    result_queue = (
        ctx.Queue()
    )

    process = ctx.Process(
        target=
            probe_worker,

        args=(
            str(step_path),
            edge_index,
            radius,
            result_queue,
        ),
    )

    process.start()

    process.join(
        timeout_seconds
    )

    if process.is_alive():
        process.terminate()
        process.join()

        return {
            "success": False,
            "timeout": True,
            "error":
                f"exceeded "
                f"{timeout_seconds}s",
        }

    try:
        result = (
            result_queue
            .get_nowait()
        )

    except queue.Empty:
        result = {
            "success": False,
            "error":
                "probe process produced "
                "no result",
        }

    result[
        "timeout"
    ] = False

    return result


# ============================================================
# Geometry helpers
# ============================================================

def point_key(
    point,
    tolerance=1.0e-4,
):
    return (
        round(
            point.x
            / tolerance
        ),

        round(
            point.y
            / tolerance
        ),

        round(
            point.z
            / tolerance
        ),
    )


def get_edge_nodes(
    edge,
):
    vertices = (
        edge.Vertices()
    )

    if len(vertices) < 2:
        return None

    p1 = (
        vertices[0]
        .Center()
    )

    p2 = (
        vertices[-1]
        .Center()
    )

    return (
        point_key(p1),
        point_key(p2),
    )


def describe_edge(
    edge_index,
    edge,
):
    center = (
        edge.Center()
    )

    return {
        "edge_index":
            edge_index,

        "type":
            edge.geomType(),

        "length_mm":
            round(
                float(
                    edge.Length()
                ),
                6,
            ),

        "center_mm": [
            round(
                center.x,
                6,
            ),
            round(
                center.y,
                6,
            ),
            round(
                center.z,
                6,
            ),
        ],
    }


# ============================================================
# Build edge graph
# ============================================================

def build_edge_graph(
    feasible_indices,
    all_edges,
):
    adjacency = defaultdict(
        list
    )

    edge_nodes = {}

    nongraph_edges = []

    for idx in feasible_indices:
        nodes = get_edge_nodes(
            all_edges[idx]
        )

        if nodes is None:
            nongraph_edges.append(
                idx
            )
            continue

        u, v = nodes

        edge_nodes[
            idx
        ] = (
            u,
            v,
        )

        adjacency[u].append(
            (
                v,
                idx,
            )
        )

        adjacency[v].append(
            (
                u,
                idx,
            )
        )

    return (
        adjacency,
        edge_nodes,
        nongraph_edges,
    )


# ============================================================
# Connected edge components
# ============================================================

def connected_edge_components(
    edge_nodes,
):
    edge_neighbors = defaultdict(
        set
    )

    node_edges = defaultdict(
        list
    )

    for (
        edge_idx,
        nodes,
    ) in edge_nodes.items():

        u, v = nodes

        node_edges[u].append(
            edge_idx
        )

        node_edges[v].append(
            edge_idx
        )

    for indices in (
        node_edges.values()
    ):
        for a in indices:
            for b in indices:
                if a != b:
                    edge_neighbors[
                        a
                    ].add(
                        b
                    )

    visited = set()

    components = []

    for start in edge_nodes:
        if start in visited:
            continue

        component = []

        stack = [
            start
        ]

        visited.add(
            start
        )

        while stack:
            edge_idx = (
                stack.pop()
            )

            component.append(
                edge_idx
            )

            for neighbor in (
                edge_neighbors[
                    edge_idx
                ]
            ):
                if neighbor in visited:
                    continue

                visited.add(
                    neighbor
                )

                stack.append(
                    neighbor
                )

        components.append(
            sorted(
                component
            )
        )

    return components


# ============================================================
# Tarjan bridge detection
# ============================================================

def find_bridges(
    adjacency,
):
    discovery = {}

    low = {}

    time_counter = [
        0
    ]

    bridges = set()

    def dfs(
        node,
        parent_edge=None,
    ):
        discovery[
            node
        ] = (
            time_counter[0]
        )

        low[
            node
        ] = (
            time_counter[0]
        )

        time_counter[0] += 1

        for (
            neighbor,
            edge_idx,
        ) in adjacency[node]:

            if (
                edge_idx
                == parent_edge
            ):
                continue

            if (
                neighbor
                not in discovery
            ):
                dfs(
                    neighbor,
                    edge_idx,
                )

                low[node] = min(
                    low[node],
                    low[
                        neighbor
                    ],
                )

                if (
                    low[
                        neighbor
                    ]
                    > discovery[
                        node
                    ]
                ):
                    bridges.add(
                        edge_idx
                    )

            else:
                low[node] = min(
                    low[node],
                    discovery[
                        neighbor
                    ],
                )

    for node in list(
        adjacency.keys()
    ):
        if (
            node
            not in discovery
        ):
            dfs(
                node
            )

    return bridges


# ============================================================
# Find closed loops after removing bridges
# ============================================================

def find_closed_loops(
    component_edges,
    edge_nodes,
    bridges,
):
    remaining = [
        idx
        for idx
        in component_edges
        if idx
        not in bridges
    ]

    if not remaining:
        return []

    sub_nodes = {
        idx:
            edge_nodes[
                idx
            ]
        for idx
        in remaining
    }

    components = (
        connected_edge_components(
            sub_nodes
        )
    )

    loops = []

    for component in components:
        degree = defaultdict(
            int
        )

        for idx in component:
            u, v = (
                edge_nodes[
                    idx
                ]
            )

            degree[u] += 1
            degree[v] += 1

        closed = (
            len(component) >= 2
            and all(
                value == 2
                for value
                in degree.values()
            )
        )

        if closed:
            loops.append(
                sorted(
                    component
                )
            )

    return loops


# ============================================================
# Group non-standard graph edges
# ============================================================

def group_nongraph_edges(
    indices,
    all_edges,
):
    groups = defaultdict(
        list
    )

    for idx in indices:
        edge = (
            all_edges[
                idx
            ]
        )

        key = (
            edge.geomType(),

            round(
                edge.Length(),
                3,
            ),
        )

        groups[
            key
        ].append(
            idx
        )

    result = []

    for (
        geom_type,
        length,
    ), members in groups.items():

        result.append(
            {
                "type":
                    geom_type,

                "approx_length_mm":
                    length,

                "edges":
                    sorted(
                        members
                    ),
            }
        )

    return result


# ============================================================
# Main generic FILLET analyzer
# ============================================================

def build_fillet_geometry_context(
    step_path,
    instruction,
    timeout_seconds=20,
):
    radius = (
        parse_fillet_radius(
            instruction
        )
    )

    shape = (
        cq.importers
        .importStep(
            str(step_path)
        )
        .val()
    )

    all_edges = (
        shape.Edges()
    )

    print(
        "\n"
        "=================================="
    )

    print(
        "FILLET GEOMETRY ANALYZER"
    )

    print(
        "=================================="
    )

    print(
        "INSTRUCTION:",
        instruction
    )

    print(
        "RADIUS:",
        radius
    )

    print(
        "TOTAL EDGES:",
        len(
            all_edges
        )
    )

    print(
        "\nRUNNING INDIVIDUAL "
        "FEASIBILITY PROBES..."
    )

    feasible_indices = []

    probe_results = []

    for (
        idx,
        edge,
    ) in enumerate(
        all_edges
    ):
        print(
            f"PROBE "
            f"{idx}/"
            f"{len(all_edges)-1}",
            end="\r",
            flush=True,
        )

        probe = probe_edge(
            step_path,
            idx,
            radius,
            timeout_seconds,
        )

        record = describe_edge(
            idx,
            edge,
        )

        record[
            "feasible"
        ] = bool(
            probe[
                "success"
            ]
        )

        record[
            "timeout"
        ] = bool(
            probe.get(
                "timeout",
                False,
            )
        )

        record[
            "error"
        ] = (
            probe.get(
                "error",
                "",
            )
        )

        if probe[
            "success"
        ]:
            feasible_indices.append(
                idx
            )

        probe_results.append(
            record
        )

    print(
        "\n"
    )

    print(
        "INDIVIDUALLY FEASIBLE:",
        feasible_indices
    )

    (
        adjacency,
        edge_nodes,
        nongraph_edges,
    ) = build_edge_graph(
        feasible_indices,
        all_edges,
    )

    components = (
        connected_edge_components(
            edge_nodes
        )
    )

    bridges = (
        find_bridges(
            adjacency
        )
    )

    component_records = []

    all_loops = []

    for (
        component_index,
        component,
    ) in enumerate(
        components,
        start=1,
    ):
        loops = (
            find_closed_loops(
                component,
                edge_nodes,
                bridges,
            )
        )

        types = sorted(
            {
                all_edges[
                    idx
                ].geomType()

                for idx
                in component
            }
        )

        total_length = sum(
            all_edges[
                idx
            ].Length()

            for idx
            in component
        )

        bridge_members = sorted(
            set(
                component
            )
            & bridges
        )

        loop_records = []

        for loop in loops:
            loop_types = [
                all_edges[
                    idx
                ].geomType()

                for idx
                in loop
            ]

            loop_length = sum(
                all_edges[
                    idx
                ].Length()

                for idx
                in loop
            )

            record = {
                "edges":
                    loop,

                "types":
                    loop_types,

                "total_length_mm":
                    round(
                        loop_length,
                        6,
                    ),
            }

            loop_records.append(
                record
            )

            all_loops.append(
                record
            )

        component_records.append(
            {
                "component_id":
                    f"FG"
                    f"{component_index}",

                "edges":
                    sorted(
                        component
                    ),

                "types":
                    types,

                "edge_count":
                    len(
                        component
                    ),

                "total_length_mm":
                    round(
                        total_length,
                        6,
                    ),

                "bridge_or_transition_edges":
                    bridge_members,

                "closed_loops":
                    loop_records,
            }
        )

    nongraph_groups = (
        group_nongraph_edges(
            nongraph_edges,
            all_edges,
        )
    )

    all_edges_requested = (
        "all edges"
        in instruction.lower()
        or
        "all the edges"
        in instruction.lower()
        or
        "all edges of the part"
        in instruction.lower()
    )

    context = {
        "requested_fillet_radius_mm":
            radius,

        "instruction_requests_all_edges":
            all_edges_requested,

        "total_input_edges":
            len(
                all_edges
            ),

        "individually_feasible_edges":
            feasible_indices,

        "individually_feasible_count":
            len(
                feasible_indices
            ),

        "feasible_edge_details": [
            item
            for item
            in probe_results
            if item[
                "feasible"
            ]
        ],

        "connected_components":
            component_records,

        "bridge_or_transition_edges":
            sorted(
                bridges
            ),

        "closed_loops":
            all_loops,

        "nongraph_feasible_groups":
            nongraph_groups,

        "ground_truth_used":
            False,
    }

    return context


# ============================================================
# CLI
# ============================================================

def main():
    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "--case",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
    )

    args = parser.parse_args()

    df = pd.read_parquet(
        PARQUET
    )

    if not (
        0
        <= args.case
        < len(df)
    ):
        raise ValueError(
            f"Invalid case: "
            f"{args.case}"
        )

    row = df.iloc[
        args.case
    ]

    instruction = str(
        row[
            "request_text"
        ]
    )

    step_path = Path(
        get_step_path(
            row
        )
    )

    context = (
        build_fillet_geometry_context(
            step_path,
            instruction,
            timeout_seconds=
                args.timeout,
        )
    )

    output_dir = (
        OUTPUT_ROOT
        / f"case_{args.case}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / "context.json"
    )

    output_file.write_text(
        json.dumps(
            context,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n"
        "=================================="
    )

    print(
        "FILLET CONTEXT RESULT"
    )

    print(
        "=================================="
    )

    print(
        "RADIUS:",
        context[
            "requested_fillet_radius_mm"
        ]
    )

    print(
        "ALL EDGES REQUESTED:",
        context[
            "instruction_requests_all_edges"
        ]
    )

    print(
        "FEASIBLE:",
        context[
            "individually_feasible_edges"
        ]
    )

    for component in (
        context[
            "connected_components"
        ]
    ):
        print(
            "\n"
            + component[
                "component_id"
            ]
        )

        print(
            "EDGES:",
            component[
                "edges"
            ]
        )

        print(
            "TYPES:",
            component[
                "types"
            ]
        )

        print(
            "BRIDGE/TRANSITION:",
            component[
                "bridge_or_transition_edges"
            ]
        )

        for (
            loop_index,
            loop,
        ) in enumerate(
            component[
                "closed_loops"
            ],
            start=1,
        ):
            print(
                f"LOOP "
                f"{loop_index}:",
                loop[
                    "edges"
                ],
                loop[
                    "types"
                ],
                "length=",
                loop[
                    "total_length_mm"
                ],
            )

    if context[
        "nongraph_feasible_groups"
    ]:
        print(
            "\nNON-GRAPH "
            "FEASIBLE GROUPS:"
        )

        for group in (
            context[
                "nongraph_feasible_groups"
            ]
        ):
            print(
                group
            )

    print(
        "\nSAVED:",
        output_file
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()