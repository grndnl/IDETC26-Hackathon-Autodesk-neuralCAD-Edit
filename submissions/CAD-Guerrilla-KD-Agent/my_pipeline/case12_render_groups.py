import json
from pathlib import Path

import cadquery as cq

from cadquery.vis import show, style


REPORT = Path(
    "my_outputs/case12_fillet_groups/report.json"
)

OUTPUT_DIR = Path(
    "my_outputs/case12_group_renders"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


data = json.loads(
    REPORT.read_text(
        encoding="utf-8"
    )
)

step_path = Path(
    data["step_path"]
)

shape = (
    cq.importers
    .importStep(
        str(step_path)
    )
    .val()
)

all_edges = shape.Edges()

views = [
    ("iso", -35, -35, 0),
    ("top", 0, -90, 0),
    ("view1", 0, -15, 0),
    ("view2", 0, -15, 90),
]


for group in data["groups"]:

    group_id = group[
        "group_id"
    ]

    selected_edges = [
        all_edges[index]
        for index
        in group["edge_indices"]
    ]

    edge_shape = (
        cq.Compound
        .makeCompound(
            selected_edges
        )
    )

    for (
        view_name,
        roll,
        elevation,
        azimuth,
    ) in views:

        output = (
            OUTPUT_DIR
            / (
                f"{group_id}_"
                f"{view_name}.png"
            )
        )

        show(
            style(
                shape,
                color="lightgray",
                alpha=0.18,
                edges=False,
            ),
            style(
                edge_shape,
                color="red",
                edgecolor="red",
                meshcolor="red",
                alpha=1.0,
                edges=True,
                linewidth=10,
                tubes=True,
            ),
            screenshot=str(
                output
            ),
            interact=False,
            zoom=0.82,
            roll=roll,
            elevation=elevation,
            azimuth=azimuth,
            orthographic=True,
            width=1000,
            height=1000,
            trihedron=True,
            gradient=False,
        )

        print(
            output
        )