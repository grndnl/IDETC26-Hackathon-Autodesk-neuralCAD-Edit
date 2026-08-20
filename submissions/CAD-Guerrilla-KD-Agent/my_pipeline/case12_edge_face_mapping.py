import math
from pathlib import Path

import cadquery as cq

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Cylinder,
    GeomAbs_Torus,
    GeomAbs_Sphere,
)


GT = Path(
    "data/edit_192_external/breps/"
    "4S7JQK6ZQMAD25GL_1758860219.557066.step"
)

PRED_DIR = Path(
    "my_outputs/case12_subset_diagnostic"
)

EDGES = [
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

TARGET_RADIUS = 2.0
RADIUS_TOL = 0.05


def distance(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2
        + (a[1] - b[1]) ** 2
        + (a[2] - b[2]) ** 2
    )


def get_r2_faces(shape):
    results = []

    for index, face in enumerate(
        shape.Faces()
    ):
        adaptor = BRepAdaptor_Surface(
            face.wrapped,
            True,
        )

        kind = adaptor.GetType()

        surface_type = None
        radius = None

        if kind == GeomAbs_Cylinder:
            surface_type = "CYLINDER"
            radius = (
                adaptor
                .Cylinder()
                .Radius()
            )

        elif kind == GeomAbs_Torus:
            surface_type = "TORUS"
            radius = (
                adaptor
                .Torus()
                .MinorRadius()
            )

        elif kind == GeomAbs_Sphere:
            surface_type = "SPHERE"
            radius = (
                adaptor
                .Sphere()
                .Radius()
            )

        if radius is None:
            continue

        if abs(
            radius - TARGET_RADIUS
        ) > RADIUS_TOL:
            continue

        center = face.Center()

        results.append({
            "face": index,
            "type": surface_type,
            "center": [
                center.x,
                center.y,
                center.z,
            ],
            "area": face.Area(),
        })

    return results


gt_shape = (
    cq.importers
    .importStep(
        str(GT)
    )
    .val()
)

gt_faces = [
    item
    for item
    in get_r2_faces(gt_shape)
    if item["type"] == "CYLINDER"
]


print("\nGT R=2 CYLINDERS")
print("==============================")

for i, face in enumerate(
    gt_faces,
    start=1,
):
    print(
        f"G{i}",
        "center=",
        [
            round(x, 4)
            for x
            in face["center"]
        ],
        "area=",
        round(
            face["area"],
            4,
        ),
    )


print(
    "\n\nEDGE -> GT FACE MAPPING"
)

print(
    "========================================"
)


for edge_index in EDGES:

    step_path = (
        PRED_DIR
        / f"edge_{edge_index}.step"
    )

    if not step_path.exists():
        print(
            "\nEDGE",
            edge_index,
            "STEP MISSING"
        )
        continue

    shape = (
        cq.importers
        .importStep(
            str(step_path)
        )
        .val()
    )

    pred_faces = get_r2_faces(
        shape
    )

    print(
        "\n========================================"
    )

    print(
        "EDGE",
        edge_index
    )

    print(
        "R=2 FACES GENERATED:",
        len(pred_faces)
    )

    for pred in pred_faces:

        distances = []

        for gt_number, gt in enumerate(
            gt_faces,
            start=1,
        ):
            d = distance(
                pred["center"],
                gt["center"],
            )

            distances.append(
                (
                    d,
                    gt_number,
                )
            )

        distances.sort()

        nearest_distance, nearest_gt = (
            distances[0]
        )

        print(
            "PRED",
            pred["face"],
            pred["type"],
            "center=",
            [
                round(x, 4)
                for x
                in pred["center"]
            ],
            "area=",
            round(
                pred["area"],
                4,
            ),
            "-> G",
            nearest_gt,
            "distance=",
            round(
                nearest_distance,
                4,
            ),
        )


print(
    "\n\nBEST START EDGE FOR EACH GT FACE"
)

print(
    "========================================"
)


for gt_number, gt in enumerate(
    gt_faces,
    start=1,
):

    candidates = []

    for edge_index in EDGES:

        step_path = (
            PRED_DIR
            / f"edge_{edge_index}.step"
        )

        if not step_path.exists():
            continue

        shape = (
            cq.importers
            .importStep(
                str(step_path)
            )
            .val()
        )

        for pred in get_r2_faces(
            shape
        ):
            if (
                pred["type"]
                != "CYLINDER"
            ):
                continue

            d = distance(
                pred["center"],
                gt["center"],
            )

            candidates.append(
                (
                    d,
                    edge_index,
                    pred,
                )
            )

    candidates.sort(
        key=lambda item: item[0]
    )

    print(
        "\nG",
        gt_number,
        "center=",
        [
            round(x, 4)
            for x
            in gt["center"]
        ],
    )

    for (
        d,
        edge_index,
        pred,
    ) in candidates[:3]:

        print(
            "EDGE",
            edge_index,
            "distance=",
            round(d, 4),
            "pred_center=",
            [
                round(x, 4)
                for x
                in pred["center"]
            ],
        )