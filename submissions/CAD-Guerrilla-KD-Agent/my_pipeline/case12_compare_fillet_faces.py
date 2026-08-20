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

PRED = Path(
    "my_outputs/case12_topology_variants/ALL_FG1.step"
)

TARGET_RADIUS = 2.0
RADIUS_TOL = 0.05


def distance(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2
        + (a[1] - b[1]) ** 2
        + (a[2] - b[2]) ** 2
    )


def get_fillet_faces(shape):
    results = []

    for index, face in enumerate(
        shape.Faces()
    ):
        adaptor = BRepAdaptor_Surface(
            face.wrapped,
            True,
        )

        kind = adaptor.GetType()

        radius = None
        surface_type = None

        if kind == GeomAbs_Cylinder:
            surface_type = "CYLINDER"
            radius = adaptor.Cylinder().Radius()

        elif kind == GeomAbs_Torus:
            surface_type = "TORUS"
            radius = adaptor.Torus().MinorRadius()

        elif kind == GeomAbs_Sphere:
            surface_type = "SPHERE"
            radius = adaptor.Sphere().Radius()

        if radius is None:
            continue

        if abs(
            radius - TARGET_RADIUS
        ) > RADIUS_TOL:
            continue

        center = face.Center()

        results.append(
            {
                "face_index": index,
                "type": surface_type,
                "radius_mm": round(
                    radius,
                    5,
                ),
                "center_mm": [
                    round(center.x, 5),
                    round(center.y, 5),
                    round(center.z, 5),
                ],
                "area_mm2": round(
                    face.Area(),
                    5,
                ),
            }
        )

    return results


gt_shape = (
    cq.importers
    .importStep(
        str(GT)
    )
    .val()
)

pred_shape = (
    cq.importers
    .importStep(
        str(PRED)
    )
    .val()
)

gt_faces = get_fillet_faces(
    gt_shape
)

pred_faces = get_fillet_faces(
    pred_shape
)


print("\n==============================")
print("GT 2 MM FILLET FACES")
print("==============================")

for item in gt_faces:
    print(item)


print("\n==============================")
print("PRED 2 MM FILLET FACES")
print("==============================")

for item in pred_faces:
    print(item)


print("\n==============================")
print("NEAREST GT -> PRED")
print("==============================")

for gt in gt_faces:

    candidates = []

    for pred in pred_faces:
        d = distance(
            gt["center_mm"],
            pred["center_mm"],
        )

        candidates.append(
            (
                d,
                pred,
            )
        )

    if not candidates:
        print(
            "GT",
            gt,
            "NO PREDICTED MATCH"
        )
        continue

    candidates.sort(
        key=lambda x: x[0]
    )

    d, pred = candidates[0]

    print(
        "\nGT FACE:",
        gt["face_index"],
        gt["type"],
        gt["center_mm"],
    )

    print(
        "NEAREST PRED:",
        pred["face_index"],
        pred["type"],
        pred["center_mm"],
    )

    print(
        "CENTER DISTANCE:",
        round(d, 5),
        "mm",
    )