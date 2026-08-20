import math
from pathlib import Path

import cadquery as cq

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)


START = Path(
    "data/edit_192_external/breps/"
    "4S7JQK6ZQMAD25GL_1758863189.5437753.step"
)

GT = Path(
    "data/edit_192_external/breps/"
    "4S7JQK6ZQMAD25GL_1758860219.557066.step"
)

CENTER_TOL = 0.15
AREA_REL_TOL = 0.03


def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def surface_info(face):
    adaptor = BRepAdaptor_Surface(
        face.wrapped,
        True,
    )

    kind = adaptor.GetType()

    info = {}

    if kind == GeomAbs_Plane:
        info["type"] = "PLANE"

    elif kind == GeomAbs_Cylinder:
        cylinder = adaptor.Cylinder()

        info["type"] = "CYLINDER"
        info["radius_mm"] = round(
            cylinder.Radius(),
            5,
        )

    elif kind == GeomAbs_Cone:
        cone = adaptor.Cone()

        info["type"] = "CONE"
        info["ref_radius_mm"] = round(
            cone.RefRadius(),
            5,
        )

        info["semi_angle_deg"] = round(
            math.degrees(
                cone.SemiAngle()
            ),
            5,
        )

    elif kind == GeomAbs_Sphere:
        sphere = adaptor.Sphere()

        info["type"] = "SPHERE"
        info["radius_mm"] = round(
            sphere.Radius(),
            5,
        )

    elif kind == GeomAbs_Torus:
        torus = adaptor.Torus()

        info["type"] = "TORUS"
        info["major_radius_mm"] = round(
            torus.MajorRadius(),
            5,
        )

        info["minor_radius_mm"] = round(
            torus.MinorRadius(),
            5,
        )

    else:
        info["type"] = str(kind)

    center = face.Center()

    info["center_mm"] = [
        round(center.x, 5),
        round(center.y, 5),
        round(center.z, 5),
    ]

    info["area_mm2"] = round(
        face.Area(),
        5,
    )

    return info


def approximately_same_face(a, b):
    if (
        surface_info(a)["type"]
        != surface_info(b)["type"]
    ):
        return False

    if (
        distance(
            a.Center(),
            b.Center(),
        )
        > CENTER_TOL
    ):
        return False

    area_a = a.Area()
    area_b = b.Area()

    if max(
        area_a,
        area_b,
    ) == 0:
        return True

    relative_area_error = (
        abs(
            area_a - area_b
        )
        / max(
            area_a,
            area_b,
        )
    )

    return (
        relative_area_error
        <= AREA_REL_TOL
    )


start_shape = (
    cq.importers
    .importStep(
        str(START)
    )
    .val()
)

gt_shape = (
    cq.importers
    .importStep(
        str(GT)
    )
    .val()
)

start_faces = start_shape.Faces()
gt_faces = gt_shape.Faces()

print(
    "START FACES:",
    len(start_faces)
)

print(
    "GT FACES:",
    len(gt_faces)
)

print(
    "FACE CHANGE:",
    len(gt_faces)
    - len(start_faces)
)

print(
    "\nSTART EDGES:",
    len(start_shape.Edges())
)

print(
    "GT EDGES:",
    len(gt_shape.Edges())
)

print(
    "EDGE CHANGE:",
    len(gt_shape.Edges())
    - len(start_shape.Edges())
)


new_gt_faces = []

for gt_index, gt_face in enumerate(
    gt_faces
):
    matched = False

    for start_face in start_faces:
        if approximately_same_face(
            gt_face,
            start_face,
        ):
            matched = True
            break

    if not matched:
        new_gt_faces.append(
            (
                gt_index,
                gt_face,
            )
        )


print(
    "\n=================================="
)

print(
    "GT NEW / CHANGED FACES:",
    len(new_gt_faces)
)

print(
    "=================================="
)


for gt_index, face in new_gt_faces:
    info = surface_info(
        face
    )

    print(
        "\nGT FACE",
        gt_index,
    )

    for key, value in info.items():
        print(
            key,
            "=",
            value,
        )