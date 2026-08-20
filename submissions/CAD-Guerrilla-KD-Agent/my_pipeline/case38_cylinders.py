import json
from pathlib import Path

import cadquery as cq

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder


STEP = Path(
    "data/edit_192_external/breps/"
    "B7A2N74ZJBF9MZHU_1770166985.8713312.step"
)

OUTPUT = Path(
    "my_outputs/case38_cylinders.json"
)


model = cq.importers.importStep(
    str(STEP)
)

faces = []
seen = set()

for obj in model.vals():
    for face in obj.Faces():
        key = face.hashCode()

        if key in seen:
            continue

        seen.add(key)
        faces.append(face)


results = []

for index, face in enumerate(faces):
    adaptor = BRepAdaptor_Surface(
        face.wrapped,
        True
    )

    if adaptor.GetType() != GeomAbs_Cylinder:
        continue

    cylinder = adaptor.Cylinder()

    axis = cylinder.Axis()
    direction = axis.Direction()
    location = axis.Location()

    center = face.Center()
    bbox = face.BoundingBox()

    radius = cylinder.Radius()

    info = {
        "face_index": index,
        "radius_mm": round(radius, 5),
        "diameter_mm": round(
            2.0 * radius,
            5
        ),
        "center_mm": [
            round(center.x, 5),
            round(center.y, 5),
            round(center.z, 5)
        ],
        "axis_point_mm": [
            round(location.X(), 5),
            round(location.Y(), 5),
            round(location.Z(), 5)
        ],
        "axis_direction": [
            round(direction.X(), 5),
            round(direction.Y(), 5),
            round(direction.Z(), 5)
        ],
        "area_mm2": round(
            face.Area(),
            5
        ),
        "bbox_mm": {
            "x": [
                round(bbox.xmin, 5),
                round(bbox.xmax, 5)
            ],
            "y": [
                round(bbox.ymin, 5),
                round(bbox.ymax, 5)
            ],
            "z": [
                round(bbox.zmin, 5),
                round(bbox.zmax, 5)
            ]
        }
    }

    results.append(info)


groups = {}

for item in results:
    key = round(
        item["radius_mm"],
        3
    )

    groups.setdefault(
        key,
        []
    ).append(item)


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT.write_text(
    json.dumps(
        {
            "step": str(STEP),
            "total_faces": len(faces),
            "cylindrical_face_count": len(results),
            "cylinders": results
        },
        indent=2
    ),
    encoding="utf-8"
)


print(
    "TOTAL FACES:",
    len(faces)
)

print(
    "CYLINDRICAL FACES:",
    len(results)
)

print(
    "\nCYLINDER GROUPS"
)

print(
    "===================================="
)

for radius in sorted(groups):
    items = groups[radius]

    print(
        f"\nR={radius} mm "
        f"D={2 * radius:.3f} mm "
        f"COUNT={len(items)}"
    )

    for item in items:
        print(
            "FACE",
            item["face_index"],
            "center=",
            item["center_mm"],
            "axis=",
            item["axis_direction"],
            "area=",
            item["area_mm2"]
        )

print(
    "\nSAVED:",
    OUTPUT
)