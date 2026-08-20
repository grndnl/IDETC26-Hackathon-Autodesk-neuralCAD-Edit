import math
from pathlib import Path

import cadquery as cq

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder


INPUT_STEP = Path(
    "data/edit_192_external/breps/"
    "B7A2N74ZJBF9MZHU_1770166985.8713312.step"
)

OUTPUT_DIR = Path(
    "my_outputs/case38_hex"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET_RADIUS = 10.0
RADIUS_TOL = 0.01


model = cq.importers.importStep(
    str(INPUT_STEP)
)

objects = model.vals()

if len(objects) == 1:
    base = objects[0]
else:
    base = cq.Compound.makeCompound(
        objects
    )


faces = []
seen = set()

for obj in objects:
    for face in obj.Faces():
        key = face.hashCode()

        if key in seen:
            continue

        seen.add(key)
        faces.append(face)


candidates = []

for index, face in enumerate(faces):
    adaptor = BRepAdaptor_Surface(
        face.wrapped,
        True
    )

    if adaptor.GetType() != GeomAbs_Cylinder:
        continue

    cylinder = adaptor.Cylinder()

    radius = cylinder.Radius()

    if abs(
        radius - TARGET_RADIUS
    ) > RADIUS_TOL:
        continue

    axis = cylinder.Axis()
    direction = axis.Direction()
    location = axis.Location()

    bbox = face.BoundingBox()

    candidates.append(
        {
            "index": index,
            "face": face,
            "radius": radius,
            "axis_point": (
                location.X(),
                location.Y(),
                location.Z()
            ),
            "direction": (
                direction.X(),
                direction.Y(),
                direction.Z()
            ),
            "bbox": bbox
        }
    )


if len(candidates) != 1:
    raise RuntimeError(
        f"Expected one R=10 cylinder, found {len(candidates)}"
    )


target = candidates[0]

radius = target["radius"]
bbox = target["bbox"]

cx = target["axis_point"][0]
cz = target["axis_point"][2]

ymin = bbox.ymin
ymax = bbox.ymax
ymid = 0.5 * (
    ymin + ymax
)

height = ymax - ymin

print("TARGET FACE:", target["index"])
print("RADIUS:", radius)
print("CENTER AXIS:", [cx, ymid, cz])
print("Y RANGE:", [ymin, ymax])
print("THICKNESS:", height)


plug = cq.Solid.makeCylinder(
    radius + 0.0001,
    height,
    cq.Vector(
        cx,
        ymax,
        cz
    ),
    cq.Vector(
        0,
        -1,
        0
    )
)


filled = base.fuse(
    plug
)

if not filled.isValid():
    raise RuntimeError(
        "Filled geometry is invalid"
    )


    angle_deg = 30.0
    points = []

    for i in range(6):
        angle = math.radians(
            angle_deg
            + i * 60.0
        )

        points.append(
            (
                radius
                * math.cos(angle),

                radius
                * math.sin(angle)
            )
        )


    cutter = (
        cq.Workplane(
            "XZ",
            origin=(
                cx,
                ymid,
                cz
            )
        )
        .polyline(
            points
        )
        .close()
        .extrude(
            height + 4.0,
            both=True
        )
        .val()
    )


    result = filled.cut(
        cutter
    )

    result = result.clean()


    if not result.isValid():
        raise RuntimeError(
            f"Invalid result at {angle_deg} degrees"
        )


    output_step = (
        OUTPUT_DIR
        / f"hex_{int(angle_deg)}deg.step"
    )

    cq.exporters.export(
        result,
        str(output_step)
    )


    print(
        "GENERATED:",
        output_step
    )


print("DONE")