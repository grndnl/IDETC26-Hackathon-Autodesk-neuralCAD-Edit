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
    "my_outputs/case38_auto"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

TARGET_RADIUS = 10.0
RADIUS_TOL = 0.01


def angle_difference_180(a, b):
    d = abs(a - b) % 180.0

    if d > 90.0:
        d = 180.0 - d

    return d


def mean_orientation_180(a, b):
    a2 = math.radians(2.0 * a)
    b2 = math.radians(2.0 * b)

    x = math.cos(a2) + math.cos(b2)
    y = math.sin(a2) + math.sin(b2)

    angle = 0.5 * math.degrees(
        math.atan2(y, x)
    )

    return angle % 180.0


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


# ==========================================================
# 1. Find unique R=10 cylindrical hole
# ==========================================================

faces = []
seen = set()

for obj in objects:
    for face in obj.Faces():
        key = face.hashCode()

        if key in seen:
            continue

        seen.add(key)
        faces.append(face)


target = None

for face_index, face in enumerate(faces):
    adaptor = BRepAdaptor_Surface(
        face.wrapped,
        True,
    )

    if adaptor.GetType() != GeomAbs_Cylinder:
        continue

    cylinder = adaptor.Cylinder()
    radius = cylinder.Radius()

    if abs(radius - TARGET_RADIUS) > RADIUS_TOL:
        continue

    axis = cylinder.Axis()
    location = axis.Location()
    direction = axis.Direction()

    target = {
        "face_index": face_index,
        "face": face,
        "radius": radius,
        "cx": location.X(),
        "cy": location.Y(),
        "cz": location.Z(),
        "axis": (
            direction.X(),
            direction.Y(),
            direction.Z(),
        ),
        "bbox": face.BoundingBox(),
    }

    break


if target is None:
    raise RuntimeError(
        "Could not find target R=10 cylindrical hole."
    )


R = target["radius"]
cx = target["cx"]
cz = target["cz"]

bbox = target["bbox"]

ymin = bbox.ymin
ymax = bbox.ymax
ymid = 0.5 * (ymin + ymax)

height = ymax - ymin


print("\nTARGET CYLINDER")
print("==============================")

print(
    "FACE:",
    target["face_index"]
)

print(
    "RADIUS:",
    R
)

print(
    "CENTER:",
    [
        round(cx, 4),
        round(ymid, 4),
        round(cz, 4),
    ]
)

print(
    "AXIS:",
    target["axis"]
)


# ==========================================================
# 2. Find straight slot-wall candidates
#
# Project straight edges into XZ plane.
# Slot walls should:
# - be long straight edges
# - be approximately tangent to the R=10 circle
# - occur as a parallel pair on opposite sides
# ==========================================================

all_edges = []

for obj in objects:
    all_edges.extend(
        obj.Edges()
    )


line_candidates = []


for edge_index, edge in enumerate(all_edges):

    if edge.geomType() != "LINE":
        continue

    vertices = edge.Vertices()

    if len(vertices) < 2:
        continue

    p1 = vertices[0].Center()
    p2 = vertices[-1].Center()

    dx = p2.x - p1.x
    dz = p2.z - p1.z

    projected_length = math.hypot(
        dx,
        dz,
    )

    if projected_length < 0.5 * R:
        continue

    angle = math.degrees(
        math.atan2(
            dz,
            dx,
        )
    ) % 180.0

    ux = math.cos(
        math.radians(angle)
    )

    uz = math.sin(
        math.radians(angle)
    )

    signed_distance = (
        ux * (cz - p1.z)
        - uz * (cx - p1.x)
    )

    distance_to_axis = abs(
        signed_distance
    )

    if not (
        0.55 * R
        <= distance_to_axis
        <= 1.45 * R
    ):
        continue

    endpoint_distance = min(
        math.hypot(
            p1.x - cx,
            p1.z - cz,
        ),
        math.hypot(
            p2.x - cx,
            p2.z - cz,
        ),
    )

    if endpoint_distance > 2.5 * R:
        continue

    line_candidates.append(
        {
            "edge_index": edge_index,
            "edge": edge,
            "angle": angle,
            "signed_distance": signed_distance,
            "distance": distance_to_axis,
            "length": projected_length,
            "center": edge.Center(),
        }
    )


print(
    "\nSLOT-WALL CANDIDATES:",
    len(line_candidates)
)

for item in line_candidates:
    c = item["center"]

    print(
        "EDGE",
        item["edge_index"],
        "angle=",
        round(item["angle"], 3),
        "offset=",
        round(item["signed_distance"], 3),
        "length=",
        round(item["length"], 3),
        "center=",
        [
            round(c.x, 3),
            round(c.y, 3),
            round(c.z, 3),
        ],
    )


# ==========================================================
# 3. Find best parallel opposite-side wall pair
# ==========================================================

pairs = []


for i in range(len(line_candidates)):
    for j in range(
        i + 1,
        len(line_candidates),
    ):

        a = line_candidates[i]
        b = line_candidates[j]

        angle_error = angle_difference_180(
            a["angle"],
            b["angle"],
        )

        if angle_error > 5.0:
            continue

        if (
            a["signed_distance"]
            * b["signed_distance"]
            >= 0
        ):
            continue

        radial_error = (
            abs(a["distance"] - R)
            + abs(b["distance"] - R)
        )

        symmetry_error = abs(
            a["distance"]
            - b["distance"]
        )

        score = (
            angle_error
            + radial_error
            + symmetry_error
        )

        pairs.append(
            (
                score,
                a,
                b,
            )
        )


if not pairs:
    raise RuntimeError(
        "Could not infer a pair of parallel slot walls."
    )


pairs.sort(
    key=lambda item: item[0]
)

score, wall_a, wall_b = pairs[0]


wall_angle = mean_orientation_180(
    wall_a["angle"],
    wall_b["angle"],
)


# ==========================================================
# 4. Regular hexagon orientation
#
# For a regular hexagon, flat directions repeat every 60 deg.
# Choose the vertex rotation so one pair of flats is parallel
# to the detected slot walls.
# ==========================================================

hex_angle = (
    wall_angle % 60.0
)

if abs(hex_angle - 60.0) < 1.0e-6:
    hex_angle = 0.0


print("\nSELECTED SLOT WALLS")
print("==============================")

print(
    "EDGE A:",
    wall_a["edge_index"]
)

print(
    "EDGE B:",
    wall_b["edge_index"]
)

print(
    "WALL ANGLE:",
    round(
        wall_angle,
        4,
    ),
    "deg",
)

print(
    "INFERRED HEX ANGLE:",
    round(
        hex_angle,
        4,
    ),
    "deg",
)


# ==========================================================
# 5. Fill original cylindrical hole
# ==========================================================

plug = cq.Solid.makeCylinder(
    R + 0.0001,
    height,
    cq.Vector(
        cx,
        ymax,
        cz,
    ),
    cq.Vector(
        0,
        -1,
        0,
    ),
)


filled = base.fuse(
    plug
)

if not filled.isValid():
    raise RuntimeError(
        "Filled geometry is invalid."
    )


# ==========================================================
# 6. Build one automatically oriented inscribed hexagon
# ==========================================================

points = []

for i in range(6):

    angle = math.radians(
        hex_angle
        + i * 60.0
    )

    points.append(
        (
            R * math.cos(angle),
            R * math.sin(angle),
        )
    )


cutter = (
    cq.Workplane(
        "XZ",
        origin=(
            cx,
            ymid,
            cz,
        ),
    )
    .polyline(
        points
    )
    .close()
    .extrude(
        height + 4.0,
        both=True,
    )
    .val()
)


result = filled.cut(
    cutter
)

result = result.clean()


if not result.isValid():
    raise RuntimeError(
        "Final geometry is invalid."
    )


output_step = (
    OUTPUT_DIR
    / "edited.step"
)


cq.exporters.export(
    result,
    str(output_step),
)


print("\n==============================")
print("AUTO CASE 38 SUCCESS")
print("==============================")

print(
    "HEX ANGLE:",
    round(
        hex_angle,
        4,
    )
)

print(
    "OUTPUT:",
    output_step
)