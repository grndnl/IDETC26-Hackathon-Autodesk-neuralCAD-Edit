import cadquery as cq

from collections import Counter, defaultdict

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane


def canonical_axis(vector):
    values = [
        vector.x,
        vector.y,
        vector.z,
    ]

    for value in values:
        if abs(value) > 1.0e-8:
            if value < 0:
                values = [
                    -v for v in values
                ]
            break

    return [
        round(values[0], 4),
        round(values[1], 4),
        round(values[2], 4),
    ]


def build_geometry_context(step_path):

    model = cq.importers.importStep(
        str(step_path)
    )

    shape = model.val()

    bb = shape.BoundingBox()

    faces = shape.Faces()
    edges = shape.Edges()
    solids = shape.Solids()

    surface_counts = Counter()

    edge_faces = defaultdict(list)

    for face in faces:

        surface = BRepAdaptor_Surface(
            face.wrapped,
            True,
        )

        surface_counts[
            str(surface.GetType()).split("_")[-1]
        ] += 1

        for edge in face.Edges():
            edge_faces[
                edge.hashCode()
            ].append(face)

    radius_groups = defaultdict(dict)

    for face in faces:

        surface = BRepAdaptor_Surface(
            face.wrapped,
            True,
        )

        if surface.GetType() != GeomAbs_Cylinder:
            continue

        cylinder = surface.Cylinder()

        radius = cylinder.Radius()

        if radius <= 1.0e-4:
            continue

        axis = cylinder.Axis()

        direction = cq.Vector(
            axis.Direction().X(),
            axis.Direction().Y(),
            axis.Direction().Z(),
        ).normalized()

        axis_values = canonical_axis(
            direction
        )

        rounded_radius = round(
            radius,
            4,
        )

        for edge in face.Edges():

            if edge.geomType() != "CIRCLE":
                continue

            try:
                edge_radius = edge.radius()
            except Exception:
                continue

            if abs(
                edge_radius - radius
            ) > max(
                1.0e-5,
                radius * 1.0e-4,
            ):
                continue

            edge_id = edge.hashCode()

            center = edge.Center()

            adjacent_faces = (
                edge_faces.get(
                    edge_id,
                    [],
                )
            )

            planar_opening = False

            for adjacent in adjacent_faces:

                if (
                    adjacent.hashCode()
                    == face.hashCode()
                ):
                    continue

                adjacent_surface = (
                    BRepAdaptor_Surface(
                        adjacent.wrapped,
                        True,
                    )
                )

                if (
                    adjacent_surface.GetType()
                    == GeomAbs_Plane
                ):
                    planar_opening = True
                    break

            radius_groups[
                rounded_radius
            ][edge_id] = {
                "center_mm": [
                    round(center.x, 4),
                    round(center.y, 4),
                    round(center.z, 4),
                ],
                "axis": axis_values,
                "planar_opening": (
                    planar_opening
                ),
            }

    repeated_groups = []

    for radius in sorted(
        radius_groups.keys()
    ):

        edge_data = list(
            radius_groups[
                radius
            ].values()
        )

        if len(edge_data) < 2:
            continue

        centers = [
            item["center_mm"]
            for item in edge_data
        ]

        axes = []

        for item in edge_data:

            axis = item["axis"]

            if axis not in axes:
                axes.append(axis)

        planar_opening_count = sum(
            1
            for item in edge_data
            if item["planar_opening"]
        )

        repeated_groups.append(
            {
                "radius_mm": radius,
                "diameter_mm": round(
                    radius * 2.0,
                    4,
                ),
                "circular_edge_count": len(
                    edge_data
                ),
                "planar_opening_count": (
                    planar_opening_count
                ),
                "axis_directions": axes,
                "representative_centers_mm": (
                    centers[:8]
                ),
            }
        )

    for index, group in enumerate(
        repeated_groups,
        start=1,
    ):
        group["group_id"] = (
            f"G{index}"
        )

    context = {
        "part_size_mm": {
            "x": round(
                bb.xlen,
                4,
            ),
            "y": round(
                bb.ylen,
                4,
            ),
            "z": round(
                bb.zlen,
                4,
            ),
        },
        "volume_mm3": round(
            shape.Volume(),
            4,
        ),
        "topology": {
            "solids": len(solids),
            "faces": len(faces),
            "edges": len(edges),
        },
        "surface_type_counts": dict(
            surface_counts
        ),
        "repeated_cylindrical_features": (
            repeated_groups[:15]
        ),
    }

    return context