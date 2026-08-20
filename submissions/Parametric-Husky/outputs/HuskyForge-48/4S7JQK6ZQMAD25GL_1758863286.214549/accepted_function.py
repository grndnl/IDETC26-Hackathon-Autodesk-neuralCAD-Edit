def my_cad_function(args):
    import math

    shape = cq.importers.importStep(args["input_file"])

    target_data = [
        {
            "id": "face_008",
            "center": (25.525387, 22.101459, 51.311858),
            "radius": 4.282455,
            "area": 57.614979,
        },
        {
            "id": "face_012",
            "center": (30.324044, 22.101459, 51.198346),
            "radius": 4.032000,
            "area": 51.072947,
        },
    ]

    def distance(a, b):
        return math.sqrt(
            (a.x - b[0]) ** 2 +
            (a.y - b[1]) ** 2 +
            (a.z - b[2]) ** 2
        )

    selected = []
    for face in shape.faces().vals():
        if face.geomType() != "PLANE":
            continue

        centre = face.Center()
        circular_edges = [
            edge for edge in face.Edges()
            if edge.geomType() == "CIRCLE"
        ]
        if len(circular_edges) != 1:
            continue

        edge = circular_edges[0]
        measured_radius = edge.Length() / (2.0 * math.pi)
        measured_area = face.Area()

        for datum in target_data:
            if (
                distance(centre, datum["center"]) < 0.02 and
                abs(measured_radius - datum["radius"]) < 0.01 and
                abs(measured_area - datum["area"]) < 0.02
            ):
                normal = face.normalAt()
                print(
                    "selected", datum["id"],
                    "centre_mm=", (centre.x, centre.y, centre.z),
                    "radius_mm=", measured_radius,
                    "area_mm2=", measured_area,
                    "normal=", (normal.x, normal.y, normal.z)
                )
                selected.append((datum["id"], centre, measured_radius, normal))
                break

    print("circular target faces matched:", len(selected))
    if len(selected) != 2:
        raise ValueError("Expected exactly the two measured circular target faces")

    result = shape
    for face_id, centre, radius, normal in selected:
        n = cq.Vector(normal.x, normal.y, normal.z)
        c = cq.Vector(centre.x, centre.y, centre.z)

        # Start 0.01 mm inside the existing face for a reliable union;
        # the exposed button height remains exactly 2.0 mm.
        start = c - n * 0.01
        button = cq.Solid.makeCylinder(radius, 2.01, start, n)
        result = result.union(button)
        print(
            "added button on", face_id,
            "radius_mm=", radius,
            "exposed_height_mm=", 2.0,
            "axis=", (n.x, n.y, n.z)
        )

    print("result solids:", len(result.solids().vals()))
    return result