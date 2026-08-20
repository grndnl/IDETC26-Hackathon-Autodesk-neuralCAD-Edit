def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    source = shape.val()

    target_faces = []
    for face in source.Faces():
        if face.geomType() != "CONE":
            continue
        c = face.Center()
        if (
            abs(c.x - 0.0) < 1.0e-4
            and abs(c.y - 2.923637) < 1.0e-4
            and abs(c.z - 0.0) < 1.0e-4
            and abs(face.Area() - 68.864686) < 1.0e-3
        ):
            target_faces.append(face)

    target_edges = []
    for edge in source.Edges():
        if edge.geomType() != "CIRCLE":
            continue
        c = edge.Center()
        bb = edge.BoundingBox()
        rx = 0.5 * (bb.xmax - bb.xmin)
        rz = 0.5 * (bb.zmax - bb.zmin)
        if (
            abs(c.x) < 1.0e-4
            and abs(c.y - 3.175) < 1.0e-4
            and abs(c.z) < 1.0e-4
            and abs(rx - 16.079649) < 1.0e-4
            and abs(rz - 16.079649) < 1.0e-4
            and abs(edge.Length() - 101.031417) < 1.0e-3
        ):
            target_edges.append(edge)

    print("front-center conical face matches:", len(target_faces))
    for face in target_faces:
        c = face.Center()
        print("selected face:", face.geomType(), "center=", (c.x, c.y, c.z), "area=", face.Area())

    print("front-center rim edge matches:", len(target_edges))
    for edge in target_edges:
        c = edge.Center()
        print("selected edge:", edge.geomType(), "center=", (c.x, c.y, c.z), "length=", edge.Length())

    if len(target_faces) != 1:
        raise ValueError("Expected exactly one measured front-center conical face")
    if len(target_edges) != 1:
        raise ValueError("Expected exactly one measured front-center circular rim edge")

    # Remove the existing front transition and form a precise 1 mm x 1 mm
    # chamfer from the measured cylindrical radius of 15.75 mm.  The profile
    # is revolved about the Y axis, matching the source part orientation.
    chamfer_profile = (
        cq.Workplane("XY")
        .polyline([
            (14.75, 3.176),
            (17.0, 3.176),
            (17.0, 2.175),
            (15.75, 2.175),
        ])
        .close()
    )
    cutter = chamfer_profile.revolve(360.0, (0.0, 0.0), (0.0, 1.0))

    edited = cq.Workplane(obj=source).cut(cutter)
    result = edited.val()

    print("explicit front-center chamfer:", "1.0 mm")
    print("source volume:", source.Volume())
    print("edited volume:", result.Volume())
    print("volume removed:", source.Volume() - result.Volume())

    if abs(source.Volume() - result.Volume()) < 1.0e-6:
        raise ValueError("The explicit front-center chamfer removed no material")

    return edited