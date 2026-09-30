def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    source = shape.val() if hasattr(shape, "val") else shape
    print("source volume_mm3:", source.Volume())

    # Locate the two broad side faces by their measured area and Y-directed normals.
    side_faces = []
    for face in source.Faces():
        area = face.Area()
        normal = face.normalAt()
        if abs(area - 1457.310182) < 0.01 and abs(normal.y) > 0.99:
            side_faces.append(face)
            c = face.Center()
            print("selected side face centre_mm:", [c.x, c.y, c.z], "area_mm2:", area, "normal:", [normal.x, normal.y, normal.z])
    print("matched side faces:", len(side_faces))

    # The 3 mm radius is taken from the measured existing circular edge feature.
    hole_radius = 3.0
    hole_centres_x = [-45.0, -30.0, -15.0]
    hole_z = 7.5
    print("cutout radius_mm:", hole_radius)
    print("cutout centres_mm:", [[x, 0.0, hole_z] for x in hole_centres_x])

    # Extend beyond both side surfaces so each cylinder is a genuine through-cut.
    cutters = []
    for x in hole_centres_x:
        cutters.append(cq.Solid.makeCylinder(
            hole_radius,
            20.0,
            cq.Vector(x, -10.0, hole_z),
            cq.Vector(0.0, 1.0, 0.0)
        ))

    cutter = cutters[0]
    for next_cutter in cutters[1:]:
        cutter = cutter.fuse(next_cutter)

    edited = source.cut(cutter)
    print("edited volume_mm3:", edited.Volume())
    print("removed volume_mm3:", source.Volume() - edited.Volume())
    return edited