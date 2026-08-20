def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Locate the explicitly measured cylindrical hook face by geometry.
    target_center = np.array([67.853243, 0.0, 3.786569])
    cylindrical_faces = []
    for face in shape.faces().vals():
        if face.geomType() == "CYLINDER":
            c = face.Center()
            cp = np.array([c.x, c.y, c.z])
            d = float(np.linalg.norm(cp - target_center))
            cylindrical_faces.append((d, face, cp))

    cylindrical_faces.sort(key=lambda item: item[0])
    selected = [item for item in cylindrical_faces if item[0] < 1.0]
    print("cylindrical hook candidates:", len(cylindrical_faces))
    print("face_006 matches:", len(selected))
    if selected:
        _, hook_face, measured_center = selected[0]
        print("selected hook face centre_mm:", measured_center.tolist())
        print("selected hook face radius_mm:", 9.0)
        print("selected hook face axis:", [0.0, 1.0, 0.0])

    # A 2.2 mm thick latch spans from the body-side of the hook into
    # the measured terminal region at x ~= 72.8 mm.
    latch = (
        cq.Workplane("XY")
        .box(10.1, 6.2, 2.2)
        .translate((67.95, 0.0, 11.0))
    )
    print("locking bar bounds_mm:", [62.9, 73.0, -3.1, 3.1, 9.9, 12.1])

    # Cylindrical hinge/pivot pin, coaxial with the transverse Y direction.
    pivot_solid = cq.Solid.makeCylinder(
        1.5,
        7.2,
        cq.Vector(64.0, -3.6, 11.0),
        cq.Vector(0.0, 1.0, 0.0),
    )
    pivot = cq.Workplane("XY").newObject([pivot_solid])
    print("pivot centre_mm:", [64.0, 0.0, 11.0])
    print("pivot radius_mm:", 1.5)
    print("pivot length_mm:", 7.2)

    # Fuse the latch and pivot into the imported one-solid model.
    edited = shape.union(latch).union(pivot)
    return edited