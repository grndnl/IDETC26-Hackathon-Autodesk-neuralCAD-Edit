def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # The four target faces are the two opposed faces of each of the two
    # congruent platform solids.  Identify them by measured area and Y centre,
    # never by imported solid or face index.
    target_area = 4471.04
    target_y_centres = (-4.247025, 7.752975, 38.605773, 50.605773)
    target_solids = []
    target_face_measurements = []

    source_solids = shape.solids().vals()
    for solid_index, solid in enumerate(source_solids):
        matched_faces = []
        for face in solid.Faces():
            centre = face.Center()
            area = face.Area()
            if abs(area - target_area) <= 1.0e-3 and any(
                abs(centre.y - y) <= 1.0e-3 for y in target_y_centres
            ):
                matched_faces.append(face)
                target_face_measurements.append(
                    (solid_index, area, centre.x, centre.y, centre.z)
                )
        if matched_faces:
            target_solids.append((solid_index, solid, matched_faces))

    print("Matched platform faces:", len(target_face_measurements))
    for measurement in target_face_measurements:
        print("Platform face measurement:", measurement)
    print("Matched platform solids:", len(target_solids))

    if len(target_face_measurements) != 4 or len(target_solids) != 2:
        raise RuntimeError("Measured platform-face localization did not find exactly two platform solids")

    # Use the measured radius of the existing cylindrical features.  The grid
    # is deliberately inside the 100 x 54 mm platform envelope and has ample
    # material between adjacent holes.
    hole_radius = 2.4
    x_positions = (-27.256598, -14.756598, -2.256598, 10.243402, 22.743402)
    z_positions = (-14.496377, 0.503623, 15.503623)
    print("Hole radius mm:", hole_radius)
    print("Hole pattern count per platform:", len(x_positions) * len(z_positions))

    target_indices = {item[0] for item in target_solids}
    edited_solids = []

    for solid_index, solid in enumerate(source_solids):
        if solid_index not in target_indices:
            edited_solids.append(solid)
            continue

        bbox = solid.BoundingBox()
        edited = solid
        hole_count = 0
        for x in x_positions:
            for z in z_positions:
                # Extend beyond both platform faces so every hole is genuinely
                # through the complete platform thickness.
                cutter = cq.Solid.makeCylinder(
                    hole_radius,
                    (bbox.ymax - bbox.ymin) + 2.0,
                    cq.Vector(x, bbox.ymin - 1.0, z),
                    cq.Vector(0.0, 1.0, 0.0),
                )
                edited = edited.cut(cutter)
                hole_count += 1
        print("Edited platform solid index:", solid_index, "holes cut:", hole_count)
        edited_solids.append(edited)

    result = cq.Compound.makeCompound(edited_solids)
    print("Returned solids:", len(result.Solids()))
    return result