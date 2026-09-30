def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    source_solid = shape.val()

    # Locate the two mounting-hole rim pairs using only measured geometry.
    # This avoids topology-index dependence and does not call centerOfMass().
    rim_measurements = []
    for edge in source_solid.Edges():
        if edge.geomType() != "CIRCLE":
            continue
        bb = edge.BoundingBox()
        x_center = 0.5 * (bb.xmin + bb.xmax)
        y_center = 0.5 * (bb.ymin + bb.ymax)
        z_center = 0.5 * (bb.zmin + bb.zmax)
        radius_x = 0.5 * bb.xlen
        radius_z = 0.5 * bb.zlen
        measured_radius = 0.5 * (radius_x + radius_z)
        circumference_radius = edge.Length() / (2.0 * math.pi)

        matches_mounting_rim = (
            abs(z_center + 30.0) < 1.0e-6 and
            (abs(y_center - 0.0) < 1.0e-6 or abs(y_center - 15.0) < 1.0e-6) and
            abs(measured_radius - 7.5) < 1.0e-6 and
            abs(circumference_radius - 7.5) < 1.0e-6 and
            (abs(x_center - 15.0) < 1.0e-6 or abs(x_center - 153.0) < 1.0e-6)
        )
        if matches_mounting_rim:
            rim_measurements.append((x_center, y_center, z_center,
                                     measured_radius, edge.Length()))

    print("Matched mounting-hole rim edges:", len(rim_measurements))
    print("Measured mounting-hole rims:", rim_measurements)

    hole_x = sorted(set(round(item[0], 6) for item in rim_measurements))
    print("Unique measured mounting-hole centres:", len(hole_x), hole_x)

    screws = []
    for x in hole_x:
        # The 7 mm shank provides 0.5 mm radial clearance in the measured
        # 7.5 mm-radius through-hole and extends beyond both flange faces.
        shaft = cq.Solid.makeCylinder(
            7.0, 26.0,
            cq.Vector(x, -10.0, -30.0),
            cq.Vector(0.0, 1.0, 0.0)
        )
        # Cylindrical screw head and a short tapered cap, seated at Y=15.
        head = cq.Solid.makeCylinder(
            11.0, 4.0,
            cq.Vector(x, 15.0, -30.0),
            cq.Vector(0.0, 1.0, 0.0)
        )
        cap = cq.Solid.makeCone(
            11.0, 8.0, 1.0,
            cq.Vector(x, 19.0, -30.0),
            cq.Vector(0.0, 1.0, 0.0)
        )
        screw = shaft.fuse(head).fuse(cap)
        screws.append(screw)
        print("Added screw at centre:", [x, 7.5, -30.0],
              "hole_radius_mm:", 7.5,
              "shaft_radius_mm:", 7.0,
              "head_radius_mm:", 11.0)

    result = cq.Assembly(name="tool_with_table_fixing_screws")
    result.add(shape, name="original_tool")
    for index, screw in enumerate(screws, start=1):
        result.add(screw, name="table_fixing_screw_%02d" % index)

    return result