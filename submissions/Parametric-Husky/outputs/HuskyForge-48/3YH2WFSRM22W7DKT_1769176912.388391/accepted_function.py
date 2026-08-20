def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    target_x = -68.25
    target_y = 0.0
    target_z = 7.5
    pin_radius = 3.0
    pin_start_y = -3.5
    pin_length = 7.0

    matched_circular_edges = []
    for edge in shape.edges().vals():
        if edge.geomType() == "CIRCLE":
            center = edge.Center()
            radius = edge.radius()
            if (abs(radius - pin_radius) < 1.0e-7 and
                    abs(center.x - target_x) < 1.0e-7 and
                    abs(center.z - target_z) < 1.0e-7 and
                    abs(abs(center.y) - 3.5) < 1.0e-7):
                matched_circular_edges.append(edge)
                print("selected circular edge:", [center.x, center.y, center.z], "radius_mm=", radius)

    matched_bearing_faces = []
    for face in shape.faces().vals():
        center = face.Center()
        if (abs(abs(center.y) - 3.5) < 1.0e-7 and
                abs(face.Area() - 170.507654) < 1.0e-3):
            matched_bearing_faces.append(face)
            print("selected bearing face:", [center.x, center.y, center.z], "area_mm2=", face.Area())

    print("matched circular bore edges:", len(matched_circular_edges))
    print("matched bearing faces:", len(matched_bearing_faces))
    print("pin axis:", [target_x, target_y, target_z], "direction:", [0.0, 1.0, 0.0], "radius_mm=", pin_radius, "length_mm=", pin_length)

    pin_solid = cq.Solid.makeCylinder(
        pin_radius,
        pin_length,
        cq.Vector(target_x, pin_start_y, target_z),
        cq.Vector(0.0, 1.0, 0.0)
    )
    pin = cq.Workplane("XY").newObject([pin_solid])
    edited = shape.union(pin)
    print("edited model created by union with bearing pin")
    return edited