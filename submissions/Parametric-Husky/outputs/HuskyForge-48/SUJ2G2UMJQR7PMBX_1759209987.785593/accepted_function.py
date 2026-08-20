def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Locate and report the paired planar pocket floors by measured geometry.
    matched = []
    for face in shape.faces().vals():
        c = face.Center()
        a = face.Area()
        if abs(a - 447.18858) < 1.0e-4 and (abs(c.y + 3.175) < 1.0e-4 or abs(c.y) < 1.0e-4):
            matched.append((c.x, c.y, c.z, a))
    print("matched target floor faces:", len(matched), matched)

    # Measured outer profile dimensions and repeated perimeter count.
    cx = 0.0
    cz = -0.027027
    root_radius = 50.18599
    tip_radius = 51.528981
    tooth_count = 26
    root_arc_length = 3.31823
    tip_arc_length = 7.27044
    pitch = 2.0 * math.pi / tooth_count
    root_gap_angle = root_arc_length / root_radius
    tip_angle = tip_arc_length / tip_radius
    root_half_angle = 0.5 * (pitch - root_gap_angle)
    tip_half_angle = 0.5 * tip_angle

    print("spur profile measurements:", {
        "root_radius_mm": root_radius,
        "tip_radius_mm": tip_radius,
        "tooth_count": tooth_count,
        "root_arc_length_mm": root_arc_length,
        "tip_arc_length_mm": tip_arc_length,
        "pitch_angle_rad": pitch
    })

    # The source spans Y=-6.35 through Y=3.175.  The XZ workplane normal
    # points toward -Y, so this prism exactly spans the measured through-span.
    y_top = 3.175
    y_length = 9.525
    envelope = cq.Workplane("XZ", origin=(cx, y_top, cz)).circle(root_radius).extrude(y_length)

    # Add one trapezoidal, straight-sided tooth per measured repeated perimeter
    # position.  The circular root remains unchanged; only material outside
    # this straight spur envelope is removed by the final intersection.
    for i in range(tooth_count):
        center_angle = i * pitch
        angles = (
            center_angle - root_half_angle,
            center_angle - tip_half_angle,
            center_angle + tip_half_angle,
            center_angle + root_half_angle,
        )
        points = []
        radii = (root_radius, tip_radius, tip_radius, root_radius)
        for radius, angle in zip(radii, angles):
            points.append((cx + radius * math.cos(angle), cz + radius * math.sin(angle)))
        tooth = cq.Workplane("XZ", origin=(0.0, y_top, 0.0)).polyline(points).close().extrude(y_length)
        envelope = envelope.union(tooth)

    print("constructed straight spur envelope teeth:", tooth_count)
    result = shape.intersect(envelope).clean()
    print("edited result solids:", len(result.solids().vals()))
    return result