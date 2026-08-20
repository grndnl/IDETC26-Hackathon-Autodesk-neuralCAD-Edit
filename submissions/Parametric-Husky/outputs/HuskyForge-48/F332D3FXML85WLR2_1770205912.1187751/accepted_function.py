def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Locate and report the measured planar bottom host face geometrically.
    bottom_matches = []
    for face in shape.faces().vals():
        c = face.Center()
        n = face.normalAt()
        a = face.Area()
        if abs(c.z + 0.75) < 1.0e-7 and n.z < -0.999999 and abs(a - 3.04) < 1.0e-6:
            bottom_matches.append(face)
    print("bottom host face matches:", len(bottom_matches))
    for face in bottom_matches:
        c = face.Center()
        print("selected face centre/area/normal:", (c.x, c.y, c.z), face.Area(), face.normalAt())

    # Exact source bottom and opening dimensions from face_009 measurements.
    host_z = -0.75
    flange_thickness = 0.5
    flange_width = 2.0
    outer_x = 1.0 + flange_width
    outer_y = 3.0 + flange_width
    inner_x = 0.8
    inner_y = 2.8
    flange_bottom = host_z - flange_thickness

    # Build an annular flange: 6 x 10 mm outside, retaining the measured
    # 1.6 x 5.6 mm central opening.
    outer = (cq.Workplane("XY")
             .box(2.0 * outer_x, 2.0 * outer_y, flange_thickness,
                  centered=(True, True, False))
             .translate((0.0, 0.0, flange_bottom)))
    opening = (cq.Workplane("XY")
               .box(2.0 * inner_x, 2.0 * inner_y, flange_thickness,
                    centered=(True, True, False))
               .translate((0.0, 0.0, flange_bottom)))
    flange = outer.cut(opening)

    # Four D=0.5 mm holes.  The specified 0.6 mm edge spacing is taken as
    # center-to-outer-edge spacing, giving centres at (+/-2.4,+/-4.4) mm.
    hole_diameter = 0.5
    hole_radius = hole_diameter / 2.0
    edge_spacing = 0.6
    hole_x = outer_x - edge_spacing
    hole_y = outer_y - edge_spacing
    hole_centres = [(sx * hole_x, sy * hole_y)
                    for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    print("flange outer dimensions/thickness:", (2.0 * outer_x, 2.0 * outer_y, flange_thickness))
    print("preserved opening dimensions:", (2.0 * inner_x, 2.0 * inner_y))
    print("hole diameter/radius/count:", hole_diameter, hole_radius, len(hole_centres))
    print("hole centres:", hole_centres)

    holes = None
    for x, y in hole_centres:
        h = (cq.Workplane("XY")
             .cylinder(flange_thickness, hole_radius,
                      centered=(True, True, False))
             .translate((x, y, flange_bottom)))
        holes = h if holes is None else holes.union(h)
    flange = flange.cut(holes)

    # Fuse the added flange to the measured flat bottom host surface.
    edited = shape.union(flange)
    print("edited model created with annular flange and four mounting holes")
    return edited