def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Locate the measured host plane geometrically rather than by unstable face index.
    host_matches = []
    for face in shape.faces().vals():
        if face.geomType() != "PLANE":
            continue
        c = face.Center()
        n = face.normalAt()
        if (abs(c.x - 6.19551) < 0.01 and
                abs(c.y - 0.09) < 0.01 and
                abs(c.z - 1.080301) < 0.01 and
                abs(n.z + 1.0) < 0.01):
            host_matches.append(face)

    print("face_183 host matches:", len(host_matches))
    for face in host_matches:
        c = face.Center()
        n = face.normalAt()
        print("selected host centre_mm:", [c.x, c.y, c.z], "normal:", [n.x, n.y, n.z], "area_mm2:", face.Area())

    # The host face spans X=3.34956..9.04146 and has its outward normal in -Z.
    # Build a triangular gusset with an exact 1.5 mm X thickness, 1.5 mm Y depth,
    # and a 1.5 mm nominal downward projection from the support plane.
    x_center = 6.19551
    y_center = 0.09
    z_host = 1.080301
    rib_thickness = 1.5
    rib_depth = 1.5
    rib_height = 1.5
    x_start = x_center - rib_thickness / 2.0
    y_start = y_center - rib_depth / 2.0
    y_end = y_start + rib_depth
    z_top = z_host + 0.02
    z_bottom = z_host - rib_height

    print("rib thickness_mm:", rib_thickness)
    print("rib depth_mm:", rib_depth)
    print("rib height_mm:", rib_height)
    print("rib centre_mm:", [x_center, y_center, z_host - rib_height / 2.0])

    # YZ profile: its top edge slightly penetrates the host for a reliable union,
    # while the remaining material projects from the face along -Z.
    rib = (cq.Workplane("YZ")
           .polyline([(y_start, z_top),
                      (y_end, z_top),
                      (y_end, z_bottom)])
           .close()
           .extrude(rib_thickness)
           .translate((x_start, 0.0, 0.0)))

    result = shape.union(rib)
    print("source volume_mm3:", shape.val().Volume())
    print("edited volume_mm3:", result.val().Volume())
    print("volume increase_mm3:", result.val().Volume() - shape.val().Volume())
    return result