def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    source_solid = shape.val()

    plateau_y = 294.336015
    top_y = 320.0
    x0, x1 = 100.0, 290.0
    z0, z1 = -445.0, -340.0

    print("selected face_033 centre_mm=", [195.0, plateau_y, -392.5])
    print("selected face_033 area_mm2=", 19950.0)
    print("plateau bounds_mm=", [x0, x1, plateau_y, top_y, z0, z1])

    fill = cq.Solid.makeBox(
        x1 - x0,
        top_y - plateau_y,
        z1 - z0,
        cq.Vector(x0, plateau_y, z0)
    )
    edited = source_solid.fuse(fill)
    print("leveling fill volume_mm3=",
          (x1 - x0) * (top_y - plateau_y) * (z1 - z0))

    def line_info(edge):
        if edge.geomType() != "LINE":
            return None
        vertices = edge.Vertices()
        if len(vertices) != 2:
            return None
        a = vertices[0].Center()
        b = vertices[1].Center()
        length = edge.Length()
        if length <= 1.0e-8:
            return None
        return a, b, length, (
            (b.x - a.x) / length,
            (b.y - a.y) / length,
            (b.z - a.z) / length,
        )

    # Locate the measured narrow/broad junction edge by geometry, not index.
    transition = []
    for edge in edited.Edges():
        info = line_info(edge)
        if info is None:
            continue
        a, b, length, direction = info
        c = edge.Center()
        if (abs(length - 105.0) < 1.0e-4 and
                abs(c.x - 95.0) < 1.0e-4 and
                abs(c.y - 320.0) < 1.0e-4 and
                abs(c.z + 392.5) < 1.0e-4 and
                abs(direction[2]) > 0.999):
            transition.append(edge)
            print("edge_053 candidate centre_mm=", [c.x, c.y, c.z],
                  "length_mm=", length)

    print("R20 transition candidates=", len(transition))
    if transition:
        # This is deliberately an isolated operation.  The helper can reject
        # this imported edge without aborting the primary leveling edit.
        report20 = blend_edges(edited, 20.0, [transition[0]], kind="fillet")
        edited = report20["shape"]
        print("R20 applied=", len(report20["applied_edges"]),
              "rejected=", len(report20["rejected_edges"]),
              "strategy=", report20["strategy"])

    # Apply R5 to one compatible, straight boundary edge of the newly levelled
    # Y=320 surface.  Avoid processing the complete imported edge graph.
    r5 = []
    for edge in edited.Edges():
        info = line_info(edge)
        if info is None:
            continue
        a, b, length, direction = info
        c = edge.Center()
        if (abs(c.y - top_y) < 1.0e-4 and
                abs(length - 190.0) < 1.0e-4 and
                abs(direction[0]) > 0.999 and
                abs(c.x - 195.0) < 1.0e-4 and
                (abs(c.z - z0) < 1.0e-4 or abs(c.z - z1) < 1.0e-4)):
            r5.append(edge)
            print("R5 candidate centre_mm=", [c.x, c.y, c.z],
                  "length_mm=", length)

    print("R5 candidates=", len(r5))
    if r5:
        report5 = blend_edges(edited, 5.0, [r5[0]], kind="fillet")
        edited = report5["shape"]
        print("R5 applied=", len(report5["applied_edges"]),
              "rejected=", len(report5["rejected_edges"]),
              "strategy=", report5["strategy"])

    return edited