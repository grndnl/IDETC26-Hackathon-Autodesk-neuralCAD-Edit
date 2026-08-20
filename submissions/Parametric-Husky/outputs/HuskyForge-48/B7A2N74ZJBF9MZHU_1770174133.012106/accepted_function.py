def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    solids = shape.solids().vals()
    target_length = 353.877048
    target_center = (-150.0, 251.790352, 310.614242)

    matches = []
    for si, solid in enumerate(solids):
        for ei, edge in enumerate(solid.Edges()):
            c = edge.Center().toTuple()
            length = edge.Length()
            score = abs(length - target_length) + 0.01 * math.sqrt(
                (c[0] - target_center[0]) ** 2
                + (c[1] - target_center[1]) ** 2
                + (c[2] - target_center[2]) ** 2
            )
            if abs(length - target_length) < 1.0 and math.dist(c, target_center) < 2.0:
                matches.append((score, si, ei, edge, solid, c, length))

    print("edge_189 geometric matches:", len(matches))
    if not matches:
        raise ValueError("Localized lever edge was not found by measured geometry")

    matches.sort(key=lambda item: item[0])
    _, solid_index, edge_index, target_edge, target_solid, edge_center, edge_length = matches[0]
    print("selected lever edge: solid", solid_index, "edge", edge_index)
    print("selected edge center/length:", edge_center, edge_length)

    bb = target_solid.BoundingBox()
    print("target solid bounding box:",
          (bb.xmin, bb.ymin, bb.zmin),
          (bb.xmax, bb.ymax, bb.zmax))

    # The localized lever is frontward along +Y.  Use the measured containing
    # solid's X/Z envelope for the handle section and extend from its front end.
    xmid = 0.5 * (bb.xmin + bb.xmax)
    zmid = 0.5 * (bb.zmin + bb.zmax)
    xspan = bb.xmax - bb.xmin
    zspan = bb.zmax - bb.zmin
    radius = 0.5 * min(xspan, zspan)
    if radius <= 0.0:
        raise ValueError("Measured lever section has no usable radius")

    overlap = 1.0
    extension_start_y = bb.ymax - overlap
    extension_length = 50.0 + overlap
    print("lever extension axis: +Y")
    print("extension start, length, radius:",
          extension_start_y, extension_length, radius)

    extension = cq.Solid.makeCylinder(
        radius,
        extension_length,
        cq.Vector(xmid, extension_start_y, zmid),
        cq.Vector(0.0, 1.0, 0.0)
    )
    edited_target = target_solid.fuse(extension)

    result_parts = []
    for si, solid in enumerate(solids):
        result_parts.append(edited_target if si == solid_index else solid)

    result = cq.Compound.makeCompound(result_parts)
    return cq.Workplane("XY").newObject([result])