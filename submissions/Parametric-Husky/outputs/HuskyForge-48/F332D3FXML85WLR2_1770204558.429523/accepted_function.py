def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    target_center = (-7.008282, 0.0, 10.591222)
    target_length = 381.0
    radius_mm = 6.35
    tol_length = 1.0e-4
    tol_center = 1.0e-3

    solids = list(shape.solids().vals())
    matches = []

    for solid_index, solid in enumerate(solids):
        for edge in solid.Edges():
            c = edge.Center()
            length = edge.Length()
            if (
                abs(length - target_length) <= tol_length
                and abs(c.x - target_center[0]) <= tol_center
                and abs(c.y - target_center[1]) <= tol_center
                and abs(c.z - target_center[2]) <= tol_center
            ):
                print(
                    "Selected target edge: solid_index=%d length_mm=%.9f centre_mm=[%.9f, %.9f, %.9f]"
                    % (solid_index, length, c.x, c.y, c.z)
                )
                matches.append((solid_index, solid, edge))

    print("Measured target edge matches: %d" % len(matches))
    if len(matches) != 1:
        raise ValueError("Measured geometry did not uniquely identify edge_151")

    target_index, target_solid, target_edge = matches[0]
    vertices = target_edge.Vertices()
    print("Target edge vertex count: %d" % len(vertices))
    if len(vertices) != 2:
        raise ValueError("Target edge is not a two-vertex straight edge")

    p0 = vertices[0].Center()
    p1 = vertices[1].Center()
    axis = p1.sub(p0)
    axis_length = axis.Length
    direction = axis.normalized()
    print(
        "Measured edge endpoints: p0=[%.9f, %.9f, %.9f] p1=[%.9f, %.9f, %.9f] length_mm=%.9f radius_mm=%.9f"
        % (p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, axis_length, radius_mm)
    )

    # Explicitly remove the quarter-cylinder at the selected convex edge.
    # The cylinder axis is the exact measured edge line; only the portion
    # intersecting the target solid is removed by the boolean operation.
    tool = cq.Solid.makeCylinder(
        radius_mm,
        axis_length,
        p0,
        direction,
    )
    edited_solid = target_solid.cut(tool)

    print(
        "Explicit edge-round cut: source_volume_mm3=%.9f edited_volume_mm3=%.9f"
        % (target_solid.Volume(), edited_solid.Volume())
    )
    if edited_solid.Volume() >= target_solid.Volume():
        raise RuntimeError("Explicit edge-round construction did not remove material")

    result_solids = list(solids)
    result_solids[target_index] = edited_solid
    print("Returning preserved solid count: %d" % len(result_solids))
    return cq.Compound.makeCompound(result_solids)