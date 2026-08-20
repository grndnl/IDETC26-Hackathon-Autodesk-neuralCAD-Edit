def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Locate the slot enclosure from measured geometry rather than topology order.
    # The slot boundary occupies x ~= 25.1..30.4, y = 10..28, and
    # z ~= 43.6..59.2.  Only straight edges in that region are selected;
    # the circular wheel-rim edges are therefore excluded.
    selected = []
    for edge in shape.edges().vals():
        c = edge.Center()
        x, y, z = c.x, c.y, c.z
        length = edge.Length()
        geom = edge.geomType()
        if (
            geom == "LINE"
            and 24.8 <= x <= 30.7
            and 9.8 <= y <= 28.2
            and 43.3 <= z <= 59.5
            and 5.0 <= length <= 18.2
        ):
            selected.append(edge)
            print(
                "slot fillet edge: geom=%s center=(%.6f, %.6f, %.6f) length=%.6f"
                % (geom, x, y, z, length)
            )

    print("slot fillet selection count:", len(selected))
    print("slot fillet radius_mm:", 2.0)

    report = blend_edges(shape, 2.0, edges=selected, kind="fillet")
    print("slot fillet strategy:", report["strategy"])
    print("slot fillet applied edges:", len(report["applied_edges"]))
    print("slot fillet rejected edges:", len(report["rejected_edges"]))
    return report["shape"]