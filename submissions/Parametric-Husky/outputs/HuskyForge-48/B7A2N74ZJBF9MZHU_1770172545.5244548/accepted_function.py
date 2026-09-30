def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Measured target datum: face_028 / lower inner-facing strip.
    origin = cq.Vector(-556.619997, -501.352250, 28.176505)
    x_dir = cq.Vector(1.0, 0.0, 0.0)
    normal = cq.Vector(0.0, -0.258819, -0.965926)
    plane = cq.Plane(origin=origin, xDir=x_dir, normal=normal)

    print("target face_028 centre_mm:", [-556.619997, -494.123899, 39.698265])
    print("target face_028 span_mm:", 660.0, "x", 16.0)
    print("support offset_mm:", 20.0, "support thickness_mm:", 5.0)
    print("transition radius_mm:", 2.0)

    # The measured inner opening is 766 x 566 mm with approximately 61 mm
    # corner radii.  Offset inward by 20 mm gives a 726 x 526 mm opening
    # with 41 mm corner radii.
    outer_w = 766.0
    outer_h = 566.0
    outer_r = 61.0
    inner_w = 726.0
    inner_h = 526.0
    inner_r = 41.0
    thickness = 5.0

    # Start 0.5 mm into the existing bottom material so the added support
    # has a positive-volume overlap for a reliable Boolean union.
    support_origin = origin - normal * 0.5
    support_plane = cq.Plane(origin=support_origin, xDir=x_dir, normal=normal)

    def rounded_prism(w, h, r):
        result = cq.Workplane(support_plane).rect(w - 2.0 * r, h).extrude(thickness)
        result = result.union(cq.Workplane(support_plane).rect(w, h - 2.0 * r).extrude(thickness))
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                result = result.union(
                    cq.Workplane(support_plane)
                    .center(sx * (w / 2.0 - r), sy * (h / 2.0 - r))
                    .circle(r)
                    .extrude(thickness)
                )
        return result

    outer = rounded_prism(outer_w, outer_h, outer_r)
    inner = rounded_prism(inner_w, inner_h, inner_r)
    support = outer.cut(inner)

    base = shape.val() if isinstance(shape, cq.Workplane) else shape
    added = support.val() if isinstance(support, cq.Workplane) else support
    fused = base.fuse(added)

    # Select only the upper perimeter edges of the newly added support.
    # The lower perimeter is deliberately excluded so the bottom remains flat.
    top_edges = []
    for edge in fused.Edges():
        c = edge.Center()
        projection = (c - support_origin).dot(normal)
        if projection > thickness - 0.15:
            top_edges.append(edge)

    print("selected upper transition edges:", len(top_edges))
    for edge in top_edges:
        c = edge.Center()
        print("edge centre_mm:", [c.x, c.y, c.z], "length_mm:", edge.Length())

    report = blend_edges(fused, 2.0, edges=top_edges, kind="fillet")
    print("fillet strategy:", report["strategy"])
    print("applied transition edges:", len(report["applied_edges"]))
    print("rejected transition edges:", len(report["rejected_edges"]))

    return cq.Workplane(obj=report["shape"])