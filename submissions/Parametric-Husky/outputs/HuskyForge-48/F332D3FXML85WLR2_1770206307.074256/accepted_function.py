def my_cad_function(args):
    import math
    from OCP.BRepOffsetAPI import BRepOffsetAPI_DraftAngle
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    shape = cq.importers.importStep(args["input_file"])
    source_solid = shape.val()

    solid = source_solid.scale(10.0)
    z_bottom = -7.5
    z_top = 7.5
    print("scaled bounding box:", solid.BoundingBox().xmin, solid.BoundingBox().ymin,
          solid.BoundingBox().zmin, solid.BoundingBox().xmax,
          solid.BoundingBox().ymax, solid.BoundingBox().zmax)

    # Select measured planar faces whose normals are horizontal.  The planar
    # bottom face is the neutral hinge and is explicitly excluded.
    vertical_faces = []
    for face in cq.Workplane(obj=solid).faces().vals():
        if face.geomType() != "PLANE":
            continue
        c = face.Center()
        n = face.normalAt(c)
        if abs(n.z) < 0.10 and c.z > z_bottom + 1.0e-5:
            vertical_faces.append(face)
            print("draft face:", c.toTuple(), "normal:", n.toTuple(),
                  "area:", face.Area())
    print("vertical planar faces selected:", len(vertical_faces))

    # OCC requires the pull direction as the second argument to Add().
    neutral = gp_Pln(gp_Pnt(0.0, 0.0, z_bottom), gp_Dir(0.0, 0.0, 1.0))
    pull_direction = gp_Dir(0.0, 0.0, 1.0)
    draft_builder = BRepOffsetAPI_DraftAngle(solid.wrapped)
    for face in vertical_faces:
        draft_builder.Add(face.wrapped, pull_direction, math.radians(2.0),
                          neutral, True)
    draft_builder.Build()
    drafted = cq.Shape.cast(draft_builder.Shape())
    print("draft result solids:", len(drafted.Solids()))

    def is_bottom_edge(edge):
        bb = edge.BoundingBox()
        return (abs(bb.zmin - z_bottom) < 1.0e-5 and
                abs(bb.zmax - z_bottom) < 1.0e-5)

    def is_outer_edge(edge):
        c = edge.Center()
        bb = edge.BoundingBox()
        return (abs(c.x) >= 9.5 or abs(c.y) >= 29.5 or
                bb.xmin <= -9.5 or bb.xmax >= 9.5 or
                bb.ymin <= -29.5 or bb.ymax >= 29.5)

    eligible = [e for e in cq.Workplane(obj=drafted).edges().vals()
                if not is_bottom_edge(e)]
    outer_edges = [e for e in eligible if is_outer_edge(e)]
    inner_edges = [e for e in eligible if not is_outer_edge(e)]
    print("eligible edges:", len(eligible), "outer:", len(outer_edges),
          "inner:", len(inner_edges))

    if outer_edges:
        report = blend_edges(drafted, 3.0, outer_edges, kind="fillet")
        drafted = report["shape"]
        print("outer R3 blend strategy:", report["strategy"],
              "applied:", len(report["applied_edges"]),
              "rejected:", len(report["rejected_edges"]))

    # Re-query after topology changes caused by the outer blends.
    inner_after = [e for e in cq.Workplane(obj=drafted).edges().vals()
                   if not is_bottom_edge(e) and not is_outer_edge(e)]
    print("inner edges after outer blend:", len(inner_after))
    if inner_after:
        report = blend_edges(drafted, 1.0, inner_after, kind="fillet")
        drafted = report["shape"]
        print("inner R1 blend strategy:", report["strategy"],
              "applied:", len(report["applied_edges"]),
              "rejected:", len(report["rejected_edges"]))

    # The long Y direction is the only direction supporting 30 mm spacing.
    # Posts begin at the scaled bottom datum and terminate at the scaled top.
    posts = (cq.Workplane("XY")
             .workplane(offset=z_bottom)
             .pushPoints([(0.0, -15.0), (0.0, 15.0)])
             .circle(3.0)
             .circle(1.5)
             .extrude(z_top - z_bottom))
    print("annular post centers:", [(0.0, -15.0), (0.0, 15.0)])
    print("post diameters: outer=6.0 inner=3.0; height:", z_top - z_bottom)

    result = drafted.fuse(posts.val())
    print("final solids:", len(result.Solids()), "final volume:", result.Volume())
    return result