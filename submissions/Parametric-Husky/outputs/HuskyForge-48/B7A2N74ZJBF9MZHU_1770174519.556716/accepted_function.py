def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Locate the measured rear BSPLINE face by geometry, not STEP index.
    rear_faces = []
    for face in shape.faces().vals():
        c = face.Center()
        n = face.normalAt()
        a = face.Area()
        if (a > 90000.0 and abs(c.x + 150.0) < 5.0 and
                abs(c.y - 0.603489) < 5.0 and n.y < -0.9):
            rear_faces.append(face)

    print("rear BSPLINE target faces matched:", len(rear_faces))
    for f in rear_faces:
        c = f.Center()
        n = f.normalAt()
        print("rear face:", [c.x, c.y, c.z], "area", f.Area(),
              "normal", [n.x, n.y, n.z])

    if not rear_faces:
        # The requested target is required; allow the kernel/runtime traceback
        # to expose any unexpected source-topology problem.
        raise RuntimeError("Measured rear target face was not found")

    # Select the owning solid containing the measured target face.
    solids = shape.solids().vals()
    target_solid_index = None
    for i, solid in enumerate(solids):
        for sf in solid.faces():
            sc = sf.Center()
            sn = sf.normalAt()
            if (abs(sf.Area() - rear_faces[0].Area()) < 1.0 and
                    abs(sc.x + 150.0) < 1.0 and
                    abs(sc.y - 0.603489) < 1.0 and sn.y < -0.9):
                target_solid_index = i
                break
        if target_solid_index is not None:
            break

    print("imported solids:", len(solids),
          "target solid index:", target_solid_index)
    if target_solid_index is None:
        raise RuntimeError("Owning solid for measured rear face was not found")

    cx = -150.0
    cz = 100.0
    rear_y = 0.603489
    width = 200.0
    height = 100.0
    depth = 30.0
    corner_radius = 10.0

    xmin = cx - width / 2.0
    zmin = cz - height / 2.0
    # Start just outside the rear surface and extend inward along +Y.
    y0 = rear_y - 1.0
    cutter_depth = depth + 1.0

    print("opening center:", [cx, rear_y, cz])
    print("opening dimensions:", [width, height, depth],
          "corner radius:", corner_radius)
    print("opening bounds:", [xmin, y0, zmin],
          [xmin + width, rear_y + depth, zmin + height])

    # Rounded rectangle cutter constructed from primitives, avoiding imported
    # spline-edge fillets.  All dimensions are in the source mm frame.
    hbar = cq.Solid.makeBox(
        width - 2.0 * corner_radius,
        cutter_depth,
        height,
        cq.Vector(xmin + corner_radius, y0, zmin)
    )
    vbar = cq.Solid.makeBox(
        width,
        cutter_depth,
        height - 2.0 * corner_radius,
        cq.Vector(xmin, y0, zmin + corner_radius)
    )
    cutter = hbar.fuse(vbar)

    for x in (xmin + corner_radius, xmin + width - corner_radius):
        for z in (zmin + corner_radius, zmin + height - corner_radius):
            corner = cq.Solid.makeCylinder(
                corner_radius,
                cutter_depth,
                cq.Vector(x, y0, z),
                cq.Vector(0.0, 1.0, 0.0)
            )
            cutter = cutter.fuse(corner)

    # Boolean only the owning enclosure solid; untouched imported solids are
    # retained verbatim, avoiding the expensive compound-wide cut.
    edited_solids = []
    for i, solid in enumerate(solids):
        if i == target_solid_index:
            edited = solid.cut(cutter)
            print("edited target solid generated; result solids:",
                  len(edited.Solids()))
            edited_solids.extend(edited.Solids())
        else:
            edited_solids.append(solid)

    result = cq.Compound.makeCompound(edited_solids)
    print("final preserved solid count:", len(result.Solids()))
    return result