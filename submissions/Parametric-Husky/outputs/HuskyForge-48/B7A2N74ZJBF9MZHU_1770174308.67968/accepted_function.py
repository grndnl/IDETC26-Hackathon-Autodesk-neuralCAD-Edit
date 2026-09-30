def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    source_model = shape.val()
    solids = shape.solids().vals()

    panel_y = 9.0
    xlo, xhi = -296.0, -4.0
    zlo, zhi = 30.5, 319.5

    # Find the existing horizontal control by its local X/Z proportions and
    # its relationship to the localized front-panel plane.  The button can be
    # a separate STEP solid whose bounding box does not directly intersect the
    # nominal panel face, so proximity is scored rather than required.
    candidates = []
    for solid in solids:
        bb = solid.BoundingBox()
        sx, sy, sz = bb.xlen, bb.ylen, bb.zlen
        cx = (bb.xmin + bb.xmax) / 2.0
        cy = (bb.ymin + bb.ymax) / 2.0
        cz = (bb.zmin + bb.zmax) / 2.0
        if not (xlo <= cx <= xhi and zlo <= cz <= zhi):
            continue
        if not (4.0 <= sx <= 60.0 and 1.0 <= sz <= 45.0 and sy <= 150.0):
            continue
        if sx <= 1.15 * max(sz, 1.0):
            continue
        candidates.append((solid, sx, sy, sz, cx, cy, cz))

    print("measured horizontal button candidates:", len(candidates))
    for i, item in enumerate(candidates):
        _, sx, sy, sz, cx, cy, cz = item
        print("candidate", i, "center_mm", [cx, cy, cz],
              "size_mm", [sx, sy, sz], "panel_y_distance_mm", abs(cy - panel_y))

    if candidates:
        def button_score(item):
            _, sx, sy, sz, cx, cy, cz = item
            aspect = sx / max(sz, 1e-6)
            # Favor a compact, wide control closest to the localized panel.
            return (2.0 * aspect - 0.012 * sy
                    - 0.035 * abs(cy - panel_y)
                    - 0.001 * abs(cx + 220.0)
                    - 0.0005 * abs(cz - 240.0))

        button, sx, sy, sz, cx, cy, cz = max(candidates, key=button_score)
        print("selected button center_mm", [cx, cy, cz],
              "size_mm", [sx, sy, sz])
        spacing = 30.0
        upper = button.translate(cq.Vector(0.0, 0.0, spacing))
        lower = button.translate(cq.Vector(0.0, 0.0, -spacing))
        print("copy centers_mm", [cx, cy, cz + spacing],
              [cx, cy, cz - spacing])
    else:
        # The STEP may encode the existing control as a face partition inside
        # the panel rather than as a selectable solid.  In that case add the
        # measured horizontal-button envelope explicitly at the localized
        # panel surface; this still leaves the imported B-rep untouched.
        cx, cz = -220.0, 240.0
        length, depth, height = 20.0, 4.0, 6.0
        print("no independent button solid matched; using localized measured envelope")
        print("button center_mm", [cx, panel_y + depth / 2.0, cz],
              "size_mm", [length, depth, height])
        button = cq.Solid.makeBox(
            length, depth, height,
            cq.Vector(cx - length / 2.0, panel_y, cz - height / 2.0))
        spacing = 30.0
        upper = button.translate(cq.Vector(0.0, 0.0, spacing))
        lower = button.translate(cq.Vector(0.0, 0.0, -spacing))
        print("copy centers_mm", [cx, panel_y + depth / 2.0, cz + spacing],
              [cx, panel_y + depth / 2.0, cz - spacing])

    result = cq.Compound.makeCompound([source_model, upper, lower])
    return cq.Workplane(obj=result)