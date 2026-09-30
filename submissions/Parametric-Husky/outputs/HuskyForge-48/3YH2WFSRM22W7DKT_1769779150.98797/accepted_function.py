def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    src = shape.val() if hasattr(shape, "val") else shape

    # Decompose the imported assembly so the localized cordholder can be
    # removed without disturbing the remaining imported solids.
    solids = list(src.Solids())
    kept = []
    removed = []
    for i, solid in enumerate(solids):
        bb = solid.BoundingBox()
        c = solid.Center()
        print("solid", i, "center_mm", [c.x, c.y, c.z],
              "bbox_mm", [bb.xmin, bb.ymin, bb.zmin, bb.xmax, bb.ymax, bb.zmax],
              "volume_mm3", solid.Volume())

        # The cordholder is the small rear toroidal/cylindrical assembly
        # localized around the measured torus center.  Keep the cable itself,
        # whose component bounds/centroid are not localized in this region.
        in_holder_region = (
            abs(c.x) <= 22.0 and
            190.0 <= c.y <= 245.0 and
            -112.0 <= c.z <= -55.0
        )
        if in_holder_region:
            removed.append(solid)
        else:
            kept.append(solid)

    print("cordholder candidates removed", len(removed))
    if not kept:
        raise RuntimeError("No source solids remain after localized cordholder removal")
    base = cq.Compound.makeCompound(kept)

    # Measured opposed stand region: y centre 281.622497 mm, face extent
    # approximately 72 mm, and opposed x-side face centres near +/-60 mm.
    yc = 281.622497
    zc = -69.034000
    stand_height = 72.0
    stand_width = 25.4
    stand_thickness = 6.35
    r = stand_width / 2.0
    zmin = zc - stand_height / 2.0
    ztop = zmin + stand_height
    zarc = ztop - r
    ymin = yc - r

    def make_stand(xmin):
        stem_h = zarc - zmin
        stem = cq.Solid.makeBox(
            stand_thickness, stand_width, stem_h,
            cq.Vector(xmin, ymin, zmin)
        )
        crown = cq.Solid.makeCylinder(
            r, stand_thickness,
            cq.Vector(xmin, yc, zarc),
            cq.Vector(1, 0, 0)
        )
        return stem.fuse(crown)

    # Side-wall offsets are taken from the measured opposed face centres;
    # the inner/outer positions use the exact 6.35 mm wall-scale thickness.
    right_stand = make_stand(53.0)
    left_stand = make_stand(-59.35)
    print("stand centres_mm", [56.175, yc, zc], [-56.175, yc, zc])
    print("stand extent_mm", stand_height, "stand radius_mm", r)

    # Cut the lower portions of both localized stand bands with a common
    # horizontal datum, leaving the added stands with a flat supporting edge.
    flat_datum = zmin
    cut_z0 = -250.0
    right_cut = cq.Solid.makeBox(
        45.0, 75.0, flat_datum - cut_z0,
        cq.Vector(40.0, 244.0, cut_z0)
    )
    left_cut = cq.Solid.makeBox(
        45.0, 75.0, flat_datum - cut_z0,
        cq.Vector(-85.0, 244.0, cut_z0)
    )
    base = base.cut(right_cut.fuse(left_cut))
    print("flat bottom datum_mm", flat_datum)

    # Add both opposed stand bodies.  The explicit solids avoid unreliable
    # imported-spline edge fillets while preserving the requested flat base.
    result = base.fuse(right_stand).fuse(left_stand)
    return cq.Workplane(obj=result)