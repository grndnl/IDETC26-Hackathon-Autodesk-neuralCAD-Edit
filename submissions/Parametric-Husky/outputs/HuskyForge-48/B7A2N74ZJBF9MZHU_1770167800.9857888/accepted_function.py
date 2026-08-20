def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    imported = shape.val()
    source_solids = imported.Solids()
    print("imported solids:", len(source_solids))
    base = source_solids[0]

    # Locate face_018 by its measured planar geometry.
    candidates = []
    for face in base.Faces():
        c = face.Center()
        if (
            face.geomType() == "PLANE"
            and abs(c.x - (-0.272962)) < 1.0e-4
            and abs(c.y - 14.0) < 1.0e-4
            and abs(c.z - (-51.77605)) < 1.0e-4
            and abs(face.Area() - 1316.425066) < 1.0e-3
        ):
            candidates.append(face)

    print("face_018 candidates:", len(candidates))
    for face in candidates:
        c = face.Center()
        print("selected face_018:", [c.x, c.y, c.z], "area", face.Area())

    plateau_face = candidates[0]

    # Mirror the plateau profile through Y=0.  Use Solid.extrudeLinear with
    # an explicit vector so the added material is directed toward +Y and
    # overlaps the original body by 0.25 mm at the symmetry plane.
    mirrored_face = plateau_face.translate(cq.Vector(0.0, -28.0, 0.0))
    mirrored_plateau = cq.Solid.extrudeLinear(
        mirrored_face.outerWire(),
        mirrored_face.innerWires(),
        cq.Vector(0.0, 14.25, 0.0)
    )
    print(
        "mirrored plateau:",
        "profile Y=-14.0",
        "end Y=0.25",
        "profile area", plateau_face.Area()
    )

    result = base.fuse(mirrored_plateau).clean()
    print("solids after mirrored plateau fuse:", len(result.Solids()))

    # Text workplane from the measured face_018 datum: +Z horizontal,
    # +X vertical in the face, and +Y outward normal.
    cx = -0.272962
    cz = -51.77605
    text_plane = cq.Plane(
        origin=(cx, 13.999, cz),
        xDir=(0.0, 0.0, 1.0),
        normal=(0.0, 1.0, 0.0)
    )
    print(
        "text workplane:",
        [cx, 13.999, cz],
        "xDir", [0.0, 0.0, 1.0],
        "normal", [0.0, 1.0, 0.0]
    )

    text_wp = cq.Workplane(text_plane).text(
        "TOP",
        10.0,
        1.001,
        font="Arial",
        halign="center",
        valign="center",
        combine=False
    )
    text_items = text_wp.vals()
    print("text items:", len(text_items), "font Arial", "height 10.0", "top Y=15.0")

    # Fuse actual glyph solids individually, avoiding a compound result.
    glyph_solids = []
    for item in text_items:
        item_solids = item.Solids()
        if item_solids:
            glyph_solids.extend(item_solids)
        elif item.ShapeType() == "Solid":
            glyph_solids.append(item)
    print("glyph solids:", len(glyph_solids))

    for glyph in glyph_solids:
        result = result.fuse(glyph).clean()

    final_solids = result.Solids()
    print("final solids:", len(final_solids))
    return final_solids[0]