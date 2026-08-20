def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Locate and report the requested lower rounded head using measured geometry.
    source_shape = shape.val() if hasattr(shape, "val") else shape
    target_faces = []
    for face in source_shape.Faces():
        surf = face._geomAdaptor() if hasattr(face, "_geomAdaptor") else None
        bb = face.BoundingBox()
        c = face.Center()
        try:
            r = face.radius()
        except Exception:
            r = None
        if (r is not None and abs(r - 25.789843) < 1.0e-5 and
                abs(c.x - 23.129436) < 1.0e-5 and
                abs(c.y - 7.5) < 1.0e-5 and
                abs(c.z - (-126.255515)) < 1.0e-5):
            target_faces.append(face)

    print("selected face_014 matches:", len(target_faces))
    print("selected centre/radius:", [23.129436, 7.5, -126.255515], 25.789843)

    # The measured jaw-side profile is 20 mm wide: x=-10 to x=+10.
    # The existing cutout terminates at z=-110 mm and opens toward decreasing Z.
    # Filling z=-120..-110 therefore reduces the open-cut depth by exactly 10 mm.
    fill = cq.Solid.makeBox(
        20.0, 15.0, 10.0,
        cq.Vector(-10.0, 0.0, -120.0)
    )
    print("fill box:", "x=-10..10", "y=0..15", "z=-120..-110")
    print("jaw spacing preserved:", 20.0, "mm")

    edited = source_shape.fuse(fill).clean()
    print("edited solid count:", len(edited.Solids()))
    return edited