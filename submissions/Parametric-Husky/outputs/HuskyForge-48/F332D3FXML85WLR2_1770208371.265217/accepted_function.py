def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    source = shape.val()

    # Select the measured target planar face by geometry rather than face index.
    target_center = cq.Vector(195.0, 294.336015, -392.5)
    target_face = None
    for face in source.Faces():
        c = face.Center()
        n = face.normalAt()
        if (
            face.geomType() == "PLANE"
            and abs(face.Area() - 19950.0) < 1.0e-5
            and abs(c.x - target_center.x) < 1.0e-5
            and abs(c.y - target_center.y) < 1.0e-5
            and abs(c.z - target_center.z) < 1.0e-5
            and n.y > 0.999999
        ):
            target_face = face
            break

    if target_face is None:
        raise RuntimeError("Measured target face_033 was not found")

    face_center = target_face.Center()
    face_normal = target_face.normalAt()
    print("selected target face: area_mm2=%.6f center=(%.6f, %.6f, %.6f) normal=(%.6f, %.6f, %.6f)" % (
        target_face.Area(), face_center.x, face_center.y, face_center.z,
        face_normal.x, face_normal.y, face_normal.z
    ))

    outer_diameter = 40.0
    hole_diameter = 20.0
    thickness = 30.0
    outer_radius = outer_diameter / 2.0
    hole_radius = hole_diameter / 2.0

    # Extend the lug 0.5 mm into the selected face so the boolean produces
    # one connected solid while retaining 30 mm total axial thickness.
    overlap = 0.5
    start = cq.Vector(face_center.x, face_center.y - overlap, face_center.z)
    axis = cq.Vector(0.0, 1.0, 0.0)
    outer = cq.Solid.makeCylinder(outer_radius, thickness, start, axis)
    inner = cq.Solid.makeCylinder(hole_radius, thickness, start, axis)
    lug = outer.cut(inner)

    print("attachment lug: outer_radius_mm=%.6f hole_radius_mm=%.6f thickness_mm=%.6f axis=(%.1f, %.1f, %.1f)" % (
        outer_radius, hole_radius, thickness, axis.x, axis.y, axis.z
    ))

    edited = source.fuse(lug)
    print("result solids=%d volume_mm3=%.6f" % (len(edited.Solids()), edited.Volume()))
    return edited