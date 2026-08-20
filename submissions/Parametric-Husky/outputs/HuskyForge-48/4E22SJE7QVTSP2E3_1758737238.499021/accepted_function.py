def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Resolve the designated top face by measured geometry rather than topology index.
    target_face = None
    for face in shape.faces().vals():
        c = face.Center()
        n = face.normalAt()
        area = face.Area()
        if (abs(area - 10067.168298) < 1.0e-3 and
            abs(c.x - 79.847332) < 1.0e-3 and
            abs(c.y - 68.574787) < 1.0e-3 and
            abs(c.z) < 1.0e-3 and
            n.z > 0.999):
            target_face = face
            break

    if target_face is None:
        raise ValueError("Measured top mounting face_049 was not found")

    anchor = target_face.Center()
    rod_radius = 7.5
    rod_length = 200.0
    print("Selected face_049: area_mm2=%.6f center_mm=[%.6f, %.6f, %.6f] normal=[%.6f, %.6f, %.6f]" % (
        target_face.Area(), anchor.x, anchor.y, anchor.z,
        target_face.normalAt().x, target_face.normalAt().y, target_face.normalAt().z))
    print("Selected rod: anchor_mm=[%.6f, %.6f, %.6f] radius_mm=%.6f length_mm=%.6f" % (
        anchor.x, anchor.y, anchor.z, rod_radius, rod_length))

    # Extend 0.5 mm into the host to make the attachment a robust volumetric union;
    # the exposed rod length from the Z=0 mounting plane remains exactly 200 mm.
    embed = 0.5
    rod = cq.Solid.makeCylinder(
        rod_radius,
        rod_length + embed,
        cq.Vector(anchor.x, anchor.y, anchor.z - embed),
        cq.Vector(0, 0, 1)
    )

    result = shape.union(rod)
    bb = result.val().BoundingBox()
    print("Result bounding_box_mm: min=[%.6f, %.6f, %.6f] max=[%.6f, %.6f, %.6f]" % (
        bb.xmin, bb.ymin, bb.zmin, bb.xmax, bb.ymax, bb.zmax))
    print("Result solid count: %d" % len(result.solids().vals()))
    return result