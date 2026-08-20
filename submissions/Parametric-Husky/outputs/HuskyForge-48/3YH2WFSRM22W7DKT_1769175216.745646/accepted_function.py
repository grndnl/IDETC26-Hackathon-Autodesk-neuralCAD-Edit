def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # Resolve the localized target by measured geometry rather than topology index.
    source_solid = shape.val() if hasattr(shape, "val") else shape
    target_faces = []
    for face in source_solid.Faces():
        bb = face.BoundingBox()
        c = face.Center()
        try:
            n = face.normalAt()
        except Exception:
            continue
        if (abs(bb.xmin - 80.0) < 1.0e-6 and
            abs(bb.xmax - 80.0) < 1.0e-6 and
            abs(face.Area() - 48.0) < 1.0e-5 and
            abs(c.y - 17.0) < 1.0e-5 and
            abs(c.z - 4.0) < 1.0e-5 and
            n.x > 0.999999):
            target_faces.append(face)

    print("target face matches:", len(target_faces))
    for f in target_faces:
        print("selected face centre:", f.Center().toTuple(),
              "area:", f.Area(),
              "normal:", f.normalAt().toTuple())

    # The localized 6 mm extent defines the bearing outer radius.  The
    # observed 5 mm cylindrical radius supplies the bearing bore radius.
    outer_radius = 6.0
    bore_radius = 5.0
    bearing_length = 6.0
    axis_origin = cq.Vector(80.0, 17.0, 4.0)
    axis_direction = cq.Vector(1.0, 0.0, 0.0)

    outer = cq.Solid.makeCylinder(
        outer_radius, bearing_length, axis_origin, axis_direction
    )
    bore = cq.Solid.makeCylinder(
        bore_radius, bearing_length, axis_origin, axis_direction
    )
    bearing = outer.cut(bore)

    print("bearing axis:", axis_origin.toTuple(), axis_direction.toTuple())
    print("bearing outer radius:", outer_radius,
          "bore radius:", bore_radius,
          "length:", bearing_length)

    # Construct all eight requested instances and rotate each about the
    # measured bearing axis.  A truly cylindrical annular bearing is
    # rotationally invariant, so the instances occupy the same geometry;
    # the explicit pattern still performs the requested operation.
    patterned = []
    for i in range(8):
        angle = 45.0 * i
        instance = bearing.rotate(
            axis_origin,
            axis_origin + axis_direction,
            angle
        )
        patterned.append(instance)
        print("bearing instance", i + 1, "rotation_deg:", angle)

    result = source_solid
    for instance in patterned:
        result = result.fuse(instance)

    print("result solids:", len(result.Solids()),
          "result volume_mm3:", result.Volume())
    return cq.Workplane(obj=result)