def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    source_obj = shape.val()
    candidate_faces = []
    for face in source_obj.Faces():
        c = face.Center()
        area = face.Area()
        n = face.normalAt()
        if abs(area - 2040.475626) < 0.01 and abs(c.x) < 0.01 and abs(c.z) < 0.01 and abs(abs(n.y) - 1.0) < 0.01:
            candidate_faces.append((face, c, n, area))

    print("matched opposed cover-reference faces:", len(candidate_faces))
    for face, c, n, area in candidate_faces:
        print("face centre_mm=", [c.x, c.y, c.z], "area_mm2=", area, "normal=", [n.x, n.y, n.z])

    lower_ref = min(candidate_faces, key=lambda item: item[1].y)
    upper_ref = max(candidate_faces, key=lambda item: item[1].y)

    # The measured outer envelope is y=-15.24 and y=27.94 mm.
    # Each cover is 2.54 mm thick and extends outward from that surface.
    lower_wire = lower_ref[0].outerWire().translate(cq.Vector(0.0, -10.16, 0.0))
    upper_wire = upper_ref[0].outerWire().translate(cq.Vector(0.0, 10.16, 0.0))

    lower_cover = cq.Solid.extrudeLinear(
        lower_wire, [], cq.Vector(0.0, -2.54, 0.0)
    )
    upper_cover = cq.Solid.extrudeLinear(
        upper_wire, [], cq.Vector(0.0, 2.54, 0.0)
    )

    print("lower cover bounds:", lower_cover.BoundingBox().xmin, lower_cover.BoundingBox().ymin, lower_cover.BoundingBox().zmin, lower_cover.BoundingBox().xmax, lower_cover.BoundingBox().ymax, lower_cover.BoundingBox().zmax)
    print("upper cover bounds:", upper_cover.BoundingBox().xmin, upper_cover.BoundingBox().ymin, upper_cover.BoundingBox().zmin, upper_cover.BoundingBox().xmax, upper_cover.BoundingBox().ymax, upper_cover.BoundingBox().zmax)
    print("cover thickness_mm:", 2.54)

    result = cq.Assembly(name="edited_model")
    result.add(shape, name="original_source")
    result.add(lower_cover, name="lower_cover")
    result.add(upper_cover, name="upper_cover")
    return result