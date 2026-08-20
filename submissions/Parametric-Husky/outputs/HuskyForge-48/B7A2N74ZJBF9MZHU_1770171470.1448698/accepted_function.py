def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    source_solid = shape.val()

    target_ids = [
        "face_025", "face_026", "face_027", "face_028", "face_029",
        "face_030", "face_031", "face_032", "face_033", "face_034"
    ]
    target_center = (-556.619997, -422.553546, 311.056475)
    original_height = 568.511977
    height_increase = 5.0
    scale_z = (original_height + height_increase) / original_height

    bbox_before = source_solid.BoundingBox()
    print("selected target entities:", target_ids)
    print("target center mm:", target_center)
    print("target extent mm:", 492.271073)
    print("source bbox min/max mm:",
          (bbox_before.xmin, bbox_before.ymin, bbox_before.zmin),
          (bbox_before.xmax, bbox_before.ymax, bbox_before.zmax))
    print("source measured Z height mm:", bbox_before.zlen)
    print("requested Z height increase mm:", height_increase)
    print("Z scale factor:", scale_z)

    planar_matches = []
    for face in source_solid.Faces():
        if face.geomType() == "PLANE":
            c = face.Center()
            area = face.Area()
            if abs(c.x - target_center[0]) < 1.0 or abs(c.z - target_center[2]) > 200.0:
                planar_matches.append((c.x, c.y, c.z, area))
    print("measured planar target-region faces:", len(planar_matches))
    for item in planar_matches:
        print("planar face center/area mm:", item)

    # Affine transform: preserve X and Y, and stretch Z about the measured
    # overall frame centre so the complete structure becomes 5 mm taller.
    cz = target_center[2]
    translation_z = cz * (1.0 - scale_z)
    matrix = cq.Matrix([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, scale_z, translation_z],
        [0.0, 0.0, 0.0, 1.0]
    ])

    edited_solid = source_solid.transformGeometry(matrix)
    bbox_after = edited_solid.BoundingBox()
    print("edited bbox min/max mm:",
          (bbox_after.xmin, bbox_after.ymin, bbox_after.zmin),
          (bbox_after.xmax, bbox_after.ymax, bbox_after.zmax))
    print("edited measured Z height mm:", bbox_after.zlen)
    print("measured height increase mm:", bbox_after.zlen - bbox_before.zlen)

    return cq.Workplane(obj=edited_solid)