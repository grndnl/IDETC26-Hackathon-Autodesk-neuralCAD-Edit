def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    source = shape.val()
    solids = source.Solids()
    if not solids:
        solids = [source]

    body_candidates = []
    for solid_index, solid in enumerate(solids):
        for face in solid.Faces():
            if face.geomType() != "CYLINDER":
                continue
            centre = face.Center()
            bb = face.BoundingBox()
            if abs(centre.y - 108.0) <= 3.0 and max(bb.xlen, bb.zlen) >= 115.0:
                body_candidates.append((solid.Volume(), solid_index, face, centre, bb))

    body_candidates.sort(reverse=True, key=lambda item: item[0])
    body_volume, body_index, body_face, body_centre, body_bb = body_candidates[0]
    print("selected coffeepot body solid", body_index,
          "volume_mm3", body_volume,
          "cylinder_face_centre_mm", [body_centre.x, body_centre.y, body_centre.z],
          "bbox_mm", [body_bb.xlen, body_bb.ylen, body_bb.zlen])

    handle_indices = []
    for solid_index, solid in enumerate(solids):
        torus_faces = []
        for face in solid.Faces():
            if face.geomType() != "TORUS":
                continue
            centre = face.Center()
            if (abs(centre.y - 201.0) <= 3.0 and
                    8.0 <= centre.z <= 30.0 and
                    abs(centre.x) <= 15.0):
                torus_faces.append((face, centre, face.Area()))
        if torus_faces:
            handle_indices.append(solid_index)
            for face, centre, area in torus_faces:
                print("selected handle transition face",
                      "solid_index", solid_index,
                      "geom", face.geomType(),
                      "area_mm2", area,
                      "centre_mm", [centre.x, centre.y, centre.z])

    print("matched handle transition solids", len(handle_indices))
    print("matched coffeepot body cylinders", len(body_candidates))

    body = solids[body_index]
    edited_parts = []
    total_removed = 0.0
    for solid_index, solid in enumerate(solids):
        if solid_index in handle_indices:
            before = solid.Volume()
            edited = solid.cut(body)
            after = edited.Volume()
            removed = before - after
            print("edited handle solid", solid_index,
                  "volume_before_mm3", before,
                  "volume_after_mm3", after,
                  "removed_overlap_mm3", removed)
            total_removed += removed
            edited_parts.append(edited)
        else:
            edited_parts.append(solid)

    print("total_removed_overlap_mm3", total_removed)
    result = cq.Compound.makeCompound(edited_parts)
    return cq.Workplane(obj=result)