def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    measured_center = (-39.999665, -33.999826, 2.028939)
    measured_radius = 3.0
    measured_area = 627.132382

    solids = shape.solids().vals()
    candidates = []

    for solid_index, solid in enumerate(solids):
        for face in solid.Faces():
            if face.geomType() != "CYLINDER":
                continue

            bb = face.BoundingBox()
            bbox_center = (
                0.5 * (bb.xmin + bb.xmax),
                0.5 * (bb.ymin + bb.ymax),
                0.5 * (bb.zmin + bb.zmax),
            )
            radius_y = 0.5 * (bb.ymax - bb.ymin)
            radius_z = 0.5 * (bb.zmax - bb.zmin)
            x_span = bb.xmax - bb.xmin
            area = face.Area()

            # The reported face centre is an area centroid and need not equal
            # the bounding-box centre exactly, especially for trimmed faces.
            if (
                abs(bbox_center[0] - measured_center[0]) < 0.25 and
                abs(bbox_center[1] - measured_center[1]) < 0.25 and
                abs(bbox_center[2] - measured_center[2]) < 0.25 and
                abs(radius_y - measured_radius) < 0.05 and
                abs(radius_z - measured_radius) < 0.05 and
                abs(area - measured_area) < 2.0 and
                x_span > 20.0
            ):
                score = (
                    abs(area - measured_area) / measured_area
                    + abs(bbox_center[0] - measured_center[0])
                    + abs(bbox_center[1] - measured_center[1])
                    + abs(bbox_center[2] - measured_center[2])
                )
                candidates.append((score, solid_index, face, bb, bbox_center, area, x_span))

    print("threaded cylindrical-face geometric matches:", len(candidates))
    for item in candidates:
        _, solid_index, face, bb, bbox_center, area, x_span = item
        print(
            "candidate centre/radii/area/x-range:",
            bbox_center,
            (0.5 * (bb.ymax - bb.ymin), 0.5 * (bb.zmax - bb.zmin)),
            area,
            (bb.xmin, bb.xmax),
            "solid:", solid_index,
        )

    if not candidates:
        raise ValueError("Measured threaded cylindrical face was not found")

    candidates.sort(key=lambda item: item[0])
    _, solid_index, target_face, face_bb, selected_center, selected_area, x_span = candidates[0]
    print("selected threaded face:", selected_center, "area:", selected_area,
          "radius:", (0.5 * (face_bb.ymax - face_bb.ymin),
                       0.5 * (face_bb.zmax - face_bb.zmin)),
          "x-span:", x_span, "solid:", solid_index)

    # Trim one millimetre from the positive-X end of the measured threaded
    # region.  The cutter spans the complete Y/Z extent so the axial length
    # of the target threaded portion is reduced without scaling unrelated parts.
    cut_start_x = face_bb.xmax - 1.0
    tool = cq.Solid.makeBox(
        100.0,
        200.0,
        200.0,
        cq.Vector(cut_start_x, -134.0, -98.0),
    )

    target_solid = solids[solid_index]
    before_volume = target_solid.Volume()
    edited_solid = target_solid.cut(tool)
    after_volume = edited_solid.Volume()

    print("target solid volume before/after:", before_volume, after_volume)
    print("volume removed:", before_volume - after_volume)
    print("trimmed axial interval:", (cut_start_x, face_bb.xmax))
    print("edited solid valid:", edited_solid.isValid())

    edited_solids = list(solids)
    edited_solids[solid_index] = edited_solid
    result = cq.Compound.makeCompound(edited_solids)
    return cq.Workplane(obj=result)