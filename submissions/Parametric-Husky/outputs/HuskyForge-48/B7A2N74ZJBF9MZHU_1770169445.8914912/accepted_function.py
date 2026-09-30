def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    solids = shape.solids().vals()
    target_solid_index = None
    target_face = None

    # Locate the reported face using area, position, axis direction inferred
    # from the bounding box, and the measured 3 mm cylindrical radius.
    for si, solid in enumerate(solids):
        for face in solid.Faces():
            if face.geomType().upper() != "CYLINDER":
                continue
            bb = face.BoundingBox()
            c = face.Center()
            transverse_radius = 0.5 * max(bb.ylen, bb.zlen)
            if (
                abs(face.Area() - 627.132382) < 2.0
                and abs(c.x + 40.0) < 1.0
                and abs(c.y + 34.0) < 1.0
                and abs(c.z - 2.0) < 1.0
                and bb.xlen > 25.0
                and abs(transverse_radius - 3.0) < 0.1
            ):
                target_solid_index = si
                target_face = face
                print("selected cylindrical face:", c.toTuple(), "area:", face.Area(), "bbox:", (bb.xlen, bb.ylen, bb.zlen), "radius:", transverse_radius)
                break
        if target_face is not None:
            break

    if target_face is None:
        # Some STEP readers expose the cylindrical surface with a slightly
        # different reported centre, so use the same measured geometric
        # signature with a broader positional tolerance.
        best = None
        for si, solid in enumerate(solids):
            for face in solid.Faces():
                if face.geomType().upper() != "CYLINDER":
                    continue
                bb = face.BoundingBox()
                transverse_radius = 0.5 * max(bb.ylen, bb.zlen)
                score = abs(face.Area() - 627.132382)
                if bb.xlen > 25.0 and abs(transverse_radius - 3.0) < 0.15 and score < 10.0:
                    if best is None or score < best[0]:
                        best = (score, si, face)
        if best is not None:
            target_solid_index = best[1]
            target_face = best[2]
            c = target_face.Center()
            bb = target_face.BoundingBox()
            print("selected fallback cylindrical face:", c.toTuple(), "area:", target_face.Area(), "bbox:", (bb.xlen, bb.ylen, bb.zlen))

    if target_face is None:
        raise ValueError("Measured cylindrical target face was not found")

    target_solid = solids[target_solid_index]

    # Determine the existing top chamfer size from measured long edges.  The
    # observed top levels are 7.3 and 7.5 mm, giving the existing 0.2 mm size.
    long_levels = []
    for edge in target_solid.Edges():
        if edge.geomType().upper() != "LINE":
            continue
        ec = edge.Center()
        if edge.Length() > 25.0 and -39.0 < ec.y < -29.0 and 6.5 < ec.z < 8.0:
            long_levels.append(ec.z)
    long_levels = sorted(set(round(v, 6) for v in long_levels))
    top_gaps = [long_levels[i + 1] - long_levels[i] for i in range(len(long_levels) - 1) if long_levels[i + 1] > long_levels[i]]
    chamfer_size = min((g for g in top_gaps if g <= 0.5), default=0.2)
    print("measured top long-edge levels:", long_levels, "top gaps:", top_gaps, "chamfer size:", chamfer_size)

    # Select the lower longitudinal edge geometrically.  Prefer an edge of
    # the localized cylindrical face, then use the same measured location on
    # the containing solid if the STEP topology split the face boundary.
    lower_candidates = []
    for edge in target_face.Edges():
        ec = edge.Center()
        if edge.geomType().upper() == "LINE" and edge.Length() > 25.0 and ec.z < -0.7 and abs(ec.y + 34.0) < 4.0:
            lower_candidates.append(edge)

    if not lower_candidates:
        for edge in target_solid.Edges():
            ec = edge.Center()
            if edge.geomType().upper() == "LINE" and edge.Length() > 25.0 and abs(ec.z + 1.0) < 0.5 and abs(ec.y + 34.0) < 4.0:
                lower_candidates.append(edge)

    if not lower_candidates:
        raise ValueError("Measured lower cylindrical edge was not found")

    lower_edge = min(lower_candidates, key=lambda e: (abs(e.Center().z + 1.0), abs(e.Center().y + 34.0), -e.Length()))
    lc = lower_edge.Center()
    print("selected lower edge:", lc.toTuple(), "length:", lower_edge.Length(), "candidates:", len(lower_candidates))

    report = blend_edges(target_solid, chamfer_size, [lower_edge], kind="chamfer")
    edited_target = report["shape"]
    print("chamfer report:", report["strategy"], "applied:", len(report["applied_edges"]), "rejected:", len(report["rejected_edges"]))

    if len(report["applied_edges"]) == 0:
        raise RuntimeError("Kernel rejected the localized lower-edge chamfer")

    result_solids = [edited_target if i == target_solid_index else solid for i, solid in enumerate(solids)]
    return cq.Compound.makeCompound(result_solids)