def my_cad_function(args):
    from collections import Counter

    shape = cq.importers.importStep(args["input_file"])
    solid = shape.val() if hasattr(shape, "val") else shape

    def close(a, b, tol):
        return abs(float(a) - float(b)) <= tol

    def surface_radius(face):
        # BRepAdaptor_Surface exposes analytic cylinder/sphere radii even when
        # the CadQuery Face wrapper does not provide Face.radius().
        adaptor = face._geomAdaptor()
        if face.geomType() == "CYLINDER":
            return float(adaptor.Cylinder().Radius())
        if face.geomType() == "SPHERE":
            return float(adaptor.Sphere().Radius())
        return None

    # Resolve face_022 from its measured geometric datum.
    target_faces = []
    for face in solid.Faces():
        bb = face.BoundingBox()
        c = face.Center()
        if (face.geomType() == "PLANE" and
                close(bb.xmin, 100.0, 0.01) and
                close(bb.xmax, 100.0, 0.01) and
                close(c.y, 304.668007, 0.05) and
                close(c.z, -392.5, 0.05)):
            target_faces.append(face)

    print("target face_022 matches:", len(target_faces))
    if len(target_faces) != 1:
        raise RuntimeError("Measured face_022 was not uniquely located")

    target_face = target_faces[0]
    target_edges = list(target_face.Edges())
    print("target face centre:", target_face.Center())
    print("target edge lengths:", [float(e.Length()) for e in target_edges])

    # Locate the corresponding opposite-end planar face, then inspect its
    # neighbouring analytic blend surfaces.  This avoids relying on unstable
    # edge numbering or on circular boundary edges, which are not necessarily
    # present in the imported representation of a fillet.
    opposite_faces = []
    for face in solid.Faces():
        bb = face.BoundingBox()
        c = face.Center()
        if (face.geomType() == "PLANE" and
                close(bb.xmin, 300.0, 0.02) and
                close(bb.xmax, 300.0, 0.02) and
                close(c.y, 304.668007, 0.15) and
                close(c.z, -392.5, 0.15)):
            opposite_faces.append(face)

    print("opposite X=300 matching planar faces:", len(opposite_faces))

    neighbouring = []
    for face in opposite_faces:
        for edge in face.Edges():
            for adjacent in edge.Faces():
                if adjacent.geomType() in ("CYLINDER", "SPHERE"):
                    if not any(adjacent.isSame(old) for old in neighbouring):
                        neighbouring.append(adjacent)

    measured = []
    for face in neighbouring:
        r = surface_radius(face)
        bb = face.BoundingBox()
        if r is not None and r > 0.0:
            measured.append((r, bb.xmin, bb.xmax, face.geomType()))

    print("opposite-end neighbouring analytic blends:", measured)

    # If the matching end face is split in the STEP topology, broaden the
    # search to short analytic surfaces physically located at X=300.
    if not measured:
        for face in solid.Faces():
            if face.geomType() not in ("CYLINDER", "SPHERE"):
                continue
            bb = face.BoundingBox()
            if bb.xmax >= 299.0 and bb.xmin >= 275.0 and (bb.xmax - bb.xmin) <= 30.0:
                r = surface_radius(face)
                if r is not None and r > 0.0:
                    measured.append((r, bb.xmin, bb.xmax, face.geomType()))
        print("broadened X=300 analytic blend measurements:", measured)

    if not measured:
        raise RuntimeError("No measured opposite-end blend surface was found")

    grouped = Counter(round(item[0], 7) for item in measured)
    radius_key, sample_count = grouped.most_common(1)[0]
    blend_radius = next(item[0] for item in measured
                         if round(item[0], 7) == radius_key)
    print("selected matching radius:", blend_radius,
          "sample count:", sample_count)
    print("applying radius to target edges:", len(target_edges))

    report = blend_edges(solid, blend_radius,
                         edges=target_edges, kind="fillet")
    print("blend strategy:", report.get("strategy"))
    print("applied edges:", len(report.get("applied_edges", [])))
    print("rejected edges:", len(report.get("rejected_edges", [])))

    if not report.get("applied_edges"):
        raise RuntimeError("No face_022 boundary edge accepted the measured fillet")

    return report["shape"]