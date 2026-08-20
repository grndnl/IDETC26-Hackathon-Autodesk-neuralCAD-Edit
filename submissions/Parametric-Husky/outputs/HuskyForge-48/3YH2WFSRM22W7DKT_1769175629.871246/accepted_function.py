def my_cad_function(args):
    import cadquery as cq

    shape = cq.importers.importStep(args["input_file"])
    base = shape.val() if hasattr(shape, "val") else shape

    # Measured localized source feature: outer R7 cylinder, concentric R5 hole,
    # axis parallel to Y, centered at X=0, Z=4.
    feature_center = (0.0, 29.25, 4.0)
    outer_radius = 7.0
    hole_radius = 5.0
    print("selected face_003 center/radius:", feature_center, outer_radius)
    print("selected face_004 center/radius:", feature_center, hole_radius)

    # The existing feature is retained at X=0. Add three copies at regular
    # 25 mm pitch along the measured long X direction.
    copy_x = (25.0, 50.0, 75.0)
    result = base
    for x in copy_x:
        # Start slightly inside the host body (Y=22.5 versus the measured
        # plateau/top interface at Y=23) to guarantee a volumetric union.
        outer = cq.Solid.makeCylinder(
            outer_radius, 11.5,
            cq.Vector(x, 22.5, 4.0),
            cq.Vector(0, 1, 0)
        )
        bore = cq.Solid.makeCylinder(
            hole_radius, 10.0,
            cq.Vector(x, 25.0, 4.0),
            cq.Vector(0, 1, 0)
        )
        ring = outer.cut(bore)
        print("added cylindrical assembly center/radii:", (x, 29.25, 4.0), 7.0, 5.0)
        result = result.fuse(ring)

    # Add paired side ribs at all four pot positions.  Each rib overlaps the
    # measured 4 mm-thick base (Z=2..6) and projects outward on its side.
    rib_x = (0.0, 25.0, 50.0, 75.0)
    rib_count = 0
    for x in rib_x:
        lower_rib = cq.Solid.makeBox(
            10.0, 5.0, 1.5,
            cq.Vector(x - 5.0, 19.0, 0.5)
        )
        upper_rib = cq.Solid.makeBox(
            10.0, 5.0, 1.5,
            cq.Vector(x - 5.0, 19.0, 6.0)
        )
        result = result.fuse(lower_rib)
        result = result.fuse(upper_rib)
        rib_count += 2

    print("cylindrical feature copies added:", len(copy_x))
    print("side ribs added:", rib_count)
    print("result solids:", len(result.Solids()))

    return result