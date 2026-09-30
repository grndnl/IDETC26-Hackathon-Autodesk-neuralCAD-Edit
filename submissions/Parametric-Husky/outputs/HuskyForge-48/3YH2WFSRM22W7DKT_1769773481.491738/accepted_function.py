def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    cx = -34.756598
    cz = 0.503623
    xmin = -47.256598
    zmin = -21.896377
    old_width = 25.0
    old_length = 44.8
    old_r = old_width / 2.0
    new_r = 13.0
    pocket_depth = 8.5

    print("pocket_001 floor centres:", [-34.756598, -0.747025, 0.503623], [-34.756598, 4.252975, 0.503623])
    print("pocket_001 floor centres:", [-34.756598, 42.105773, 0.503623], [-34.756598, 50.605773, 0.503623])
    print("profile selected: centre=(%.6f, %.6f), old bounds X=(%.6f, %.6f), Z=(%.6f, %.6f), old diameter=%.3f, new diameter=%.3f" % (cx, cz, xmin, xmin + old_width, zmin, zmin + old_length, 2.0 * old_r, 2.0 * new_r))

    def capsule(xc, zc0, radius, y0, depth):
        zc1 = zmin + old_length - radius
        zc0 = zmin + radius
        middle_len = zc1 - zc0
        middle = cq.Solid.makeBox(2.0 * radius, depth, middle_len,
                                   cq.Vector(xc - radius, y0, zc0))
        end0 = cq.Solid.makeCylinder(radius, depth,
                                      cq.Vector(xc, y0, zc0),
                                      cq.Vector(0, 1, 0))
        end1 = cq.Solid.makeCylinder(radius, depth,
                                      cq.Vector(xc, y0, zc1),
                                      cq.Vector(0, 1, 0))
        return middle.fuse(end0).fuse(end1)

    # The imported pockets are rectangular.  First restore the two rectangular
    # corner regions, then cut the enlarged capsule so the resulting opening is
    # a true long hole rather than merely a cosmetic edge treatment.
    for y0 in (-4.247025, 42.105773):
        rectangular = cq.Solid.makeBox(old_width, pocket_depth, old_length,
                                        cq.Vector(xmin, y0, zmin))
        old_slot = capsule(cx, cz, old_r, y0, pocket_depth)
        corner_material = rectangular.cut(old_slot)
        shape = shape.union(corner_material)

        new_slot = capsule(cx, cz, new_r, y0, pocket_depth)
        shape = shape.cut(new_slot)

    # Enlarge the measured 2.4 mm-radius Z-axis pivot holes by 0.5 mm radially.
    # These are the four arm-end holes and the central arm pivot hole.
    hole_centres = [
        (-37.303780, 1.752975),
        (-37.303780, 44.605773),
        (42.743402, 1.752975),
        (42.743402, 44.605773),
        (2.719811, 23.179374),
    ]
    print("selected link-arm hole centres:", hole_centres)
    print("selected hole count: %d; old radius=2.400000; new radius=2.900000" % len(hole_centres))

    for x, y in hole_centres:
        tool = cq.Solid.makeCylinder(2.9, 54.0,
                                     cq.Vector(x, y, -26.496377),
                                     cq.Vector(0, 0, 1))
        shape = shape.cut(tool)

    return shape