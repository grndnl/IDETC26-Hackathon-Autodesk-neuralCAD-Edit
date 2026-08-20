def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    # The localized target is the coaxial clevis-hole pair, whose measured
    # axis is X and whose centre is the measured clevis-gap centre.
    cx = 6.12264
    cy = 3.51
    cz = 2.943179
    span_start = 4.697641
    span_end = 7.547638
    hole_radius = 1.7 / 2.0
    groove_depth = 0.1

    print("Selected clevis faces: face_114, face_127")
    print("Clevis centre:", [cx, cy, cz])
    print("Existing hole radius:", 0.75)
    print("Connecting-hole radius:", hole_radius)
    print("Connecting span:", span_start, span_end)
    print("Groove depth:", groove_depth)

    base = shape.val()

    # Enlarge/connect the coaxial hole pair with a single X-axis cylinder.
    bore = cq.Solid.makeCylinder(
        hole_radius,
        span_end - span_start,
        cq.Vector(span_start, cy, cz),
        cq.Vector(1, 0, 0),
    )
    result = base.cut(bore)

    # Circumferential grooves in each clevis ear.  The torus major radius
    # equals the new bore radius; its outer half removes 0.1 mm radially
    # from the bore wall while leaving the surrounding ear intact.
    ear_centres_x = [
        (4.697641 + 5.297640) / 2.0,
        (6.947640 + 7.547638) / 2.0,
    ]
    for x in ear_centres_x:
        groove = cq.Solid.makeTorus(
            hole_radius,
            groove_depth,
            cq.Vector(x, cy, cz),
            cq.Vector(1, 0, 0),
        )
        result = result.cut(groove)

    print("Applied connecting bore and circumferential grooves:", len(ear_centres_x))
    return cq.Workplane(obj=result.clean())