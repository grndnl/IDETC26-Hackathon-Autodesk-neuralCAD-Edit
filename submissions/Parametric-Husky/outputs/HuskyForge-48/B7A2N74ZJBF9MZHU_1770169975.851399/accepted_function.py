def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    mounting_centres = [
        (-50.0, -6.0, 25.0),
        (-40.0, -16.0, 25.0),
        (-40.0, -6.0, 25.0),
    ]
    hole_radius = 4.2

    source_solids = shape.solids().vals()
    edited_solids = []
    target_index = None
    matched_measurements = []

    for solid_index, solid in enumerate(source_solids):
        matches = []
        for edge in solid.Edges():
            if edge.geomType() != "CIRCLE":
                continue
            centre = edge.Center().toTuple()
            radius = edge.radius()
            for expected in mounting_centres:
                if (abs(centre[0] - expected[0]) < 1.0e-6 and
                    abs(centre[1] - expected[1]) < 1.0e-6 and
                    abs(centre[2] - expected[2]) < 1.0e-6 and
                    abs(radius - hole_radius) < 1.0e-6):
                    matches.append((centre, radius, edge.Length()))
                    break

        if len(matches) >= 3 and target_index is None:
            target_index = solid_index
            matched_measurements = matches

    print("mounting-pattern solid index:", target_index)
    print("matched circular mounting edges:", len(matched_measurements))
    print("selected measurements:", matched_measurements)

    if target_index is None:
        raise RuntimeError("No solid matched the measured three-point mounting pattern")

    # The fourth point completes the measured 10 mm by 10 mm square:
    # (-50,-6), (-40,-6), (-40,-16), (-50,-16), all on z=25.
    fourth_centre = (-50.0, -16.0, 25.0)
    print("new mounting-hole centre:", fourth_centre)
    print("new mounting-hole radius:", hole_radius)

    # Extend beyond the complete source Z envelope so the new mounting hole
    # is a through cut wherever the target heatsink material is present.
    cutting_tool = cq.Solid.makeCylinder(
        hole_radius,
        56.0,
        cq.Vector(fourth_centre[0], fourth_centre[1], -16.0),
        cq.Vector(0.0, 0.0, 1.0),
    )

    for index, solid in enumerate(source_solids):
        if index == target_index:
            edited_solids.append(solid.cut(cutting_tool))
        else:
            edited_solids.append(solid)

    edited_compound = cq.Compound.makeCompound(edited_solids)
    return cq.Workplane(obj=edited_compound)