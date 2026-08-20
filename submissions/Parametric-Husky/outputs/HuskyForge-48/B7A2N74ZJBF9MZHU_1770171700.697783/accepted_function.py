def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])
    src = shape.val() if hasattr(shape, "val") else shape

    target_radius_mm = 63.0
    replacement_radius_mm = 61.0
    target_center_mm = (-556.619997, -425.518269, 311.192772)

    # STEP_SI_UNIT models can be exposed by the kernel either in metres or
    # millimetres. Determine the scale from the measured target radius rather
    # than assuming the observer's unit declaration is the kernel unit.
    circles = [edge for edge in src.Edges() if edge.geomType() == "CIRCLE"]
    scale_options = (1.0, 1000.0)
    scale = max(
        scale_options,
        key=lambda s: sum(
            1 for edge in circles
            if abs(edge.radius() * s - target_radius_mm) < 1.0e-5
        ),
    )

    matched = [
        edge for edge in circles
        if abs(edge.radius() * scale - target_radius_mm) < 1.0e-5
    ]

    print("circular edges measured:", len(circles))
    print("selected kernel-to-mm scale:", scale)
    print("selected radius-63 edges:", len(matched))
    print("target radius mm:", target_radius_mm)
    print("replacement radius mm:", replacement_radius_mm)
    for edge in matched:
        c = edge.Center()
        print(
            "selected edge radius/center mm:",
            edge.radius() * scale,
            (c.x * scale, c.y * scale, c.z * scale),
        )

    if len(matched) != 8:
        raise ValueError("Measured radius-63 target did not resolve to eight circular edges")

    model_scale = 1.0 / scale
    origin = cq.Vector(
        target_center_mm[0] * model_scale,
        target_center_mm[1] * model_scale,
        target_center_mm[2] * model_scale,
    )
    profile_plane = cq.Plane(
        origin=origin,
        xDir=(1.0, 0.0, 0.0),
        normal=(0.0, -0.965926, 0.258819),
    )

    r = replacement_radius_mm * model_scale
    half_x = 330.0 * model_scale
    half_y = 230.0 * model_scale
    depth = 100.0 * model_scale

    # Exact replacement envelope: 660 mm and 460 mm straight profile spans,
    # with all four corner radii set to the measured matching value of 61 mm.
    envelope = cq.Workplane(profile_plane).rect(
        2.0 * (half_x + r),
        2.0 * half_y,
    ).extrude(depth, both=True)
    envelope = envelope.union(
        cq.Workplane(profile_plane).rect(
            2.0 * half_x,
            2.0 * (half_y + r),
        ).extrude(depth, both=True)
    )

    for x in (-half_x, half_x):
        for y in (-half_y, half_y):
            envelope = envelope.union(
                cq.Workplane(profile_plane)
                .center(x, y)
                .circle(r)
                .extrude(depth, both=True)
            )

    edited = cq.Workplane(obj=src).intersect(envelope)
    result = edited.val()
    bb = result.BoundingBox()
    print(
        "edited bounding box mm:",
        (bb.xmin * scale, bb.ymin * scale, bb.zmin * scale),
        (bb.xmax * scale, bb.ymax * scale, bb.zmax * scale),
    )
    return edited