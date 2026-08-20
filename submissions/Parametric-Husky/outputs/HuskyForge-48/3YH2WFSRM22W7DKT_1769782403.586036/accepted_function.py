def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"])

    target = cq.Vector(0.0, 11.43, -141.591301)
    solids = shape.solids().vals()
    print("localized target centre_mm:", [target.x, target.y, target.z])
    print("localized target extent_mm:", 28.0)
    print("source solids matched for geometric target:", len(solids))

    def bbox_distance(bb, p):
        dx = 0.0 if bb.xmin <= p.x <= bb.xmax else min(abs(p.x - bb.xmin), abs(p.x - bb.xmax))
        dy = 0.0 if bb.ymin <= p.y <= bb.ymax else min(abs(p.y - bb.ymin), abs(p.y - bb.ymax))
        dz = 0.0 if bb.zmin <= p.z <= bb.zmax else min(abs(p.z - bb.zmin), abs(p.z - bb.zmax))
        return dx + dy + dz

    candidates = []
    for i, solid in enumerate(solids):
        bb = solid.BoundingBox()
        distance = bbox_distance(bb, target)
        volume = max((bb.xmax - bb.xmin) * (bb.ymax - bb.ymin) * (bb.zmax - bb.zmin), 1.0)
        candidates.append((distance, volume, i, solid, bb))
        print("solid", i, "bbox_mm:", [bb.xmin, bb.ymin, bb.zmin, bb.xmax, bb.ymax, bb.zmax], "target_distance_mm:", distance)

    candidates.sort(key=lambda item: (item[0], item[1]))
    selected = candidates[0]
    base_index = selected[2]
    base = selected[3]
    print("selected solid index:", base_index)
    print("selected solid bbox_mm:", [selected[4].xmin, selected[4].ymin, selected[4].zmin, selected[4].xmax, selected[4].ymax, selected[4].zmax])

    pin_radius = 2.0
    pin_spacing = 19.05
    pin_length = 19.05
    tip_length = 1.27
    top_z = -140.321301
    bottom_z = top_z - pin_length

    pins = []
    for x in (-pin_spacing / 2.0, pin_spacing / 2.0):
        tip = cq.Solid.makeCone(1.5, pin_radius, tip_length, cq.Vector(x, 11.43, bottom_z), cq.Vector(0, 0, 1))
        shank = cq.Solid.makeCylinder(pin_radius, pin_length - tip_length, cq.Vector(x, 11.43, bottom_z + tip_length), cq.Vector(0, 0, 1))
        pin = tip.fuse(shank)
        pins.append(pin)
        print("round pin centre_mm:", [x, 11.43, (bottom_z + top_z) / 2.0], "radius_mm:", pin_radius, "length_mm:", pin_length)

    edited = base.fuse(pins[0]).fuse(pins[1])

    result_solids = []
    for i, solid in enumerate(solids):
        result_solids.append(edited if i == base_index else solid)

    result = cq.Compound.makeCompound(result_solids)
    return cq.Workplane(obj=result)