import os
import cadquery as cq


def find_hole_edges(model, min_radius=0.5, max_radius=10.0):
    shape = model.val()
    hole_edges = []

    for i, edge in enumerate(shape.Edges()):
        try:
            if edge.geomType() != "CIRCLE":
                continue

            radius = edge.radius()

            if not (min_radius <= radius <= max_radius):
                continue

            adjacent_faces = edge.ancestors(shape, "Face").Faces()

            has_cylinder = any(
                face.geomType() == "CYLINDER"
                for face in adjacent_faces
            )

            if not has_cylinder:
                continue

            center = edge.Center()

            hole_edges.append(edge)

            print(
                f"Hole-edge candidate {i}: "
                f"R={radius:.3f} mm, "
                f"D={2*radius:.3f} mm, "
                f"center=({center.x:.3f}, "
                f"{center.y:.3f}, "
                f"{center.z:.3f})"
            )

        except Exception:
            continue

    print(f"\nPotential hole edges: {len(hole_edges)}")
    return hole_edges


def chamfer_hole_edges(model, edges, amount, output_path):
    if not edges:
        raise RuntimeError("No hole-edge candidates found.")

    print("\n===== CHAMFER =====")
    print(f"Chamfer: {amount} mm")
    print(f"Edges selected: {len(edges)}")

    # Workplane chamfer needs selected edges with the solid in the parent chain.
    wp = cq.Workplane(obj=model.val())
    edited = wp.newObject(edges).chamfer(amount)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cq.exporters.export(
        edited.val(),
        output_path
    )

    print("\nEdited STEP saved:")
    print(output_path)

    return edited

def test_chamfer_candidates(
    model,
    edges,
    amount=0.2,
    output_dir="my_outputs/case_0/probes"
):
    import os

    print("\n===== TEST EACH CANDIDATE =====")

    os.makedirs(output_dir, exist_ok=True)

    valid = []

    for i, edge in enumerate(edges):
        try:
            base = cq.Workplane(obj=model.val())

            test_result = base.newObject([edge]).chamfer(amount)
            result_shape = test_result.val()

            if result_shape is None:
                continue

            radius = edge.radius()
            center = edge.Center()

            output_path = os.path.join(
                output_dir,
                f"candidate_{i}.step"
            )

            cq.exporters.export(
                result_shape,
                output_path
            )

            print(
                f"Candidate {i}: SUCCESS | "
                f"R={radius:.3f} mm | "
                f"center=({center.x:.3f}, "
                f"{center.y:.3f}, "
                f"{center.z:.3f})"
            )

            print(f"    -> {output_path}")

            valid.append((i, edge))

        except Exception:
            print(f"Candidate {i}: fail")

    print(f"\nChamferable candidates: {len(valid)}")

    return valid