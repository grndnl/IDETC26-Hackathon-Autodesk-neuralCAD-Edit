import cadquery as cq
import os


def chamfer_circular_edges(model, amount, output_path):
    print("\n===== EDIT =====")
    print(f"Requested chamfer: {amount} mm")

    circular_edges = []

    for edge in model.val().Edges():
        try:
            if edge.geomType() == "CIRCLE":
                circular_edges.append(edge)
        except Exception:
            pass

    print(f"Circular edges found: {len(circular_edges)}")

    if not circular_edges:
        raise RuntimeError("No circular edges found")

    # First MVP:
    # apply chamfer to circular edges.
    edited = model.newObject(circular_edges).chamfer(amount)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cq.exporters.export(
        edited,
        output_path
    )

    print("Exported edited STEP:")
    print(output_path)

    return edited