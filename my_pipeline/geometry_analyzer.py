import cadquery as cq
from collections import Counter


def analyze_step(step_path):
    model = cq.importers.importStep(step_path)

    shape = model.val()

    bbox = shape.BoundingBox()

    faces = shape.Faces()
    edges = shape.Edges()
    solids = shape.Solids()

    print("\n===== GEOMETRY ANALYSIS =====")

    print(
        f"Bounding box: "
        f"{bbox.xlen:.3f} x "
        f"{bbox.ylen:.3f} x "
        f"{bbox.zlen:.3f} mm"
    )

    print(f"Volume: {shape.Volume():.3f} mm^3")
    print(f"Faces: {len(faces)}")
    print(f"Edges: {len(edges)}")
    print(f"Solids: {len(solids)}")

    face_types = Counter()

    for face in faces:
        try:
            face_types[face.geomType()] += 1
        except Exception:
            face_types["UNKNOWN"] += 1

    print("\nFace types:")
    for geom_type, count in face_types.items():
        print(f"  {geom_type}: {count}")

    cylindrical_faces = []

    for i, face in enumerate(faces):
        try:
            if face.geomType() == "CYLINDER":
                cylindrical_faces.append((i, face))
        except Exception:
            pass

    print(f"\nCylindrical faces: {len(cylindrical_faces)}")

    for i, face in cylindrical_faces:
        center = face.Center()

        print(
            f"  Face {i}: "
            f"center=({center.x:.3f}, "
            f"{center.y:.3f}, "
            f"{center.z:.3f})"
        )
    return model

def list_circular_edges(model, min_radius=0.2):

    print("\n===== CIRCULAR EDGE CANDIDATES =====")

    candidates = []

    for i, edge in enumerate(model.val().Edges()):
        try:
            if edge.geomType() != "CIRCLE":
                continue

            radius = edge.radius()

            if radius < min_radius:
                continue

            center = edge.Center()

            candidates.append({
                "index": i,
                "edge": edge,
                "radius": radius,
                "diameter": 2 * radius,
                "center": center,
            })

        except Exception:
            pass

    candidates.sort(
        key=lambda x: x["radius"],
        reverse=True
    )

    print(f"Candidates with R >= {min_radius} mm: {len(candidates)}")

    for c in candidates[:30]:
        center = c["center"]

        print(
            f"Edge {c['index']}: "
            f"R={c['radius']:.3f} mm, "
            f"D={c['diameter']:.3f} mm, "
            f"center=({center.x:.3f}, "
            f"{center.y:.3f}, "
            f"{center.z:.3f})"
        )

    return candidates