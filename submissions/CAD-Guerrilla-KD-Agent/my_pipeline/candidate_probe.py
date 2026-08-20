import argparse
import json
from collections import defaultdict

import cadquery as cq

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder


def load_solid(step_path):
    shape = cq.importers.importStep(step_path).val()

    if isinstance(shape, cq.Solid):
        return shape

    solids = shape.Solids()

    if len(solids) != 1:
        raise ValueError(
            f"Expected one solid, found {len(solids)}"
        )

    return solids[0]


def collect_groups(solid):
    groups = defaultdict(dict)

    for face in solid.Faces():
        surface = BRepAdaptor_Surface(
            face.wrapped,
            True,
        )

        if surface.GetType() != GeomAbs_Cylinder:
            continue

        radius = surface.Cylinder().Radius()

        if radius <= 1.0e-4:
            continue

        radius_key = round(radius, 4)

        for edge in face.Edges():
            if edge.geomType() != "CIRCLE":
                continue

            try:
                edge_radius = edge.radius()
            except Exception:
                continue

            if abs(edge_radius - radius) > max(
                1.0e-5,
                radius * 1.0e-4,
            ):
                continue

            groups[radius_key][
                edge.hashCode()
            ] = edge

    return groups


def probe_edge(solid, edge, chamfer_size):
    start_volume = abs(solid.Volume())
    start_area = abs(solid.Area())
    start_faces = len(solid.Faces())
    start_edges = len(solid.Edges())

    try:
        base = cq.Workplane("XY").newObject(
            [solid]
        )

        selected = base.newObject(
            [edge]
        )

        result = selected.chamfer(
            chamfer_size
        ).val()

        if result is None:
            return False

        if result.isNull():
            return False

        if not result.isValid():
            return False

        volume_change = abs(
            abs(result.Volume())
            - start_volume
        )

        area_change = abs(
            abs(result.Area())
            - start_area
        )

        face_change = (
            len(result.Faces())
            - start_faces
        )

        edge_change = (
            len(result.Edges())
            - start_edges
        )

        changed = (
            volume_change > 1.0e-8
            or area_change > 1.0e-8
            or face_change != 0
            or edge_change != 0
        )

        return changed

    except Exception:
        return False


def probe_chamfer_candidates(
    step_path,
    chamfer_size,
):
    solid = load_solid(
        step_path
    )

    groups = collect_groups(
        solid
    )

    results = []

    repeated_radii = [
        radius
        for radius in sorted(groups.keys())
        if len(groups[radius]) >= 2
    ]

    for index, radius in enumerate(
        repeated_radii,
        start=1,
    ):
        edges = list(
            groups[radius].values()
        )

        feasible_centers = []

        for edge in edges:
            if not probe_edge(
                solid,
                edge,
                chamfer_size,
            ):
                continue

            center = edge.Center()

            feasible_centers.append(
                [
                    round(center.x, 4),
                    round(center.y, 4),
                    round(center.z, 4),
                ]
            )

        results.append(
            {
                "group_id": f"G{index}",
                "radius_mm": radius,
                "diameter_mm": round(
                    radius * 2.0,
                    4,
                ),
                "candidate_edge_count": len(
                    edges
                ),
                "feasible_edge_count": len(
                    feasible_centers
                ),
                "feasible_centers_mm": (
                    feasible_centers
                ),
            }
        )

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--step",
        required=True,
    )

    parser.add_argument(
        "--size",
        required=True,
        type=float,
    )

    parser.add_argument(
        "--out",
        default=None,
    )

    args = parser.parse_args()

    results = probe_chamfer_candidates(
        args.step,
        args.size,
    )

    text = json.dumps(
        results,
        indent=2,
    )

    print(text)

    if args.out:
        with open(
            args.out,
            "w",
            encoding="utf-8",
        ) as f:
            f.write(text)


if __name__ == "__main__":
    main()