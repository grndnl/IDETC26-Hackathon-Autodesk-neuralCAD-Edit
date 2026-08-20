import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cadquery as cq
import pandas as pd

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Torus,
    GeomAbs_Sphere,
)


PARQUET = Path(
    "data/edit_192_external/parquets/val_edit_text.parquet"
)

DATA_ROOT = Path(
    "data/edit_192_external"
)

CANDIDATE_DIR = Path(
    "my_outputs/fillet_candidates"
)


def flatten(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten(item)

    elif hasattr(value, "tolist"):
        yield from flatten(value.tolist())

    else:
        yield value


def find_step_path(value):
    for item in flatten(value):
        if not isinstance(item, str):
            continue

        if not item.lower().endswith(
            (".step", ".stp")
        ):
            continue

        path = Path(item)

        if path.exists():
            return path.resolve()

        path = DATA_ROOT / path

        if path.exists():
            return path.resolve()

    raise FileNotFoundError(
        "Could not find STEP file."
    )


def surface_type(face):
    surface = BRepAdaptor_Surface(
        face.wrapped,
        True,
    )

    kind = surface.GetType()

    if kind == GeomAbs_Plane:
        return "PLANE"

    if kind == GeomAbs_Cylinder:
        return "CYLINDER"

    if kind == GeomAbs_Torus:
        return "TORUS"

    if kind == GeomAbs_Sphere:
        return "SPHERE"

    return str(kind)


def plane_info(face):
    surface = BRepAdaptor_Surface(
        face.wrapped,
        True,
    )

    if surface.GetType() != GeomAbs_Plane:
        return None

    plane = surface.Plane()

    axis = plane.Axis()

    normal = axis.Direction()

    center = face.Center()

    return {
        "center_mm": [
            round(center.x, 4),
            round(center.y, 4),
            round(center.z, 4),
        ],
        "normal": [
            round(normal.X(), 4),
            round(normal.Y(), 4),
            round(normal.Z(), 4),
        ],
        "area_mm2": round(
            face.Area(),
            4,
        ),
    }


def analyze_feature(
    shape,
    feature,
):
    all_faces = shape.Faces()

    target_indices = set(
        feature["face_indices"]
    )

    edge_to_faces = defaultdict(list)

    for face_index, face in enumerate(
        all_faces
    ):
        for edge in face.Edges():
            edge_to_faces[
                edge.hashCode()
            ].append(
                face_index
            )

    neighboring_indices = set()

    for face_index in target_indices:
        face = all_faces[
            face_index
        ]

        for edge in face.Edges():
            for neighbor_index in edge_to_faces[
                edge.hashCode()
            ]:
                if (
                    neighbor_index
                    not in target_indices
                ):
                    neighboring_indices.add(
                        neighbor_index
                    )

    neighbor_types = Counter()

    planar_neighbors = []

    for neighbor_index in sorted(
        neighboring_indices
    ):
        face = all_faces[
            neighbor_index
        ]

        kind = surface_type(
            face
        )

        neighbor_types[
            kind
        ] += 1

        info = plane_info(
            face
        )

        if info is not None:
            info[
                "face_index"
            ] = neighbor_index

            planar_neighbors.append(
                info
            )

    return {
        "feature_id": feature[
            "feature_id"
        ],
        "center_mm": feature[
            "center_mm"
        ],
        "normalized_position": feature[
            "normalized_position"
        ],
        "face_count": feature[
            "face_count"
        ],
        "total_area_mm2": feature[
            "total_area_mm2"
        ],
        "neighbor_count": len(
            neighboring_indices
        ),
        "neighbor_surface_types": dict(
            neighbor_types
        ),
        "planar_neighbors": (
            planar_neighbors
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--features",
        nargs="+",
        required=True,
    )

    args = parser.parse_args()

    df = pd.read_parquet(
        PARQUET
    )

    row = df.iloc[
        args.case
    ]

    step_path = find_step_path(
        row["brep_start_path"]
    )

    shape = cq.importers.importStep(
        str(step_path)
    ).val()

    candidate_file = (
        CANDIDATE_DIR
        / f"case_{args.case}.json"
    )

    data = json.loads(
        candidate_file.read_text(
            encoding="utf-8"
        )
    )

    lookup = {
        feature["feature_id"]:
        feature
        for feature
        in data["features"]
    }

    for feature_id in args.features:
        if feature_id not in lookup:
            print(
                feature_id,
                "NOT FOUND",
            )
            continue

        result = analyze_feature(
            shape,
            lookup[feature_id],
        )

        print(
            "\n=============================="
        )

        print(
            feature_id
        )

        print(
            "=============================="
        )

        print(
            json.dumps(
                result,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()