import argparse
import json
from collections import defaultdict
from pathlib import Path

import cadquery as cq
import pandas as pd

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Torus, GeomAbs_Sphere


PARQUET = Path("data/edit_192_external/parquets/val_edit_text.parquet")
DATA_ROOT = Path("data/edit_192_external")
OUTPUT_DIR = Path("my_outputs/fillet_candidates")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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

        if not item.lower().endswith((".step", ".stp")):
            continue

        path = Path(item)

        if path.exists():
            return path.resolve()

        path = DATA_ROOT / path

        if path.exists():
            return path.resolve()

    raise FileNotFoundError("Could not find STEP file.")


def canonical_direction(x, y, z):
    values = [x, y, z]

    for value in values:
        if abs(value) > 1.0e-8:
            if value < 0:
                values = [-v for v in values]
            break

    return tuple(
        round(v, 4)
        for v in values
    )


def point_tuple(point):
    return (
        round(point.X(), 4),
        round(point.Y(), 4),
        round(point.Z(), 4),
    )


def surface_signature(face):
    surface = BRepAdaptor_Surface(
        face.wrapped,
        True,
    )

    kind = surface.GetType()

    if kind == GeomAbs_Cylinder:
        cylinder = surface.Cylinder()

        axis = cylinder.Axis()
        location = axis.Location()
        direction = axis.Direction()

        return (
            "CYLINDER",
            round(cylinder.Radius(), 4),
            point_tuple(location),
            canonical_direction(
                direction.X(),
                direction.Y(),
                direction.Z(),
            ),
        )

    if kind == GeomAbs_Torus:
        torus = surface.Torus()

        axis = torus.Axis()
        location = axis.Location()
        direction = axis.Direction()

        return (
            "TORUS",
            round(torus.MajorRadius(), 4),
            round(torus.MinorRadius(), 4),
            point_tuple(location),
            canonical_direction(
                direction.X(),
                direction.Y(),
                direction.Z(),
            ),
        )

    if kind == GeomAbs_Sphere:
        sphere = surface.Sphere()

        location = sphere.Location()

        return (
            "SPHERE",
            round(sphere.Radius(), 4),
            point_tuple(location),
        )

    return None


def normalized_position(point, bbox):
    def normalize(value, low, length):
        if length == 0:
            return 0.0

        return (
            2.0
            * (value - low)
            / length
            - 1.0
        )

    return [
        round(
            normalize(
                point.x,
                bbox.xmin,
                bbox.xlen,
            ),
            4,
        ),
        round(
            normalize(
                point.y,
                bbox.ymin,
                bbox.ylen,
            ),
            4,
        ),
        round(
            normalize(
                point.z,
                bbox.zmin,
                bbox.zlen,
            ),
            4,
        ),
    ]


def signature_info(signature):
    kind = signature[0]

    if kind == "CYLINDER":
        return {
            "surface_type": "CYLINDER",
            "radius_mm": signature[1],
            "surface_origin_mm": list(
                signature[2]
            ),
            "axis_direction": list(
                signature[3]
            ),
        }

    if kind == "TORUS":
        return {
            "surface_type": "TORUS",
            "major_radius_mm": signature[1],
            "minor_radius_mm": signature[2],
            "surface_origin_mm": list(
                signature[3]
            ),
            "axis_direction": list(
                signature[4]
            ),
        }

    if kind == "SPHERE":
        return {
            "surface_type": "SPHERE",
            "radius_mm": signature[1],
            "surface_origin_mm": list(
                signature[2]
            ),
        }

    return {}


def extract_features(step_path):
    shape = cq.importers.importStep(
        str(step_path)
    ).val()

    part_bbox = shape.BoundingBox()

    groups = defaultdict(list)

    for face_index, face in enumerate(
        shape.Faces()
    ):
        signature = surface_signature(
            face
        )

        if signature is None:
            continue

        groups[signature].append(
            {
                "face_index": face_index,
                "face": face,
            }
        )

    features = []

    for signature, members in groups.items():
        faces = [
            member["face"]
            for member in members
        ]

        xmins = [
            face.BoundingBox().xmin
            for face in faces
        ]

        xmaxs = [
            face.BoundingBox().xmax
            for face in faces
        ]

        ymins = [
            face.BoundingBox().ymin
            for face in faces
        ]

        ymaxs = [
            face.BoundingBox().ymax
            for face in faces
        ]

        zmins = [
            face.BoundingBox().zmin
            for face in faces
        ]

        zmaxs = [
            face.BoundingBox().zmax
            for face in faces
        ]

        xmin = min(xmins)
        xmax = max(xmaxs)

        ymin = min(ymins)
        ymax = max(ymaxs)

        zmin = min(zmins)
        zmax = max(zmaxs)

        center = cq.Vector(
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            (zmin + zmax) / 2.0,
        )

        representative_centers = []

        for face in faces[:8]:
            c = face.Center()

            representative_centers.append(
                [
                    round(c.x, 4),
                    round(c.y, 4),
                    round(c.z, 4),
                ]
            )

        unique_edges = set()

        for face in faces:
            for edge in face.Edges():
                unique_edges.add(
                    edge.hashCode()
                )

        feature = {
            "face_count": len(faces),
            "total_area_mm2": round(
                sum(
                    face.Area()
                    for face in faces
                ),
                4,
            ),
            "edge_count": len(
                unique_edges
            ),
            "center_mm": [
                round(center.x, 4),
                round(center.y, 4),
                round(center.z, 4),
            ],
            "normalized_position": (
                normalized_position(
                    center,
                    part_bbox,
                )
            ),
            "bbox_mm": {
                "x": [
                    round(xmin, 4),
                    round(xmax, 4),
                ],
                "y": [
                    round(ymin, 4),
                    round(ymax, 4),
                ],
                "z": [
                    round(zmin, 4),
                    round(zmax, 4),
                ],
            },
            "representative_centers_mm": (
                representative_centers
            ),
            "face_indices": [
                member["face_index"]
                for member in members
            ],
        }

        feature.update(
            signature_info(
                signature
            )
        )

        features.append(
            feature
        )

    features.sort(
        key=lambda x: (
            x["surface_type"],
            x.get(
                "minor_radius_mm",
                x.get(
                    "radius_mm",
                    0.0,
                ),
            ),
            -x["face_count"],
        )
    )

    for index, feature in enumerate(
        features,
        start=1,
    ):
        feature["feature_id"] = (
            f"FF{index}"
        )

    return {
        "feature_count": len(
            features
        ),
        "features": features,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    df = pd.read_parquet(
        PARQUET
    )

    row = df.iloc[
        args.case
    ]

    instruction = str(
        row["request_text"]
    )

    step_path = find_step_path(
        row["brep_start_path"]
    )

    result = extract_features(
        step_path
    )

    result["case"] = args.case
    result["instruction"] = instruction
    result["step_path"] = str(
        step_path
    )

    output_file = (
        OUTPUT_DIR
        / f"case_{args.case}.json"
    )

    output_file.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nCASE")
    print(args.case)

    print("\nINSTRUCTION")
    print(instruction)

    print("\nFEATURE COUNT")
    print(
        result["feature_count"]
    )

    print("\nFEATURES")

    for feature in result["features"]:
        radius = feature.get(
            "minor_radius_mm",
            feature.get(
                "radius_mm",
                None,
            ),
        )

        print(
            feature["feature_id"],
            feature["surface_type"],
            "R=",
            radius,
            "faces=",
            feature["face_count"],
            "center=",
            feature["center_mm"],
            "pos=",
            feature["normalized_position"],
            "area=",
            feature["total_area_mm2"],
        )

    print("\nSAVED")
    print(output_file)


if __name__ == "__main__":
    main()