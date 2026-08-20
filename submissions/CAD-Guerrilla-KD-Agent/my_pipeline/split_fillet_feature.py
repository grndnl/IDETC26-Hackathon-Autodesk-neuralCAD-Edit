import argparse
import json
import math
from pathlib import Path

import cadquery as cq


CANDIDATE_DIR = Path(
    "my_outputs/fillet_candidates"
)

OUTPUT_DIR = Path(
    "my_outputs/fillet_subfeatures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def point_distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def face_center(face):
    return face.Center()


def face_bbox_center(face):
    bbox = face.BoundingBox()

    return cq.Vector(
        (bbox.xmin + bbox.xmax) / 2.0,
        (bbox.ymin + bbox.ymax) / 2.0,
        (bbox.zmin + bbox.zmax) / 2.0,
    )


def face_extent(face):
    bbox = face.BoundingBox()

    return math.sqrt(
        bbox.xlen ** 2
        + bbox.ylen ** 2
        + bbox.zlen ** 2
    )


def should_connect(face_a, face_b):
    center_a = face_bbox_center(
        face_a
    )

    center_b = face_bbox_center(
        face_b
    )

    distance = point_distance(
        center_a,
        center_b,
    )

    scale = max(
        face_extent(face_a),
        face_extent(face_b),
        1.0e-6,
    )

    threshold = scale * 1.5

    return (
        distance <= threshold
    )


def split_feature(
    shape,
    feature,
):
    all_faces = shape.Faces()

    selected_faces = [
        all_faces[index]
        for index in feature["face_indices"]
    ]

    parent = list(
        range(
            len(selected_faces)
        )
    )

    def find(x):
        while parent[x] != x:
            parent[x] = parent[
                parent[x]
            ]

            x = parent[x]

        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for i in range(
        len(selected_faces)
    ):
        for j in range(
            i + 1,
            len(selected_faces),
        ):
            if should_connect(
                selected_faces[i],
                selected_faces[j],
            ):
                union(i, j)

    groups = {}

    for i, face in enumerate(
        selected_faces
    ):
        root = find(i)

        groups.setdefault(
            root,
            [],
        ).append(
            (
                i,
                face,
            )
        )

    subfeatures = []

    for sub_index, members in enumerate(
        groups.values(),
        start=1,
    ):
        faces = [
            face
            for _, face
            in members
        ]

        face_indices = [
            feature["face_indices"][i]
            for i, _
            in members
        ]

        xmin = min(
            face.BoundingBox().xmin
            for face in faces
        )

        xmax = max(
            face.BoundingBox().xmax
            for face in faces
        )

        ymin = min(
            face.BoundingBox().ymin
            for face in faces
        )

        ymax = max(
            face.BoundingBox().ymax
            for face in faces
        )

        zmin = min(
            face.BoundingBox().zmin
            for face in faces
        )

        zmax = max(
            face.BoundingBox().zmax
            for face in faces
        )

        center = cq.Vector(
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            (zmin + zmax) / 2.0,
        )

        subfeatures.append(
            {
                "subfeature_id": (
                    f"{feature['feature_id']}_{sub_index}"
                ),
                "face_count": len(
                    faces
                ),
                "face_indices": (
                    face_indices
                ),
                "center_mm": [
                    round(center.x, 4),
                    round(center.y, 4),
                    round(center.z, 4),
                ],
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
                "total_area_mm2": round(
                    sum(
                        face.Area()
                        for face in faces
                    ),
                    4,
                ),
            }
        )

    return subfeatures


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--feature",
        required=True,
    )

    args = parser.parse_args()

    candidate_file = (
        CANDIDATE_DIR
        / f"case_{args.case}.json"
    )

    data = json.loads(
        candidate_file.read_text(
            encoding="utf-8"
        )
    )

    feature = None

    for item in data[
        "features"
    ]:
        if (
            item["feature_id"]
            == args.feature
        ):
            feature = item
            break

    if feature is None:
        raise RuntimeError(
            f"{args.feature} not found."
        )

    step_path = Path(
        data["step_path"]
    )

    shape = (
        cq.importers
        .importStep(
            str(step_path)
        )
        .val()
    )

    subfeatures = split_feature(
        shape,
        feature,
    )

    result = {
        "case": args.case,
        "parent_feature": (
            args.feature
        ),
        "subfeature_count": len(
            subfeatures
        ),
        "subfeatures": subfeatures,
    }

    output_file = (
        OUTPUT_DIR
        / (
            f"case_{args.case}_"
            f"{args.feature}.json"
        )
    )

    output_file.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\nPARENT FEATURE:",
        args.feature,
    )

    print(
        "ORIGINAL FACE COUNT:",
        feature["face_count"],
    )

    print(
        "SUBFEATURE COUNT:",
        len(subfeatures),
    )

    for subfeature in subfeatures:
        print(
            subfeature[
                "subfeature_id"
            ],
            "faces=",
            subfeature[
                "face_count"
            ],
            "center=",
            subfeature[
                "center_mm"
            ],
            "area=",
            subfeature[
                "total_area_mm2"
            ],
        )

    print(
        "\nSAVED:",
        output_file,
    )


if __name__ == "__main__":
    main()