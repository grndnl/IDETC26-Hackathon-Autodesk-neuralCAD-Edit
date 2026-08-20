import argparse
import json
from pathlib import Path

import cadquery as cq
import pandas as pd

from operation_router import PARQUET, get_step_path


OUTPUT_ROOT = Path(
    "my_outputs/planar_context"
)


def vec_to_list(v):
    return [
        round(float(v.x), 6),
        round(float(v.y), 6),
        round(float(v.z), 6),
    ]


def bbox_info(bb):
    return {
        "xmin": round(bb.xmin, 6),
        "xmax": round(bb.xmax, 6),
        "ymin": round(bb.ymin, 6),
        "ymax": round(bb.ymax, 6),
        "zmin": round(bb.zmin, 6),
        "zmax": round(bb.zmax, 6),

        "xlen": round(bb.xlen, 6),
        "ylen": round(bb.ylen, 6),
        "zlen": round(bb.zlen, 6),
    }


def dominant_axis(normal):
    values = {
        "X": abs(normal.x),
        "Y": abs(normal.y),
        "Z": abs(normal.z),
    }

    axis = max(
        values,
        key=values.get,
    )

    strength = values[axis]

    if strength < 0.90:
        return None, strength

    sign = {
        "X": normal.x,
        "Y": normal.y,
        "Z": normal.z,
    }[axis]

    return (
        axis,
        strength if sign >= 0 else -strength,
    )


def spatial_extreme_label(
    center,
    normal,
    part_bb,
):
    axis, signed_strength = dominant_axis(
        normal
    )

    if axis is None:
        return None

    dimensions = {
        "X": part_bb.xlen,
        "Y": part_bb.ylen,
        "Z": part_bb.zlen,
    }

    tolerance = max(
        0.5,
        dimensions[axis] * 0.03,
    )

    if axis == "X":
        coordinate = center.x

        if abs(
            coordinate - part_bb.xmin
        ) <= tolerance:
            return "X_MIN_EXTREME"

        if abs(
            coordinate - part_bb.xmax
        ) <= tolerance:
            return "X_MAX_EXTREME"

    elif axis == "Y":
        coordinate = center.y

        if abs(
            coordinate - part_bb.ymin
        ) <= tolerance:
            return "Y_MIN_EXTREME"

        if abs(
            coordinate - part_bb.ymax
        ) <= tolerance:
            return "Y_MAX_EXTREME"

    elif axis == "Z":
        coordinate = center.z

        if abs(
            coordinate - part_bb.zmin
        ) <= tolerance:
            return "Z_MIN_EXTREME"

        if abs(
            coordinate - part_bb.zmax
        ) <= tolerance:
            return "Z_MAX_EXTREME"

    return None


def distance_to_extremes(
    center,
    part_bb,
):
    return {
        "to_xmin": round(
            abs(center.x - part_bb.xmin),
            6,
        ),

        "to_xmax": round(
            abs(part_bb.xmax - center.x),
            6,
        ),

        "to_ymin": round(
            abs(center.y - part_bb.ymin),
            6,
        ),

        "to_ymax": round(
            abs(part_bb.ymax - center.y),
            6,
        ),

        "to_zmin": round(
            abs(center.z - part_bb.zmin),
            6,
        ),

        "to_zmax": round(
            abs(part_bb.zmax - center.z),
            6,
        ),
    }


def build_planar_face_context(
    step_path,
):
    shape = (
        cq.importers
        .importStep(
            str(step_path)
        )
        .val()
    )

    part_bb = (
        shape.BoundingBox()
    )

    dimensions = {
        "X": part_bb.xlen,
        "Y": part_bb.ylen,
        "Z": part_bb.zlen,
    }

    longest_axis = max(
        dimensions,
        key=dimensions.get,
    )

    shortest_axis = min(
        dimensions,
        key=dimensions.get,
    )

    middle_axis = [
        axis
        for axis in (
            "X",
            "Y",
            "Z",
        )
        if axis
        not in (
            longest_axis,
            shortest_axis,
        )
    ][0]

    faces = shape.Faces()

    planar_faces = []

    for face_index, face in enumerate(
        faces
    ):
        if (
            face.geomType()
            != "PLANE"
        ):
            continue

        center = (
            face.Center()
        )

        try:
            normal = (
                face.normalAt()
            )

        except Exception:
            try:
                normal = (
                    face.normalAt(
                        center
                    )
                )

            except Exception:
                continue

        face_bb = (
            face.BoundingBox()
        )

        axis, signed_strength = (
            dominant_axis(
                normal
            )
        )

        record = {
            "face_index":
                face_index,

            "area_mm2":
                round(
                    float(
                        face.Area()
                    ),
                    6,
                ),

            "center_mm":
                vec_to_list(
                    center
                ),

            "normal":
                vec_to_list(
                    normal
                ),

            "dominant_normal_axis":
                axis,

            "dominant_normal_strength":
                round(
                    float(
                        abs(
                            signed_strength
                        )
                    ),
                    6,
                ),

            "normal_direction":
                (
                    "+"
                    if signed_strength >= 0
                    else "-"
                )
                if axis
                else None,

            "spatial_extreme":
                spatial_extreme_label(
                    center,
                    normal,
                    part_bb,
                ),

            "distance_to_part_extremes_mm":
                distance_to_extremes(
                    center,
                    part_bb,
                ),

            "face_bbox":
                bbox_info(
                    face_bb
                ),
        }

        planar_faces.append(
            record
        )

    planar_faces.sort(
        key=lambda item:
            item[
                "area_mm2"
            ],
        reverse=True,
    )

    extreme_faces = [
        item
        for item in planar_faces
        if item[
            "spatial_extreme"
        ]
        is not None
    ]

    context = {
        "part_bbox":
            bbox_info(
                part_bb
            ),

        "axis_interpretation": {
            "longest_bbox_axis":
                longest_axis,

            "middle_bbox_axis":
                middle_axis,

            "shortest_bbox_axis":
                shortest_axis,

            "note":
                (
                    "These are purely geometric "
                    "bbox axes. Do not automatically "
                    "equate them with front/back/"
                    "left/right/up/down."
                ),
        },

        "total_faces":
            len(
                faces
            ),

        "planar_face_count":
            len(
                planar_faces
            ),

        "largest_planar_faces":
            planar_faces[
                :20
            ],

        "bbox_extreme_planar_faces":
            extreme_faces,

        "ground_truth_used":
            False,
    }

    return context


def main():
    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "--case",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    df = pd.read_parquet(
        PARQUET
    )

    if not (
        0 <= args.case < len(df)
    ):
        raise ValueError(
            f"Invalid case: "
            f"{args.case}"
        )

    row = df.iloc[
        args.case
    ]

    instruction = str(
        row[
            "request_text"
        ]
    )

    step_path = Path(
        get_step_path(
            row
        )
    )

    context = (
        build_planar_face_context(
            step_path
        )
    )

    output_dir = (
        OUTPUT_ROOT
        / f"case_{args.case}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / "context.json"
    )

    output_file.write_text(
        json.dumps(
            context,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n=================================="
    )

    print(
        "PLANAR FACE CONTEXT"
    )

    print(
        "=================================="
    )

    print(
        "CASE:",
        args.case
    )

    print(
        "INSTRUCTION:",
        instruction
    )

    print(
        "PART BBOX:",
        context[
            "part_bbox"
        ]
    )

    print(
        "LONGEST AXIS:",
        context[
            "axis_interpretation"
        ][
            "longest_bbox_axis"
        ]
    )

    print(
        "MIDDLE AXIS:",
        context[
            "axis_interpretation"
        ][
            "middle_bbox_axis"
        ]
    )

    print(
        "SHORTEST AXIS:",
        context[
            "axis_interpretation"
        ][
            "shortest_bbox_axis"
        ]
    )

    print(
        "PLANAR FACES:",
        context[
            "planar_face_count"
        ]
    )

    print(
        "\nLARGEST PLANAR FACES"
    )

    print(
        "=================================="
    )

    for face in context[
        "largest_planar_faces"
    ]:
        print(
            "FACE",
            face[
                "face_index"
            ],
            "area=",
            face[
                "area_mm2"
            ],
            "center=",
            face[
                "center_mm"
            ],
            "normal=",
            face[
                "normal"
            ],
            "extreme=",
            face[
                "spatial_extreme"
            ],
        )

    print(
        "\nBBOX EXTREME PLANAR FACES"
    )

    print(
        "=================================="
    )

    for face in context[
        "bbox_extreme_planar_faces"
    ]:
        print(
            "FACE",
            face[
                "face_index"
            ],
            "area=",
            face[
                "area_mm2"
            ],
            "center=",
            face[
                "center_mm"
            ],
            "normal=",
            face[
                "normal"
            ],
            "extreme=",
            face[
                "spatial_extreme"
            ],
        )

    print(
        "\nSAVED:",
        output_file
    )


if __name__ == "__main__":
    main()