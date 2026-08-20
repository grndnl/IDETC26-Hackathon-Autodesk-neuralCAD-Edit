import math
from collections import defaultdict
from pathlib import Path

import cadquery as cq

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)


START = Path(
    "data/edit_192_external/breps/"
    "4S7JQK6ZQMAD25GL_1758863189.5437753.step"
)

GT = Path(
    "data/edit_192_external/breps/"
    "4S7JQK6ZQMAD25GL_1758860219.557066.step"
)

TARGET_RADIUS = 2.0
RADIUS_TOL = 0.05
TOP_MATCHES = 4


def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def surface_info(face):
    adaptor = BRepAdaptor_Surface(
        face.wrapped,
        True,
    )

    kind = adaptor.GetType()

    info = {
        "kind": str(kind),
        "type": str(kind),
    }

    if kind == GeomAbs_Plane:
        plane = adaptor.Plane()
        direction = (
            plane.Axis()
            .Direction()
        )

        info["type"] = "PLANE"
        info["normal"] = (
            direction.X(),
            direction.Y(),
            direction.Z(),
        )

    elif kind == GeomAbs_Cylinder:
        cylinder = adaptor.Cylinder()
        direction = (
            cylinder.Axis()
            .Direction()
        )

        info["type"] = "CYLINDER"
        info["radius"] = (
            cylinder.Radius()
        )
        info["axis"] = (
            direction.X(),
            direction.Y(),
            direction.Z(),
        )

    elif kind == GeomAbs_Cone:
        info["type"] = "CONE"

    elif kind == GeomAbs_Sphere:
        sphere = adaptor.Sphere()

        info["type"] = "SPHERE"
        info["radius"] = (
            sphere.Radius()
        )

    elif kind == GeomAbs_Torus:
        torus = adaptor.Torus()

        info["type"] = "TORUS"
        info["major_radius"] = (
            torus.MajorRadius()
        )
        info["minor_radius"] = (
            torus.MinorRadius()
        )

    center = face.Center()

    info["center"] = center
    info["area"] = face.Area()

    return info


def dot_abs(a, b):
    return abs(
        a[0] * b[0]
        + a[1] * b[1]
        + a[2] * b[2]
    )


def face_match_score(
    gt_face,
    start_face,
    diagonal,
):
    g = surface_info(
        gt_face
    )

    s = surface_info(
        start_face
    )

    if g["type"] != s["type"]:
        return None

    center_score = (
        distance(
            g["center"],
            s["center"],
        )
        / max(
            diagonal,
            1.0e-9,
        )
    )

    area_score = (
        abs(
            g["area"]
            - s["area"]
        )
        / max(
            g["area"],
            s["area"],
            1.0e-9,
        )
    )

    score = (
        center_score
        + 0.15 * area_score
    )

    if g["type"] == "PLANE":
        score += (
            1.0
            - dot_abs(
                g["normal"],
                s["normal"],
            )
        )

    if g["type"] == "CYLINDER":
        radius_score = (
            abs(
                g["radius"]
                - s["radius"]
            )
            / max(
                g["radius"],
                s["radius"],
                1.0e-9,
            )
        )

        axis_score = (
            1.0
            - dot_abs(
                g["axis"],
                s["axis"],
            )
        )

        score += (
            radius_score
            + axis_score
        )

    return score


start_shape = (
    cq.importers
    .importStep(
        str(START)
    )
    .val()
)

gt_shape = (
    cq.importers
    .importStep(
        str(GT)
    )
    .val()
)

start_faces = (
    start_shape.Faces()
)

gt_faces = (
    gt_shape.Faces()
)

start_edges = (
    start_shape.Edges()
)

bbox = (
    start_shape
    .BoundingBox()
)

diagonal = math.sqrt(
    bbox.xlen ** 2
    + bbox.ylen ** 2
    + bbox.zlen ** 2
)

start_edge_index = {
    edge.hashCode(): index
    for index, edge
    in enumerate(start_edges)
}

start_face_edges = {}

for face_index, face in enumerate(
    start_faces
):
    start_face_edges[
        face_index
    ] = {
        edge.hashCode()
        for edge
        in face.Edges()
    }

gt_edge_faces = defaultdict(
    list
)

for face_index, face in enumerate(
    gt_faces
):
    for edge in face.Edges():
        gt_edge_faces[
            edge.hashCode()
        ].append(
            face_index
        )


gt_fillet_faces = []

for face_index, face in enumerate(
    gt_faces
):
    info = surface_info(
        face
    )

    if (
        info["type"]
        == "CYLINDER"
        and abs(
            info["radius"]
            - TARGET_RADIUS
        )
        <= RADIUS_TOL
    ):
        gt_fillet_faces.append(
            face_index
        )


edge_votes = defaultdict(
    list
)


print(
    "\nGT R=2 FILLET FACES:",
    gt_fillet_faces
)


for fillet_number, fillet_index in enumerate(
    gt_fillet_faces,
    start=1,
):
    fillet_face = (
        gt_faces[
            fillet_index
        ]
    )

    fillet_info = surface_info(
        fillet_face
    )

    neighbor_indices = set()

    for edge in fillet_face.Edges():
        for face_index in gt_edge_faces[
            edge.hashCode()
        ]:
            if (
                face_index
                != fillet_index
            ):
                neighbor_indices.add(
                    face_index
                )

    print(
        "\n========================================"
    )

    print(
        "GT FILLET",
        fillet_number,
        "FACE",
        fillet_index
    )

    print(
        "CENTER:",
        [
            round(
                fillet_info["center"].x,
                4,
            ),
            round(
                fillet_info["center"].y,
                4,
            ),
            round(
                fillet_info["center"].z,
                4,
            ),
        ]
    )

    print(
        "NEIGHBOR GT FACES:",
        sorted(
            neighbor_indices
        )
    )

    neighbor_matches = {}

    for neighbor_index in sorted(
        neighbor_indices
    ):
        gt_neighbor = (
            gt_faces[
                neighbor_index
            ]
        )

        gt_neighbor_info = (
            surface_info(
                gt_neighbor
            )
        )

        matches = []

        for start_index, start_face in enumerate(
            start_faces
        ):
            score = face_match_score(
                gt_neighbor,
                start_face,
                diagonal,
            )

            if score is None:
                continue

            matches.append(
                (
                    score,
                    start_index,
                )
            )

        matches.sort(
            key=lambda item:
            item[0]
        )

        matches = matches[
            :TOP_MATCHES
        ]

        neighbor_matches[
            neighbor_index
        ] = matches

        print(
            "\nGT NEIGHBOR FACE",
            neighbor_index,
            gt_neighbor_info[
                "type"
            ]
        )

        for (
            score,
            start_index,
        ) in matches:
            info = surface_info(
                start_faces[
                    start_index
                ]
            )

            print(
                "  START FACE",
                start_index,
                "score=",
                round(
                    score,
                    5,
                ),
                "type=",
                info["type"],
                "center=",
                [
                    round(
                        info["center"].x,
                        3,
                    ),
                    round(
                        info["center"].y,
                        3,
                    ),
                    round(
                        info["center"].z,
                        3,
                    ),
                ],
            )

    candidate_edges = {}

    neighbor_list = list(
        neighbor_matches.keys()
    )

    for i in range(
        len(neighbor_list)
    ):
        for j in range(
            i + 1,
            len(neighbor_list),
        ):
            gt_a = (
                neighbor_list[i]
            )

            gt_b = (
                neighbor_list[j]
            )

            for (
                score_a,
                start_a,
            ) in neighbor_matches[
                gt_a
            ]:

                for (
                    score_b,
                    start_b,
                ) in neighbor_matches[
                    gt_b
                ]:

                    if (
                        start_a
                        == start_b
                    ):
                        continue

                    shared = (
                        start_face_edges[
                            start_a
                        ]
                        & start_face_edges[
                            start_b
                        ]
                    )

                    for edge_hash in shared:
                        if (
                            edge_hash
                            not in
                            start_edge_index
                        ):
                            continue

                        edge_index = (
                            start_edge_index[
                                edge_hash
                            ]
                        )

                        score = (
                            score_a
                            + score_b
                        )

                        old_score = (
                            candidate_edges
                            .get(
                                edge_index
                            )
                        )

                        if (
                            old_score is None
                            or score
                            < old_score
                        ):
                            candidate_edges[
                                edge_index
                            ] = score

    ranked_edges = sorted(
        candidate_edges.items(),
        key=lambda item:
        item[1],
    )

    print(
        "\nCANDIDATE START EDGES"
    )

    if not ranked_edges:
        print(
            "  NONE"
        )

    for (
        edge_index,
        score,
    ) in ranked_edges[
        :10
    ]:
        edge = (
            start_edges[
                edge_index
            ]
        )

        center = (
            edge.Center()
        )

        print(
            "  EDGE",
            edge_index,
            edge.geomType(),
            "score=",
            round(
                score,
                5,
            ),
            "center=",
            [
                round(
                    center.x,
                    3,
                ),
                round(
                    center.y,
                    3,
                ),
                round(
                    center.z,
                    3,
                ),
            ],
            "length=",
            round(
                edge.Length(),
                4,
            ),
        )

        edge_votes[
            edge_index
        ].append(
            score
        )


print(
    "\n========================================"
)

print(
    "AGGREGATED START EDGE EVIDENCE"
)

print(
    "========================================"
)


ranking = []

for (
    edge_index,
    scores,
) in edge_votes.items():

    ranking.append(
        (
            len(scores),
            sum(scores)
            / len(scores),
            edge_index,
        )
    )


ranking.sort(
    key=lambda item:
    (
        -item[0],
        item[1],
    )
)


for (
    votes,
    avg_score,
    edge_index,
) in ranking:

    edge = (
        start_edges[
            edge_index
        ]
    )

    center = (
        edge.Center()
    )

    print(
        "EDGE",
        edge_index,
        edge.geomType(),
        "votes=",
        votes,
        "avg_score=",
        round(
            avg_score,
            5,
        ),
        "center=",
        [
            round(
                center.x,
                3,
            ),
            round(
                center.y,
                3,
            ),
            round(
                center.z,
                3,
            ),
        ],
    )