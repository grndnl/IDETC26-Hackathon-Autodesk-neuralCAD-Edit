import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cadquery as cq

from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer


INPUT_STEP = Path(
    "my_outputs/case3_remove_fillet/tmp.step"
)

EDGE_REPORT = Path(
    "my_outputs/case3_edge_probe/report.json"
)

OUTPUT_DIR = Path(
    "my_outputs/case3_native_chamfer"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHAMFER_SIZE = 1.0
MATCH_TOLERANCE = 0.25
TIMEOUT_SECONDS = 20


def distance(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2
        + (a[1] - b[1]) ** 2
        + (a[2] - b[2]) ** 2
    )


def find_edge(shape, target):
    target_center = target["center_mm"]
    target_length = target["length_mm"]
    target_type = target["geom_type"]

    candidates = []

    for edge in shape.Edges():
        if edge.geomType() != target_type:
            continue

        center = edge.Center()

        center_tuple = [
            center.x,
            center.y,
            center.z,
        ]

        center_error = distance(
            center_tuple,
            target_center,
        )

        length_error = abs(
            edge.Length()
            - target_length
        )

        score = (
            center_error
            + length_error
        )

        candidates.append(
            (
                score,
                center_error,
                length_error,
                edge,
            )
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0]
    )

    score, center_error, length_error, edge = (
        candidates[0]
    )

    if center_error > MATCH_TOLERANCE:
        return None

    return edge


def worker(candidate_number):
    report = json.loads(
        EDGE_REPORT.read_text(
            encoding="utf-8"
        )
    )

    if (
        candidate_number < 1
        or candidate_number > len(report)
    ):
        raise RuntimeError(
            "Invalid candidate number."
        )

    target = report[
        candidate_number - 1
    ]

    shape = (
        cq.importers
        .importStep(
            str(INPUT_STEP)
        )
        .val()
    )

    edge = find_edge(
        shape,
        target,
    )

    if edge is None:
        result = {
            "candidate": candidate_number,
            "success": False,
            "reason": "Could not match edge",
        }

        print(
            json.dumps(
                result
            )
        )

        return

    try:
        builder = (
            BRepFilletAPI_MakeChamfer(
                shape.wrapped
            )
        )

        builder.Add(
            CHAMFER_SIZE,
            edge.wrapped,
        )

        contour_count = (
            builder.NbContours()
        )

        contour_edge_count = 0

        if contour_count > 0:
            contour_edge_count = (
                builder.NbEdges(1)
            )

        builder.Build()

        if not builder.IsDone():
            result = {
                "candidate": candidate_number,
                "success": False,
                "reason": "Build not done",
                "contour_count": contour_count,
                "contour_edge_count": contour_edge_count,
            }

            print(
                json.dumps(
                    result
                )
            )

            return

        output_shape = cq.Shape.cast(
            builder.Shape()
        )

        if output_shape.isNull():
            result = {
                "candidate": candidate_number,
                "success": False,
                "reason": "Null result",
                "contour_count": contour_count,
                "contour_edge_count": contour_edge_count,
            }

            print(
                json.dumps(
                    result
                )
            )

            return

        if not output_shape.isValid():
            result = {
                "candidate": candidate_number,
                "success": False,
                "reason": "Invalid result",
                "contour_count": contour_count,
                "contour_edge_count": contour_edge_count,
            }

            print(
                json.dumps(
                    result
                )
            )

            return

        before_volume = abs(
            shape.Volume()
        )

        after_volume = abs(
            output_shape.Volume()
        )

        volume_ratio = (
            abs(
                after_volume
                - before_volume
            )
            / before_volume
            if before_volume
            else 0.0
        )

        before_area = abs(
            shape.Area()
        )

        after_area = abs(
            output_shape.Area()
        )

        area_ratio = (
            abs(
                after_area
                - before_area
            )
            / before_area
            if before_area
            else 0.0
        )

        face_change = (
            len(
                output_shape.Faces()
            )
            - len(
                shape.Faces()
            )
        )

        edge_change = (
            len(
                output_shape.Edges()
            )
            - len(
                shape.Edges()
            )
        )

        changed = (
            volume_ratio > 1.0e-8
            or area_ratio > 1.0e-8
            or face_change != 0
            or edge_change != 0
        )

        if not changed:
            result = {
                "candidate": candidate_number,
                "success": False,
                "reason": "No geometric change",
                "contour_count": contour_count,
                "contour_edge_count": contour_edge_count,
            }

            print(
                json.dumps(
                    result
                )
            )

            return

        output_step = (
            OUTPUT_DIR
            / f"candidate_{candidate_number}.step"
        )

        cq.exporters.export(
            output_shape,
            str(output_step),
        )

        result = {
            "candidate": candidate_number,
            "success": True,
            "geom_type": target["geom_type"],
            "center_mm": target["center_mm"],
            "length_mm": target["length_mm"],
            "contour_count": contour_count,
            "contour_edge_count": contour_edge_count,
            "volume_ratio": volume_ratio,
            "area_ratio": area_ratio,
            "face_change": face_change,
            "edge_change": edge_change,
            "output_step": str(
                output_step
            ),
        }

        print(
            json.dumps(
                result
            )
        )

    except Exception as e:
        result = {
            "candidate": candidate_number,
            "success": False,
            "reason": (
                f"{type(e).__name__}: {e}"
            ),
        }

        print(
            json.dumps(
                result
            )
        )


def parent():
    report = json.loads(
        EDGE_REPORT.read_text(
            encoding="utf-8"
        )
    )

    results = []

    script = Path(
        __file__
    ).resolve()

    print(
        "\nNATIVE CHAMFER PROBE"
    )

    print(
        "CANDIDATES:",
        len(report),
    )

    print(
        "CHAMFER:",
        CHAMFER_SIZE,
        "mm",
    )

    for candidate_number in range(
        1,
        len(report) + 1,
    ):
        print(
            "\n=============================="
        )

        print(
            "PROBING",
            candidate_number,
        )

        try:
            process = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--worker",
                    str(
                        candidate_number
                    ),
                ],
                text=True,
                capture_output=True,
                timeout=TIMEOUT_SECONDS,
            )

        except subprocess.TimeoutExpired:
            result = {
                "candidate": candidate_number,
                "success": False,
                "reason": (
                    f"TIMEOUT > "
                    f"{TIMEOUT_SECONDS}s"
                ),
            }

            results.append(
                result
            )

            print(
                json.dumps(
                    result,
                    indent=2,
                )
            )

            continue

        output = (
            process.stdout
            .strip()
        )

        if not output:
            result = {
                "candidate": candidate_number,
                "success": False,
                "reason": (
                    process.stderr.strip()
                    or "No worker output"
                ),
            }

        else:
            try:
                result = json.loads(
                    output.splitlines()[-1]
                )

            except Exception:
                result = {
                    "candidate": candidate_number,
                    "success": False,
                    "reason": output,
                }

        results.append(
            result
        )

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

    result_file = (
        OUTPUT_DIR
        / "report.json"
    )

    result_file.write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )

    successful = [
        item
        for item in results
        if item.get(
            "success"
        )
    ]

    print(
        "\n=============================="
    )

    print(
        "TOTAL:",
        len(results),
    )

    print(
        "NATIVE 1 MM FEASIBLE:",
        len(successful),
    )

    print(
        "=============================="
    )

    for item in successful:
        print(
            "CANDIDATE",
            item["candidate"],
            "contour_edges=",
            item["contour_edge_count"],
            "center=",
            item["center_mm"],
            "volume_ratio=",
            item["volume_ratio"],
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--worker",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.worker is not None:
        worker(
            args.worker
        )

    else:
        parent()


if __name__ == "__main__":
    main()