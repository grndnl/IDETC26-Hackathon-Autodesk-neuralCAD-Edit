import argparse
import json
from pathlib import Path

import cadquery as cq
import pandas as pd

from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing


PARQUET = Path("data/edit_192_external/parquets/val_edit_text.parquet")
DATA_ROOT = Path("data/edit_192_external")
CANDIDATE_DIR = Path("my_outputs/fillet_candidates")
OUTPUT_DIR = Path("my_outputs/fillet_probe")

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


def probe_feature(shape, feature):
    faces = shape.Faces()

    selected_faces = [
        faces[index]
        for index in feature["face_indices"]
    ]

    remover = BRepAlgoAPI_Defeaturing()

    remover.SetShape(
        shape.wrapped
    )

    for face in selected_faces:
        remover.AddFaceToRemove(
            face.wrapped
        )

    try:
        remover.Build()
    except Exception as e:
        return False, None, (
            f"{type(e).__name__}: {e}"
        )

    if not remover.IsDone():
        return False, None, (
            "BRepAlgoAPI_Defeaturing did not complete."
        )

    try:
        result = cq.Shape.cast(
            remover.Shape()
        )
    except Exception as e:
        return False, None, (
            f"Could not convert result: "
            f"{type(e).__name__}: {e}"
        )

    if not result.isValid():
        return False, None, (
            "Resulting shape is invalid."
        )

    start_volume = abs(
        shape.Volume()
    )

    result_volume = abs(
        result.Volume()
    )

    start_area = abs(
        shape.Area()
    )

    result_area = abs(
        result.Area()
    )

    report = {
        "feature_id": feature["feature_id"],
        "success": True,
        "removed_face_count": len(
            selected_faces
        ),
        "volume_ratio": (
            abs(
                result_volume
                - start_volume
            )
            / start_volume
            if start_volume
            else 0.0
        ),
        "area_ratio": (
            abs(
                result_area
                - start_area
            )
            / start_area
            if start_area
            else 0.0
        ),
        "face_change": (
            len(result.Faces())
            - len(shape.Faces())
        ),
        "edge_change": (
            len(result.Edges())
            - len(shape.Edges())
        ),
    }

    return True, result, report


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
        feature["feature_id"]: feature
        for feature in data["features"]
    }

    reports = []

    for feature_id in args.features:
        print(
            f"\nPROBING {feature_id}"
        )

        if feature_id not in lookup:
            print("FEATURE NOT FOUND")
            continue

        feature = lookup[
            feature_id
        ]

        success, result, report = (
            probe_feature(
                shape,
                feature,
            )
        )

        if not success:
            report = {
                "feature_id": feature_id,
                "success": False,
                "error": report,
            }

            print(
                json.dumps(
                    report,
                    indent=2,
                )
            )

            reports.append(
                report
            )

            continue

        output_step = (
            OUTPUT_DIR
            / (
                f"case_{args.case}_"
                f"{feature_id}.step"
            )
        )

        cq.exporters.export(
            result,
            str(output_step),
        )

        report["output_step"] = str(
            output_step
        )

        reports.append(
            report
        )

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

    report_file = (
        OUTPUT_DIR
        / f"case_{args.case}_report.json"
    )

    report_file.write_text(
        json.dumps(
            reports,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()