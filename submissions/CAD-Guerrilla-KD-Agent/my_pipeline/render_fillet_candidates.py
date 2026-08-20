import argparse
import json
from pathlib import Path

import cadquery as cq
import pandas as pd

from cadquery.vis import show, style


PARQUET = Path("data/edit_192_external/parquets/val_edit_text.parquet")
DATA_ROOT = Path("data/edit_192_external")
CANDIDATE_DIR = Path("my_outputs/fillet_candidates")
OUTPUT_DIR = Path("my_outputs/fillet_renders")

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


def render_candidate(shape, feature, case_index):
    all_faces = shape.Faces()

    selected_indices = set(
        feature["face_indices"]
    )

    selected_faces = [
        face
        for index, face in enumerate(all_faces)
        if index in selected_indices
    ]

    background_faces = [
        face
        for index, face in enumerate(all_faces)
        if index not in selected_indices
    ]

    selected_shape = cq.Compound.makeCompound(
        selected_faces
    )

    background_shape = cq.Compound.makeCompound(
        background_faces
    )

    views = [
        ("iso", -35, -35, 0),
        ("view1", 0, -15, 0),
        ("view2", 0, -15, 90),
        ("view3", 0, -15, 180),
        ("view4", 0, -15, 270),
        ("top", 0, -90, 0),
    ]

    paths = []

    for name, roll, elevation, azimuth in views:
        path = (
            OUTPUT_DIR
            / f"case_{case_index}_{feature['feature_id']}_{name}.png"
        )

        show(
            style(
                background_shape,
                color="lightgray",
                alpha=0.30,
                edges=True,
                linewidth=1,
            ),
            style(
                selected_shape,
                color="red",
                alpha=1.0,
                edges=True,
                linewidth=4,
            ),
            screenshot=str(path),
            interact=False,
            zoom=0.85,
            roll=roll,
            elevation=elevation,
            azimuth=azimuth,
            orthographic=True,
            width=1000,
            height=1000,
            trihedron=True,
            gradient=False,
        )

        paths.append(path)

    return paths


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

    df = pd.read_parquet(PARQUET)

    row = df.iloc[args.case]

    instruction = str(
        row["request_text"]
    )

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

    print("\nINSTRUCTION")
    print(instruction)

    for feature_id in args.features:
        if feature_id not in lookup:
            print(feature_id, "NOT FOUND")
            continue

        print("\nRENDERING", feature_id)

        paths = render_candidate(
            shape,
            lookup[feature_id],
            args.case,
        )

        for path in paths:
            print(path)


if __name__ == "__main__":
    main()