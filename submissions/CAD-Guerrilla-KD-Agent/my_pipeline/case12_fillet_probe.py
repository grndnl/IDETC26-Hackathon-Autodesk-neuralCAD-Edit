import json
from pathlib import Path

import cadquery as cq
import pandas as pd


PARQUET = Path("data/edit_192_external/parquets/val_edit_text.parquet")
DATA_ROOT = Path("data/edit_192_external")
OUTPUT_DIR = Path("my_outputs/case12_fillet_probe")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CASE = 12
FILLET_SIZE = 2.0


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


def probe_edge(shape, edge):
    try:
        result = (
            cq.Workplane("XY")
            .newObject([shape])
            .newObject([edge])
            .fillet(FILLET_SIZE)
            .val()
        )

        if result is None:
            return False, None

        if result.isNull():
            return False, None

        if not result.isValid():
            return False, None

        changed = (
            abs(result.Volume() - shape.Volume()) > 1.0e-8
            or abs(result.Area() - shape.Area()) > 1.0e-8
            or len(result.Faces()) != len(shape.Faces())
            or len(result.Edges()) != len(shape.Edges())
        )

        if not changed:
            return False, None

        return True, result

    except Exception:
        return False, None


df = pd.read_parquet(PARQUET)
row = df.iloc[CASE]

instruction = str(row["request_text"])
step_path = find_step_path(row["brep_start_path"])

shape = cq.importers.importStep(str(step_path)).val()
edges = shape.Edges()

print("\nCASE 12")
print(instruction)

print("\nSTEP")
print(step_path)

print("\nTOTAL EDGES:", len(edges))
print("PROBING 2 MM FILLET...\n")

results = []

for index, edge in enumerate(edges):
    success, result = probe_edge(shape, edge)

    if not success:
        continue

    center = edge.Center()
    bbox = edge.BoundingBox()

    info = {
        "edge_index": index,
        "geom_type": edge.geomType(),
        "length_mm": round(edge.Length(), 4),
        "center_mm": [
            round(center.x, 4),
            round(center.y, 4),
            round(center.z, 4),
        ],
        "bbox_mm": {
            "x": [
                round(bbox.xmin, 4),
                round(bbox.xmax, 4),
            ],
            "y": [
                round(bbox.ymin, 4),
                round(bbox.ymax, 4),
            ],
            "z": [
                round(bbox.zmin, 4),
                round(bbox.zmax, 4),
            ],
        },
    }

    try:
        if edge.geomType() == "CIRCLE":
            info["radius_mm"] = round(
                edge.radius(),
                4,
            )
    except Exception:
        pass

    results.append(info)

    output_step = (
        OUTPUT_DIR
        / f"edge_{index}.step"
    )

    cq.exporters.export(
        result,
        str(output_step),
    )

    print(
        "FEASIBLE",
        index,
        edge.geomType(),
        "center=",
        info["center_mm"],
        "length=",
        info["length_mm"],
    )


report = {
    "case": CASE,
    "instruction": instruction,
    "step_path": str(step_path),
    "fillet_size_mm": FILLET_SIZE,
    "total_edge_count": len(edges),
    "feasible_edge_count": len(results),
    "feasible_edges": results,
}

report_file = (
    OUTPUT_DIR
    / "report.json"
)

report_file.write_text(
    json.dumps(
        report,
        indent=2,
    ),
    encoding="utf-8",
)

print("\n==============================")
print("TOTAL EDGES:", len(edges))
print("2 MM FILLET FEASIBLE:", len(results))
print("==============================")
print("SAVED:", report_file)