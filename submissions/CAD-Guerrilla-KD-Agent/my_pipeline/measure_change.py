import cadquery as cq
from pathlib import Path


START = Path(
    r"data/edit_192_external/breps/ZK22J6VYRKQ2RTFD_1758875194.249227.step"
)

PRED_CODEX = Path(
    r"my_outputs/codex_case0/tmp.step"
)

PRED_GOOD = Path(
    r"my_outputs/case_0/edited.step"
)


def load_shape(path):
    return cq.importers.importStep(str(path)).val()


def get_metrics(shape):
    bb = shape.BoundingBox()
    center = shape.Center()

    return {
        "volume": shape.Volume(),
        "area": shape.Area(),
        "faces": len(shape.Faces()),
        "edges": len(shape.Edges()),
        "solids": len(shape.Solids()),
        "xmin": bb.xmin,
        "xmax": bb.xmax,
        "ymin": bb.ymin,
        "ymax": bb.ymax,
        "zmin": bb.zmin,
        "zmax": bb.zmax,
        "center_x": center.x,
        "center_y": center.y,
        "center_z": center.z,
    }


def compare(start_metrics, pred_metrics):
    volume_diff = abs(
        pred_metrics["volume"] - start_metrics["volume"]
    )

    area_diff = abs(
        pred_metrics["area"] - start_metrics["area"]
    )

    volume_ratio = (
        volume_diff / abs(start_metrics["volume"])
        if start_metrics["volume"] != 0
        else 0.0
    )

    area_ratio = (
        area_diff / abs(start_metrics["area"])
        if start_metrics["area"] != 0
        else 0.0
    )

    bbox_diff = max(
        abs(pred_metrics[k] - start_metrics[k])
        for k in [
            "xmin",
            "xmax",
            "ymin",
            "ymax",
            "zmin",
            "zmax",
        ]
    )

    center_diff = (
        (
            pred_metrics["center_x"]
            - start_metrics["center_x"]
        ) ** 2
        + (
            pred_metrics["center_y"]
            - start_metrics["center_y"]
        ) ** 2
        + (
            pred_metrics["center_z"]
            - start_metrics["center_z"]
        ) ** 2
    ) ** 0.5

    return {
        "volume_diff": volume_diff,
        "volume_ratio": volume_ratio,
        "area_diff": area_diff,
        "area_ratio": area_ratio,
        "face_change": (
            pred_metrics["faces"]
            - start_metrics["faces"]
        ),
        "edge_change": (
            pred_metrics["edges"]
            - start_metrics["edges"]
        ),
        "solid_change": (
            pred_metrics["solids"]
            - start_metrics["solids"]
        ),
        "bbox_max_diff": bbox_diff,
        "center_diff": center_diff,
    }


start_shape = load_shape(START)
codex_shape = load_shape(PRED_CODEX)
good_shape = load_shape(PRED_GOOD)

start_metrics = get_metrics(start_shape)
codex_metrics = get_metrics(codex_shape)
good_metrics = get_metrics(good_shape)

codex_change = compare(
    start_metrics,
    codex_metrics,
)

good_change = compare(
    start_metrics,
    good_metrics,
)

print("\n===== CODEX RESULT =====")

for key, value in codex_change.items():
    print(f"{key:16s}: {value}")

print("\n===== GOOD CHAMFER =====")

for key, value in good_change.items():
    print(f"{key:16s}: {value}")