import json
from pathlib import Path

import cadquery as cq


INPUT_STEP = Path(
    "data/edit_192_external/breps/"
    "4S7JQK6ZQMAD25GL_1758863189.5437753.step"
)

DIAGNOSTICS = Path(
    "my_outputs/codex_fallback/case_12/diagnostics.json"
)

OUTPUT_DIR = Path(
    "my_outputs/case12_replay"
)

OUTPUT_STEP = (
    OUTPUT_DIR
    / "edited.step"
)

RADIUS = 2.0


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ----------------------------------------------------------
# Load Codex's automatically generated diagnostics
# ----------------------------------------------------------

data = json.loads(
    DIAGNOSTICS.read_text(
        encoding="utf-8"
    )
)

selected_indices = data[
    "selected_edges"
]


print(
    "CODEX SELECTED INDICES:",
    selected_indices
)


# ----------------------------------------------------------
# Load ORIGINAL STEP
# ----------------------------------------------------------

wp = cq.importers.importStep(
    str(INPUT_STEP)
)

shape = wp.val()

all_edges = shape.Edges()


print(
    "TOTAL INPUT EDGES:",
    len(all_edges)
)


# ----------------------------------------------------------
# Recover exactly the same INPUT edges
# ----------------------------------------------------------

selected_edges = []

for idx in selected_indices:

    if not (
        0 <= idx < len(all_edges)
    ):
        raise RuntimeError(
            f"Invalid edge index: {idx}"
        )

    edge = all_edges[idx]

    selected_edges.append(
        edge
    )

    c = edge.Center()

    print(
        f"EDGE {idx}",
        f"type={edge.geomType()}",
        f"length={edge.Length():.6f}",
        "center=",
        [
            round(c.x, 6),
            round(c.y, 6),
            round(c.z, 6),
        ],
    )


# ----------------------------------------------------------
# Apply ONE deterministic 2 mm multi-edge fillet
# directly to the ORIGINAL imported solid
# ----------------------------------------------------------

print(
    "\nAPPLYING DETERMINISTIC FILLET..."
)

result = (
    cq.Workplane("XY")
    .newObject(
        [shape]
    )
    .newObject(
        selected_edges
    )
    .fillet(
        RADIUS
    )
    .val()
)


# ----------------------------------------------------------
# Validate
# ----------------------------------------------------------

if not result.isValid():
    raise RuntimeError(
        "Replay result is invalid."
    )


# ----------------------------------------------------------
# Export
# ----------------------------------------------------------

cq.exporters.export(
    result,
    str(OUTPUT_STEP),
)


print(
    "\n=================================="
)

print(
    "REPLAY SUCCESS"
)

print(
    "=================================="
)

print(
    "SELECTED EDGES:",
    selected_indices
)

print(
    "OUTPUT:",
    OUTPUT_STEP
)