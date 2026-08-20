import os
import pandas as pd

from geometry_analyzer import analyze_step, list_circular_edges
from hole_editor import find_hole_edges, chamfer_hole_edges, test_chamfer_candidates


PARQUET = "data/edit_192_external/parquets/val_edit_text.parquet"
DATA_ROOT = "data/edit_192_external"


df = pd.read_parquet(PARQUET)

print("Number of cases:", len(df))

row = df.iloc[0]

print("\n===== CASE 0 =====")
print("Request ID:", row["request"])
print("Instruction:", row["request_text"])


step_entry = row["brep_start_path"]

step_rel_path = None

for item in step_entry:
    for path in item:
        if str(path).lower().endswith((".step", ".stp")):
            step_rel_path = str(path)
            break

    if step_rel_path is not None:
        break

if step_rel_path is None:
    raise FileNotFoundError("No STEP file found in brep_start_path")


step_path = os.path.join(DATA_ROOT, step_rel_path)

print("\nSTEP path:")
print(step_path)

model = analyze_step(step_path)
circular_edges = list_circular_edges(model)
hole_edges = find_hole_edges(model)

hole_edges = find_hole_edges(model)

valid_edges = test_chamfer_candidates(
    model,
    hole_edges,
    amount=0.2
)

print(
    "\nHole candidates:",
    len(hole_edges),
    "Chamferable:",
    len(valid_edges)
)

final_edges = [edge for index, edge in valid_edges]

output_path = "my_outputs/case_0/edited.step"

edited = chamfer_hole_edges(
    model,
    final_edges,
    amount=0.2,
    output_path=output_path
)