import sys
sys.path.insert(0, '.')
import os
import cadquery as cq
import pandas as pd
from src.vlms.anthropic_improved import VLM

os.environ.setdefault("ANTHROPIC_API_KEY", "dummy-key-for-testing")
vlm = VLM({"model": "claude-sonnet-4-5", "system_prompt": ""}, cache=False)

df = pd.read_parquet('data/edit_192_external/parquets/val_edit_text.parquet')

def get_step(row):
    for arr in row['brep_start_path']:
        if arr[0].endswith('.step'):
            return os.path.join('data/edit_192_external', arr[0])
    return None

os.makedirs("diff_test_tmp", exist_ok=True)
out_lines = []

for idx in range(5):
    row = df.iloc[idx]
    step_in = get_step(row)
    out_lines.append("=" * 60)
    out_lines.append(f"EXAMPLE {idx}: {row['request_text'][:60]}")

    # TEST 1: input vs itself -> must say "no change"
    res_same = vlm.check_geometry_diff(step_in, step_in)
    out_lines.append(f"[self-compare] changed={res_same['changed']} "
                     f"(expected False)  valid={res_same['valid_output']}")
    out_lines.append(f"    msg: {res_same['message'][:90]}")

    # TEST 2: make a synthetic edit (drill a hole through the top), compare
    try:
        shape = cq.importers.importStep(step_in)
        solid = shape.val()
        bb = solid.BoundingBox()
        # tiny hole relative to model size, drilled down the Z axis
        r = max((bb.xmax - bb.xmin), (bb.ymax - bb.ymin)) * 0.02
        edited = (
            cq.Workplane("XY")
            .add(solid)
            .faces(">Z").workplane()
            .hole(r * 2)
        )
        edited_path = f"diff_test_tmp/edit_{idx}.step"
        cq.exporters.export(edited, edited_path)
        res_edit = vlm.check_geometry_diff(step_in, edited_path)
        out_lines.append(f"[synthetic-edit] changed={res_edit['changed']} "
                         f"(expected True)")
        out_lines.append(f"    msg: {res_edit['message'][:110]}")
    except Exception as e:
        out_lines.append(f"[synthetic-edit] could not build test edit: {e}")

    out_lines.append("")

text = "\n".join(out_lines)
with open("diff_test_output.txt", "w", encoding="utf-8") as f:
    f.write(text)
print(text)
print("\nWrote diff_test_output.txt")