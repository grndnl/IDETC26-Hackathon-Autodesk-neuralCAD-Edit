import sys
sys.path.insert(0, '.')
import pandas as pd
import os
from src.vlms.anthropic_improved import VLM

# Minimal config just to instantiate the class
config = {"model": "claude-sonnet-4-5", "system_prompt": ""}

# Set a dummy API key so __init__ doesn't fail (we're not calling the API)
os.environ.setdefault("ANTHROPIC_API_KEY", "dummy-key-for-testing")

vlm = VLM(config, cache=False)

df = pd.read_parquet('data/edit_192_external/parquets/val_edit_text.parquet')

def get_step_path(row):
    brep = row['brep_start_path']
    for arr in brep:
        path = arr[0]
        if path.endswith('.step') or path.endswith('.stp'):
            return os.path.join('data/edit_192_external', path)
    return None

output_lines = []

# Test on first 5 examples
for idx in range(5):
    row = df.iloc[idx]
    step_file = get_step_path(row)
    output_lines.append("=" * 70)
    output_lines.append(f"EXAMPLE {idx}")
    output_lines.append(f"Instruction: {row['request_text']}")
    output_lines.append(
        f"Step file exists: {os.path.exists(step_file) if step_file else False}"
    )
    output_lines.append("-" * 70)
    metadata = vlm.extract_geometry_metadata(step_file)
    output_lines.append(metadata)
    output_lines.append("")

# Write everything to a file
output_text = "\n".join(output_lines)
with open("metadata_test_output.txt", "w", encoding="utf-8") as f:
    f.write(output_text)

print(f"Done. Wrote {len(output_lines)} lines to metadata_test_output.txt")
print("Open it in VS Code to review.")