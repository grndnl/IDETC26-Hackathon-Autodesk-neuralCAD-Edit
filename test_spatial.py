import sys, os
sys.path.insert(0, '.')
os.environ.setdefault("ANTHROPIC_API_KEY", "dummy")
from src.vlms.anthropic_improved import VLM

vlm = VLM({"model": "claude-sonnet-4-5", "system_prompt": ""}, cache=False)

root = "data/edit_192_external/breps"
INPUT = f"{root}/ZK22J6VYRKQ2RTFD_1758875194.249227.step"
YOUR_FAILED = f"{root}/claude-improved_cadquery-script_1787101348.7627778.step"
GPT_GOOD = f"{root}/gpt-5.2_cadquery-script_1771001601.962851.step"

print("=== Your FAILED chamfer (expect ~0 changed voxels) ===")
r = vlm.check_spatial_diff(INPUT, YOUR_FAILED)
print(f"changed={r['changed']}, n_voxels={r['n_changed_voxels']}")
print(r['message'][:220])

print("\n=== GPT's REAL chamfer (expect many changed voxels) ===")
r = vlm.check_spatial_diff(INPUT, GPT_GOOD)
print(f"changed={r['changed']}, n_voxels={r['n_changed_voxels']}")
print(r['message'][:220])