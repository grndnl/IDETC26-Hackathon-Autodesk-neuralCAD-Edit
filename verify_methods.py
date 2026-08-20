import sys, os, json
sys.path.insert(0, '.')
os.environ.setdefault("ANTHROPIC_API_KEY", "dummy")
from src.vlms.anthropic_improved import VLM

vlm = VLM({"model": "claude-sonnet-4-5", "system_prompt": ""}, cache=False)

root = "data/edit_192_external"
INPUT = f"{root}/breps/ZK22J6VYRKQ2RTFD_1758875194.249227.step"
GT    = f"{root}/breps/ZK22J6VYRKQ2RTFD_1758872753.6348438.step"
GPT   = f"{root}/breps/gpt-5.2_cadquery-script_1771001601.962851.step"
YOURS = f"{root}/breps/claude-improved_cadquery-script_1787101348.7627778.step"

out = []

# ===== METHOD 1: extract_geometry_metadata =====
out.append("="*70)
out.append("METHOD 1: extract_geometry_metadata")
out.append("="*70)
meta = vlm.extract_geometry_metadata(INPUT)
out.append(meta)
# Prove it found the holes and adjacency
try:
    j = json.loads(meta.split("=== GEOMETRY METADATA (Structured JSON) ===")[1].split("=== END")[0])
    out.append(f"\n>>> VERIFY: {len(j['faces'])} faces reported, "
               f"{len(j['adjacency'])} adjacency links found")
    cyls = [f for f in j['faces'] if f['type']=='Cylinder']
    out.append(f">>> VERIFY: {len(cyls)} cylinder faces (holes) surfaced to the model")
except Exception as e:
    out.append(f">>> metadata JSON parse note: {e}")

# ===== METHOD 2: check_geometry_diff =====
out.append("\n"+"="*70)
out.append("METHOD 2: check_geometry_diff")
out.append("="*70)

out.append("\n--- (a) INPUT vs GPT output (a REAL chamfer) ---")
d = vlm.check_geometry_diff(INPUT, GPT)
out.append(f"changed={d['changed']}, faces {d['face_count_before']}->{d['face_count_after']}, "
           f"vol {d['volume_before']}->{d['volume_after']}")
out.append(f"message: {d['message']}")

out.append("\n--- (b) INPUT vs YOUR output (the FAILED no-op chamfer) ---")
d = vlm.check_geometry_diff(INPUT, YOURS)
out.append(f"changed={d['changed']}, faces {d['face_count_before']}->{d['face_count_after']}, "
           f"vol {d['volume_before']}->{d['volume_after']}")
out.append(f"message: {d['message']}")

out.append("\n--- (c) INPUT vs INPUT (pure no-op control) ---")
d = vlm.check_geometry_diff(INPUT, INPUT)
out.append(f"changed={d['changed']} (expected False)")

text = "\n".join(out)
open("verify_methods_output.txt","w",encoding="utf-8").write(text)
print(text[:4000])
print("\n\n[Full output written to verify_methods_output.txt]")