import json
import re
import shutil
import subprocess
from pathlib import Path

import cadquery as cq
import pandas as pd


PARQUET = Path("data/edit_192_external/parquets/val_edit_text.parquet")
DATA_ROOT = Path("data/edit_192_external")

OUTPUT_DIR = Path("my_outputs/case3_remove_fillet")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_FILE = Path("my_outputs/fillet_candidates/case_3.json")

IMAGE_ISO = Path("my_outputs/fillet_renders/case_3_FF249_iso.png")
IMAGE_TOP = Path("my_outputs/fillet_renders/case_3_FF249_top.png")

FUNCTION_FILE = OUTPUT_DIR / "my_cad_function.py"
OUTPUT_STEP = OUTPUT_DIR / "tmp.step"

MAX_ATTEMPTS = 2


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


def clean_code(text):
    text = text.strip()

    match = re.search(
        r"```(?:python)?\s*(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE,
    )

    return match.group(1).strip() if match else text


def run_codex(prompt, attempt):
    exe = shutil.which("codex.cmd")

    if exe is None:
        raise FileNotFoundError("Could not find codex.cmd")

    response_file = OUTPUT_DIR / f"codex_attempt_{attempt}.txt"

    images = (
        str(IMAGE_ISO.resolve())
        + ","
        + str(IMAGE_TOP.resolve())
    )

    result = subprocess.run(
        [
            exe,
            "exec",
            "--ephemeral",
            "-i",
            images,
            "-o",
            str(response_file),
            "-",
        ],
        input=prompt,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError("Codex execution failed.")

    return clean_code(
        response_file.read_text(
            encoding="utf-8"
        )
    )


def execute_code(code, attempt, step_path):
    if OUTPUT_STEP.exists():
        OUTPUT_STEP.unlink()

    FUNCTION_FILE.write_text(
        code,
        encoding="utf-8",
    )

    (
        OUTPUT_DIR
        / f"my_cad_function_attempt_{attempt}.py"
    ).write_text(
        code,
        encoding="utf-8",
    )

    try:
        result = subprocess.run(
            [
                "uv",
                "run",
                "python",
                "src/harnesses/cadquery_script.py",
                "--output_dir",
                str(OUTPUT_DIR),
                "--input_file",
                str(step_path),
                "--function_file",
                str(FUNCTION_FILE),
            ],
            text=True,
            capture_output=True,
            timeout=120,
        )

    except subprocess.TimeoutExpired:
        return False, "CAD execution exceeded 120 seconds."

    log = result.stdout + "\n" + result.stderr

    print(log)

    if not OUTPUT_STEP.exists():
        return False, "No tmp.step generated.\n\n" + log

    try:
        pred = cq.importers.importStep(
            str(OUTPUT_STEP)
        ).val()

        if not pred.isValid():
            return False, "Generated STEP is invalid.\n\n" + log

    except Exception as e:
        return False, (
            f"STEP validation failed: "
            f"{type(e).__name__}: {e}\n\n{log}"
        )

    return True, log


df = pd.read_parquet(PARQUET)
row = df.iloc[3]

instruction = str(row["request_text"])
step_path = find_step_path(
    row["brep_start_path"]
)

candidate_data = json.loads(
    CANDIDATE_FILE.read_text(
        encoding="utf-8"
    )
)

ff249 = None

for feature in candidate_data["features"]:
    if feature["feature_id"] == "FF249":
        ff249 = feature
        break

if ff249 is None:
    raise RuntimeError("FF249 not found.")

if not IMAGE_ISO.exists():
    raise FileNotFoundError(IMAGE_ISO)

if not IMAGE_TOP.exists():
    raise FileNotFoundError(IMAGE_TOP)

print("\nCASE 3")
print(instruction)

print("\nSELECTED FEATURE")
print(
    json.dumps(
        ff249,
        indent=2,
    )
)

previous_code = None
previous_error = None

for attempt in range(1, MAX_ATTEMPTS + 1):

    retry = ""

    if previous_code is not None:
        retry = f"""
PREVIOUS CODE:

{previous_code}

ACTUAL FAILURE:

{previous_error}

Generate a corrected implementation.
"""

    prompt = f"""
Perform ONLY STEP 1 of this CAD edit.

FULL USER INSTRUCTION:

{instruction}

STEP 1:

Remove the fillet at the front center.

INPUT STEP:

{step_path}

The target has already been visually and geometrically selected as FF249.

FF249 GEOMETRY:

{json.dumps(ff249, indent=2)}

Two attached images show FF249 highlighted in red:
1. isometric view
2. top view

Use the images and geometry only to understand the selected target.

Do not select a different fillet.

Remove FF249 while preserving all non-target geometry.

IMPORTANT:

Do NOT use BRepAlgoAPI_Defeaturing or BOPAlgo_RemoveFeatures.
Those methods are too slow on this STEP model.

Find another local CadQuery/OCP geometric method.

Do NOT add the 1 mm chamfer yet.

This run performs only removal of the selected fillet.

{retry}

Return only Python source code.

Define exactly:

def my_cad_function(args):

Load the STEP using:

args["input_file"]

Return a CadQuery Workplane, Shape, or Assembly.

Do not export files.
Do not modify repository files.
Do not include Markdown fences or explanations.
"""

    print(
        f"\nATTEMPT {attempt}/{MAX_ATTEMPTS}"
    )

    code = run_codex(
        prompt,
        attempt,
    )

    print("\nGENERATED CODE")
    print(code)

    success, result = execute_code(
        code,
        attempt,
        step_path,
    )

    if success:
        print("\nREMOVE FILLET SUCCESS")
        print("TARGET: FF249")
        print("OUTPUT:", OUTPUT_STEP)
        break

    print("\nATTEMPT FAILED")
    print(result)

    previous_code = code
    previous_error = result

else:
    raise RuntimeError(
        "Both remove-fillet attempts failed."
    )