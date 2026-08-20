import json
import re
import shutil
import subprocess
from pathlib import Path

import cadquery as cq
import pandas as pd

from candidate_probe import probe_chamfer_candidates
from geometry_context import build_geometry_context


DATA_ROOT = Path("data/edit_192_external")
PARQUET = DATA_ROOT / "parquets" / "val_edit_text.parquet"
OUTPUT_DIR = Path("my_outputs/codex_case0")

MAX_ATTEMPTS = 3
NO_OP_VOLUME_RATIO = 0.0005
NO_OP_AREA_RATIO = 0.0005

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FUNCTION_FILE = OUTPUT_DIR / "my_cad_function.py"
OUTPUT_STEP = OUTPUT_DIR / "tmp.step"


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


def get_codex():
    exe = shutil.which("codex.cmd")

    if exe is None:
        raise FileNotFoundError("Could not find codex.cmd")

    return exe


def run_codex(prompt, output_file):
    result = subprocess.run(
        [
            get_codex(),
            "exec",
            "--ephemeral",
            "-o",
            str(output_file),
            "-",
        ],
        input=prompt,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError("Codex execution failed.")

    return output_file.read_text(
        encoding="utf-8"
    ).strip()


def extract_edit_size(instruction):
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*mm",
        instruction,
        re.IGNORECASE,
    )

    if not match:
        raise ValueError(
            "Could not extract edit size from instruction."
        )

    return float(match.group(1))


def select_group(
    instruction,
    geometry_context,
    feasible_groups,
):
    geometry_text = json.dumps(
        geometry_context,
        indent=2,
    )

    feasible_text = json.dumps(
        feasible_groups,
        indent=2,
    )

    prompt = f"""
Select the single geometric candidate group most likely targeted by this CAD edit.

USER INSTRUCTION:

{instruction}

PART GEOMETRY CONTEXT:

{geometry_text}

OPERATION-FEASIBLE CANDIDATE GROUPS:

{feasible_text}

Every listed candidate has already been tested with the requested CAD operation and found geometrically feasible.

Choose only from the listed feasible groups.

Prefer the candidate that best satisfies the instruction while preserving all non-target geometry.

When multiple candidates are plausible, prefer the most local and minimal modification consistent with the instruction rather than modifying unnecessary repeated features.

Return exactly one group ID such as:

G7

Return nothing else.
"""

    response = run_codex(
        prompt,
        OUTPUT_DIR / "target_group_selection.txt",
    )

    match = re.search(
        r"\bG\d+\b",
        response,
    )

    if match is None:
        raise RuntimeError(
            f"Invalid target selection: {response}"
        )

    group_id = match.group(0)

    for group in feasible_groups:
        if group["group_id"] == group_id:
            return group

    raise RuntimeError(
        f"Codex selected unavailable group: {group_id}"
    )


def check_output(input_path):
    if not OUTPUT_STEP.exists():
        return False, "No tmp.step was generated."

    try:
        start = cq.importers.importStep(
            str(input_path)
        ).val()

        pred = cq.importers.importStep(
            str(OUTPUT_STEP)
        ).val()

        if not pred.isValid():
            return False, "Generated STEP is invalid."

    except Exception as e:
        return (
            False,
            f"STEP validation failed: "
            f"{type(e).__name__}: {e}",
        )

    start_volume = abs(start.Volume())
    pred_volume = abs(pred.Volume())

    start_area = abs(start.Area())
    pred_area = abs(pred.Area())

    volume_ratio = (
        abs(pred_volume - start_volume)
        / start_volume
        if start_volume
        else 0.0
    )

    area_ratio = (
        abs(pred_area - start_area)
        / start_area
        if start_area
        else 0.0
    )

    face_change = (
        len(pred.Faces())
        - len(start.Faces())
    )

    edge_change = (
        len(pred.Edges())
        - len(start.Edges())
    )

    report = (
        f"volume_ratio={volume_ratio}\n"
        f"area_ratio={area_ratio}\n"
        f"face_change={face_change}\n"
        f"edge_change={edge_change}"
    )

    no_op = (
        volume_ratio < NO_OP_VOLUME_RATIO
        and area_ratio < NO_OP_AREA_RATIO
        and face_change == 0
        and edge_change == 0
    )

    if no_op:
        return (
            False,
            "NO-OP DETECTED\n" + report,
        )

    return True, report


def execute_code(
    code,
    attempt,
    step_path,
):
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
    )

    log = (
        result.stdout
        + "\n"
        + result.stderr
    )

    print(log)

    success, validation = check_output(
        step_path
    )

    if not success:
        return (
            False,
            validation + "\n\n" + log,
        )

    print("\nCHANGE CHECK")
    print(validation)

    return True, validation


def make_prompt(
    instruction,
    step_path,
    geometry_context,
    selected_group,
    edit_size,
    previous_code=None,
    previous_error=None,
):
    retry = ""

    if previous_code is not None:
        retry = f"""
PREVIOUS CODE:

{previous_code}

ACTUAL EXECUTION OR VALIDATION FAILURE:

{previous_error}

Correct the implementation based on this actual failure.

Do not hide failed CAD operations with broad exception handling.
"""

    return f"""
Edit the existing STEP model according to the user instruction.

USER INSTRUCTION:

{instruction}

INPUT STEP:

{step_path}

GEOMETRY CONTEXT:

{json.dumps(geometry_context, indent=2)}

SELECTED TARGET GROUP:

{json.dumps(selected_group, indent=2)}

REQUESTED EDIT SIZE:

{edit_size} mm

The target group has already passed a real geometric feasibility probe using the requested operation.

Restrict the edit to the selected target group.

Use the selected radius and feasible center coordinates to identify the intended circular edges.

Do not modify cylindrical groups outside the selected group.

Preserve all non-target geometry.

{retry}

Return only valid Python source code.

Define exactly:

def my_cad_function(args):

Load the existing STEP from:

args["input_file"]

Return a CadQuery Workplane, Shape, or Assembly.

Do not export files.

Do not modify repository files.

Do not include Markdown fences or explanation.
"""


df = pd.read_parquet(PARQUET)
row = df.iloc[0]

instruction = str(
    row["request_text"]
)

step_path = find_step_path(
    row["brep_start_path"]
)

edit_size = extract_edit_size(
    instruction
)

geometry_context = build_geometry_context(
    str(step_path)
)

print("\nINSTRUCTION")
print(instruction)

print("\nEDIT SIZE")
print(edit_size)

print("\nRUNNING FEASIBILITY PROBE")

probe_results = probe_chamfer_candidates(
    str(step_path),
    edit_size,
)

feasible_groups = [
    group
    for group in probe_results
    if group["feasible_edge_count"] > 0
]

print("\nFEASIBLE GROUPS")
print(
    json.dumps(
        feasible_groups,
        indent=2,
    )
)

if not feasible_groups:
    raise RuntimeError(
        "No operation-feasible candidate groups found."
    )

selected_group = select_group(
    instruction,
    geometry_context,
    feasible_groups,
)

print("\nSELECTED TARGET GROUP")
print(
    json.dumps(
        selected_group,
        indent=2,
    )
)

previous_code = None
previous_error = None

for attempt in range(
    1,
    MAX_ATTEMPTS + 1,
):
    print(
        f"\nATTEMPT "
        f"{attempt}/{MAX_ATTEMPTS}"
    )

    prompt = make_prompt(
        instruction,
        step_path,
        geometry_context,
        selected_group,
        edit_size,
        previous_code,
        previous_error,
    )

    response_file = (
        OUTPUT_DIR
        / f"codex_response_attempt_{attempt}.txt"
    )

    code = clean_code(
        run_codex(
            prompt,
            response_file,
        )
    )

    print("\nGENERATED CODE")
    print(code)

    success, result = execute_code(
        code,
        attempt,
        step_path,
    )

    if success:
        print("\nSUCCESS")
        print(f"ATTEMPT: {attempt}")
        print(
            "TARGET:",
            selected_group,
        )
        print(
            "OUTPUT:",
            OUTPUT_STEP,
        )
        break

    print("\nATTEMPT FAILED")
    print(result)

    previous_code = code
    previous_error = result

else:
    raise RuntimeError(
        f"All {MAX_ATTEMPTS} attempts failed."
    )