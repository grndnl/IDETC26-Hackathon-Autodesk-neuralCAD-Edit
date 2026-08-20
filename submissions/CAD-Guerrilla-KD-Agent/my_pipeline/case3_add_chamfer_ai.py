import re
import shutil
import subprocess
from pathlib import Path

import cadquery as cq


INPUT_STEP = Path(
    "my_outputs/case3_remove_fillet/tmp.step"
)

INPUT_IMAGE = Path(
    "my_outputs/case3_remove_fillet/tmp.png"
)

FF249_ISO = Path(
    "my_outputs/fillet_renders/case_3_FF249_iso.png"
)

FF249_TOP = Path(
    "my_outputs/fillet_renders/case_3_FF249_top.png"
)

OUTPUT_DIR = Path(
    "my_outputs/case3_final"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FUNCTION_FILE = (
    OUTPUT_DIR
    / "my_cad_function.py"
)

OUTPUT_STEP = (
    OUTPUT_DIR
    / "tmp.step"
)

MAX_ATTEMPTS = 3


def clean_code(text):
    text = text.strip()

    match = re.search(
        r"```(?:python)?\s*(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE,
    )

    return (
        match.group(1).strip()
        if match
        else text
    )


def run_codex(
    prompt,
    attempt,
):
    exe = shutil.which(
        "codex.cmd"
    )

    if exe is None:
        raise FileNotFoundError(
            "Could not find codex.cmd"
        )

    response_file = (
        OUTPUT_DIR
        / f"codex_attempt_{attempt}.txt"
    )

    image_paths = [
        INPUT_IMAGE.resolve(),
        FF249_ISO.resolve(),
        FF249_TOP.resolve(),
    ]

    command = [
        exe,
        "exec",
        "--ephemeral",
    ]

    for image in image_paths:
        command.extend(
            [
                "-i",
                str(image),
            ]
        )

    command.extend(
        [
            "-o",
            str(response_file),
            "-",
        ]
    )

    result = subprocess.run(
        command,
        input=prompt,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Codex execution failed."
        )

    return clean_code(
        response_file.read_text(
            encoding="utf-8"
        )
    )


def validate_output():
    if not OUTPUT_STEP.exists():
        return (
            False,
            "No tmp.step was generated.",
        )

    try:
        before = (
            cq.importers
            .importStep(
                str(INPUT_STEP)
            )
            .val()
        )

        after = (
            cq.importers
            .importStep(
                str(OUTPUT_STEP)
            )
            .val()
        )

        if not after.isValid():
            return (
                False,
                "Generated STEP is invalid.",
            )

    except Exception as e:
        return (
            False,
            f"STEP validation failed: "
            f"{type(e).__name__}: {e}",
        )

    before_volume = abs(
        before.Volume()
    )

    after_volume = abs(
        after.Volume()
    )

    before_area = abs(
        before.Area()
    )

    after_area = abs(
        after.Area()
    )

    volume_ratio = (
        abs(
            after_volume
            - before_volume
        )
        / before_volume
        if before_volume
        else 0.0
    )

    area_ratio = (
        abs(
            after_area
            - before_area
        )
        / before_area
        if before_area
        else 0.0
    )

    face_change = (
        len(after.Faces())
        - len(before.Faces())
    )

    edge_change = (
        len(after.Edges())
        - len(before.Edges())
    )

    report = (
        f"volume_ratio={volume_ratio}\n"
        f"area_ratio={area_ratio}\n"
        f"face_change={face_change}\n"
        f"edge_change={edge_change}"
    )

    no_op = (
        volume_ratio < 1.0e-6
        and area_ratio < 1.0e-6
        and face_change == 0
        and edge_change == 0
    )

    if no_op:
        return (
            False,
            "NO-OP DETECTED\n"
            + report,
        )

    return (
        True,
        report,
    )


def execute_code(
    code,
    attempt,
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
                str(INPUT_STEP),
                "--function_file",
                str(FUNCTION_FILE),
            ],
            text=True,
            capture_output=True,
            timeout=120,
        )

    except subprocess.TimeoutExpired:
        return (
            False,
            "CAD execution exceeded 120 seconds.",
        )

    log = (
        result.stdout
        + "\n"
        + result.stderr
    )

    print(log)

    success, validation = (
        validate_output()
    )

    if not success:
        return (
            False,
            validation
            + "\n\n"
            + log,
        )

    print("\nCHANGE CHECK")
    print(validation)

    return (
        True,
        validation,
    )


previous_code = None
previous_error = None

for attempt in range(
    1,
    MAX_ATTEMPTS + 1,
):
    retry = ""

    if previous_code is not None:
        retry = f"""
PREVIOUS CODE:

{previous_code}

ACTUAL EXECUTION OR VALIDATION FAILURE:

{previous_error}

Correct the implementation based on the actual failure.
"""

    prompt = f"""
Perform STEP 2 of this CAD editing task.

The original instruction was:

Remove the fillet at the front center and add a 1 millimeter chamfer instead.

STEP 1 HAS ALREADY BEEN COMPLETED.

The selected front-center fillet FF249 has already been removed.

The input STEP for this stage is:

{INPUT_STEP.resolve()}

Your only task now is:

Add a 1.0 mm chamfer to the edge or edges created/exposed by removal of FF249.

The first attached image shows the current intermediate model after fillet removal.

The other attached images show the original FF249 target region highlighted in red.

Use these images to understand the intended local region.

Do not chamfer unrelated edges.

Do not modify geometry outside the former FF249 region.

Prefer the smallest local edit that satisfies the instruction.

Do not redo the fillet removal.

Do not use BRepAlgoAPI_Defeaturing.

{retry}

Return only valid Python source code.

Define exactly:

def my_cad_function(args):

Load the intermediate STEP using:

args["input_file"]

Return a CadQuery Workplane, Shape, or Assembly.

Do not export files.

Do not modify repository files.

Do not include Markdown fences or explanations.
"""

    print(
        f"\nATTEMPT "
        f"{attempt}/{MAX_ATTEMPTS}"
    )

    code = run_codex(
        prompt,
        attempt,
    )

    print(
        "\nGENERATED CODE"
    )

    print(
        code
    )

    success, result = (
        execute_code(
            code,
            attempt,
        )
    )

    if success:
        print(
            "\nCASE 3 STEP 2 SUCCESS"
        )

        print(
            "OUTPUT:",
            OUTPUT_STEP,
        )

        break

    print(
        "\nATTEMPT FAILED"
    )

    print(
        result
    )

    previous_code = code
    previous_error = result

else:
    raise RuntimeError(
        "All chamfer attempts failed."
    )