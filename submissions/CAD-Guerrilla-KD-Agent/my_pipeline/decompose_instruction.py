import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd


PARQUET = Path(
    "data/edit_192_external/parquets/val_edit_text.parquet"
)

OUTPUT_DIR = Path(
    "my_outputs/operation_plans"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def run_codex(prompt, output_file):
    exe = shutil.which("codex.cmd")

    if exe is None:
        raise FileNotFoundError(
            "Could not find codex.cmd"
        )

    result = subprocess.run(
        [
            exe,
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
        raise RuntimeError(
            "Codex execution failed."
        )

    return output_file.read_text(
        encoding="utf-8"
    ).strip()


def extract_json(text):
    text = text.strip()

    match = re.search(
        r"```(?:json)?\s*(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE,
    )

    if match:
        text = match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(
            f"No JSON object found:\n{text}"
        )

    return json.loads(
        text[start:end + 1]
    )


def validate_plan(plan):
    if "operations" not in plan:
        raise ValueError(
            "Plan has no operations list."
        )

    operations = plan["operations"]

    if not isinstance(
        operations,
        list,
    ):
        raise ValueError(
            "operations must be a list."
        )

    if len(operations) == 0:
        raise ValueError(
            "Operation list is empty."
        )

    for i, operation in enumerate(
        operations,
        start=1,
    ):
        required = [
            "step",
            "operation",
            "target_description",
            "parameters",
            "depends_on_previous",
        ]

        for key in required:
            if key not in operation:
                raise ValueError(
                    f"Operation {i} missing {key}"
                )

    return operations


def decompose_instruction(
    instruction,
    case_index,
):
    response_file = (
        OUTPUT_DIR
        / f"case_{case_index}_raw.txt"
    )

    prompt = f"""
Decompose the following CAD edit instruction into the smallest reliable sequence of CAD operations.

USER INSTRUCTION:

{instruction}

The operations will be executed sequentially.

Each operation will be validated before the next operation begins.

Do not combine separate geometric modifications into one operation if one depends on the result of another.

Return only JSON using exactly this structure:

{{
  "operations": [
    {{
      "step": 1,
      "operation": "short operation name",
      "target_description": "geometric target described from the instruction",
      "parameters": {{}},
      "depends_on_previous": false
    }}
  ]
}}

Put explicit numeric dimensions such as millimeters inside parameters.

Do not invent dimensions or geometric targets that are not stated in the instruction.

Return JSON only.
"""

    raw = run_codex(
        prompt,
        response_file,
    )

    plan = extract_json(
        raw
    )

    validate_plan(
        plan
    )

    plan_file = (
        OUTPUT_DIR
        / f"case_{case_index}_plan.json"
    )

    plan_file.write_text(
        json.dumps(
            plan,
            indent=2,
        ),
        encoding="utf-8",
    )

    return plan


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    df = pd.read_parquet(
        PARQUET
    )

    row = df.iloc[
        args.case
    ]

    instruction = str(
        row["request_text"]
    )

    print("\nCASE")
    print(args.case)

    print("\nINSTRUCTION")
    print(instruction)

    plan = decompose_instruction(
        instruction,
        args.case,
    )

    print("\nOPERATION PLAN")
    print(
        json.dumps(
            plan,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()