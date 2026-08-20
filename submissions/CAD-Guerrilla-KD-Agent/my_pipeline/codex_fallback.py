import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cadquery as cq
import pandas as pd

from operation_router import (
    PARQUET,
    get_step_path,
    route_instruction,
)

from fillet_geometry_context import (
    build_fillet_geometry_context,
)

from planar_face_context import (
    build_planar_face_context,
)


ROOT = Path.cwd()

OUT_ROOT = Path(
    "my_outputs/codex_fallback"
)


# ============================================================
# STEP validation
# ============================================================

def validate_step(path):
    if not path.exists():
        return (
            False,
            "edited.step was not generated",
        )

    try:
        model = cq.importers.importStep(
            str(path)
        )

        objects = model.vals()

        if not objects:
            return (
                False,
                "STEP contains no objects",
            )

        for obj in objects:
            if not obj.isValid():
                return (
                    False,
                    "STEP contains invalid geometry",
                )

        return (
            True,
            "VALID",
        )

    except Exception as e:
        return (
            False,
            f"{type(e).__name__}: {e}",
        )


# ============================================================
# Run generated CAD solver
# ============================================================

def run_generated_solver(
    solver_file,
    input_step,
    output_step,
):
    return subprocess.run(
        [
            sys.executable,
            str(solver_file),
            "--input",
            str(input_step),
            "--output",
            str(output_step),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=240,
    )


# ============================================================
# Diagnostic parsing
# ============================================================

def extract_json_marker(
    stdout,
    marker,
):
    prefix = marker + "="

    for line in stdout.splitlines():
        line = line.strip()

        if not line.startswith(prefix):
            continue

        raw = line[
            len(prefix):
        ].strip()

        try:
            return json.loads(
                raw
            )

        except Exception:
            return None

    return None


def extract_diagnostics(
    stdout,
):
    selected_edges = (
        extract_json_marker(
            stdout,
            "DIAGNOSTIC_SELECTED_EDGES",
        )
    )

    selected_types = (
        extract_json_marker(
            stdout,
            "DIAGNOSTIC_SELECTED_TYPES",
        )
    )

    selected_centers = (
        extract_json_marker(
            stdout,
            "DIAGNOSTIC_SELECTED_CENTERS",
        )
    )

    selection_reason = (
        extract_json_marker(
            stdout,
            "DIAGNOSTIC_SELECTION_REASON",
        )
    )

    if selected_edges is None:
        return None

    if selected_types is None:
        return None

    if selected_centers is None:
        return None

    return {
        "selected_edges":
            selected_edges,

        "selected_types":
            selected_types,

        "selected_centers":
            selected_centers,

        "selection_reason":
            selection_reason or "",
    }


# ============================================================
# Automatic START-only geometry context
# ============================================================

def build_automatic_geometry_context(
    case_number,
    instruction,
    input_step,
    out_dir,
):
    decision = route_instruction(
        instruction
    )

    route = decision[
        "route"
    ]

    print(
        "\nGEOMETRY CONTEXT ROUTE:",
        route
    )

    # ========================================================
    # FILLET / ROUND
    # ========================================================

    if route == "FILLET":

        print(
            "\nBUILDING AUTOMATIC "
            "FILLET GEOMETRY CONTEXT..."
        )

        context = (
            build_fillet_geometry_context(
                input_step,
                instruction,
                timeout_seconds=20.0,
            )
        )

        context_file = (
            out_dir
            / "geometry_context.json"
        )

        context_file.write_text(
            json.dumps(
                context,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(
            "GEOMETRY CONTEXT SAVED:",
            context_file
        )

        return (
            """
The following geometry context was generated automatically
from the INPUT STEP only.

Benchmark ground truth was NOT used.

FILLET GEOMETRY CONTEXT:

"""
            + json.dumps(
                context,
                indent=2,
            )
            + """

INTERPRETATION GUIDANCE:

- individually_feasible_edges contains INPUT STEP edges that
  independently accepted the requested fillet radius.

- connected_components groups feasible edges according to
  original geometric connectivity.

- bridge_or_transition_edges identifies feasible edges that
  connect otherwise cyclic portions of the topology.

- closed_loops identifies automatically detected boundary loops.

- nongraph_feasible_groups may contain circular or other geometry
  that does not fit ordinary endpoint-connectivity analysis.

IMPORTANT:

Do not automatically choose the largest component.

Do not automatically choose every feasible edge.

Do not automatically discard bridge or transition edges.

Do not automatically prefer closed loops.

Interpret the user's requested semantic feature using:

    topology
    location
    edge type
    connectivity
    dimensions
    feasibility
    symmetry
    relative position

The final generated solver should recover the target from INPUT
geometry programmatically.

Do not inspect benchmark ground truth.

Do not inspect evaluation scores.
"""
        )

    # ========================================================
    # GENERAL PLANAR / SPATIAL CONTEXT
    #
    # Used for general Codex fallback cases such as:
    #
    # front / back
    # lower / upper
    # left / right
    # side
    # end face
    # planar face
    # opening
    # pocket
    # cut
    # mirror
    #
    # This is generic. No case IDs or GT information are used.
    # ========================================================

    print(
        "\nBUILDING AUTOMATIC "
        "PLANAR / SPATIAL GEOMETRY CONTEXT..."
    )

    try:
        context = (
            build_planar_face_context(
                input_step
            )
        )

        context_file = (
            out_dir
            / "geometry_context.json"
        )

        context_file.write_text(
            json.dumps(
                context,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(
            "GEOMETRY CONTEXT SAVED:",
            context_file
        )

        return (
            """
The following spatial and planar-face context was generated
automatically from the INPUT STEP only.

Benchmark ground truth was NOT used.

PLANAR / SPATIAL GEOMETRY CONTEXT:

"""
            + json.dumps(
                context,
                indent=2,
            )
            + """

SPATIAL-GROUNDING RULES:

1. Coordinate axes do NOT automatically correspond to semantic
   directions such as:

       front
       back
       left
       right
       top
       bottom

2. Do NOT assume that "back" means the shortest bounding-box axis.

3. Do NOT assume that front/back necessarily corresponds to X.

4. Do NOT assume that front/back necessarily corresponds to Y.

5. Do NOT assume that vertical necessarily corresponds to Z.

6. Infer semantic orientation from actual INPUT geometry.

7. For enclosure-like objects, compare opposing regions of the
   geometry rather than selecting a bounding-box axis by length.

Useful evidence includes:

    planar face area
    surface continuity
    face fragmentation
    degree of curvature
    bounding-box extreme location
    face normal
    face dimensions
    symmetry
    nearby details
    overall object form
    whether a surface resembles a broad enclosure panel

8. A broad, relatively uninterrupted planar panel may be stronger
   evidence for a front/back enclosure wall than a highly curved
   or geometrically fragmented extreme.

9. For semantic words such as "lower" or "upper", first infer the
   object's likely vertical direction from overall geometry.

10. Do NOT blindly map "lower" to the minimum coordinate of an
    arbitrary global axis.

11. Do NOT blindly map "upper" to the maximum coordinate of an
    arbitrary global axis.

12. For words such as "left" and "right", determine the object's
    local orientation before applying spatial placement.

13. For an operation requested on a surface:

    infer the semantic target surface
    -> establish its local plane
    -> determine local in-plane directions
    -> construct the requested profile
    -> place it according to semantic constraints
    -> execute the operation along the appropriate surface normal

14. If the user asks for approximately equal spacing from bottom
    and sides, perform spacing calculations in the LOCAL coordinate
    system of the selected target surface.

15. For a rectangular opening, pocket or cut:

    identify the target wall first
    -> infer local width direction
    -> infer local vertical direction
    -> position the profile
    -> construct requested dimensions
    -> cut inward from that wall

16. For a mirror operation:

    identify the requested reference face or plane from geometry
    -> construct the mirror plane
    -> mirror the original geometry
    -> perform the requested boolean merge if required

17. Dimensions given in cm must be converted to mm when the STEP
    geometry uses millimetres.

18. Preserve unrelated geometry.

19. Never use benchmark target geometry.

20. Never use evaluation scores.

21. The final solver must recover semantic target geometry from the
    INPUT STEP programmatically.

22. Do not hard-code face indices from this context as a benchmark
    answer. Use the context as evidence to form geometric rules.

23. If several planar faces occupy the same spatial extreme,
    compare their:

        area
        orientation
        location
        continuity
        neighboring geometry
        suitability for the requested operation

24. A STEP model may contain duplicated or segmented faces.
    Do not assume the largest face index or first face encountered
    is automatically correct.

25. Prefer a geometric selection rule that would still work if STEP
    face numbering changed.
"""
        )

    except Exception as e:

        print(
            "PLANAR CONTEXT FAILED:",
            type(e).__name__,
            str(e),
        )

        return f"""
Automatic planar geometry analysis failed:

{type(e).__name__}: {e}

Inspect the INPUT STEP programmatically.

Do not infer semantic orientation from bounding-box axis length alone.

Do not inspect benchmark ground truth.

Do not inspect evaluation scores.
"""


# ============================================================
# Prompt builder
# ============================================================

def build_prompt(
    instruction,
    input_step,
    geometry_context,
    previous_code="",
    previous_error="",
    previous_diagnostics=None,
    refinement=False,
):
    prompt = f"""
You are generating a Python CAD-editing solver for ONE benchmark task.

USER INSTRUCTION:

{instruction}


INPUT STEP:

{input_step}


AUTOMATIC START-GEOMETRY CONTEXT:

{geometry_context}


Return Python source code in the required JSON field "code".

The generated Python program must run exactly as:

python solve.py --input INPUT.step --output OUTPUT.step


============================================================
GENERAL RULES
============================================================

1. Use CadQuery and/or OCP.

2. Read only the STEP supplied through --input.

3. Inspect INPUT geometry programmatically.

4. Perform the requested CAD edit.

5. Preserve unrelated geometry.

6. Export exactly one valid STEP to --output.

7. Do NOT inspect benchmark ground truth.

8. Do NOT inspect alternative BREP versions for this request.

9. Do NOT inspect evaluation metrics.

10. Do NOT inspect benchmark scores.

11. Do NOT inspect human answer files.

12. Do NOT inspect GT STEP files.

13. Do NOT copy INPUT directly to OUTPUT.

14. Use argparse with:

    --input
    --output

15. Prefer geometric rules that generalize to similar CAD parts.

16. Do NOT hard-code benchmark target geometry.

17. If the task can be interpreted several ways, use geometric and
    topological evidence from the INPUT STEP to choose the most
    plausible semantic interpretation.


============================================================
UNIT HANDLING
============================================================

18. STEP geometry is generally represented in millimetres in this
    benchmark workflow.

19. Convert units carefully.

Examples:

    20 cm = 200 mm
    10 cm = 100 mm
    3 cm  = 30 mm
    1 cm  = 10 mm

20. Do not silently treat centimetres as millimetres.


============================================================
GEOMETRY-GROUNDING RULES
============================================================

21. Use geometric evidence such as:

    radius
    diameter
    length
    center
    axis
    surface type
    edge type
    face area
    face normal
    adjacency
    connectivity
    topology
    symmetry
    bounding box
    relative position
    operation feasibility

22. Automatically generated edge and face indices in supplied
    context refer only to the current INPUT STEP.

23. They may be used for diagnosis and understanding.

24. The generated solver should recover the final target using
    geometry and topology wherever practical rather than relying
    exclusively on fixed indices.

25. A semantic CAD feature may contain multiple STEP entities.

26. A semantic feature may contain multiple closed boundary loops.

27. A feasible edge does NOT automatically belong to the requested
    feature.

28. An edge outside a closed loop is NOT automatically unrelated.

29. A large planar face is NOT automatically the semantic target
    surface.

30. Interpret the entire geometric feature described by the user.


============================================================
SEMANTIC SPATIAL REASONING
============================================================

31. Never infer front/back/left/right/top/bottom solely from
    bounding-box axis length.

32. Determine semantic orientation from the object geometry.

33. If the instruction references:

    lower
    upper
    front
    back
    left
    right
    side
    end
    flat end
    rounded end

explicitly reason about which geometric region corresponds to that
description.

34. For an opening or pocket on a wall:

    choose target surface
    -> form a local coordinate plane
    -> establish local horizontal direction
    -> establish local vertical direction
    -> position profile
    -> perform cut along inward normal

35. For equal spacing from bottom and sides, calculate spacing in
    the LOCAL plane of the chosen wall.

36. If the requested operation refers to an enclosure surface,
    compare broad planar regions and surrounding geometry.

37. Avoid rules such as:

    "shortest bbox axis = front/back"

unless geometry independently supports them.


============================================================
IMPORTED STEP FILLET RULES
============================================================

38. Do NOT use APIs such as:

    Solid.makeFillet(...)
    shape.makeFillet(...)

39. For imported STEP fillets use a CadQuery pattern equivalent to:

    shape = cq.importers.importStep(input_path).val()

    result = (
        cq.Workplane("XY")
        .newObject([shape])
        .newObject(selected_edges)
        .fillet(radius)
        .val()
    )

40. Every feasibility probe must start from the ORIGINAL input shape.

41. Do not progressively modify one test shape while probing
    candidate edges.

42. If a multi-edge operation fails, investigate topology-consistent
    subsets rather than switching to unsupported APIs.

43. Validate the result using isValid().


============================================================
BOOLEAN / CONSTRUCTION RULES
============================================================

44. For new solid features such as:

    pins
    bosses
    cylinders
    supports

derive location, axis and dimensions from INPUT geometry.

45. If the instruction implies a movable pin inside a bearing, do
    not automatically fuse the pin to the surrounding part unless
    the instruction requires fusion.

46. For mirror + merge operations, ensure the final result is the
    requested number of solids/bodies.

47. For cuts, ensure the cutter intersects the intended target
    region before accepting the result.

48. A valid STEP file alone is NOT sufficient. The geometry must
    reflect the requested semantic edit.


============================================================
MANDATORY DIAGNOSTIC CONTRACT
============================================================

49. The generated solver MUST print exactly these markers:

DIAGNOSTIC_SELECTED_EDGES=<JSON array>

DIAGNOSTIC_SELECTED_TYPES=<JSON array>

DIAGNOSTIC_SELECTED_CENTERS=<JSON array>

DIAGNOSTIC_SELECTION_REASON=<JSON string>

50. If the final operation uses INPUT edges, then
    DIAGNOSTIC_SELECTED_EDGES must contain the indices from:

    original_edges = shape.Edges()

that were actually passed to the final CAD operation.

51. DIAGNOSTIC_SELECTED_TYPES must correspond to those same edges.

52. DIAGNOSTIC_SELECTED_CENTERS must correspond to those same edges.

53. Use json.dumps() for all diagnostic values.

54. If the operation does NOT involve edge selection, print:

    DIAGNOSTIC_SELECTED_EDGES=[]
    DIAGNOSTIC_SELECTED_TYPES=[]
    DIAGNOSTIC_SELECTED_CENTERS=[]

55. DIAGNOSTIC_SELECTION_REASON must still clearly explain:

    which geometric feature was selected
    where it is located
    why it matches the instruction
    which geometric evidence was used

56. The diagnostic contract is mandatory.


============================================================
VALIDATION REQUIREMENTS
============================================================

57. The final exported geometry must pass isValid().

58. Confirm the requested operation produced an actual geometric
    change.

59. For subtractive operations, verify that the final volume differs
    appropriately from the original.

60. For additive operations, verify that the new geometry exists.

61. For boolean union tasks, verify the requested union succeeded.

62. Do not accept an unchanged copy of INPUT as success.

63. Do not use benchmark scores as validation.
"""

    # ========================================================
    # Successful-candidate geometry refinement
    # ========================================================

    if (
        refinement
        and previous_diagnostics
        is not None
    ):
        prompt += f"""

============================================================
GEOMETRY REFINEMENT PASS
============================================================

The previous generated solver produced a VALID STEP.

Its reported target diagnostics were:

SELECTED EDGES:

{previous_diagnostics["selected_edges"]}

SELECTED TYPES:

{previous_diagnostics["selected_types"]}

SELECTED CENTERS:

{previous_diagnostics["selected_centers"]}

PREVIOUS SELECTION REASON:

{previous_diagnostics["selection_reason"]}


IMPORTANT:

A geometrically valid result does NOT prove that semantic target
selection was correct.

Critique the previous solver using ONLY:

- the user instruction
- INPUT STEP geometry
- automatic START-geometry context

Do NOT use ground truth.

Do NOT use evaluation scores.


Review these questions:

1. Was the correct semantic feature selected?

2. Was the correct side / face / region selected?

3. Were important geometric entities omitted?

4. Were unrelated entities included?

5. If the operation references front/back/lower/upper, was orientation
   inferred from actual geometry rather than bbox axis length?

6. If the operation is a cut or pocket, did the cutter intersect the
   correct wall?

7. If the operation is additive, was the new geometry positioned on
   the correct feature?

8. If the operation is mirror-based, was the correct reference plane
   inferred?

9. If the operation is a fillet, were the complete intended feature
   edges considered?

10. Can a stronger geometry-based selection rule replace a fragile
    heuristic from the previous solver?

Return a COMPLETE revised solver.

Do not return a patch.

Do not explain outside the code.
"""

    # ========================================================
    # Failed solver repair
    # ========================================================

    if previous_error:
        prompt += f"""

============================================================
PREVIOUS SOLVER FAILURE
============================================================

The previous generated solver failed.

PREVIOUS PROGRAM:

{previous_code}


EXECUTION OR VALIDATION ERROR:

{previous_error}


Repair requirements:

1. Do not repeat an API call that already failed.

2. Use the automatic START-geometry context.

3. Preserve the mandatory DIAGNOSTIC_* markers.

4. Do not use benchmark ground truth.

5. Do not use benchmark evaluation scores.

6. Replace fragile assumptions with geometry/topology reasoning.

7. Return a COMPLETE corrected Python program.

8. Do not return a patch.

9. Do not return prose outside the Python program.
"""

    return prompt


# ============================================================
# Codex generation
# ============================================================

def generate_solver(
    codex,
    prompt,
    schema_file,
    response_file,
    log_file,
):
    result = subprocess.run(
        [
            codex,
            "exec",
            "--ephemeral",
            "--sandbox",
            "workspace-write",
            "-C",
            str(ROOT),
            "--output-schema",
            str(schema_file),
            "-o",
            str(response_file),
            "-",
        ],
        cwd=ROOT,
        input=prompt,
        text=True,
        capture_output=True,
        timeout=600,
    )

    log_file.write_text(
        "STDOUT\n"
        + result.stdout
        + "\n\nSTDERR\n"
        + result.stderr,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        raise RuntimeError(
            "CODEX EXEC FAILED:\n"
            + result.stderr[-6000:]
        )

    if not response_file.exists():
        raise RuntimeError(
            "Codex response file was not generated."
        )

    response = json.loads(
        response_file.read_text(
            encoding="utf-8"
        )
    )

    code = response.get(
        "code",
        ""
    ).strip()

    if len(code) < 50:
        raise RuntimeError(
            "Codex returned unusable Python."
        )

    compile(
        code,
        "generated_solver",
        "exec",
    )

    return code


# ============================================================
# Main
# ============================================================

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

    if not (
        0 <= args.case < len(df)
    ):
        raise ValueError(
            f"Invalid case: {args.case}"
        )

    row = df.iloc[
        args.case
    ]

    instruction = str(
        row["request_text"]
    )

    request_id = str(
        row["request"]
    )

    input_step = Path(
        get_step_path(
            row
        )
    ).resolve()

    out_dir = (
        OUT_ROOT
        / f"case_{args.case}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\n=================================="
    )

    print(
        "CODEX GENERAL CAD FALLBACK"
    )

    print(
        "=================================="
    )

    print(
        "CASE:",
        args.case
    )

    print(
        "REQUEST:",
        request_id
    )

    print(
        "INSTRUCTION:",
        instruction
    )

    print(
        "INPUT:",
        input_step
    )

    # ========================================================
    # Build automatic START-only geometry context
    # ========================================================

    geometry_context = (
        build_automatic_geometry_context(
            args.case,
            instruction,
            input_step,
            out_dir,
        )
    )

    # ========================================================
    # Structured Codex response schema
    # ========================================================

    schema_file = (
        out_dir
        / "response_schema.json"
    ).resolve()

    schema = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string"
            }
        },
        "required": [
            "code"
        ],
        "additionalProperties": False,
    }

    schema_file.write_text(
        json.dumps(
            schema,
            indent=2,
        ),
        encoding="utf-8",
    )

    codex = shutil.which(
        "codex"
    )

    if not codex:
        raise RuntimeError(
            "Codex CLI not found."
        )

    previous_code = ""
    previous_error = ""
    previous_diagnostics = None

    successful_candidates = []

    # ========================================================
    # Maximum 3 autonomous Codex passes
    # ========================================================

    for attempt in range(
        1,
        4,
    ):
        print(
            "\n=================================="
        )

        print(
            f"CODEX ATTEMPT {attempt}"
        )

        print(
            "=================================="
        )

        refinement = (
            previous_diagnostics
            is not None
        )

        prompt = build_prompt(
            instruction=
                instruction,

            input_step=
                input_step,

            geometry_context=
                geometry_context,

            previous_code=
                previous_code,

            previous_error=
                previous_error,

            previous_diagnostics=
                previous_diagnostics,

            refinement=
                refinement,
        )

        response_file = (
            out_dir
            / f"response_{attempt}.json"
        ).resolve()

        solver_file = (
            out_dir
            / f"solve_{attempt}.py"
        ).resolve()

        output_step = (
            out_dir
            / f"candidate_{attempt}.step"
        ).resolve()

        codex_log = (
            out_dir
            / f"codex_{attempt}.log"
        )

        for stale in (
            response_file,
            output_step,
        ):
            if stale.exists():
                stale.unlink()

        # ====================================================
        # Generate solver
        # ====================================================

        try:
            code = generate_solver(
                codex,
                prompt,
                schema_file,
                response_file,
                codex_log,
            )

        except Exception as e:
            previous_error = str(
                e
            )

            print(
                previous_error
            )

            continue

        previous_code = code

        solver_file.write_text(
            code,
            encoding="utf-8",
        )

        print(
            "GENERATED SOLVER:",
            solver_file
        )

        # ====================================================
        # Execute generated solver
        # ====================================================

        try:
            execution = (
                run_generated_solver(
                    solver_file,
                    input_step,
                    output_step,
                )
            )

        except subprocess.TimeoutExpired:
            previous_error = (
                "Generated solver exceeded "
                "240 second timeout."
            )

            print(
                previous_error
            )

            continue

        solver_log = (
            out_dir
            / f"solver_{attempt}.log"
        )

        solver_log.write_text(
            "STDOUT\n"
            + execution.stdout
            + "\n\nSTDERR\n"
            + execution.stderr,
            encoding="utf-8",
            errors="replace",
        )

        if execution.stdout:
            print(
                execution.stdout
            )

        if execution.returncode != 0:
            previous_error = (
                "GENERATED SOLVER FAILED\n\n"
                + execution.stdout[-3000:]
                + "\n\n"
                + execution.stderr[-6000:]
            )

            print(
                previous_error
            )

            continue

        # ====================================================
        # Validate generated STEP
        # ====================================================

        valid, message = (
            validate_step(
                output_step
            )
        )

        if not valid:
            previous_error = (
                "STEP VALIDATION FAILED:\n"
                + message
            )

            print(
                previous_error
            )

            continue

        # ====================================================
        # Parse solver diagnostics
        # ====================================================

        diagnostics = (
            extract_diagnostics(
                execution.stdout
            )
        )

        if diagnostics is None:
            previous_error = (
                "Generated solver failed "
                "diagnostic contract."
            )

            print(
                previous_error
            )

            continue

        diagnostics_file = (
            out_dir
            / f"diagnostics_{attempt}.json"
        )

        diagnostics_file.write_text(
            json.dumps(
                diagnostics,
                indent=2,
            ),
            encoding="utf-8",
        )

        successful_candidates.append(
            {
                "attempt":
                    attempt,

                "step":
                    output_step,

                "solver":
                    solver_file,

                "diagnostics":
                    diagnostics,
            }
        )

        print(
            "\nVALID CANDIDATE"
        )

        print(
            "ATTEMPT:",
            attempt
        )

        print(
            "SELECTED EDGES:",
            diagnostics[
                "selected_edges"
            ]
        )

        print(
            "REASON:",
            diagnostics[
                "selection_reason"
            ]
        )

        previous_diagnostics = (
            diagnostics
        )

        previous_error = ""

    # ========================================================
    # Finalize
    # ========================================================

    if not successful_candidates:
        raise RuntimeError(
            "Codex produced no valid candidate."
        )

    print(
        "\n=================================="
    )

    print(
        "CODEX VALID CANDIDATES"
    )

    print(
        "=================================="
    )

    for candidate in (
        successful_candidates
    ):
        print(
            "ATTEMPT",
            candidate[
                "attempt"
            ],
            "EDGES",
            candidate[
                "diagnostics"
            ][
                "selected_edges"
            ],
        )

    # ========================================================
    # No GT scoring is used to choose the final candidate.
    #
    # Use the last successful autonomous refinement candidate.
    # ========================================================

    final_candidate = (
        successful_candidates[-1]
    )

    final_step = (
        out_dir
        / "edited.step"
    )

    shutil.copy2(
        final_candidate[
            "step"
        ],
        final_step,
    )

    final_diagnostics = (
        out_dir
        / "diagnostics.json"
    )

    final_diagnostics.write_text(
        json.dumps(
            final_candidate[
                "diagnostics"
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n=================================="
    )

    print(
        "CODEX FALLBACK SUCCESS"
    )

    print(
        "=================================="
    )

    print(
        "FINAL ATTEMPT:",
        final_candidate[
            "attempt"
        ]
    )

    print(
        "FINAL SELECTED EDGES:",
        final_candidate[
            "diagnostics"
        ][
            "selected_edges"
        ]
    )

    print(
        "FINAL REASON:",
        final_candidate[
            "diagnostics"
        ][
            "selection_reason"
        ]
    )

    print(
        "OUTPUT:",
        final_step
    )


if __name__ == "__main__":
    main()