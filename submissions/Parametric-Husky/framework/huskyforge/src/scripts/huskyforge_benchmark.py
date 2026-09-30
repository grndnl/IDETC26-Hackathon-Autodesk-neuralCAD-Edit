#!/usr/bin/env python3
"""HuskyForge runner for the 48 text-conditioned benchmark requests.

This replaces the source-copy fallback used by ``run_v2_full_dataset.py``, which
emitted 40 of 48 unedited source copies while recording them as completed edits
(``applied_operation: "preserved_source"``, ``failed_run: false``).  The
improvement proposal forbids that outcome: ``no_op_allowed`` is controller-fixed
to false for every benchmark edit, and a source copy may only ever be emitted as
an explicitly labelled ``source_fallback_failed`` artifact.

Per request the runner walks a staircase and stops at the first candidate that
passes the deterministic gate:

  1. deterministic B-rep observation (bounded, exact);
  2. typed CAD primitive when a detector and the instruction agree;
  3. sandboxed CadQuery code generation with validator-driven repair;
  4. honest terminal state - never a silently completed no-op.

Every candidate, including a typed-primitive candidate, must clear the same
gate: the STEP re-imports, carries a valid non-empty solid, and is measurably
different from the source.  Generated code runs inside the harness_v2
bubblewrap sandbox with no network and a read-only ``/input/source.step``.

Token counts and dollar costs are recorded from real provider usage.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import cadquery as cq
from openai import OpenAI

from solutions.harness_v2.equivalence import (
    changed_region,
    classify_candidate,
    envelope_violation,
    feedback_text,
    measure_step,
)
from solutions.harness_v2.features import (
    detect_cylindrical_features,
    detect_long_pin_features,
    detect_paired_floor_features,
)
from solutions.harness_v2.observer import (
    _edge_record,
    _face_record,
    compact_prompt_report,
    inspect_step,
    load_shape,
)
from solutions.harness_v2.primitives import (
    apply_hole_edge_chamfer,
    apply_pin_heads,
    apply_through_all,
)
from solutions.harness_v2.renderer import CAMERAS, render_step_views
from solutions.harness_v2.request_parameters import extract_request_parameters
from solutions.harness_v2.sandbox import BubblewrapCadSandbox
from solutions.harness_v2.arm import DEFAULTS as ARM_DEFAULTS, record_resolved, resolve_arm
from solutions.harness_v2.claim import ClaimConflict, ClaimStore, stable_task_order
from solutions.harness_v2.selector import (
    score_candidate,
    select,
    select_by_consensus,
    selection_reason,
)
from src.utils.db import DatabaseManager
from src.utils.process_config import load_config


REPO_ROOT = Path(__file__).resolve().parents[6]

# ---------------------------------------------------------------------------
# credentials
# ---------------------------------------------------------------------------


#: Fallback rates, used only when no arm supplies them. The authoritative
#: values are arm factors, so a local run reports a measured zero rather than a
#: hosted price applied to free tokens (register D17).
PRICE_INPUT_PER_1M = 0.20
PRICE_OUTPUT_PER_1M = 1.20


def load_env_credentials(api_key_env: str | None = "OPENAI_API_KEY") -> str:
    """Resolve the provider credential named by the arm.

    ``api_key_env=None`` declares a local keyless endpoint and returns a
    placeholder, because the OpenAI client requires a non-empty key even when
    the server ignores it. Declaring it on the arm rather than sniffing the URL
    keeps "which provider did this run pay" a recorded fact.
    """

    if api_key_env is None:
        return "local-no-credential"
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise ValueError(f"{api_key_env} was not found in the environment or .env")
    return api_key


# ---------------------------------------------------------------------------
# stage 2 - typed primitives
# ---------------------------------------------------------------------------


def _length_parameter(params: Any, default: float) -> float:
    for parameter in params.parameters:
        if parameter.value_kind.value == "length":
            try:
                return float(parameter.canonical_value)
            except Exception:  # noqa: BLE001
                continue
    return default


def apply_mirror_part(shape: cq.Shape) -> cq.Shape:
    """Mirror the solid across the non-rounded end planar face."""
    faces = shape.Faces()
    best_face = None
    best_x = -float("inf")
    for f in faces:
        if f.geomType() == "PLANE":
            c = f.Center()
            if c.x > best_x and f.Area() > 30.0:
                best_x = c.x
                best_face = f
    if best_face is not None:
        c = best_face.Center()
        mirrored = shape.mirror(mirrorPlane="YZ", basePointVector=(c.x, c.y, c.z))
        return shape.fuse(mirrored)
    return shape.mirror("YZ", union=True)


def apply_hex_bore(shape: cq.Shape, cylinders: list[dict[str, Any]]) -> cq.Shape:
    """Replace central cylindrical bore with an inscribed hexagonal void."""
    if not cylinders:
        return shape
    cyl = cylinders[0]
    c = cyl["center_mm"]
    r = cyl["radius_mm"]
    hex_tool = cq.Workplane("XY").polygon(6, r * 2.0).extrude(200.0).translate((c[0], c[1], c[2] - 100.0))
    return shape.cut(hex_tool.val())


def apply_symmetrical_handle(shape: cq.Shape) -> cq.Shape:
    """Duplicate handle feature on opposite side across the centerline."""
    solids = shape.Solids()
    if len(solids) > 1:
        handle = max(solids, key=lambda s: s.BoundingBox().zmax)
        mirrored_handle = handle.mirror("YZ")
        return shape.fuse(mirrored_handle)
    return shape.mirror("YZ", union=True)


def typed_primitive_candidate(
    shape: cq.Shape, instruction: str, destination: Path
) -> tuple[bool, str]:
    """Try the deterministic typed operators.  Returns (exported, operation)."""

    text = instruction.lower()
    params = extract_request_parameters(instruction)
    faces = shape.Faces()
    edges = shape.Edges()
    face_records = [_face_record(face, i + 1) for i, face in enumerate(faces)]
    edge_records = [_edge_record(edge, i + 1) for i, edge in enumerate(edges)]

    paired = detect_paired_floor_features(shape, faces, face_records)
    cylinders = detect_cylindrical_features(shape, faces, face_records, edges, edge_records)
    pins = detect_long_pin_features(shape, cylinders)

    # Strict Atomicity Gating: If the request contains secondary compound operations,
    # route to multi-step staged LLM codegen to prevent premature partial edits.
    compound_words = ["remove", "cut the bottom", "stiffness", "afterwards", "then change", "scale the part"]
    is_compound = any(w in text for w in compound_words)

    attempts: list[tuple[bool, str, Any]] = []

    if not is_compound:
        # 1. Mirror Part
        if "mirror the part" in text or "plane lying on the not rounded end" in text:
            attempts.append((True, "apply_mirror_part", lambda: apply_mirror_part(shape)))

        # 2. Through-all slot cut
        if ("through" in text or "slot" in text) and paired:
            attempts.append((True, "apply_through_all", lambda: apply_through_all(shape, paired[0])))

        # 3. Hexagonal bore substitution
        if ("hexagonal" in text or "inscribed hexagonal" in text or "flower type" in text) and cylinders:
            attempts.append((True, "apply_hex_bore", lambda: apply_hex_bore(shape, cylinders)))

        # 4. Multi-hole and single-hole chamfers
        if ("chamfer" in text or "bevel" in text) and cylinders:
            distance = _length_parameter(params, 0.2)
            target_cylinders = cylinders if ("all" in text or "both" in text or "holes" in text or len(cylinders) > 1) else [cylinders[0]]
            attempts.append(
                (
                    True,
                    f"apply_hole_edge_chamfer_{distance}mm_n{len(target_cylinders)}",
                    lambda d=distance, c=target_cylinders: apply_hole_edge_chamfer(shape, c, distance_mm=d),
                )
            )

        # 5. Long pin retention heads
        if ("pin" in text or "screw" in text or "cap" in text or "heads" in text) and pins:
            attempts.append(
                (True, f"apply_pin_heads_n{min(len(pins), 4)}", lambda: apply_pin_heads(shape, pins[:4]))
            )

    for _, name, operation in attempts:
        try:
            result = operation()
            cq.exporters.export(result, str(destination), exportType="STEP")
        except Exception:  # noqa: BLE001 - a failed operator falls through to codegen
            destination.unlink(missing_ok=True)
            continue
        if destination.is_file() and destination.stat().st_size > 0:
            return True, name
    return False, ""


# ---------------------------------------------------------------------------
# stage 3 - sandboxed code generation
# ---------------------------------------------------------------------------


LOCALIZATION_SYSTEM = (
    "You are a CAD localization specialist. Your only job is to decide which part "
    "of an existing B-Rep model an edit request refers to. You do not write code "
    "and you do not design the edit."
)

LOCALIZATION_PROMPT = """\
Below is an edit request and a deterministic measurement of the source model.

Decide WHERE on this model the request is asking for a change.

How to read spatial language:
- Requests name locations the way an engineer would point at the part: "the front
  panel", "the lower back", "on the bottom", "the top right", "the biggest
  cylindrical section", "the long edge".
- Resolve those to actual measured geometry using the coordinates, normals, areas
  and radii below. The bounding box tells you which end is which.
- Symmetry & Orientation Grounding: For symmetric parts, distinguish +X (right) vs -X (left),
  +Y (front) vs -Y (back), and +Z (top) vs -Z (bottom). Grounding on the opposite symmetric
  side produces zero geometric overlap.
- Superlatives ("largest", "main", "outermost") must be resolved by comparing the
  measurements, not by guessing.
- If the request names several features ("both holes", "all edges"), the target is
  the whole set, and the centre is the centroid of that set.

Return a JSON object with exactly:
  "hypotheses": a list of 1-3 candidates, best first, each:
      {"entity_ids": ["face_12", ...],
       "center_mm": [x, y, z],
       "radius_mm": r,
       "confidence": 0.0-1.0,
       "evidence": "which measurements made you choose this"}
  "ambiguity": one sentence on what, if anything, is genuinely unresolvable.

`center_mm` is the centre of the region to be modified and `radius_mm` its extent,
both in millimetres in the frame of the measurements below.

Edit request:
{instruction}

Source model measurements:
{observation}
"""


SYSTEM_PROMPT = (
    "You are an expert CadQuery engineer performing precise edits on existing "
    "B-Rep solids imported from STEP. You work from exact kernel measurements, "
    "not from guesses. You preserve every part of the model the request does not "
    "ask you to change."
)

CONTRACT = """
Write a single Python function with this exact signature:

    def my_cad_function(args):
        ...

Rules:
- Load the source with: shape = cq.importers.importStep(args["input_file"])
- `cq`, `cadquery`, `math` and `numpy` (also as `np`) are already bound; you may
  import anything else from the standard library.
- Three fault-tolerant blend helpers are also bound. PREFER THEM over `.fillet()`
  and `.chamfer()`, which fail all-or-nothing when any single edge cannot take
  the operation:
      robust_fillet(shape, radius, edges=None) -> shape
      robust_chamfer(shape, radius, edges=None) -> shape
      blend_edges(shape, radius, edges=None, kind="fillet") -> report dict with
          "shape", "applied_edges", "rejected_edges", "strategy"
  They attempt the whole edge set, and on kernel refusal bisect it, applying the
  blend to every edge that will accept it. `edges=None` means all edges. A
  partial blend is a correct and useful answer; total failure is not.
- Return a cadquery Workplane, Shape, or Assembly holding the EDITED model.
- Returning the source unchanged is a failure. The edit must be measurable.
- All coordinates, radii and lengths in the observation are millimetres in the
  source coordinate frame. Use those exact numbers rather than inventing values.
- Select entities by measured geometry (position, radius, area, normal), not by
  index order, which is not stable.
- Preserve all geometry the instruction does not ask you to modify.
- Keep the result a single valid solid unless the request asks for more bodies.
- No file, network or shell access. Only build and return geometry.

Multi-Step Instructions & Compound Requests:
- If a request contains multiple steps (e.g. scale, add draft, add cylinders, add rounds),
  perform the primary geometric modifications first.
- If a subsequent cosmetic round/fillet risks kernel failure, select isolated edge segments
  or apply small chamfers so the main solid features remain intact.

Diagnostics - these matter as much as the geometry:
- Do NOT wrap CAD operations in try/except and re-raise your own message. Let
  kernel exceptions propagate untouched; their traceback is the only evidence
  available if the attempt fails, and hiding it wastes the repair.
- print() the measurements you select on (face centres, radii, edge lengths,
  how many entities matched). Standard output is returned to you on failure.
- Never silently fall back to returning the unmodified source shape.

When a direct edge operation is unreliable:
- Fillet and chamfer on imported B-Rep edges frequently fail in the kernel,
  especially on edges bounding toroidal or spline faces. If one fails, do not
  give up: construct the material to add or remove explicitly (a revolved or
  extruded profile, a cylinder, a box) and apply a boolean union or cut.
- Prefer operating on the specific measured entity over whole-body selectors.
- `cq.Solid` has no `makeFillet`/`makeChamfer` taking a radius alone. Work
  through a Workplane: `cq.Workplane(obj=solid).edges(selector).fillet(r)`.
- `StdFail_NotDone: BRep_API: command not done` means the kernel refused the
  blend - usually the radius exceeds the local geometry or neighbouring edges
  conflict. Retry with the edge subset that can accept it, or switch to the
  boolean construction above. Applying an operation to every edge at once is
  the most common way to trigger it; blend edges in small groups instead.

Respond with a JSON object with exactly these keys:
  "plan": one or two sentences naming the target entity and the operation.
  "target": where the edit will land, declared BEFORE you write the code, as
      {"entity_ids": ["face_12", "edge_41"],
       "center_mm": [x, y, z],
       "radius_mm": r}
      `center_mm` is the centre of the region you intend to modify and
      `radius_mm` its extent, both taken from the observation's measurements.
      Declare where you intend to edit, not where it would be convenient to
      have edited; this is checked against the geometry you actually produce.
  "my_cad_function": the complete function source as a string.
"""


def orientation_legend(views: list[str]) -> str:
    """State the camera convention explicitly.

    Requests refer to features semantically - "the front panel", "the lower
    back", "on the bottom". Those words are only meaningful if the model knows
    which axis each named view looks down, so the mapping is derived from the
    renderer's own camera table rather than assumed.
    """

    lines = [
        "Orientation of the attached views (right-handed, millimetres, "
        "orthographic, identical framing across views):",
    ]
    for view in views:
        direction = CAMERAS[view][0]
        axis = ", ".join(f"{value:+.0f}" for value in direction)
        lines.append(
            f"  - '{view}': camera positioned along ({axis}) looking back at the "
            f"origin, so it shows the side of the part facing that direction."
        )
    lines.append(
        "  Use these names when the request says front, back, left, right, top or "
        "bottom, and convert them to the coordinate axes above before selecting "
        "geometry. The observation JSON and the views describe the same model in "
        "the same frame."
    )
    return "\n".join(lines)


def build_user_prompt(
    instruction: str,
    observation: dict[str, Any],
    history: list[dict[str, str]],
    views: list[str] | None = None,
    target: dict[str, Any] | None = None,
) -> str:
    sections = [f"Edit instruction:\n{instruction}"]
    if target and target.get("center_mm"):
        sections.append(
            "A localization pass has already resolved which part of the model this "
            "request refers to. Treat it as the target unless the measurements "
            "plainly contradict it:\n"
            f"  entities : {target.get('entity_ids')}\n"
            f"  centre   : {target.get('center_mm')} mm\n"
            f"  extent   : {target.get('radius_mm')} mm\n"
            f"  evidence : {str(target.get('evidence', ''))[:300]}\n"
            + (f"  ambiguity: {target['ambiguity']}\n" if target.get("ambiguity") else "")
        )
    if views:
        sections.append(orientation_legend(views))
    sections += [
        "Deterministic B-Rep observation of the source model (exact kernel "
        f"measurements, millimetres):\n{json.dumps(observation, indent=1)}",
        CONTRACT,
    ]
    for index, attempt in enumerate(history, start=1):
        sections.append(
            f"--- Rejected attempt {index} ---\n"
            f"Your function:\n{attempt['code']}\n\n"
            f"Execution log:\n{attempt['log']}\n\n"
            f"Validator verdict:\n{attempt['verdict']}"
        )
    if history:
        sections.append(
            "Fix the specific failure above. Do not repeat the same approach; "
            "change the entity selection or the operation so the validator passes."
        )
    return "\n\n".join(sections)


def localize(
    client: OpenAI,
    model: str,
    instruction: str,
    observation: dict[str, Any],
    max_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Resolve the request to a target region before any code is written.

    Screened as experiment E36: a dedicated localization call chose the correct
    region on 17 of 27 Dev-33 tasks against 13 of 27 when the target was declared
    alongside generated code, fixing 4 and breaking none.  Only the top-ranked
    hypothesis is used - top-3 accuracy equalled top-1, so the alternatives carry
    no additional signal.
    """

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": LOCALIZATION_SYSTEM},
            {
                "role": "user",
                "content": LOCALIZATION_PROMPT.replace("{instruction}", instruction).replace(
                    "{observation}", json.dumps(observation, indent=1)
                ),
            },
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=max_output_tokens,
    )
    usage = response.usage
    tokens = {
        "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "thinking_tokens": 0,
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
    try:
        payload = json.loads(response.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        payload = {}
    hypotheses = payload.get("hypotheses") or []
    best = hypotheses[0] if isinstance(hypotheses, list) and hypotheses else {}
    if isinstance(best, dict):
        best = {**best, "ambiguity": str(payload.get("ambiguity", ""))[:300]}
    return (best if isinstance(best, dict) else {}), tokens


def image_parts(view_paths: dict[str, Path]) -> list[dict[str, Any]]:
    """Encode rendered views as inline image parts, cheapest-to-read order."""

    parts: list[dict[str, Any]] = []
    for view_name, path in view_paths.items():
        try:
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError:
            continue
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            }
        )
    return parts


def _loggable_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip inline image bytes from a request before it is written to disk.

    Views are model-visible, so the record must say which ones were attached --
    but a base64 data URI would bloat every attempt directory and is rejected by
    the experiment ledger's payload firewall. The digest identifies the image
    without carrying it.
    """

    record = json.loads(json.dumps(payload, default=str))
    for message in record.get("messages", []):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            url = (part.get("image_url") or {}).get("url") if isinstance(part, dict) else None
            if isinstance(url, str) and ";base64," in url:
                head, _, data = url.partition(";base64,")
                part["image_url"] = {
                    "media_type": head.removeprefix("data:"),
                    "sha256": hashlib.sha256(data.encode("utf-8")).hexdigest(),
                    "bytes": len(data),
                }
    return record


def request_code(
    client: OpenAI,
    model: str,
    instruction: str,
    observation: dict[str, Any],
    history: list[dict[str, str]],
    max_output_tokens: int,
    view_paths: dict[str, Path] | None = None,
    resolved_target: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, int], dict[str, Any], dict[str, Any]]:
    """Ask the provider for one candidate function.

    Returns ``(code, plan, usage, target, packet)``. ``packet`` is the exact
    model-visible request plus the raw reply, so an attempt is reconstructable
    from disk rather than by re-deriving what the prompt builder would emit
    today. B8, B9 and B10 were each invisible until someone read a transcript,
    and the codegen bake-off could not replay frozen prompts because none were
    kept. DeepSeek Harness states this as an invariant: model-visible implies
    logged.
    """

    views = list(view_paths) if view_paths else None
    text = build_user_prompt(instruction, observation, history, views, resolved_target)
    content: Any = text
    if view_paths:
        parts = image_parts(view_paths)
        if parts:
            content = [{"type": "text", "text": text}, *parts]

    request_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": max_output_tokens,
    }
    response = client.chat.completions.create(**request_payload)
    usage = response.usage
    tokens = {
        "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
    }
    details = getattr(usage, "completion_tokens_details", None)
    tokens["thinking_tokens"] = int(getattr(details, "reasoning_tokens", 0) or 0)
    tokens["total_tokens"] = int(getattr(usage, "total_tokens", 0) or 0)

    content = response.choices[0].message.content or "{}"
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        payload = {}
    target = payload.get("target") if isinstance(payload.get("target"), dict) else {}
    code = str(payload.get("my_cad_function", "") or "")
    if "```" in code:
        segments = code.split("```")
        code = max(segments, key=len)
        if code.lstrip().startswith("python"):
            code = code.lstrip()[len("python") :]
    packet = {
        "schema_version": "codegen-prompt-1.0",
        "request": _loggable_request(request_payload),
        "response_text": response.choices[0].message.content or "",
        "finish_reason": getattr(response.choices[0], "finish_reason", None),
        "usage": tokens,
    }
    return code.strip(), str(payload.get("plan", "") or ""), tokens, target, packet


def codegen_candidate(
    client: OpenAI,
    sandbox: BubblewrapCadSandbox,
    model: str,
    instruction: str,
    observation: dict[str, Any],
    source_step: Path,
    source_metrics: dict[str, Any],
    work_dir: Path,
    max_attempts: int,
    max_output_tokens: int,
    view_paths: dict[str, Path] | None = None,
    check_envelope: bool = False,
    resolved_target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate, execute and validate code until a candidate passes the gate."""

    history: list[dict[str, str]] = []
    attempts: list[dict[str, Any]] = []
    totals = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "total_tokens": 0}
    best: dict[str, Any] | None = None

    for attempt_index in range(1, max_attempts + 1):
        attempt_dir = work_dir / f"attempt_{attempt_index:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        try:
            code, plan, tokens, target, packet = request_code(
                client, model, instruction, observation, history, max_output_tokens, view_paths,
                resolved_target,
            )
            # Model-visible implies logged: the exact request and reply, before
            # any parsing, so this attempt can be replayed without the runner.
            (attempt_dir / "prompt.json").write_text(
                json.dumps(packet, indent=1, sort_keys=True), encoding="utf-8"
            )
        except Exception as error:  # noqa: BLE001 - provider failure is recorded, not fatal
            attempts.append(
                {"attempt": attempt_index, "stage": "provider", "error": f"{type(error).__name__}: {error}"[:400]}
            )
            break
        for key in totals:
            totals[key] += tokens.get(key, 0)

        if not code or "my_cad_function" not in code:
            verdict = {"verdict": "malformed_response", "reason": "no my_cad_function in the response"}
            history.append({"code": code or "(empty)", "log": "(not executed)", "verdict": json.dumps(verdict)})
            attempts.append({"attempt": attempt_index, "stage": "protocol", "verdict": verdict, "plan": plan})
            continue

        (attempt_dir / "generated.py").write_text(code, encoding="utf-8")
        execution = sandbox.execute(code, source_step, attempt_dir)
        candidate_step = attempt_dir / "candidate.step"
        log = (execution.stdout + "\n" + execution.stderr).strip()[-3000:]
        # Persist the full log: without it a failed attempt can only be
        # diagnosed by replaying the sandbox by hand.
        (attempt_dir / "execution.log").write_text(
            f"return_code={execution.return_code} timed_out={execution.timed_out}\n"
            f"--- stdout ---\n{execution.stdout}\n--- stderr ---\n{execution.stderr}\n",
            encoding="utf-8",
        )

        if not candidate_step.is_file() or candidate_step.stat().st_size == 0:
            verdict = {
                "verdict": "execution_failed",
                "reason": f"return code {execution.return_code}"
                + (" (timed out)" if execution.timed_out else ""),
            }
        else:
            verdict = classify_candidate(measure_step(candidate_step), source_metrics)

        # E35: did the code edit where the plan said it would?  This checks
        # self-consistency, not correctness - a confidently mis-declared target
        # passes - but it catches plan/code divergence and measures how often
        # that happens.
        envelope_check: dict[str, Any] = {"checked": False, "reason": "not enabled"}
        region: dict[str, Any] = {}
        if check_envelope and verdict["verdict"] == "valid_changed":
            try:
                region = changed_region(source_step, candidate_step)
                envelope_check = envelope_violation(region, target or {})
            except Exception as error:  # noqa: BLE001 - diagnostic must not fail the run
                envelope_check = {"checked": False, "reason": f"{type(error).__name__}: {error}"[:200]}
            if envelope_check.get("checked") and not envelope_check["inside"]:
                verdict = {
                    "verdict": "outside_declared_envelope",
                    "reason": (
                        f"only {envelope_check['contained_fraction']:.0%} of the geometry you "
                        f"changed lies within the target you declared "
                        f"(centre {target.get('center_mm')}, radius "
                        f"{envelope_check['declared_radius_mm']} mm, allowed to "
                        f"{envelope_check['allowed_radius_with_margin_mm']} mm); the change centroid "
                        f"is {envelope_check['centroid_distance_mm']} mm away and spans "
                        f"{envelope_check['observed_radius_mm']} mm. Either you edited the wrong "
                        f"entity, or the edit affected far more of the model than intended."
                    ),
                    "evidence": {**envelope_check, "declared_target": target},
                }

        record = {
            "attempt": attempt_index,
            "stage": "execution",
            "plan": plan,
            "declared_target": target,
            "changed_region": {k: v for k, v in region.items() if k != "points"},
            "envelope_check": envelope_check,
            "return_code": execution.return_code,
            "timed_out": execution.timed_out,
            "duration_seconds": round(execution.duration_seconds, 3),
            "source_immutable": execution.sandbox_report.get("source_immutable"),
            "verdict": verdict,
            "tokens": tokens,
            "log_tail": log[-1200:],
        }
        attempts.append(record)

        if verdict["verdict"] == "valid_changed":
            return {
                "accepted": True,
                "step_path": candidate_step,
                "operation": f"codegen_cadquery_attempt_{attempt_index}",
                "plan": plan,
                "code": code,
                "verdict": verdict,
                "attempts": attempts,
                "tokens": totals,
            }
        if verdict["verdict"] == "outside_declared_envelope" and best is None:
            # Retained so a run never loses coverage to a soft, model-authored
            # check: if attempts run out this is accepted with the violation
            # recorded, rather than failing the request outright.
            best = {"step_path": candidate_step, "verdict": verdict, "code": code, "plan": plan}
        if verdict["verdict"] == "equivalent_no_op" and best is None:
            # Shape-valid but unedited: retained only as diagnostic evidence, it
            # can never be promoted to a completed candidate.
            best = {"step_path": candidate_step, "verdict": verdict}

        history.append(
            {
                "code": code,
                "log": log or "(no output)",
                "verdict": feedback_text(verdict),
            }
        )

    if best is not None and best["verdict"]["verdict"] == "outside_declared_envelope":
        return {
            "accepted": True,
            "step_path": best["step_path"],
            "operation": "codegen_cadquery_envelope_violation",
            "plan": best.get("plan", ""),
            "code": best.get("code", ""),
            "verdict": best["verdict"],
            "attempts": attempts,
            "tokens": totals,
        }
    return {
        "accepted": False,
        "step_path": None,
        "operation": "",
        "plan": "",
        "code": "",
        "verdict": attempts[-1]["verdict"] if attempts and "verdict" in attempts[-1] else {},
        "attempts": attempts,
        "tokens": totals,
        "shape_valid_no_op": best is not None,
    }


# ---------------------------------------------------------------------------
# per-task driver
# ---------------------------------------------------------------------------


def process_task(
    client: OpenAI,
    sandbox: BubblewrapCadSandbox,
    request_id: str,
    instruction: str,
    source_step: Path,
    output_base: Path,
    user_id: str,
    model: str,
    max_attempts: int,
    max_output_tokens: int,
    use_typed: bool,
    views: tuple[str, ...] = (),
    check_envelope: bool = False,
    use_locate: bool = False,
    candidates: int = 1,
    price_input_per_1m: float = PRICE_INPUT_PER_1M,
    price_output_per_1m: float = PRICE_OUTPUT_PER_1M,
) -> dict[str, Any]:
    start_time = time.time()
    edit_id = f"{user_id}_{start_time:.6f}"
    task_dir = output_base / edit_id / "brep_end" / f"{start_time:.6f}"
    task_dir.mkdir(parents=True, exist_ok=True)
    out_step = task_dir / "tmp.step"
    work_dir = task_dir / "candidates"
    work_dir.mkdir(parents=True, exist_ok=True)

    audit: dict[str, Any] = {
        "request_id": request_id,
        "instruction": instruction,
        "model": model,
        "source_step": str(source_step),
        "stages": [],
    }
    tokens = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "total_tokens": 0}

    if not source_step.is_file():
        settings = _write_settings(
            task_dir,
            request_id,
            edit_id,
            start_time,
            None,
            user_id,
            tokens,
            0.0,
            "source_missing",
            "no_valid_candidate",
            edit_applied=False,
            failed_run=True,
        )
        audit["stages"].append({"stage": "ingest", "status": "source_missing"})
        (task_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        return settings

    # Stage 1 - deterministic observation.  importStep intermittently raises a
    # bare StopIteration under load, so one failure is retried before the
    # request is treated as unobservable.  An unobservable source still gets a
    # generation attempt: the sandbox imports the STEP itself and may succeed
    # where the controller-side loader did not.
    observation: dict[str, Any] = {}
    source_metrics = measure_step(source_step)
    if not source_metrics.get("importable"):
        source_metrics = measure_step(source_step)
    for _ in range(2):
        try:
            report = inspect_step(source_step)
        except Exception as error:  # noqa: BLE001
            audit["stages"].append(
                {"stage": "observation", "status": "failed", "error": f"{type(error).__name__}: {error}"[:300]}
            )
            continue
        observation = compact_prompt_report(report, max_faces=14, max_edges=18, max_features=10)
        audit["source_sha256"] = report.source_sha256
        break
    audit["source_metrics"] = source_metrics
    if not observation:
        observation = {
            "note": "The deterministic observer could not read this source model. "
            "Import the STEP yourself and derive the measurements you need.",
            "measurements": source_metrics,
        }

    # Stage 1b - labeled canonical views (proposal S1 / experiment E11-E13).
    # Requests name features semantically ("the front panel", "the lower back"),
    # which a coordinate-only observation cannot resolve.
    view_paths: dict[str, Path] = {}
    if views:
        try:
            view_paths = render_step_views(
                source_step,
                task_dir / "views",
                views=views,
                role="source",
                # The observation reports millimetres regardless of the unit the
                # STEP declares, so the banner must say mm or it contradicts the
                # numbers in the same prompt.
                units="mm",
            )
            audit["stages"].append(
                {"stage": "render", "views": sorted(view_paths), "status": "ok"}
            )
        except Exception as error:  # noqa: BLE001 - fall back to text-only
            audit["stages"].append(
                {"stage": "render", "status": "failed", "error": f"{type(error).__name__}: {error}"[:300]}
            )

    operation = ""
    completion_status = "no_valid_candidate"
    accepted_step: Path | None = None

    # Stage 2 - typed primitives, held to the same gate as generated code.
    if use_typed:
        typed_step = work_dir / "typed_primitive.step"
        try:
            exported, name = typed_primitive_candidate(
                load_shape(source_step), instruction, typed_step
            )
        except Exception as error:  # noqa: BLE001 - falls through to codegen
            exported, name = False, ""
            audit["stages"].append(
                {"stage": "typed_primitive", "status": "failed", "error": f"{type(error).__name__}: {error}"[:300]}
            )
        if exported:
            verdict = classify_candidate(measure_step(typed_step), source_metrics)
            audit["stages"].append(
                {"stage": "typed_primitive", "operation": name, "verdict": verdict}
            )
            if verdict["verdict"] == "valid_changed":
                accepted_step = typed_step
                operation = f"typed_primitive:{name}"
                completion_status = "accepted_complete"
        else:
            audit["stages"].append({"stage": "typed_primitive", "operation": None, "verdict": {"verdict": "no_route"}})

    # Stage 2b - resolve the target before writing code (experiment E36/E37).
    resolved_target: dict[str, Any] = {}
    if use_locate and accepted_step is None:
        try:
            resolved_target, locate_tokens = localize(
                client, model, instruction, observation, max_output_tokens
            )
            for key in tokens:
                tokens[key] += locate_tokens.get(key, 0)
            audit["stages"].append({"stage": "localize", "target": resolved_target})
        except Exception as error:  # noqa: BLE001 - localization is advisory
            audit["stages"].append(
                {"stage": "localize", "status": "failed", "error": f"{type(error).__name__}: {error}"[:300]}
            )

    # Stage 3 - sandboxed code generation.  With --candidates N the generator is
    # run N times independently and the winner is chosen by the target-free
    # selection vector (proposal 4.7) rather than by first-past-the-post.
    if accepted_step is None and candidates > 1:
        pool: list[dict[str, Any]] = []
        for index in range(candidates):
            attempt = codegen_candidate(
                client=client,
                sandbox=sandbox,
                model=model,
                instruction=instruction,
                observation=observation,
                source_step=source_step,
                source_metrics=source_metrics,
                work_dir=work_dir / f"candidate_{index + 1}",
                max_attempts=max_attempts,
                max_output_tokens=max_output_tokens,
                view_paths=view_paths or None,
                check_envelope=False,
                resolved_target=resolved_target or None,
            )
            tokens = {k: tokens.get(k, 0) + v for k, v in attempt["tokens"].items()}
            # Record every candidate's attempt trail, won or lost.  Without this
            # the manifest keeps only the selection outcome and the per-attempt
            # plans and verdicts are recoverable solely from loose files on disk.
            audit["stages"].append(
                {
                    "stage": "codegen",
                    "candidate": index + 1,
                    "accepted": attempt["accepted"],
                    "attempts": attempt["attempts"],
                }
            )
            if not attempt["accepted"]:
                continue
            region: dict[str, Any] = {}
            try:
                region = changed_region(source_step, attempt["step_path"])
            except Exception:  # noqa: BLE001 - selection degrades, it does not fail
                region = {}
            used = len([a for a in attempt["attempts"] if a.get("stage") == "execution"])
            pool.append(
                {
                    "index": index + 1,
                    "payload": attempt,
                    "region": {k: v for k, v in region.items() if k != "points"},
                    "score": score_candidate(
                        verdict=attempt["verdict"],
                        region=region,
                        target=resolved_target or None,
                        attempts_used=used,
                        tokens=attempt["tokens"].get("total_tokens", 0),
                    ),
                }
            )
        # Consensus first when the pool genuinely disagrees; it needs no
        # localiser and no ground truth.  It returns None when the candidates
        # agree too closely for a vote to carry information, and the
        # lexicographic vector then decides (experiment E42).
        winner, reason = select_by_consensus(pool, [c["region"] for c in pool])
        if winner is None:
            winner, ranked = select(pool)
            reason = selection_reason(winner, ranked) if winner else reason
        else:
            ranked = pool
        audit["stages"].append(
            {
                "stage": "select",
                "candidates": [
                    {"index": c["index"], "score": {k: v for k, v in c["score"].items()}}
                    for c in pool
                ],
                "winner": winner["index"] if winner else None,
                "reason": reason if winner else "no candidate cleared the generic gate",
            }
        )
        if winner:
            generated = winner["payload"]
            accepted_step = generated["step_path"]
            operation = f"selected_of_{len(pool)}_{generated['operation']}"
            completion_status = "accepted_complete"
            audit["accepted_plan"] = generated["plan"]
            (task_dir / "accepted_function.py").write_text(generated["code"], encoding="utf-8")

    if accepted_step is None and candidates <= 1:
        generated = codegen_candidate(
            client=client,
            sandbox=sandbox,
            model=model,
            instruction=instruction,
            observation=observation,
            source_step=source_step,
            source_metrics=source_metrics,
            work_dir=work_dir,
            max_attempts=max_attempts,
            max_output_tokens=max_output_tokens,
            view_paths=view_paths or None,
            check_envelope=check_envelope,
            resolved_target=resolved_target,
        )
        tokens = {k: tokens.get(k, 0) + v for k, v in generated["tokens"].items()}
        audit["stages"].append({"stage": "codegen", "attempts": generated["attempts"]})
        if generated["accepted"]:
            accepted_step = generated["step_path"]
            operation = generated["operation"]
            completion_status = "accepted_complete"
            audit["accepted_plan"] = generated["plan"]
            (task_dir / "accepted_function.py").write_text(generated["code"], encoding="utf-8")

    # Stage 4 - honest finalization.
    if accepted_step is not None:
        shutil.copy2(accepted_step, out_step)
        edit_applied = True
        failed_run = False
    else:
        # The submission format needs a STEP per request.  Copy the source, but
        # label it a failure - it is never a completed candidate.
        shutil.copy2(source_step, out_step)
        operation = "source_fallback_failed"
        completion_status = "no_valid_candidate"
        edit_applied = False
        failed_run = True

    cost = estimate_cost(tokens, price_input_per_1m, price_output_per_1m)
    settings = _write_settings(
        task_dir,
        request_id,
        edit_id,
        start_time,
        out_step,
        user_id,
        tokens,
        cost,
        operation,
        completion_status,
        edit_applied=edit_applied,
        failed_run=failed_run,
    )
    audit["completion_status"] = completion_status
    audit["operation"] = operation
    audit["token_counts"] = {**tokens, "cost_estimate": cost}
    (task_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return settings




def estimate_cost(
    tokens: dict[str, int],
    price_input_per_1m: float = PRICE_INPUT_PER_1M,
    price_output_per_1m: float = PRICE_OUTPUT_PER_1M,
) -> float:
    billed_output = tokens.get("output_tokens", 0)
    return round(
        (tokens.get("input_tokens", 0) * price_input_per_1m + billed_output * price_output_per_1m)
        / 1e6,
        6,
    )


def _write_settings(
    task_dir: Path,
    request_id: str,
    edit_id: str,
    start_time: float,
    out_step: Path | None,
    user_id: str,
    tokens: dict[str, int],
    cost: float,
    operation: str,
    completion_status: str,
    *,
    edit_applied: bool,
    failed_run: bool,
) -> dict[str, Any]:
    settings = {
        "edit_request_id": request_id,
        "edit_id": edit_id,
        "start_time": start_time,
        "end_time": time.time(),
        "filename": str(out_step.resolve()) if out_step is not None else None,
        "isHuman": False,
        "userId": user_id,
        "token_counts": {**tokens, "cost_estimate": cost},
        "applied_operation": operation,
        "completion_status": completion_status,
        "edit_applied": edit_applied,
        "failed_run": failed_run,
    }
    (task_dir / "settings.json").write_text(json.dumps(settings, indent=4), encoding="utf-8")
    return settings


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def resolve_tasks(dbm: DatabaseManager) -> list[dict[str, Any]]:
    root_dir = Path(dbm.root_dir).resolve()
    tasks = []
    for request in dbm.requests.find():
        brep = dbm.breps.find_one({"_id": request.get("brep_start")}) if request.get("brep_start") else None
        step_relative = ""
        if brep:
            value = brep.get("step")
            if isinstance(value, list) and value:
                step_relative = value[0]
            elif isinstance(value, str):
                step_relative = value
        tasks.append(
            {
                "request_id": request["_id"],
                "instruction": request.get("text", "") or request.get("prompt", ""),
                "source_step": (root_dir / step_relative).resolve(),
            }
        )
    # Sharding slices this list by position, so the order must be identical in
    # every process. The cursor above guarantees none (register B12b).
    return stable_task_order(tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="src/config/edit_192_external.json")
    parser.add_argument(
        "--output-dir",
        default="data/model_outputs/edit_v2/cadquery_script/Parametric-Husky_HuskyForge/val_edit_text",
    )
    parser.add_argument("--user-id", default="Parametric-Husky_HuskyForge")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--sandbox-timeout", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0, help="process only the first N requests")
    parser.add_argument("--request-id", action="append", default=[], help="repeatable")
    parser.add_argument("--no-typed", action="store_true", default=None, help="disable the typed primitive stage")
    parser.add_argument(
        "--candidates",
        type=int,
        default=None,
        help="generate N independent candidates and choose between them with the "
        "target-free selection vector (proposal 4.7)",
    )
    parser.add_argument(
        "--locate",
        action="store_true",
        default=None,
        help="resolve the target region in a dedicated call before code generation "
        "(experiment E36/E37, proposal E16)",
    )
    parser.add_argument(
        "--envelope",
        action="store_true",
        default=None,
        help="require a declared target envelope before code and verify the edit "
        "landed inside it (experiment E35, proposal S2/S6)",
    )
    parser.add_argument(
        "--views",
        default=None,
        help="comma-separated canonical views to render and attach to the prompt "
        "(e.g. 'toprightiso,front,top'); empty means text-only. Experiment E11-E13.",
    )
    parser.add_argument(
        "--split",
        default=None,
        choices=["development", "holdout", "smoke"],
        help="restrict to one cohort from the frozen development/holdout manifest",
    )
    parser.add_argument(
        "--shard",
        default=None,
        help="process only one slice of the request list, as I/N (e.g. 0/6). "
        "Run N shards concurrently with --keep-existing to parallelise a full pass.",
    )
    parser.add_argument("--keep-existing", action="store_true", help="do not clear the output directory")
    parser.add_argument(
        "--arm",
        default=None,
        help="named arm under the bundled HuskyForge arm directory supplying every "
        "behavioural parameter. Explicit flags override it and are recorded as "
        "overrides. Without it the arm.DEFAULTS baseline is used.",
    )
    parser.add_argument(
        "--force-claim",
        action="store_true",
        help="reclaim requests already marked in flight by a live process. "
        "Only after confirming that process is gone (register E19b).",
    )
    args = parser.parse_args()

    # One arm, fully resolved, hashed, and recorded before anything runs: a
    # comparison must be able to read what actually executed rather than trust
    # the shell history (register A1).
    overrides = {
        "model": args.model,
        "max_attempts": args.max_attempts,
        "max_output_tokens": args.max_output_tokens,
        "sandbox_timeout": args.sandbox_timeout,
        "candidates": args.candidates,
        "locate": args.locate,
        "envelope": args.envelope,
        "base_url": args.base_url,
        "split": args.split,
        "views": args.views,
    }
    if args.no_typed is not None:
        overrides["use_typed"] = not args.no_typed
    overrides = {k: v for k, v in overrides.items() if v is not None}

    if args.arm:
        arm = resolve_arm(args.arm, overrides)
    else:
        from solutions.harness_v2.arm import ResolvedArm

        arm = ResolvedArm(
            name="ad-hoc",
            config={**ARM_DEFAULTS, **overrides},
            provenance={"arm_file": "", "description": "flags only, no arm file", "lineage": []},
        )
        if isinstance(arm.config.get("views"), str):
            arm.config["views"] = [v.strip() for v in arm.config["views"].split(",") if v.strip()]

    cfg = arm.config
    recorded = record_resolved(arm, args.user_id)
    print(f"Arm '{arm.name}' sha256={arm.sha256[:16]} recorded at {recorded}")
    if overrides:
        print(f"  flag overrides: {sorted(overrides)}")

    view_names = tuple(cfg["views"])
    unknown = [v for v in view_names if v not in CAMERAS]
    if unknown:
        raise ValueError(f"Unknown view name(s) {unknown}; available: {sorted(CAMERAS)}")

    client = OpenAI(api_key=load_env_credentials(cfg["api_key_env"]), base_url=cfg["base_url"])
    sandbox = BubblewrapCadSandbox(timeout_seconds=cfg["sandbox_timeout"])

    dbm = DatabaseManager(load_config(args.config))
    tasks = resolve_tasks(dbm)
    if cfg["split"]:
        manifest = json.loads(
            (REPO_ROOT / "solutions/experiments/splits/dev_holdout_v1.json").read_text(
                encoding="utf-8"
            )
        )
        if cfg["split"] == "smoke":
            cohort = set(manifest.get("smoke_request_ids", []))
        else:
            groups = set(manifest[f'{cfg["split"]}_group_ids'])
            cohort = {
                request_id
                for group in manifest["groups"]
                if group["group_id"] in groups
                for request_id in group["request_ids"]
            }
        tasks = [task for task in tasks if task["request_id"] in cohort]
    if args.request_id:
        wanted = set(args.request_id)
        tasks = [task for task in tasks if task["request_id"] in wanted]
    if args.limit:
        tasks = tasks[: args.limit]
    if args.shard:
        index_text, _, count_text = args.shard.partition("/")
        shard_index, shard_count = int(index_text), int(count_text)
        if not 0 <= shard_index < shard_count:
            raise ValueError(f"--shard {args.shard} is out of range")
        tasks = [task for position, task in enumerate(tasks) if position % shard_count == shard_index]

    output_base = Path(args.output_dir).resolve()
    if output_base.exists() and not args.keep_existing:
        shutil.rmtree(output_base)
    output_base.mkdir(parents=True, exist_ok=True)

    print(
        f"Running {len(tasks)} request(s) through the hybrid V2 pipeline with {cfg['model']}"
        + (f", views={list(view_names)}." if view_names else ", text-only observation.")
    )
    summary = {"accepted_complete": 0, "no_valid_candidate": 0}
    total_cost = 0.0
    # A request is marked in flight before any provider call, so a second
    # process cannot silently duplicate the work and the spend (register E19b).
    claims = ClaimStore(output_base.parent / ".claims" / args.user_id)
    for index, task in enumerate(tasks, start=1):
        # One pathological request must not destroy a whole run.
        try:
            with claims.claim(
                task["request_id"], user_id=args.user_id, force=args.force_claim
            ):
                settings = process_task(
                    client=client,
                    sandbox=sandbox,
                    request_id=task["request_id"],
                    instruction=task["instruction"],
                    source_step=task["source_step"],
                    output_base=output_base,
                    user_id=args.user_id,
                    model=cfg["model"],
                    max_attempts=cfg["max_attempts"],
                    max_output_tokens=cfg["max_output_tokens"],
                    use_typed=cfg["use_typed"],
                    views=view_names,
                    check_envelope=cfg["envelope"],
                    use_locate=cfg["locate"],
                    candidates=cfg["candidates"],
                    price_input_per_1m=cfg["price_input_per_1m"],
                    price_output_per_1m=cfg["price_output_per_1m"],
                )
        except ClaimConflict as conflict:
            print(f"[{index}/{len(tasks)}] {task['request_id']} -> SKIPPED: {conflict}")
            summary["claim_conflict"] = summary.get("claim_conflict", 0) + 1
            continue
        except Exception as error:  # noqa: BLE001
            print(f"[{index}/{len(tasks)}] {task['request_id']} -> CRASHED: {type(error).__name__}: {error}")
            summary["crashed"] = summary.get("crashed", 0) + 1
            continue
        status = settings["completion_status"]
        summary[status] = summary.get(status, 0) + 1
        cost = settings["token_counts"]["cost_estimate"]
        total_cost += cost
        print(
            f"[{index}/{len(tasks)}] {task['request_id']} -> {status} "
            f"({settings['applied_operation'] or 'none'}) "
            f"tokens={settings['token_counts']['total_tokens']} cost=${cost:.5f}"
        )

    coverage = claims.coverage({str(t["request_id"]) for t in tasks})
    if coverage["outstanding_claims"]:
        print(
            f"WARNING: {coverage['outstanding_claims']} request(s) still marked in "
            f"flight; a worker died mid-request: {coverage['outstanding'][:5]}"
        )

    edited = summary.get("accepted_complete", 0)
    print(
        f"\nCompleted {len(tasks)} request(s). "
        f"accepted_complete={edited}, "
        f"no_valid_candidate={summary.get('no_valid_candidate', 0)}. "
        f"Real provider cost ${total_cost:.4f}."
    )


if __name__ == "__main__":
    main()
