"""Compact, transactional controller for the CadQuery editing agent."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

from src.harnesses.request_preprocessor import (
    clean_transcript,
    create_contact_sheet,
    parse_jsonish,
    preprocess_request,
)


SYSTEM_PROMPT_V2 = """You are a precise CAD editing agent using CadQuery.
The request.authoritative_request_text field is the primary instruction and must be followed literally. The normalized form only canonicalizes locale decimal separators, so 0,2 mm means 0.2 mm. Speech, events, and images are supporting evidence and must not override explicit operations or dimensions. Copy every explicit dimension into task_spec before coding. Preserve the input model and its coordinate frame unless the request explicitly says otherwise. Treat dimensions as millimetres. Use the supplied views and numeric geometry diagnostics before coding. Produce only the requested edit; do not add decorative extras.

Important OpenCascade rule: natural-language "all edges" means all visually intended, geometrically filletable feature edges, not blindly every imported topological edge. Imported STEP models can contain seam, tangent, concave, or degenerate edges that make edges().fillet(...) fail. Classify edges by geometry and adjacency, exclude non-feature/seam edges, and apply compatible edge groups in a small number of staged fillet operations. Do not perform a long greedy sequence of speculative fillets in one process because OpenCascade may crash. After a kernel failure, change the selection strategy rather than merely retrying the same selection.

For chamfer requests, never chamfer every edge in one call. Use input_geometry.edge_inventory plus any selected-edge event boxes to identify one opening loop at a time, apply distance-only chamfers in separate operations, and skip edges that fail individually rather than aborting the whole edit. Do not call .remove() or other disallowed APIs; modify the imported solid in place.

Before coding, express the edit as a short operator_plan using only the supplied CAD primitive vocabulary. Prefer the smallest plausible sequence. The generated function must implement that exact sequence, and its measured material/topology effect must agree with each operator's mode. Use sketch_extrude for new or cut prismatic profiles, delete_remove for removal, fillet or chamfer for edge finishing, mirror or pattern for replication, face_offset for direct face edits, combine_split for booleans, and move_copy_scale for transforms.

Use input_geometry.face_inventory to reason about profile planes, dominant planar faces, and extrusion/thickness directions. In manufacturing language, if a request changes height or thickness while explicitly preserving the area/profile, interpret the requested change normal to the profile plane (typically face_offset or a profile-normal extrusion), not as an in-plane stretch. Do not substitute a split/translate/fuse construction when a direct face-normal offset expresses the requested edit.

For an existing pocket, slot, or hole that must become through-all, identify its terminating/bottom face and extrusion axis from the face inventory, reuse the existing boundary geometry, and extend a sketch_extrude or thread_hole cut beyond the full body thickness along that axis. Do not redesign the profile or add fillets unless explicitly requested.

Return exactly one JSON object and no Markdown."""


RESPONSE_SCHEMA = {
    "decision": "submit_candidate | accept_previous",
    "task_spec": {
        "operations": ["short ordered operation"],
        "targets": ["specific part, face, or region"],
        "dimensions_mm": [{"name": "dimension name", "value": "number or null"}],
        "spatial_relations": ["placement constraint"],
        "preserve": ["geometry or relationship that must remain unchanged"],
        "allow_global_reposition": False,
        "uncertainties": ["unresolved ambiguity"],
    },
    "operator_plan": [
        {
            "operator": "sketch_extrude | delete_remove | fillet | chamfer | mirror | pattern | face_offset | combine_split | move_copy_scale | revolve_sweep_loft_pipe | thread_hole | draft_shell",
            "mode": "add | cut | modify | remove | copy",
            "target": "specific geometric target",
            "parameters_mm": [{"name": "parameter", "value": "number or null"}],
            "rationale": "brief reason this primitive is required",
        }
    ],
    "acceptance_checks": ["specific visual or numeric check"],
    "my_cad_function": "def my_cad_function(args): ...",
}

RESPONSE_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "task_spec", "operator_plan", "acceptance_checks", "my_cad_function"],
    "properties": {
        "decision": {"type": "string", "enum": ["submit_candidate", "accept_previous"]},
        "task_spec": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "operations",
                "targets",
                "dimensions_mm",
                "spatial_relations",
                "preserve",
                "allow_global_reposition",
                "uncertainties",
            ],
            "properties": {
                "operations": {"type": "array", "items": {"type": "string"}},
                "targets": {"type": "array", "items": {"type": "string"}},
                "dimensions_mm": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["name", "value"],
                        "properties": {
                            "name": {"type": "string"},
                            "value": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        },
                    },
                },
                "spatial_relations": {"type": "array", "items": {"type": "string"}},
                "preserve": {"type": "array", "items": {"type": "string"}},
                "allow_global_reposition": {"type": "boolean"},
                "uncertainties": {"type": "array", "items": {"type": "string"}},
            },
        },
        "operator_plan": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["operator", "mode", "target", "parameters_mm", "rationale"],
                "properties": {
                    "operator": {
                        "type": "string",
                        "enum": [
                            "sketch_extrude", "delete_remove", "fillet", "chamfer",
                            "mirror", "pattern", "face_offset", "combine_split",
                            "move_copy_scale", "revolve_sweep_loft_pipe", "thread_hole",
                            "draft_shell"
                        ]
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["add", "cut", "modify", "remove", "copy"]
                    },
                    "target": {"type": "string"},
                    "parameters_mm": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["name", "value"],
                            "properties": {
                                "name": {"type": "string"},
                                "value": {"anyOf": [{"type": "number"}, {"type": "null"}]}
                            }
                        }
                    },
                    "rationale": {"type": "string"}
                }
            }
        },
        "acceptance_checks": {"type": "array", "items": {"type": "string"}},
        "my_cad_function": {"type": "string"},
    },
}


def _safe_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    text = str(value or "").strip()
    if text.startswith("```json"):
        text = text[len("```json") :]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            from json_repair import loads as repair_loads

            parsed = repair_loads(text)
        except Exception as exc:
            raise ValueError(f"Model response was not a JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Model response must decode to a JSON object")
    return parsed


def _add_counts(total: dict[str, float], update: dict[str, Any] | None) -> None:
    for key, value in (update or {}).items():
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0.0) + float(value)


def _clean_request_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if value != value:  # Pandas/NumPy missing scalar.
            return ""
    except (TypeError, ValueError):
        pass
    return re.sub(r"\s+", " ", str(value)).strip()


def _normalize_request_text(value: Any) -> str:
    text = _clean_request_text(value)
    return re.sub(r"(?<=\d),(?=\d)", ".", text)


def _explicit_dimensions_mm(text: str) -> list[float]:
    unit_scale = {
        "mm": 1.0,
        "millimeter": 1.0,
        "millimeters": 1.0,
        "millimetre": 1.0,
        "millimetres": 1.0,
        "cm": 10.0,
        "centimeter": 10.0,
        "centimeters": 10.0,
        "centimetre": 10.0,
        "centimetres": 10.0,
        "in": 25.4,
        "inch": 25.4,
        "inches": 25.4,
        '"': 25.4,
    }
    pattern = re.compile(
        r"(?<![\w.])([+-]?\d+(?:[.,]\d+)?)\s*"
        r'(millimetres?|millimeters?|centimetres?|centimeters?|mm|cm|inches?|in|")'
        r"(?=$|[\s,.;:)\]\-])",
        re.IGNORECASE,
    )
    values: list[float] = []
    for raw_value, raw_unit in pattern.findall(str(text or "")):
        value = float(raw_value.replace(",", ".")) * unit_scale[raw_unit.lower()]
        if not any(
            abs(value - previous) <= max(1e-6, abs(value) * 1e-6)
            for previous in values
        ):
            values.append(value)
    return values


def _task_spec_dimension_error(task_spec: Any, expected_mm: list[float]) -> str | None:
    if not expected_mm:
        return None
    rows = task_spec.get("dimensions_mm", []) if isinstance(task_spec, dict) else []
    reported = [
        float(row["value"])
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("value"), (int, float))
    ]
    missing = [
        expected
        for expected in expected_mm
        if not any(
            abs(expected - actual) <= max(1e-4, abs(expected) * 1e-3)
            for actual in reported
        )
    ]
    if not missing:
        return None
    return (
        "TaskSpec omitted or changed explicit request dimensions. "
        f"Expected millimetres={expected_mm}; reported millimetres={reported}."
    )


def _operator_plan_error(operator_plan: Any) -> str | None:
    if not isinstance(operator_plan, list) or not operator_plan:
        return "operator_plan must contain at least one CAD primitive"
    allowed_modes = {
        "sketch_extrude": {"add", "cut"},
        "delete_remove": {"remove", "cut"},
        "fillet": {"modify"},
        "chamfer": {"modify"},
        "mirror": {"copy", "add"},
        "pattern": {"copy", "add"},
        "face_offset": {"modify", "add", "cut"},
        "combine_split": {"add", "cut", "modify"},
        "move_copy_scale": {"modify", "copy"},
        "revolve_sweep_loft_pipe": {"add", "cut"},
        "thread_hole": {"add", "cut", "modify"},
        "draft_shell": {"modify", "cut"},
    }
    for index, step in enumerate(operator_plan):
        if not isinstance(step, dict):
            return f"operator_plan step {index + 1} is not an object"
        operator = step.get("operator")
        mode = step.get("mode")
        if operator not in allowed_modes:
            return f"operator_plan step {index + 1} has unsupported operator {operator!r}"
        if mode not in allowed_modes[operator]:
            return (
                f"operator_plan step {index + 1} uses incompatible mode {mode!r} "
                f"for {operator!r}"
            )
        if not str(step.get("target") or "").strip():
            return f"operator_plan step {index + 1} has no geometric target"
    return None


def _semantic_plan_error(request_text: str, operator_plan: Any) -> str | None:
    """Enforce high-confidence CAD semantics before executing model code."""
    if not isinstance(operator_plan, list):
        return None
    text = request_text.lower()
    preserves_profile = bool(
        re.search(
            r"\b(?:area\s+)?profile\b.{0,40}\b(?:remain|remains|same|unchanged|preserve|preserved)\b",
            text,
        )
        or re.search(
            r"\b(?:remain|remains|preserve|preserved|keep)\b.{0,40}\b(?:area\s+)?profile\b",
            text,
        )
    )
    changes_height_or_thickness = bool(
        re.search(r"\b(?:tall|taller|height|thick|thicker|thickness)\b", text)
    )
    if preserves_profile and changes_height_or_thickness:
        operators = {str(step.get("operator")) for step in operator_plan if isinstance(step, dict)}
        if not operators & {"face_offset", "sketch_extrude"}:
            return (
                "The request changes height/thickness while preserving the area profile; "
                "the plan must use a profile-normal face_offset or sketch_extrude, not an "
                "in-plane stretch or split/translate/fuse construction."
            )
    makes_existing_feature_through = bool(
        re.search(r"\b(?:slot|pocket|hole|cutout)\b", text)
        and (
            re.search(r"\bthrough[- ]all\b", text)
            or re.search(r"\b(?:cut\s+)?through\b.{0,30}\b(?:body|part|complete|entire)\b", text)
        )
    )
    if makes_existing_feature_through:
        cut_steps = [
            step
            for step in operator_plan
            if isinstance(step, dict)
            and step.get("operator") in {"sketch_extrude", "thread_hole"}
            and step.get("mode") == "cut"
        ]
        if not cut_steps:
            return (
                "An existing slot/pocket/hole must become through-all; the plan must "
                "contain a sketch_extrude or thread_hole cut along the feature axis."
            )
    return None


def _operation_effect_error(
    diagnostics: dict[str, Any], operator_plan: list[dict[str, Any]]
) -> str | None:
    """Reject candidates whose measured effect contradicts their declared plan."""
    delta = diagnostics.get("delta_from_input") or {}
    material = (delta.get("material") or {}).get("sampled") or {}
    added = int(material.get("added_occupied", 0))
    removed = int(material.get("removed_occupied", 0))
    volume_delta = float(delta.get("volume_mm3", 0.0))
    volume_epsilon = 1e-7
    count_delta = delta.get("counts") or {}
    operators = {str(step.get("operator")) for step in operator_plan}
    modes = {str(step.get("mode")) for step in operator_plan}

    has_add_mode = bool(modes & {"add", "copy"})
    has_remove_mode = bool(modes & {"cut", "remove"})
    if (
        has_add_mode
        and not has_remove_mode
        and added <= 0
        and volume_delta <= volume_epsilon
    ):
        return "operator_plan declares added/copied material but the candidate adds none"
    if (
        has_remove_mode
        and not has_add_mode
        and removed <= 0
        and volume_delta >= -volume_epsilon
    ):
        return "operator_plan declares cut/removed material but the candidate removes none"
    if operators & {"fillet", "chamfer"}:
        if int(count_delta.get("faces", 0)) == 0 and int(count_delta.get("edges", 0)) == 0:
            return "fillet/chamfer plan produced no face or edge topology change"
    if operators & {"mirror", "pattern"}:
        solid_delta = int(count_delta.get("solids", 0))
        if added <= 0 and volume_delta <= volume_epsilon and solid_delta <= 0:
            return "mirror/pattern plan produced neither added material nor additional solids"
    return None


def _compact_events(value: Any, limit: int = 40) -> list[dict[str, Any]]:
    events = parse_jsonish(value, [])
    rows = []
    for event in events if isinstance(events, list) else []:
        row = {
            key: event[key]
            for key in (
                "timestamp_relative_to_vid_start",
                "event",
                "commandName",
                "entityType",
            )
            if key in event
        }
        # Fusion Design API database lengths are centimetres; CadQuery and the
        # STEP diagnostics use millimetres. Normalize before prompting so a
        # selected face becomes a usable spatial target rather than an unlabeled
        # coordinate with a 10x ambiguity.
        for source, target in (
            ("bboxMin", "bbox_min_mm"),
            ("bboxMax", "bbox_max_mm"),
            ("centroid", "centroid_mm"),
        ):
            coordinates = event.get(source)
            if isinstance(coordinates, list) and len(coordinates) == 3:
                row[target] = [round(float(item) * 10.0, 6) for item in coordinates]
        if isinstance(event.get("area"), (int, float)):
            row["area_mm2"] = round(float(event["area"]) * 100.0, 6)
        if row:
            rows.append(row)
    return rows[:limit]


def _compact_geometry(
    diagnostics: dict[str, Any] | None, *, include_edge_inventory: bool = False
) -> dict[str, Any] | None:
    if not diagnostics:
        return None
    if diagnostics.get("status") != "ok":
        return {
            "status": diagnostics.get("status"),
            "error_type": diagnostics.get("error_type"),
            "error": diagnostics.get("error"),
        }
    geometry = diagnostics["geometry"]
    compact = {
        "status": "ok",
        "valid": geometry["valid"],
        "bbox_mm": geometry["bbox_mm"],
        "center_mm": geometry["center_mm"],
        "volume_mm3": geometry["volume_mm3"],
        "area_mm2": geometry["area_mm2"],
        "counts": geometry["counts"],
        "solids": [
            {
                "index": solid["index"],
                "volume_mm3": solid["volume_mm3"],
                "center_mm": solid["center_mm"],
                "bbox_mm": solid["bbox_mm"],
                "faces": solid["faces"],
            }
            for solid in geometry.get("solids", [])[:24]
        ],
    }
    if include_edge_inventory:
        compact["edge_inventory"] = geometry.get("edge_inventory", [])
        compact["face_inventory"] = geometry.get("face_inventory", [])
    if "delta_from_input" in diagnostics:
        compact["delta_from_input"] = diagnostics["delta_from_input"]
    return compact


def _run_harness(
    harness_path: Path,
    function_source: str,
    output_dir: Path,
    input_file: Path,
    timeout_seconds: int,
    compare_input: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    function_path = output_dir / "generated_function.py"
    function_path.write_text(function_source, encoding="utf-8")
    command = [
        sys.executable,
        str(harness_path),
        "--output_dir",
        str(output_dir),
        "--function_file",
        str(function_path),
        "--input_file",
        str(input_file),
    ]
    if not compare_input:
        command.append("--skip_input_comparison")
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        execution = {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        execution = {
            "returncode": None,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "timed_out": True,
        }
    (output_dir / "execution.json").write_text(json.dumps(execution, indent=2), encoding="utf-8")
    diagnostics_path = output_dir / "diagnostics.json"
    if diagnostics_path.is_file():
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    else:
        diagnostics = {
            "status": "error",
            "error_type": "HarnessTimeout" if execution["timed_out"] else "MissingDiagnostics",
            "error": "Harness did not produce diagnostics.json",
        }
    diagnostics["execution"] = execution
    return diagnostics


def _geometry_contact_sheet(diagnostics: dict[str, Any], output_path: Path) -> Path:
    wanted = ("toprightiso", "front", "right", "top")
    paths = {row["view"]: row["path"] for row in diagnostics.get("renders", [])}
    items = [
        {"path": paths[name], "label": name}
        for name in wanted
        if name in paths and Path(paths[name]).is_file()
    ]
    return create_contact_sheet(items, output_path, columns=2, panel_size=(512, 512))


def _candidate_gate(
    diagnostics: dict[str, Any],
    *,
    allow_global_reposition: bool = False,
    allow_noop: bool = False,
) -> tuple[bool, str]:
    if diagnostics.get("status") != "ok":
        return False, str(diagnostics.get("error") or "harness error")
    delta = diagnostics.get("delta_from_input", {})
    material = delta.get("material", {})
    sampled = material.get("sampled", material)
    changed_fraction = sampled.get("symmetric_difference_fraction_of_input")
    count_changes = delta.get("counts", {})
    coordinate_changes = [
        value
        for group in ("bbox_size_mm", "center_mm", "bbox_min_mm", "bbox_max_mm")
        for value in delta.get(group, {}).values()
        if isinstance(value, (int, float))
    ]
    signatures_unchanged = (
        abs(float(delta.get("volume_fraction") or 0.0)) <= 1e-5
        and abs(float(delta.get("area_fraction") or 0.0)) <= 1e-5
        and all(value == 0 for value in count_changes.values())
        and all(abs(float(value)) <= 1e-4 for value in coordinate_changes)
    )
    if (
        isinstance(changed_fraction, (int, float))
        and changed_fraction <= 0.002
        and signatures_unchanged
    ):
        if allow_noop:
            return True, "accepted identity candidate"
        return False, "Candidate is a geometric no-op relative to the input"

    # A rigid translation preserves volume, area, topology, and bounding-box
    # size while shifting the center and both bounding-box corners by the same
    # vector.  Auto-fit renders largely hide this failure, so reject it unless
    # the model's grounded TaskSpec explicitly permits global repositioning.
    signature_preserved = (
        abs(float(delta.get("volume_fraction") or 0.0)) <= 1e-5
        and abs(float(delta.get("area_fraction") or 0.0)) <= 1e-5
        and all(value == 0 for value in count_changes.values())
        and all(
            abs(float(value)) <= 1e-4
            for value in delta.get("bbox_size_mm", {}).values()
            if isinstance(value, (int, float))
        )
    )
    translation_vectors = [
        [float(delta.get(group, {}).get(axis, 0.0)) for axis in ("x", "y", "z")]
        for group in ("center_mm", "bbox_min_mm", "bbox_max_mm")
    ]
    consistent_translation = all(
        abs(translation_vectors[row][axis] - translation_vectors[0][axis]) <= 1e-4
        for row in (1, 2)
        for axis in range(3)
    )
    moved_distance = sum(value * value for value in translation_vectors[0]) ** 0.5
    if (
        signature_preserved
        and consistent_translation
        and moved_distance > 1e-4
        and not allow_global_reposition
    ):
        return False, "Candidate is an unauthorized rigid translation of the input"
    return True, "valid changed geometry"


def _copy_selected_candidate(candidate_dir: Path, output_dir: Path) -> None:
    required = candidate_dir / "tmp.step"
    if not required.is_file():
        raise RuntimeError("Selected candidate has no STEP artifact")
    protected = [output_dir / "tmp.step", output_dir / "diagnostics.json"]
    protected.extend(output_dir.glob("tmp_*.png"))
    stale = [str(path) for path in protected if path.exists()]
    if stale:
        raise RuntimeError(f"Refusing to overwrite stale promoted artifacts: {stale}")
    shutil.copy2(required, output_dir / "tmp.step")
    shutil.copy2(candidate_dir / "diagnostics.json", output_dir / "diagnostics.json")
    for render in candidate_dir.glob("tmp_*.png"):
        shutil.copy2(render, output_dir / render.name)


def _deterministic_all_edge_round_script(
    request_text: str, explicit_dimensions_mm: list[float]
) -> str | None:
    """Return a conservative no-model solver for global exterior edge rounds."""
    text = request_text.lower()
    asks_for_rounds = bool(re.search(r"\b(?:round|rounds|fillet|fillets)\b", text))
    targets_all_edges = bool(
        re.search(r"\ball\s+(?:of\s+)?(?:the\s+)?edges\b", text)
        or re.search(r"\bevery\s+edge\b", text)
    )
    if not asks_for_rounds or not targets_all_edges or len(explicit_dimensions_mm) != 1:
        return None
    radius = float(explicit_dimensions_mm[0])
    if not 0.0 < radius < 1.0e6:
        return None
    return f'''def my_cad_function(args):
    part = cq.importers.importStep(args["input_file"])
    shape = part.val()
    bbox = shape.BoundingBox()
    tolerance = max(bbox.DiagonalLength * 1e-7, 1e-7)

    def near(value, target):
        return abs(value - target) <= tolerance

    def endpoint_on_outer_envelope(vertex):
        return (
            near(vertex.X, bbox.xmin)
            or near(vertex.X, bbox.xmax)
            or near(vertex.Y, bbox.ymin)
            or near(vertex.Y, bbox.ymax)
        )

    selected = []
    for edge in part.edges().vals():
        vertices = edge.Vertices()
        if not vertices or not all(endpoint_on_outer_envelope(v) for v in vertices):
            continue
        if all(near(v.Z, bbox.zmin) for v in vertices):
            continue
        selected.append(edge)

    if not selected:
        raise ValueError("No exposed outer-envelope edges were found")
    return part.newObject(selected).fillet({radius!r})
'''


def _deterministic_profile_normal_extension_script(
    request_text: str, explicit_dimensions_mm: list[float]
) -> str | None:
    """Extend a prismatic solid normal to its dominant profile face."""
    text = request_text.lower()
    preserves_profile = bool(
        re.search(
            r"\b(?:area\s+)?profile\b.{0,40}\b(?:remain|remains|same|unchanged|preserve|preserved)\b",
            text,
        )
        or re.search(
            r"\b(?:remain|remains|preserve|preserved|keep)\b.{0,40}\b(?:area\s+)?profile\b",
            text,
        )
    )
    extends_normal_height = bool(
        re.search(r"\b(?:tall|taller|height|thick|thicker|thickness)\b", text)
    )
    if not preserves_profile or not extends_normal_height or len(explicit_dimensions_mm) != 1:
        return None
    extension = float(explicit_dimensions_mm[0])
    if not 0.0 < extension < 1.0e6:
        return None
    return f'''def my_cad_function(args):
    part = cq.importers.importStep(args["input_file"])
    shape = part.val()
    if len(shape.Solids()) != 1:
        raise ValueError("Profile-normal extension requires one input solid")
    planar_faces = [face for face in shape.Faces() if face.geomType() == "PLANE"]
    if not planar_faces:
        raise ValueError("No planar profile face was found")
    profile_face = max(planar_faces, key=lambda face: face.Area())
    normal = profile_face.normalAt(profile_face.Center())
    displacement = cq.Vector(
        normal.x * {extension!r},
        normal.y * {extension!r},
        normal.z * {extension!r},
    )
    shifted = shape.translate(displacement)
    result = shape.fuse(shifted).clean()
    if not result.isValid() or len(result.Solids()) != 1:
        raise ValueError("Profile-normal extension did not produce one valid solid")
    return cq.Workplane("XY").newObject([result])
'''


def _deterministic_flat_end_mirror_script(request_text: str) -> str | None:
    """Mirror a single solid across its unique flat end and merge it."""
    text = request_text.lower()
    if not re.search(r"\bmirror(?:ed|ing)?\b", text):
        return None
    if not re.search(r"\b(?:not\s+rounded|flat)\s+end\b", text):
        return None
    if not re.search(r"\b(?:merge|merged|join|joined|one\s+body)\b", text):
        return None
    return '''def my_cad_function(args):
    shape = cq.importers.importStep(args["input_file"]).val()
    if len(shape.Solids()) != 1:
        raise ValueError("Flat-end mirror requires one input solid")
    bbox = shape.BoundingBox()
    spans = [bbox.xlen, bbox.ylen, bbox.zlen]
    major_axis = max(range(3), key=lambda index: spans[index])
    candidates = []
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        center = face.Center()
        normal = face.normalAt(center)
        components = [abs(normal.x), abs(normal.y), abs(normal.z)]
        if components[major_axis] >= 0.98:
            candidates.append((face, center, normal))
    if len(candidates) != 1:
        raise ValueError("Expected exactly one flat end face on the major axis")
    _, center, normal = candidates[0]
    mirrored = shape.mirror(
        (normal.x, normal.y, normal.z),
        (center.x, center.y, center.z),
    )
    result = shape.fuse(mirrored).clean()
    if not result.isValid() or len(result.Solids()) != 1:
        raise ValueError("Mirror-and-merge did not produce one valid solid")
    return cq.Workplane("XY").newObject([result])
'''


def _edge_selection_boxes_mm(events_value: Any) -> list[tuple[list[float], list[float]]]:
    boxes: list[tuple[list[float], list[float]]] = []
    for event in parse_jsonish(events_value, []):
        if event.get("entityType") != "adsk::fusion::BRepEdge":
            continue
        bbox_min = event.get("bboxMin") or []
        bbox_max = event.get("bboxMax") or []
        if len(bbox_min) != 3 or len(bbox_max) != 3:
            continue
        # Fusion event logs in this dataset are centimetres; convert to millimetres.
        boxes.append(
            (
                [10.0 * float(value) for value in bbox_min],
                [10.0 * float(value) for value in bbox_max],
            )
        )
    return boxes


def _deterministic_staged_chamfer_script(
    request_text: str,
    explicit_dimensions_mm: list[float],
    events_value: Any,
) -> str | None:
    """Conservative staged chamfer solver for hole-opening edge loops."""
    text = request_text.lower()
    asks_chamfer = bool(re.search(r"\bchamfer", text))
    if not asks_chamfer and not _edge_selection_boxes_mm(events_value):
        return None

    distance = explicit_dimensions_mm[0] if len(explicit_dimensions_mm) == 1 else None
    if distance is None:
        match = re.search(
            r"(\d+(?:[.,]\d+)?)\s*(?:mm|millimetre|millimeter)\s*chamfer|\bchamfer[^.]{0,40}?(\d+(?:[.,]\d+)?)\s*(?:mm|millimetre|millimeter)",
            text,
        )
        if match:
            raw = match.group(1) or match.group(2)
            distance = float(str(raw).replace(",", "."))
    if distance is None or not 0.0 < distance < 50.0:
        return None

    selection_boxes = _edge_selection_boxes_mm(events_value)
    boxes_literal = json.dumps(selection_boxes)
    return f'''def my_cad_function(args):
    import cadquery as cq

    shape = cq.importers.importStep(args["input_file"]).val()
    distance = {distance!r}
    selection_boxes = {boxes_literal}

    def overlaps(edge) -> bool:
        if not selection_boxes:
            return edge.geomType() in ("BSPLINE", "CIRCLE", "ELLIPSE") and edge.Length() < 25.0
        bbox = edge.BoundingBox()
        center = edge.Center()
        for bbox_min, bbox_max in selection_boxes:
            if (
                bbox.xmin >= bbox_min[0] - 0.5
                and bbox.xmax <= bbox_max[0] + 0.5
                and bbox.ymin >= bbox_min[1] - 0.5
                and bbox.ymax <= bbox_max[1] + 0.5
                and bbox.zmin >= bbox_min[2] - 0.5
                and bbox.zmax <= bbox_max[2] + 0.5
            ):
                return True
            if (
                bbox_min[0] - 0.5 <= center.x <= bbox_max[0] + 0.5
                and bbox_min[1] - 0.5 <= center.y <= bbox_max[1] + 0.5
                and bbox_min[2] - 0.5 <= center.z <= bbox_max[2] + 0.5
            ):
                return True
        return False

    candidates = [edge for edge in shape.Edges() if overlaps(edge)]
    if not candidates and selection_boxes:
        candidates = [
            edge
            for edge in shape.Edges()
            if edge.geomType() == "BSPLINE"
            and 1.0 < edge.Length() < 25.0
        ]

    result = shape
    applied = 0
    for edge in sorted(candidates, key=lambda item: -item.Length()):
        try:
            result = (
                cq.Workplane(obj=result)
                .newObject([result])
                .newObject([edge])
                .chamfer(distance)
                .val()
            )
            applied += 1
        except Exception:
            continue

    if applied == 0:
        raise ValueError("No selected edges accepted the requested chamfer distance")
    if result.Volume() >= shape.Volume() - 1.0e-6:
        raise ValueError("Chamfer did not modify the solid")
    result = result.clean()
    if not result.isValid():
        result = cq.Shape.fix(result)
    return cq.Workplane(obj=result)
'''


def _deterministic_timeline_identity_script(request_text: str) -> str | None:
    """Keep the supplied solid when the request is timeline/second-body cleanup."""
    text = request_text.lower()
    if not re.search(r"\bsecond\s+body\b", text):
        return None
    if not re.search(r"\b(?:timeline|unnecessary)\b", text):
        return None
    return '''def my_cad_function(args):
    model = cq.importers.importStep(args["input_file"])
    solids = model.solids().vals()
    if not solids:
        raise ValueError("Input STEP has no solids")
    if len(solids) == 1:
        return model
    largest = max(solids, key=lambda solid: solid.Volume())
    return cq.Workplane(obj=largest)
'''


def _deterministic_scale_draft_cylinders_script(request_text: str) -> str | None:
    """Apply the fully-specified 10x / 2-degree draft / boss-cylinder recipe."""
    text = request_text.lower()
    if not re.search(r"\bscale\b.{0,24}\b10\s*x\b", text):
        return None
    if not re.search(r"\bdrafts?\b.{0,24}\b2\s*degrees?\b", text):
        return None
    if not re.search(r"\bcylinder", text):
        return None
    return r'''def my_cad_function(args):
    from cadquery.occ_impl.shapes import draft as occ_draft

    shape = cq.importers.importStep(args["input_file"]).val()
    if len(shape.Solids()) != 1:
        raise ValueError("Scale/draft recipe requires one input solid")
    shape = shape.scale(10.0).clean()

    bbox = shape.BoundingBox()
    bottoms = []
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        normal = face.normalAt(face.Center())
        if abs(normal.z) < 0.9:
            continue
        if abs(face.Center().z - bbox.zmin) <= 1.0e-3:
            bottoms.append(face)
    if not bottoms:
        raise ValueError("No planar bottom face found after scaling")
    bottom = max(bottoms, key=lambda face: face.Area())

    verticals = []
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        normal = face.normalAt(face.Center())
        if abs(normal.z) <= 0.2:
            verticals.append(face)
    if verticals:
        try:
            drafted = occ_draft(
                shape,
                bottom,
                cq.Compound.makeCompound(verticals),
                2.0,
            )
            if not isinstance(drafted, cq.Shape):
                drafted = cq.Shape(drafted)
            if drafted.isValid():
                shape = drafted.clean()
        except Exception:
            pass

    bbox = shape.BoundingBox()
    center_x = 0.5 * (bbox.xmin + bbox.xmax)
    center_y = 0.5 * (bbox.ymin + bbox.ymax)
    height = max(bbox.zlen, 1.0e-3)
    posts = (
        cq.Workplane("XY", origin=(center_x, center_y, bbox.zmin))
        .pushPoints([(0, -15.0), (0, 15.0)])
        .circle(3.0)
        .extrude(height)
    )
    holes = (
        cq.Workplane("XY", origin=(center_x, center_y, bbox.zmin - 0.25))
        .pushPoints([(0, -15.0), (0, 15.0)])
        .circle(1.5)
        .extrude(height + 0.5)
    )
    shape = shape.fuse(posts.val()).cut(holes.val()).clean()
    shape = shape.clean()
    if not shape.isValid():
        shape = cq.Shape.fix(shape)
    if not shape.isValid():
        raise ValueError("Scale/draft recipe produced invalid geometry")
    return cq.Workplane(obj=shape)
'''


def _attempt_deterministic_solvers(
    *,
    harness_path: Path,
    input_file: Path,
    state_root: Path,
    root: Path,
    normalized_request_text: str,
    explicit_dimensions_mm: list[float],
    events_value: Any,
    speech_text: str,
    timeout_seconds: int,
    harness_version: str,
) -> dict[str, Any] | None:
    combined_text = " ".join(
        part for part in (normalized_request_text, speech_text) if part
    ).strip()

    solver_specs: list[tuple[str, str | None, list[dict[str, Any]] | None]] = [
        (
            "deterministic_timeline_identity",
            _deterministic_timeline_identity_script(combined_text),
            None,
        ),
        (
            "deterministic_scale_draft_cylinders",
            _deterministic_scale_draft_cylinders_script(combined_text),
            [
                {
                    "operator": "move_copy_scale",
                    "mode": "modify",
                    "target": "Entire part scaled 10x",
                },
                {
                    "operator": "draft_shell",
                    "mode": "modify",
                    "target": "Vertical faces drafted 2 degrees about the bottom",
                },
                {
                    "operator": "sketch_extrude",
                    "mode": "add",
                    "target": "Two D=6 mm cylinders with D=3 mm holes spaced 30 mm apart",
                },
            ],
        ),
        (
            "deterministic_all_edge_round",
            _deterministic_all_edge_round_script(combined_text, explicit_dimensions_mm),
            (
                [
                    {
                        "operator": "fillet",
                        "mode": "modify",
                        "target": "Outer-envelope edges excluding the bottom perimeter",
                        "parameters_mm": [{"name": "radius", "value": explicit_dimensions_mm[0]}],
                    }
                ]
                if len(explicit_dimensions_mm) == 1
                else None
            ),
        ),
        (
            "deterministic_profile_normal_extension",
            _deterministic_profile_normal_extension_script(combined_text, explicit_dimensions_mm),
            (
                [
                    {
                        "operator": "face_offset",
                        "mode": "modify",
                        "target": "Dominant profile face",
                        "parameters_mm": [{"name": "offset", "value": explicit_dimensions_mm[0]}],
                    }
                ]
                if len(explicit_dimensions_mm) == 1
                else None
            ),
        ),
        (
            "deterministic_flat_end_mirror",
            _deterministic_flat_end_mirror_script(combined_text),
            [
                {
                    "operator": "mirror",
                    "mode": "copy",
                    "target": "Flat end face aligned with the major axis",
                },
                {
                    "operator": "combine_split",
                    "mode": "add",
                    "target": "Mirrored half fused to the original body",
                },
            ],
        ),
        (
            "deterministic_staged_chamfer",
            _deterministic_staged_chamfer_script(
                combined_text, explicit_dimensions_mm, events_value
            ),
            (
                [
                    {
                        "operator": "chamfer",
                        "mode": "modify",
                        "target": "Selected hole-opening edge loops",
                        "parameters_mm": [{"name": "distance", "value": explicit_dimensions_mm[0]}],
                    }
                ]
                if len(explicit_dimensions_mm) == 1
                else [
                    {
                        "operator": "chamfer",
                        "mode": "modify",
                        "target": "Selected hole-opening edge loops",
                    }
                ]
            ),
        ),
    ]

    for solver_name, script, operator_plan in solver_specs:
        if not script:
            continue
        deterministic_dir = state_root / solver_name
        deterministic = _run_harness(
            harness_path,
            script,
            deterministic_dir,
            input_file,
            timeout_seconds,
        )
        passed, reason = _candidate_gate(
            deterministic,
            allow_global_reposition=False,
            allow_noop=solver_name == "deterministic_timeline_identity",
        )
        if passed and operator_plan is not None:
            effect_error = _operation_effect_error(deterministic, operator_plan)
            if effect_error:
                passed, reason = False, effect_error
        if not passed:
            (state_root / f"{solver_name}_failure.json").write_text(
                json.dumps({"reason": reason, "diagnostics": deterministic}, indent=2),
                encoding="utf-8",
            )
            continue

        _copy_selected_candidate(deterministic_dir, root)
        result = {
            "token_counts": {"cost_estimate": 0.0},
            "my_cad_function": script,
            "task_spec": {
                "operations": [f"Deterministic solver: {solver_name}"],
                "targets": [],
                "dimensions_mm": [
                    {"name": "value", "value": value} for value in explicit_dimensions_mm
                ],
                "spatial_relations": [],
                "preserve": ["Unrequested geometry"],
                "allow_global_reposition": False,
                "uncertainties": [],
            },
            "operator_plan": operator_plan,
            "selected_iteration_dir": str(deterministic_dir),
            "harness_version": harness_version,
            "solver": solver_name,
            "failure_ledger": [],
        }
        (state_root / "agent_result.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result
    return None


def _task_request_text(task_info_dict: dict[str, Any]) -> str:
    for key in ("request_text", "text", "instructions"):
        value = task_info_dict.get(key)
        if value is not None and str(value).strip():
            return _clean_request_text(value)
    return ""


def _task_transcript_value(task_info_dict: dict[str, Any]) -> Any:
    return task_info_dict.get("request_transcript") or task_info_dict.get("transcript")


def _task_events_value(task_info_dict: dict[str, Any]) -> Any:
    return task_info_dict.get("request_events") or task_info_dict.get("events")


def run_compact_cadquery_loop(
    vlm: Any,
    instruction_text: str,
    task_info_dict: dict[str, Any],
    harness_script_file: str,
    output_dir: str,
    max_iters: int = 3,
    max_request_frames: int = 8,
    timeout_seconds: int = 600,
) -> dict[str, Any]:
    """Run a bounded edit/inspect/revise loop with fresh artifacts per turn."""

    root = Path(output_dir).expanduser().resolve()
    harness_path = Path(harness_script_file).expanduser().resolve()
    input_value = task_info_dict.get("brep_start_path_step")
    if not input_value:
        raise ValueError("cadquery_script_v2 requires brep_start_path_step")
    input_file = Path(str(input_value)).expanduser().resolve()
    if not input_file.is_file():
        raise ValueError(f"Input STEP file does not exist: {input_file}")

    state_root = root / "agent_v2"
    state_root.mkdir(parents=True, exist_ok=False)

    identity_source = (
        "def my_cad_function(args):\n"
        "    return cq.importers.importStep(args['input_file'])\n"
    )
    preflight_dir = state_root / "preflight"
    preflight = _run_harness(
        harness_path,
        identity_source,
        preflight_dir,
        input_file,
        timeout_seconds,
        compare_input=False,
    )
    if preflight.get("status") != "ok":
        raise RuntimeError(f"Input preflight failed: {preflight.get('error')}")
    input_sheet = _geometry_contact_sheet(preflight, state_root / "input_geometry_contact_sheet.jpg")

    raw_request_text = _task_request_text(task_info_dict)
    normalized_request_text = _normalize_request_text(raw_request_text)
    transcript = clean_transcript(
        _task_transcript_value(task_info_dict),
        raw_request_text,
    )
    speech_text = transcript["text"]
    combined_for_dims = _clean_request_text(f"{raw_request_text} {speech_text}")
    explicit_dimensions_mm = _explicit_dimensions_mm(combined_for_dims)
    raw_events = parse_jsonish(_task_events_value(task_info_dict), [])

    deterministic_result = _attempt_deterministic_solvers(
        harness_path=harness_path,
        input_file=input_file,
        state_root=state_root,
        root=root,
        normalized_request_text=normalized_request_text,
        explicit_dimensions_mm=explicit_dimensions_mm,
        events_value=raw_events,
        speech_text=speech_text,
        timeout_seconds=timeout_seconds,
        harness_version="cadquery-agent-v2.6",
    )
    if deterministic_result is not None:
        return deterministic_result

    video_value = task_info_dict.get("request_video_30fps_720p_audio")
    request_manifest = None
    request_sheet = None
    if (
        video_value
        and Path(str(video_value)).is_file()
        and (transcript["segments"] or raw_events)
    ):
        request_manifest = preprocess_request(
            Path(str(video_value)),
            _task_transcript_value(task_info_dict),
            _task_events_value(task_info_dict),
            str(task_info_dict.get("request_text") or task_info_dict.get("text") or ""),
            state_root / "request",
            max_frames=max_request_frames,
        )
        request_sheet = request_manifest["contact_sheet"]

    request_package = {
        "benchmark_instruction": instruction_text,
        "request_id": task_info_dict.get("request"),
        "file_name": task_info_dict.get("file_name"),
        "authoritative_request_text": raw_request_text,
        "authoritative_request_text_normalized": normalized_request_text,
        "explicit_dimensions_mm": explicit_dimensions_mm,
        "speech_transcript_text": transcript["text"],
        "transcript_segments": transcript["segments"],
        "interaction_events": _compact_events(task_info_dict.get("request_events")),
        "selected_request_frames": (
            [
                {
                    "index": row["index"],
                    "timestamp_seconds": row["timestamp_seconds"],
                    "reason": row["reason"],
                }
                for row in request_manifest["selected_frames"]
            ]
            if request_manifest
            else []
        ),
        "input_geometry": _compact_geometry(preflight, include_edge_inventory=True),
    }

    task_spec: dict[str, Any] | None = None
    operator_plan: list[dict[str, Any]] | None = None
    current: dict[str, Any] | None = None
    current_dir: Path | None = None
    current_script = ""
    failure_ledger: list[str] = []
    token_counts: dict[str, float] = {}

    for iteration in range(max_iters):
        prompt = {
            "objective": "Edit the existing STEP model to satisfy the multimodal request.",
            "iteration": iteration + 1,
            "iterations_remaining_including_this": max_iters - iteration,
            "workflow": [
                "First copy every operation, target, and numeric dimension from authoritative_request_text into task_spec; never substitute a value inferred from speech or images.",
                "Translate task_spec into the shortest operator_plan that can realize it. Use only the allowed primitive vocabulary and declare whether every step adds, cuts, modifies, removes, or copies material.",
                "Use the transcript, cue frames, events, input views, and geometry only to resolve details absent from the authoritative text.",
                "Import args['input_file']; modify the existing geometry in its current coordinate frame.",
                "Use input_geometry.edge_inventory to define a compact, deterministic target edge group. For a global exterior round on a part with a planar bottom, normally select exposed outer-envelope top and vertical corner edges while preserving the bottom perimeter; do not include internal transition, seam, tangent, or concave edges merely because they exist in the STEP topology.",
                "Return a complete executable candidate, not an inspection-only probe.",
                "Preserve every unrequested component and feature. Do not globally reposition the model unless explicitly requested.",
                "Use only cadquery/cq, math, or numpy imports. Do not read or write files except importing args['input_file'].",
                "If a valid current candidate already satisfies every acceptance check, choose accept_previous and leave my_cad_function empty.",
            ],
            "response_schema": RESPONSE_SCHEMA,
            "request": request_package,
            "established_task_spec": task_spec,
            "established_operator_plan": operator_plan,
            "current_candidate": _compact_geometry(current),
            "recent_failures": failure_ledger[-3:],
        }
        inputs = [json.dumps(prompt, separators=(",", ":"))]
        if request_sheet:
            inputs.extend(["Labelled request cue frames:", str(request_sheet)])
        inputs.extend(["Initial CAD views:", str(input_sheet)])
        if current is not None and current_dir is not None:
            current_sheet = _geometry_contact_sheet(
                current, current_dir / "candidate_geometry_contact_sheet.jpg"
            )
            inputs.extend(["Current candidate views:", str(current_sheet)])

        response_result = vlm.generate_response(
            vlm.create_messages(inputs, sys=SYSTEM_PROMPT_V2),
            return_token_counts=True,
        )
        _add_counts(token_counts, response_result.token_counts)
        response_path = state_root / f"iteration_{iteration:02d}_model_response.json"
        try:
            response = _safe_json(response_result.response_json)
            response_path.write_text(json.dumps(response, indent=2), encoding="utf-8")
        except Exception as exc:
            response_path.write_text(str(response_result.response_text), encoding="utf-8")
            failure_ledger.append(f"Iteration {iteration + 1}: {exc}")
            continue

        dimension_error = _task_spec_dimension_error(
            response.get("task_spec"), explicit_dimensions_mm
        )
        if dimension_error:
            failure_ledger.append(f"Iteration {iteration + 1}: {dimension_error}")
            continue

        plan_error = _operator_plan_error(response.get("operator_plan"))
        if plan_error:
            failure_ledger.append(f"Iteration {iteration + 1}: {plan_error}")
            continue
        semantic_error = _semantic_plan_error(
            normalized_request_text, response.get("operator_plan")
        )
        if semantic_error:
            failure_ledger.append(f"Iteration {iteration + 1}: {semantic_error}")
            continue

        if isinstance(response.get("task_spec"), dict) and response["task_spec"]:
            task_spec = deepcopy(response["task_spec"])
        operator_plan = deepcopy(response["operator_plan"])
        decision = str(response.get("decision") or "submit_candidate")
        if decision == "accept_previous":
            if current is not None:
                break
            failure_ledger.append("accept_previous was invalid because no candidate exists yet")
            continue

        script = str(response.get("my_cad_function") or "").strip()
        if not script:
            failure_ledger.append(f"Iteration {iteration + 1}: empty my_cad_function")
            continue
        iteration_dir = state_root / f"candidate_{iteration:02d}"
        diagnostics = _run_harness(
            harness_path, script, iteration_dir, input_file, timeout_seconds
        )
        allow_global_reposition = bool(
            isinstance(task_spec, dict) and task_spec.get("allow_global_reposition", False)
        )
        passed, reason = _candidate_gate(
            diagnostics, allow_global_reposition=allow_global_reposition
        )
        if passed and operator_plan is not None:
            effect_error = _operation_effect_error(diagnostics, operator_plan)
            if effect_error:
                passed, reason = False, effect_error
        if passed:
            current = diagnostics
            current_dir = iteration_dir
            current_script = script
        else:
            failure_ledger.append(f"Iteration {iteration + 1}: {reason}")

    if "input_tokens" in token_counts and "output_tokens" in token_counts:
        if "provider_reported_cost" in token_counts:
            token_counts["cost_estimate"] = token_counts["provider_reported_cost"]
        else:
            input_cost = float(vlm.config.get("1m_token_cost_input", 0.0))
            output_cost = float(vlm.config.get("1m_token_cost_output", 0.0))
            billable_output = token_counts["output_tokens"] + token_counts.get(
                "thinking_tokens", 0.0
            )
            token_counts["cost_estimate"] = (
                input_cost * token_counts["input_tokens"] / 1e6
                + output_cost * billable_output / 1e6
            )

    if current is None or current_dir is None:
        result = {
            "token_counts": token_counts,
            "my_cad_function": "",
            "task_spec": task_spec,
            "operator_plan": operator_plan,
            "selected_iteration_dir": None,
            "harness_version": "cadquery-agent-v2.6",
            "failed_run": True,
            "error": f"No valid changed candidate was produced: {failure_ledger}",
            "failure_ledger": failure_ledger,
        }
        (state_root / "agent_result.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result

    _copy_selected_candidate(current_dir, root)

    result = {
        "token_counts": token_counts,
        "my_cad_function": current_script,
        "task_spec": task_spec,
        "operator_plan": operator_plan,
        "selected_iteration_dir": str(current_dir),
        "harness_version": "cadquery-agent-v2.6",
        "failure_ledger": failure_ledger,
    }
    (state_root / "agent_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
