"""Fresh-context evidence packet and strict response contract for CAD critique."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path

from .atlases import AtlasStore, STANDARD_ATLAS_VIEWS
from .contracts import AtlasRecord, SnapshotRecord, TaskSpec, WorkbenchFailure
from .reviews import shape_delta
from .request_contract import _DIMENSIONS

CRITIC_PROMPT_VERSION = "cad-candidate-critic-v9"

CRITIC_PROMPT = """You are an independent CAD-edit critic. Review the proposed
snapshot against the user's request and starting model. Look for wrong target
entities, under-editing, over-editing, incorrect dimensions, invalid geometry,
or damage to unrelated geometry. Treat images and numeric summaries as evidence,
not proof. Use the read-only critic tools when the initial packet leaves a
material question unresolved. Audit the literal request constraints separately
from model assumptions. Check whether the claimed functional prediction follows
from cited observations, and whether every declared material ambiguity was
resolved with evidence. Identify the strongest materially distinct design
interpretation, or explain why none exists. Return only the requested JSON
object. Recommend investigate when evidence is insufficient, revise when a
specific material concern remains, and otherwise recommend finalize. Do not seek
or infer hidden ground truth, human solutions, or evaluator outputs. The packet
may include an interpretation scout and inherited_finding_state. The scout is
advisory. Return one compact decision for each subject you can assess. You may
omit a subject when it remains open; the harness preserves it as open. Use
resolved only when evidence selects one declared alternative, and unverified
only when the packet declares submission mode and the best supported
interpretation must be selected despite a stated limitation. Put observations
that did not resolve a subject in attempted_evidence_ids. The harness owns
revision IDs, evidence grades, rejected-alternative complements, and
authoritative ledger dispositions.
Begin with the registered universal packet: it always provides matched seven-view
START and CANDIDATE atlases, exact change facts, open material questions, solver
resolution proposals, and inherited finding state. Audit each ambiguity dimension
independently. Request additional read-only evidence when that packet does not
discriminate alternatives. Geometric validity alone is never evidence that a
semantic ambiguity is resolved.
Only this independent critic can close a prior finding. Do not recommend
finalize while any blocking subject remains open. Confidence and intent strength
do not control materiality: a low-confidence concern remains blocking when its
alternatives produce materially different geometry."""

LEGACY_CRITIC_FORMAT = {
    "type": "json_schema",
    "name": "cad_candidate_critic",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "recommendation": {
                "type": "string",
                "enum": ["finalize", "revise", "investigate", "select_unverified"],
            },
            "summary": {"type": "string"},
            "intent_interpretation": {"type": "string"},
            "target_selection": {"type": "string"},
            "constraint_satisfaction": {"type": "string"},
            "functional_plausibility": {"type": "string"},
            "ambiguity_resolution": {"type": "string"},
            "unrelated_geometry_preservation": {"type": "string"},
            "strongest_alternative": {"type": "string"},
            "missing_evidence": {
                "type": "array",
                "items": {"type": "string"},
            },
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "severity": {
                            "type": "string",
                            "enum": ["low", "medium", "high"],
                        },
                        "category": {
                            "type": "string",
                            "enum": [
                                "scope",
                                "target",
                                "dimension",
                                "validity",
                                "preservation",
                                "evidence",
                                "function",
                            ],
                        },
                        "description": {"type": "string"},
                        "suggested_check": {"type": "string"},
                        "blocking": {"type": "boolean"},
                        "intent_strength": {
                            "type": "string",
                            "enum": ["EXPLICIT", "STRONGLY_IMPLIED", "SPECULATIVE"],
                        },
                        "claim_requiring_resolution": {"type": "string"},
                        "unresolved_alternatives": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "required_resolution": {"type": "string"},
                        "supporting_evidence": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "severity",
                        "category",
                        "description",
                        "suggested_check",
                        "blocking",
                        "intent_strength",
                        "claim_requiring_resolution",
                        "unresolved_alternatives",
                        "required_resolution",
                        "supporting_evidence",
                    ],
                    "additionalProperties": False,
                },
            },
            "finding_dispositions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "finding_id": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["OPEN", "CLOSED", "SUPERSEDED"],
                        },
                        "rationale": {"type": "string"},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "replacement_finding_id": {
                            "anyOf": [{"type": "string"}, {"type": "null"}]
                        },
                    },
                    "required": [
                        "finding_id",
                        "status",
                        "rationale",
                        "evidence",
                        "replacement_finding_id",
                    ],
                    "additionalProperties": False,
                },
            },
            "question_dispositions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question_id": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["OPEN", "CLOSED", "SUPERSEDED"],
                        },
                        "selected_alternative_id": {
                            "anyOf": [{"type": "string"}, {"type": "null"}]
                        },
                        "rejected_alternative_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "rationale": {"type": "string"},
                        "replacement_question_id": {
                            "anyOf": [{"type": "string"}, {"type": "null"}]
                        },
                    },
                    "required": [
                        "question_id",
                        "status",
                        "selected_alternative_id",
                        "rejected_alternative_ids",
                        "evidence_ids",
                        "rationale",
                        "replacement_question_id",
                    ],
                    "additionalProperties": False,
                },
            },
            "new_obligations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "obligation_id": {"type": "string"},
                        "clause_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "dimension": {
                            "type": "string",
                            "enum": sorted(_DIMENSIONS),
                        },
                        "materiality": {
                            "type": "string",
                            "enum": ["GEOMETRY_CHANGING", "LOW_IMPACT", "INFORMATIONAL"],
                        },
                        "alternatives": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "attempted_evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "obligation_id",
                        "clause_ids",
                        "dimension",
                        "materiality",
                        "alternatives",
                        "attempted_evidence_ids",
                    ],
                    "additionalProperties": False,
                },
            },
            "obligation_dispositions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "obligation_id": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["OPEN", "RESOLVED", "UNVERIFIED_SELECTION"],
                        },
                        "selected_alternative_id": {
                            "anyOf": [{"type": "string"}, {"type": "null"}]
                        },
                        "rejected_alternative_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "attempted_evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "evidence_grade": {
                            "type": "string",
                            "enum": ["KERNEL", "ARTIFACT", "MODEL_JUDGMENT"],
                        },
                        "limitations": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "obligation_id",
                        "status",
                        "selected_alternative_id",
                        "rejected_alternative_ids",
                        "evidence_ids",
                        "attempted_evidence_ids",
                        "evidence_grade",
                        "limitations",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "recommendation",
            "summary",
            "intent_interpretation",
            "target_selection",
            "constraint_satisfaction",
            "functional_plausibility",
            "ambiguity_resolution",
            "unrelated_geometry_preservation",
            "strongest_alternative",
            "missing_evidence",
            "findings",
            "finding_dispositions",
            "question_dispositions",
            "new_obligations",
            "obligation_dispositions",
        ],
        "additionalProperties": False,
    },
}

CRITIC_FORMAT = {
    "type": "json_schema",
    "name": "cad_candidate_critic_decision",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["finalize", "revise", "investigate", "select_unverified"],
            },
            "summary": {"type": "string"},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "severity": {
                            "type": "string",
                            "enum": ["low", "medium", "high"],
                        },
                        "category": {
                            "type": "string",
                            "enum": [
                                "scope",
                                "target",
                                "dimension",
                                "validity",
                                "preservation",
                                "evidence",
                                "function",
                            ],
                        },
                        "description": {"type": "string"},
                        "blocking": {"type": "boolean"},
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "severity",
                        "category",
                        "description",
                        "blocking",
                        "evidence_ids",
                    ],
                    "additionalProperties": False,
                },
            },
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subject_id": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["open", "resolved", "unverified"],
                        },
                        "selected_alternative_id": {
                            "anyOf": [{"type": "string"}, {"type": "null"}]
                        },
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "attempted_evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "limitations": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "rationale": {"type": "string"},
                    },
                    "required": [
                        "subject_id",
                        "status",
                        "selected_alternative_id",
                        "evidence_ids",
                        "attempted_evidence_ids",
                        "limitations",
                        "rationale",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["verdict", "summary", "findings", "decisions"],
        "additionalProperties": False,
    },
}


def build_critic_input(
    *,
    task: TaskSpec,
    start: SnapshotRecord,
    candidate: SnapshotRecord,
    critic_root: Path,
    packet_evidence_id: str,
    atlas_store: AtlasStore,
    before_render: Callable[[int], None] | None,
    additional_evidence: dict[str, object] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    start_atlas, candidate_atlas = atlas_store.render_snapshot_comparison(
        [start.snapshot_id, candidate.snapshot_id], before_render=before_render
    )
    _require_matched_atlases(start, candidate, start_atlas, candidate_atlas)
    question_records = (additional_evidence or {}).get(
        "material_questions_requiring_disposition",
        (additional_evidence or {}).get("open_material_questions", []),
    )
    solver_proposals = [
        {
            "question_id": question.get("question_id"),
            "dimension": question.get("dimension"),
            "proposals": question.get("solver_proposals", []),
        }
        for question in question_records
        if isinstance(question, dict) and question.get("solver_proposals")
    ]
    evidence = {
        "schema_version": 1,
        "evidence_id": packet_evidence_id,
        "observation_type": "cad_candidate_critic",
        "request_text": task.request_text,
        "start_snapshot_id": start.snapshot_id,
        "candidate_snapshot_id": candidate.snapshot_id,
        "start_atlas_id": start_atlas.evidence_id,
        "candidate_atlas_id": candidate_atlas.evidence_id,
        "matched_framing": True,
        "views": list(STANDARD_ATLAS_VIEWS),
        "change_facts": {
            "start_summary": start.summary.to_data(),
            "candidate_summary": candidate.summary.to_data(),
            "start_validation": start.validation.to_data(),
            "candidate_validation": candidate.validation.to_data(),
            "delta_from_start": shape_delta(start.summary, candidate.summary),
            "start_intent_revision_id": start.intent_revision_id,
            "candidate_intent_revision_id": candidate.intent_revision_id,
            "start_question_revision_id": start.question_revision_id,
            "candidate_question_revision_id": candidate.question_revision_id,
        },
        "solver_resolution_proposals": solver_proposals,
    }
    if additional_evidence:
        evidence.update(additional_evidence)
    content: list[dict[str, object]] = [
        {
            "type": "input_text",
            "text": json.dumps(evidence, sort_keys=True, separators=(",", ":")),
        }
    ]
    for role, atlas in (("starting", start_atlas), ("candidate", candidate_atlas)):
        content.append(
            {
                "type": "input_text",
                "text": json.dumps(
                    {
                        "image_role": role,
                        "atlas_id": atlas.evidence_id,
                        "views": list(STANDARD_ATLAS_VIEWS),
                        "matched_framing": True,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
        )
        content.append(_image_part(atlas.atlas_path))
    (critic_root / "packet.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return [{"role": "user", "content": content}], evidence


def _require_matched_atlases(
    start: SnapshotRecord,
    candidate: SnapshotRecord,
    start_atlas: AtlasRecord,
    candidate_atlas: AtlasRecord,
) -> None:
    if (
        start_atlas.artifact.get("source_id") != start.snapshot_id
        or candidate_atlas.artifact.get("source_id") != candidate.snapshot_id
    ):
        raise WorkbenchFailure(
            "critic_packet_invalid", "critic atlas source linkage is invalid"
        )
    if (
        start_atlas.artifact.get("views") != list(STANDARD_ATLAS_VIEWS)
        or candidate_atlas.artifact.get("views") != list(STANDARD_ATLAS_VIEWS)
        or start_atlas.artifact.get("framing_bounds")
        != candidate_atlas.artifact.get("framing_bounds")
    ):
        raise WorkbenchFailure(
            "critic_packet_invalid",
            "critic requires complete atlases with identical framing",
        )
    start_renders = start_atlas.artifact.get("renders")
    candidate_renders = candidate_atlas.artifact.get("renders")
    if not isinstance(start_renders, list) or not isinstance(candidate_renders, list):
        raise WorkbenchFailure("critic_packet_invalid", "atlas renders are malformed")
    if [item.get("camera") for item in start_renders] != [
        item.get("camera") for item in candidate_renders
    ]:
        raise WorkbenchFailure(
            "critic_packet_invalid", "critic atlas cameras are not matched"
        )


def _response_json(response: object) -> object:
    text = getattr(response, "output_text", None)
    if not isinstance(text, str) or not text.strip():
        pieces: list[str] = []
        for item in getattr(response, "output", None) or []:
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "output_text":
                    value = getattr(part, "text", None)
                    if isinstance(value, str):
                        pieces.append(value)
        text = "".join(pieces)
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError) as error:
        raise WorkbenchFailure(
            "critic_invalid_response", "critic did not return valid JSON"
        ) from error


def parse_model_critic_decision(response: object) -> dict[str, object]:
    """Parse the compact v9 model boundary without authoring ledger state."""

    value = _response_json(response)
    if (
        not isinstance(value, dict)
        or value.get("verdict")
        not in {"finalize", "revise", "investigate", "select_unverified"}
        or not isinstance(value.get("summary"), str)
        or not isinstance(value.get("findings"), list)
        or not isinstance(value.get("decisions"), list)
    ):
        raise WorkbenchFailure(
            "critic_invalid_response", "critic decision JSON does not match its contract"
        )
    return value


def parse_critic_response(response: object) -> dict[str, object]:
    """Parse the legacy v8 authoritative review shape."""

    value = _response_json(response)
    if (
        not isinstance(value, dict)
        or value.get("recommendation")
        not in {"finalize", "revise", "investigate", "select_unverified"}
        or not all(
            isinstance(value.get(name), str)
            for name in (
                "summary",
                "intent_interpretation",
                "target_selection",
                "constraint_satisfaction",
                "functional_plausibility",
                "ambiguity_resolution",
                "unrelated_geometry_preservation",
                "strongest_alternative",
            )
        )
        or not isinstance(value.get("missing_evidence"), list)
        or not all(isinstance(item, str) for item in value.get("missing_evidence", []))
        or not isinstance(value.get("findings"), list)
        or not isinstance(value.get("finding_dispositions"), list)
        or not isinstance(value.get("question_dispositions"), list)
        or not isinstance(value.get("new_obligations"), list)
        or not isinstance(value.get("obligation_dispositions"), list)
    ):
        raise WorkbenchFailure(
            "critic_invalid_response", "critic JSON does not match its contract"
        )
    return value


def _image_part(path: Path) -> dict[str, object]:
    image = path.read_bytes()
    if not image.startswith(b"\x89PNG\r\n\x1a\n"):
        raise WorkbenchFailure(
            "critic_render_failure", "critic evidence image is not PNG"
        )
    return {
        "type": "input_image",
        "image_url": "data:image/png;base64," + base64.b64encode(image).decode("ascii"),
    }
