"""Strict fresh-context interpretation and design-intent scout contract."""

from __future__ import annotations

from copy import deepcopy
import json

from .contracts import WorkbenchFailure
from .intent_questions import (
    DECISION_MATERIALITIES,
    GEOMETRY_CHANGING_DIMENSIONS,
    QUESTION_DIMENSIONS,
)

SCOUT_QUESTION_DIMENSIONS = QUESTION_DIMENSIONS - {"UNKNOWN"}

SCOUT_PROMPT_VERSION = "cad-interpretation-scout-v5"

SCOUT_PROMPT = """You are an independent interpretation and design-intent
scout for one CAD edit. You cannot edit geometry and must not select a final
answer. Before the editing solver commits, identify materially different ways
the request may refer to object components, surfaces, entities, axes, counts,
operations, or spatial relationships. Reason from request phrases to possible
3D referents, then to geometric hypotheses, intended behavior, failure modes,
and evidence that would discriminate the alternatives. Distinguish the size or
identity of a 3D component from the area of an individual face. Use read-only
tools when views and summaries are insufficient. If ambiguity is material,
return at least two hypotheses with different semantic signatures; changing
only coordinates is not a distinct interpretation. Classify intent as EXPLICIT,
STRONGLY_IMPLIED, or SPECULATIVE. Keep confidence separate from decision
materiality: a speculative preference is still GEOMETRY_CHANGING and blocking
when choosing another plausible alternative changes target, count, operation,
placement, orientation, symmetry, or resulting geometry. LOW_IMPACT and
INFORMATIONAL questions remain open records but do not block editing. Never seek
human edits, hidden targets, benchmark outputs, or official metrics. Represent
each independent material uncertainty as a separate material_question dimension;
complete geometric hypotheses do not substitute for factorized target, placement,
count, or orientation questions. Within one question, hold the fixed_context
constant and vary only dimension_value. Never
make an orientation alternative choose a different target, placement, operation,
or behavior at the same time. When a direction is underconstrained, include
materially distinct direction families when they are relevant to the request.
Return only the requested JSON
object and do not provide hidden chain-of-thought."""

INTENT_STRENGTHS = {"EXPLICIT", "STRONGLY_IMPLIED", "SPECULATIVE"}
SEMANTIC_SIGNATURE_KEYS = (
    "referent_id",
    "target_kind",
    "axis_family",
    "operation_family",
    "count",
    "spatial_relation",
    "behavior_class",
)

_STRING = {"type": "string"}
_STRING_ARRAY = {"type": "array", "items": _STRING}
_HANDLE = {
    "type": "object",
    "properties": {
        "snapshot_id": _STRING,
        "entity_kind": {"type": "string", "enum": ["body", "face", "edge"]},
        "entity_index": {"type": "integer", "minimum": 0},
        "fingerprint": _STRING,
    },
    "required": ["snapshot_id", "entity_kind", "entity_index", "fingerprint"],
    "additionalProperties": False,
}

SCOUT_FORMAT = {
    "type": "json_schema",
    "name": "cad_interpretation_scout",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "ambiguity": {
                "type": "object",
                "properties": {
                    "material": {"type": "boolean"},
                    "dimensions": _STRING_ARRAY,
                    "rationale": _STRING,
                },
                "required": ["material", "dimensions", "rationale"],
                "additionalProperties": False,
            },
            "referent_hypotheses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": _STRING,
                        "request_phrase": _STRING,
                        "object_or_component_description": _STRING,
                        "candidate_regions": _STRING_ARRAY,
                        "evidence": _STRING_ARRAY,
                        "counterevidence": _STRING_ARRAY,
                        "uncertainties": _STRING_ARRAY,
                    },
                    "required": [
                        "id",
                        "request_phrase",
                        "object_or_component_description",
                        "candidate_regions",
                        "evidence",
                        "counterevidence",
                        "uncertainties",
                    ],
                    "additionalProperties": False,
                },
                "minItems": 1,
            },
            "geometric_hypotheses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": _STRING,
                        "referent_id": _STRING,
                        "candidate_region": _STRING,
                        "target_handles": {"type": "array", "items": _HANDLE},
                        "axis_or_direction": _STRING,
                        "literal_relationships": _STRING_ARRAY,
                        "predicted_geometry": _STRING,
                        "semantic_signature": {
                            "type": "object",
                            "properties": {
                                "referent_id": _STRING,
                                "target_kind": _STRING,
                                "axis_family": _STRING,
                                "operation_family": _STRING,
                                "count": {"type": "integer", "minimum": 0},
                                "spatial_relation": _STRING,
                                "behavior_class": _STRING,
                            },
                            "required": list(SEMANTIC_SIGNATURE_KEYS),
                            "additionalProperties": False,
                        },
                        "evidence": _STRING_ARRAY,
                        "counterevidence": _STRING_ARRAY,
                    },
                    "required": [
                        "id",
                        "referent_id",
                        "candidate_region",
                        "target_handles",
                        "axis_or_direction",
                        "literal_relationships",
                        "predicted_geometry",
                        "semantic_signature",
                        "evidence",
                        "counterevidence",
                    ],
                    "additionalProperties": False,
                },
                "minItems": 1,
            },
            "intent_model": {
                "type": "object",
                "properties": {
                    "intended_outcome": _STRING,
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": _STRING,
                                "statement": _STRING,
                                "strength": {
                                    "type": "string",
                                    "enum": sorted(INTENT_STRENGTHS),
                                },
                                "blocking": {"type": "boolean"},
                                "evidence": _STRING_ARRAY,
                            },
                            "required": [
                                "id",
                                "statement",
                                "strength",
                                "blocking",
                                "evidence",
                            ],
                            "additionalProperties": False,
                        },
                    },
                    "must_be_true": _STRING_ARRAY,
                    "must_not_happen": _STRING_ARRAY,
                    "whole_object_considerations": _STRING_ARRAY,
                    "uncertainties": _STRING_ARRAY,
                },
                "required": [
                    "intended_outcome",
                    "claims",
                    "must_be_true",
                    "must_not_happen",
                    "whole_object_considerations",
                    "uncertainties",
                ],
                "additionalProperties": False,
            },
            "behavioral_predictions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "hypothesis_id": _STRING,
                        "prediction": _STRING,
                        "failure_modes": _STRING_ARRAY,
                        "evidence_needed": _STRING_ARRAY,
                    },
                    "required": [
                        "hypothesis_id",
                        "prediction",
                        "failure_modes",
                        "evidence_needed",
                    ],
                    "additionalProperties": False,
                },
            },
            "discriminating_evidence_needed": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "hypothesis_ids": _STRING_ARRAY,
                        "question": _STRING,
                        "suggested_observations": _STRING_ARRAY,
                    },
                    "required": [
                        "hypothesis_ids",
                        "question",
                        "suggested_observations",
                    ],
                    "additionalProperties": False,
                },
            },
            "material_questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "dimension": {
                            "type": "string",
                            "enum": sorted(SCOUT_QUESTION_DIMENSIONS),
                        },
                        "intent_strength": {
                            "type": "string",
                            "enum": sorted(INTENT_STRENGTHS),
                        },
                        "decision_materiality": {
                            "type": "string",
                            "enum": sorted(DECISION_MATERIALITIES),
                        },
                        "statement": _STRING,
                        "blocking": {"type": "boolean"},
                        "related_hypothesis_ids": _STRING_ARRAY,
                        "alternatives": {
                            "type": "array",
                            "minItems": 2,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "description": _STRING,
                                    "geometric_state": {
                                        "type": "object",
                                        "properties": {
                                            "dimension_value": _STRING,
                                            "fixed_context": _STRING,
                                        },
                                        "required": [
                                            "dimension_value",
                                            "fixed_context",
                                        ],
                                        "additionalProperties": False,
                                    },
                                },
                                "required": ["description", "geometric_state"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [
                        "dimension",
                        "intent_strength",
                        "decision_materiality",
                        "statement",
                        "blocking",
                        "related_hypothesis_ids",
                        "alternatives",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "ambiguity",
            "referent_hypotheses",
            "geometric_hypotheses",
            "intent_model",
            "behavioral_predictions",
            "discriminating_evidence_needed",
            "material_questions",
        ],
        "additionalProperties": False,
    },
}


def parse_scout_response(response: object) -> dict[str, object]:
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
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError) as error:
        raise _invalid("scout did not return valid JSON") from error
    return validate_scout_report(value)


def validate_scout_report(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _invalid("scout report must be an object")
    value = deepcopy(value)
    _exact_keys(value, SCOUT_FORMAT["schema"]["required"], "scout report")
    ambiguity = _object(value["ambiguity"], "ambiguity")
    _exact_keys(ambiguity, ("material", "dimensions", "rationale"), "ambiguity")
    if type(ambiguity["material"]) is not bool:
        raise _invalid("ambiguity.material must be boolean")
    _strings(ambiguity["dimensions"], "ambiguity.dimensions")
    _text(ambiguity["rationale"], "ambiguity.rationale")

    referents = _objects(value["referent_hypotheses"], "referent_hypotheses")
    geometries = _objects(value["geometric_hypotheses"], "geometric_hypotheses")
    if not referents or not geometries:
        raise _invalid("scout report requires referent and geometric hypotheses")
    referent_ids: set[str] = set()
    for item in referents:
        _exact_keys(
            item,
            (
                "id",
                "request_phrase",
                "object_or_component_description",
                "candidate_regions",
                "evidence",
                "counterevidence",
                "uncertainties",
            ),
            "referent hypothesis",
        )
        identifier = _identifier(item["id"], "referent hypothesis id")
        if identifier in referent_ids:
            raise _invalid("referent hypothesis IDs must be unique")
        referent_ids.add(identifier)
        for name in ("request_phrase", "object_or_component_description"):
            _text(item[name], name)
        for name in ("candidate_regions", "evidence", "counterevidence", "uncertainties"):
            _strings(item[name], name)

    geometry_ids: set[str] = set()
    signatures: set[tuple[object, ...]] = set()
    for item in geometries:
        _exact_keys(
            item,
            (
                "id",
                "referent_id",
                "candidate_region",
                "target_handles",
                "axis_or_direction",
                "literal_relationships",
                "predicted_geometry",
                "semantic_signature",
                "evidence",
                "counterevidence",
            ),
            "geometric hypothesis",
        )
        identifier = _identifier(item["id"], "geometric hypothesis id")
        if identifier in geometry_ids:
            raise _invalid("geometric hypothesis IDs must be unique")
        geometry_ids.add(identifier)
        referent_id = _identifier(item["referent_id"], "referent_id")
        if referent_id not in referent_ids:
            raise _invalid("geometric hypothesis references an unknown referent")
        for name in ("candidate_region", "axis_or_direction", "predicted_geometry"):
            _text(item[name], name)
        for name in ("literal_relationships", "evidence", "counterevidence"):
            _strings(item[name], name)
        if not isinstance(item["target_handles"], list):
            raise _invalid("target_handles must be an array")
        signature = _object(item["semantic_signature"], "semantic_signature")
        _exact_keys(signature, SEMANTIC_SIGNATURE_KEYS, "semantic_signature")
        if signature["referent_id"] != referent_id:
            raise _invalid("semantic signature referent does not match hypothesis")
        for name in SEMANTIC_SIGNATURE_KEYS:
            if name == "count":
                if type(signature[name]) is not int or signature[name] < 0:
                    raise _invalid("semantic signature count must be nonnegative")
            else:
                _text(signature[name], f"semantic_signature.{name}")
        signatures.add(tuple(signature[name] for name in SEMANTIC_SIGNATURE_KEYS))

    if ambiguity["material"] and (len(geometries) < 2 or len(signatures) < 2):
        raise _invalid(
            "material ambiguity requires at least two distinct semantic signatures"
        )

    intent = _object(value["intent_model"], "intent_model")
    _exact_keys(
        intent,
        (
            "intended_outcome",
            "claims",
            "must_be_true",
            "must_not_happen",
            "whole_object_considerations",
            "uncertainties",
        ),
        "intent_model",
    )
    _text(intent["intended_outcome"], "intended_outcome")
    claim_ids: set[str] = set()
    for claim in _objects(intent["claims"], "intent claims"):
        _exact_keys(claim, ("id", "statement", "strength", "blocking", "evidence"), "intent claim")
        claim_id = _identifier(claim["id"], "intent claim id")
        if claim_id in claim_ids:
            raise _invalid("intent claim IDs must be unique")
        claim_ids.add(claim_id)
        _text(claim["statement"], "intent claim statement")
        if claim["strength"] not in INTENT_STRENGTHS:
            raise _invalid("intent claim strength is invalid")
        if type(claim["blocking"]) is not bool:
            raise _invalid("intent claim blocking must be boolean")
        _strings(claim["evidence"], "intent claim evidence")
    for name in ("must_be_true", "must_not_happen", "whole_object_considerations", "uncertainties"):
        _strings(intent[name], name)

    prediction_ids: set[str] = set()
    for prediction in _objects(value["behavioral_predictions"], "behavioral_predictions"):
        _exact_keys(prediction, ("hypothesis_id", "prediction", "failure_modes", "evidence_needed"), "behavioral prediction")
        hypothesis_id = _identifier(prediction["hypothesis_id"], "behavioral hypothesis id")
        if hypothesis_id not in geometry_ids:
            raise _invalid("behavioral prediction references unknown geometry")
        prediction_ids.add(hypothesis_id)
        _text(prediction["prediction"], "behavioral prediction")
        _strings(prediction["failure_modes"], "failure_modes")
        _strings(prediction["evidence_needed"], "evidence_needed")
    if ambiguity["material"] and prediction_ids != geometry_ids:
        raise _invalid("material hypotheses each require a behavioral prediction")

    for item in _objects(value["discriminating_evidence_needed"], "discriminating evidence"):
        _exact_keys(item, ("hypothesis_ids", "question", "suggested_observations"), "discriminating evidence")
        hypothesis_ids = set(_strings(item["hypothesis_ids"], "hypothesis_ids"))
        if not hypothesis_ids or not hypothesis_ids.issubset(geometry_ids):
            raise _invalid("discriminating evidence references unknown hypotheses")
        _text(item["question"], "discriminating question")
        _strings(item["suggested_observations"], "suggested observations")

    material_questions = _objects(value["material_questions"], "material_questions")
    if ambiguity["material"] and not material_questions:
        raise _invalid("material ambiguity requires factorized material questions")
    seen_questions: set[tuple[str, str]] = set()
    for item in material_questions:
        _exact_keys(
            item,
            (
                "dimension",
                "intent_strength",
                "decision_materiality",
                "statement",
                "blocking",
                "related_hypothesis_ids",
                "alternatives",
            ),
            "material question",
        )
        if item["dimension"] not in SCOUT_QUESTION_DIMENSIONS:
            raise _invalid("material question dimension is invalid")
        if item["intent_strength"] not in INTENT_STRENGTHS:
            raise _invalid("material question strength is invalid")
        if item["decision_materiality"] not in DECISION_MATERIALITIES:
            raise _invalid("material question decision materiality is invalid")
        if (
            item["dimension"] in GEOMETRY_CHANGING_DIMENSIONS
            and item["decision_materiality"] != "GEOMETRY_CHANGING"
        ):
            raise _invalid(
                "target, count, operation, placement, orientation, and symmetry "
                "questions are geometry-changing decisions"
            )
        _text(item["statement"], "material question statement")
        if type(item["blocking"]) is not bool:
            raise _invalid("material question blocking must be boolean")
        item["blocking"] = item["decision_materiality"] == "GEOMETRY_CHANGING"
        related = set(_strings(item["related_hypothesis_ids"], "related_hypothesis_ids"))
        if not related or not related.issubset(geometry_ids):
            raise _invalid("material question references unknown hypotheses")
        alternatives = _objects(item["alternatives"], "material question alternatives")
        if len(alternatives) < 2:
            raise _invalid("material question requires at least two alternatives")
        structured_states: list[dict[str, object]] = []
        for alternative in alternatives:
            _exact_keys(alternative, ("description", "geometric_state"), "question alternative")
            _text(alternative["description"], "question alternative description")
            geometric_state = alternative["geometric_state"]
            if isinstance(geometric_state, str):
                # Backward-compatible reader for persisted v2 scout fixtures.
                _text(geometric_state, "question alternative geometric_state")
                continue
            state = _object(geometric_state, "question alternative geometric_state")
            _exact_keys(
                state,
                ("dimension_value", "fixed_context"),
                "question alternative geometric_state",
            )
            _text(state["dimension_value"], "question alternative dimension_value")
            _text(state["fixed_context"], "question alternative fixed_context")
            structured_states.append(state)
        if structured_states and len(structured_states) != len(alternatives):
            raise _invalid("question alternatives must use one geometric_state format")
        if structured_states:
            contexts = {
                str(state["fixed_context"]).strip().casefold()
                for state in structured_states
            }
            if len(contexts) != 1:
                raise _invalid("question alternatives must share one fixed context")
            values = {
                str(state["dimension_value"]).strip().casefold()
                for state in structured_states
            }
            if len(values) != len(structured_states):
                raise _invalid("question alternatives must have distinct dimension values")
        signature = (str(item["dimension"]), str(item["statement"]).strip().lower())
        if signature in seen_questions:
            raise _invalid("material questions must be independently stated")
        seen_questions.add(signature)

    return json.loads(json.dumps(value))


def _object(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _invalid(f"{name} must be an object")
    return value


def _objects(value: object, name: str) -> list[dict[str, object]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise _invalid(f"{name} must be an array of objects")
    return value


def _strings(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise _invalid(f"{name} must be an array of strings")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be non-empty text")
    return value


def _identifier(value: object, name: str) -> str:
    return _text(value, name)


def _exact_keys(value: dict[str, object], keys: object, name: str) -> None:
    expected = set(keys)
    if set(value) != expected:
        raise _invalid(f"{name} fields do not match the contract")


def _invalid(message: str) -> WorkbenchFailure:
    return WorkbenchFailure("scout_invalid_response", message)
