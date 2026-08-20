"""Strict, order-invariant referee contract for Datum Arena.

The referee never creates or edits geometry.  It sees a bundle of candidates
that was sealed before either model call and may select one only by citing
request clauses and source relations whose joint support uniquely identifies
that candidate.  Two calls use the same evidence with a deterministic label
reversal; disagreement is an abstention.

This module is intentionally isolated from the frozen E31 controller/provider
path.  It has no target, evaluator, CAD-kernel, or network dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, Sequence

from .hashing import sha256_json, sha256_text


REFEREE_CONTRACT = "datum_arena_referee_v1"
QUESTION_SCHEMA = "datum_arena_referee_question_v1"
CALL_PACKET_SCHEMA = "datum_arena_referee_call_packet_v1"
CONSENSUS_SCHEMA = "datum_arena_referee_consensus_v1"
MAX_REFEREE_CANDIDATES = 6
ALLOWED_RELATION_PREDICATES = frozenset(
    {
        "boundary_of",
        "centrally_symmetric",
        "coaxial",
        "coincident",
        "coplanar",
        "distance_farthest",
        "distance_nearest",
        "endpoint_of",
        "hosted_by",
        "member_of",
        "parallel",
        "perpendicular",
        "rank_maximum",
        "rank_minimum",
        "same_equivalence",
    }
)

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")


class RefereeContractError(ValueError):
    """Raised when a referee artifact is outside the closed contract."""


class RefereeDecision(StrEnum):
    SELECT = "select"
    ABSTAIN = "abstain"


class RefereeReason(StrEnum):
    REQUEST_RELATION_MATCH = "request_relation_match"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    TRUE_SEMANTIC_AMBIGUITY = "true_semantic_ambiguity"


class ConsensusStatus(StrEnum):
    SELECTED = "selected"
    ABSTAINED = "abstained"


class ConsensusReason(StrEnum):
    STABLE_RELATION_MATCH = "stable_relation_match"
    REFEREE_ABSTAINED = "referee_abstained"
    ORDER_DISAGREEMENT = "order_disagreement"
    TRUE_SEMANTIC_AMBIGUITY = "true_semantic_ambiguity"


@dataclass(frozen=True)
class ValidatedRefereeResponse:
    question_sha256: str
    call_order: int
    decision: RefereeDecision
    reason: RefereeReason
    selected_candidate_sha256: str | None
    cited_clause_ids: tuple[str, ...]
    cited_relation_ids: tuple[str, ...]
    response_sha256: str


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    observed = set(value)
    if observed != expected:
        raise RefereeContractError(
            f"{label} keys differ (missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)})"
        )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RefereeContractError(f"{label} must be an object")
    return value


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise RefereeContractError(f"{label} must be a lowercase SHA-256")
    return value


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
        raise RefereeContractError(f"{label} must be a bounded identifier")
    return value


def _identifier_list(
    value: Any, label: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise RefereeContractError(f"{label} must be an array")
    items = tuple(_identifier(item, f"{label}[]") for item in value)
    if not allow_empty and not items:
        raise RefereeContractError(f"{label} must not be empty")
    if len(set(items)) != len(items):
        raise RefereeContractError(f"{label} must contain unique identifiers")
    if tuple(sorted(items)) != items:
        raise RefereeContractError(f"{label} must be sorted")
    return items


def _content_sha256(value: Mapping[str, Any], hash_key: str) -> str:
    return sha256_json({key: item for key, item in value.items() if key != hash_key})


def _verify_content_hash(
    value: Mapping[str, Any], hash_key: str, label: str
) -> str:
    declared = _sha256(value.get(hash_key), f"{label}.{hash_key}")
    observed = _content_sha256(value, hash_key)
    if declared != observed:
        raise RefereeContractError(f"{label} content hash differs")
    return declared


def _canonical_clause_rows(
    clauses: Sequence[Mapping[str, Any]],
    instruction_text: str,
) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(clauses):
        value = _mapping(raw, f"clauses[{index}]")
        _exact_keys(
            value,
            {
                "clause_id",
                "source_span",
                "source_text_sha256",
                "relation_ids",
                "relation_quantifier",
            },
            f"clauses[{index}]",
        )
        clause_id = _identifier(value["clause_id"], f"clauses[{index}].clause_id")
        if clause_id in seen:
            raise RefereeContractError("clause IDs must be unique")
        seen.add(clause_id)
        span = value["source_span"]
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(type(item) is not int for item in span)
            or span[0] < 0
            or span[1] <= span[0]
            or span[1] > len(instruction_text)
        ):
            raise RefereeContractError(
                "clause source_span must be an in-bounds Unicode-codepoint [start, end]"
            )
        source_text_sha256 = _sha256(
            value["source_text_sha256"],
            f"clauses[{index}].source_text_sha256",
        )
        if source_text_sha256 != sha256_text(instruction_text[span[0] : span[1]]):
            raise RefereeContractError("clause text hash differs from its instruction span")
        relation_ids = _identifier_list(
            value["relation_ids"], f"clauses[{index}].relation_ids"
        )
        relation_quantifier = value["relation_quantifier"]
        if relation_quantifier not in {"all", "any"}:
            raise RefereeContractError(
                "clause relation_quantifier must be 'all' or 'any'"
            )
        rows.append(
            {
                "clause_id": clause_id,
                "source_span": list(span),
                "source_text_sha256": source_text_sha256,
                "relation_ids": list(relation_ids),
                "relation_quantifier": relation_quantifier,
            }
        )
    rows.sort(key=lambda item: item["clause_id"])
    by_span = sorted(rows, key=lambda item: tuple(item["source_span"]))
    if any(
        left["source_span"][1] > right["source_span"][0]
        for left, right in zip(by_span, by_span[1:], strict=False)
    ):
        raise RefereeContractError("request clause spans must not overlap")
    return tuple(rows)


def _canonical_relation_rows(
    relation_support: Sequence[Mapping[str, Any]],
    candidate_sha256s: tuple[str, ...],
) -> tuple[dict[str, Any], ...]:
    candidates = set(candidate_sha256s)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(relation_support):
        value = _mapping(raw, f"relation_support[{index}]")
        _exact_keys(
            value,
            {"relation_id", "predicate", "candidate_sha256s"},
            f"relation_support[{index}]",
        )
        relation_id = _identifier(
            value["relation_id"], f"relation_support[{index}].relation_id"
        )
        if relation_id in seen:
            raise RefereeContractError("relation IDs must be unique")
        seen.add(relation_id)
        predicate = value["predicate"]
        if predicate not in ALLOWED_RELATION_PREDICATES:
            raise RefereeContractError("relation predicate is not source-verifiable")
        raw_support = value["candidate_sha256s"]
        if not isinstance(raw_support, list) or not raw_support:
            raise RefereeContractError("relation support must be a non-empty array")
        support = tuple(
            sorted(
                {
                    _sha256(item, f"relation_support[{index}].candidate_sha256s[]")
                    for item in raw_support
                }
            )
        )
        if len(support) != len(raw_support):
            raise RefereeContractError("relation support candidates must be unique")
        if not set(support).issubset(candidates):
            raise RefereeContractError("relation support names an unknown candidate")
        rows.append(
            {
                "relation_id": relation_id,
                "predicate": predicate,
                "candidate_sha256s": list(support),
            }
        )
    rows.sort(key=lambda item: item["relation_id"])
    return tuple(rows)


def _complete_critical_support(
    *,
    clause_rows: Sequence[Mapping[str, Any]],
    critical_clause_ids: Sequence[str],
    relation_rows: Sequence[Mapping[str, Any]],
    candidate_sha256s: Sequence[str],
) -> frozenset[str]:
    """Evaluate the complete request Boolean without model cherry-picking.

    ``all`` means intersection within a clause, ``any`` means union, and every
    critical clause must hold, so clause results are intersected.  This is the
    only support set a referee is allowed to confirm.  In the E32 scored path
    the same closure is computed locally and no referee call is made.
    """

    relation_support = {
        row["relation_id"]: frozenset(row["candidate_sha256s"])
        for row in relation_rows
    }
    clauses = {row["clause_id"]: row for row in clause_rows}
    complete = frozenset(candidate_sha256s)
    for clause_id in critical_clause_ids:
        clause = clauses[clause_id]
        sets = [relation_support[item] for item in clause["relation_ids"]]
        if clause["relation_quantifier"] == "all":
            clause_support = sets[0]
            for supported in sets[1:]:
                clause_support = clause_support.intersection(supported)
        else:
            clause_support = frozenset().union(*sets)
        complete = complete.intersection(clause_support)
    return complete


def build_referee_question(
    *,
    instruction_text: str,
    atlas_bundle_sha256: str,
    ambiguity_certificate_sha256: str,
    candidate_sha256s: Sequence[str],
    clauses: Sequence[Mapping[str, Any]],
    relation_support: Sequence[Mapping[str, Any]],
    critical_clause_ids: Sequence[str],
    unconsumed_modifier_spans: Sequence[Sequence[int]] = (),
    true_semantic_ambiguity: bool = False,
) -> dict[str, Any]:
    """Build one order-invariant, self-hashed referee question."""

    candidates = tuple(
        sorted(_sha256(item, "candidate_sha256s[]") for item in candidate_sha256s)
    )
    if not 2 <= len(candidates) <= MAX_REFEREE_CANDIDATES:
        raise RefereeContractError(
            f"referee questions require 2-{MAX_REFEREE_CANDIDATES} candidates"
        )
    if len(set(candidates)) != len(candidates):
        raise RefereeContractError("referee candidate hashes must be unique")
    if type(true_semantic_ambiguity) is not bool:
        raise RefereeContractError("true_semantic_ambiguity must be a boolean")
    if not isinstance(instruction_text, str) or not instruction_text:
        raise RefereeContractError("instruction_text must be non-empty text")
    if unconsumed_modifier_spans:
        raise RefereeContractError(
            "a referee question cannot contain unconsumed request modifiers"
        )

    clause_rows = _canonical_clause_rows(clauses, instruction_text)
    critical_ids = tuple(
        sorted(
            _identifier(item, "critical_clause_ids[]")
            for item in critical_clause_ids
        )
    )
    if not critical_ids or len(set(critical_ids)) != len(critical_ids):
        raise RefereeContractError("critical_clause_ids must be non-empty and unique")
    if not set(critical_ids).issubset({row["clause_id"] for row in clause_rows}):
        raise RefereeContractError("critical_clause_ids names an unknown clause")
    relation_rows = _canonical_relation_rows(relation_support, candidates)
    clause_relation_ids = {
        relation_id
        for row in clause_rows
        for relation_id in row["relation_ids"]
    }
    support_relation_ids = {row["relation_id"] for row in relation_rows}
    if clause_relation_ids != support_relation_ids:
        raise RefereeContractError(
            "clause relation IDs must exactly match relation-support IDs"
        )
    supported_candidates = {
        candidate
        for row in relation_rows
        for candidate in row["candidate_sha256s"]
    }
    if supported_candidates != set(candidates):
        raise RefereeContractError("every referee candidate must have relation support")
    complete_support = _complete_critical_support(
        clause_rows=clause_rows,
        critical_clause_ids=critical_ids,
        relation_rows=relation_rows,
        candidate_sha256s=candidates,
    )
    if true_semantic_ambiguity != (len(complete_support) > 1):
        raise RefereeContractError(
            "true_semantic_ambiguity must equal the complete critical-clause Boolean"
        )

    question: dict[str, Any] = {
        "schema_version": QUESTION_SCHEMA,
        "instruction_text": instruction_text,
        "instruction_sha256": sha256_text(instruction_text),
        "span_encoding": "unicode_codepoint_half_open",
        "atlas_bundle_sha256": _sha256(
            atlas_bundle_sha256, "atlas_bundle_sha256"
        ),
        "ambiguity_certificate_sha256": _sha256(
            ambiguity_certificate_sha256, "ambiguity_certificate_sha256"
        ),
        "candidate_sha256s": list(candidates),
        "clauses": list(clause_rows),
        "critical_clause_ids": list(critical_ids),
        "unconsumed_modifier_spans": [],
        "relation_support": list(relation_rows),
        "true_semantic_ambiguity": true_semantic_ambiguity,
        "permutation_policy": "lexical_then_derangement_v1",
    }
    question["question_sha256"] = _content_sha256(question, "question_sha256")
    return question


def verify_referee_question(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize a persisted question."""

    raw = _mapping(value, "question")
    _exact_keys(
        raw,
        {
            "schema_version",
            "instruction_text",
            "instruction_sha256",
            "span_encoding",
            "atlas_bundle_sha256",
            "ambiguity_certificate_sha256",
            "candidate_sha256s",
            "clauses",
            "critical_clause_ids",
            "unconsumed_modifier_spans",
            "relation_support",
            "true_semantic_ambiguity",
            "permutation_policy",
            "question_sha256",
        },
        "question",
    )
    if raw["schema_version"] != QUESTION_SCHEMA:
        raise RefereeContractError("question schema is unsupported")
    if raw["permutation_policy"] != "lexical_then_derangement_v1":
        raise RefereeContractError("question permutation policy is unsupported")
    if raw["span_encoding"] != "unicode_codepoint_half_open":
        raise RefereeContractError("question span encoding is unsupported")
    rebuilt = build_referee_question(
        instruction_text=raw["instruction_text"],
        atlas_bundle_sha256=raw["atlas_bundle_sha256"],
        ambiguity_certificate_sha256=raw["ambiguity_certificate_sha256"],
        candidate_sha256s=raw["candidate_sha256s"],
        clauses=raw["clauses"],
        relation_support=raw["relation_support"],
        critical_clause_ids=raw["critical_clause_ids"],
        unconsumed_modifier_spans=raw["unconsumed_modifier_spans"],
        true_semantic_ambiguity=raw["true_semantic_ambiguity"],
    )
    if dict(raw) != rebuilt:
        raise RefereeContractError("question is not canonical or its hash differs")
    return rebuilt


def build_referee_call_packets(
    question: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create the only two allowed labelings: lexical order, then its reverse."""

    verified = verify_referee_question(question)
    candidates = tuple(verified["candidate_sha256s"])
    labels = tuple(f"candidate_{index:02d}" for index in range(1, len(candidates) + 1))
    packets: list[dict[str, Any]] = []
    deranged = (
        tuple(reversed(candidates))
        if len(candidates) % 2 == 0
        else (*candidates[1:], candidates[0])
    )
    for call_order, ordered in ((1, candidates), (2, deranged)):
        packet: dict[str, Any] = {
            "schema_version": CALL_PACKET_SCHEMA,
            "question_sha256": verified["question_sha256"],
            "call_order": call_order,
            "label_to_candidate_sha256": dict(zip(labels, ordered, strict=True)),
            "permutation_policy": "lexical_then_derangement_v1",
        }
        packet["call_packet_sha256"] = _content_sha256(
            packet, "call_packet_sha256"
        )
        packets.append(packet)
    return packets[0], packets[1]


def referee_response_json_schema(
    question: Mapping[str, Any], call_packet: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the strict structured-output schema for one frozen call packet."""

    verified_question = verify_referee_question(question)
    packet = verify_referee_call_packet(call_packet, verified_question)
    labels = sorted(packet["label_to_candidate_sha256"])
    clause_ids = sorted(row["clause_id"] for row in verified_question["clauses"])
    relation_ids = sorted(
        row["relation_id"] for row in verified_question["relation_support"]
    )
    properties: dict[str, Any] = {
        "contract": {"type": "string", "enum": [REFEREE_CONTRACT]},
        "question_sha256": {
            "type": "string",
            "enum": [verified_question["question_sha256"]],
        },
        "call_order": {"type": "integer", "enum": [packet["call_order"]]},
        "decision": {
            "type": "string",
            "enum": [item.value for item in RefereeDecision],
        },
        "selected_label": {
            "anyOf": [{"type": "string", "enum": labels}, {"type": "null"}]
        },
        "reason": {
            "type": "string",
            "enum": [item.value for item in RefereeReason],
        },
        "cited_clause_ids": {
            "type": "array",
            "items": {"type": "string", "enum": clause_ids},
            "maxItems": len(clause_ids),
        },
        "cited_relation_ids": {
            "type": "array",
            "items": {"type": "string", "enum": relation_ids},
            "maxItems": len(relation_ids),
        },
    }
    return {
        "type": "json_schema",
        "name": "datum_arena_referee",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


def verify_referee_call_packet(
    value: Mapping[str, Any], question: Mapping[str, Any]
) -> dict[str, Any]:
    raw = _mapping(value, "call packet")
    _exact_keys(
        raw,
        {
            "schema_version",
            "question_sha256",
            "call_order",
            "label_to_candidate_sha256",
            "permutation_policy",
            "call_packet_sha256",
        },
        "call packet",
    )
    verified_question = verify_referee_question(question)
    if raw["schema_version"] != CALL_PACKET_SCHEMA:
        raise RefereeContractError("call packet schema is unsupported")
    if raw["question_sha256"] != verified_question["question_sha256"]:
        raise RefereeContractError("call packet question hash differs")
    if raw["call_order"] not in {1, 2} or type(raw["call_order"]) is not int:
        raise RefereeContractError("call_order must be 1 or 2")
    expected = build_referee_call_packets(verified_question)[raw["call_order"] - 1]
    if dict(raw) != expected:
        raise RefereeContractError("call packet is not the frozen permutation")
    return expected


def validate_referee_response(
    value: Mapping[str, Any],
    *,
    question: Mapping[str, Any],
    call_packet: Mapping[str, Any],
) -> ValidatedRefereeResponse:
    """Validate a response and prove any selection has unique cited support."""

    verified_question = verify_referee_question(question)
    packet = verify_referee_call_packet(call_packet, verified_question)
    raw = _mapping(value, "referee response")
    _exact_keys(
        raw,
        {
            "contract",
            "question_sha256",
            "call_order",
            "decision",
            "selected_label",
            "reason",
            "cited_clause_ids",
            "cited_relation_ids",
        },
        "referee response",
    )
    if raw["contract"] != REFEREE_CONTRACT:
        raise RefereeContractError("referee response contract is unsupported")
    if raw["question_sha256"] != verified_question["question_sha256"]:
        raise RefereeContractError("referee response question hash differs")
    if raw["call_order"] != packet["call_order"]:
        raise RefereeContractError("referee response call order differs")
    try:
        decision = RefereeDecision(raw["decision"])
        reason = RefereeReason(raw["reason"])
    except (TypeError, ValueError) as error:
        raise RefereeContractError("referee response enum is unsupported") from error
    clause_ids = _identifier_list(
        raw["cited_clause_ids"],
        "referee response cited_clause_ids",
        allow_empty=True,
    )
    relation_ids = _identifier_list(
        raw["cited_relation_ids"],
        "referee response cited_relation_ids",
        allow_empty=True,
    )

    clauses = {
        row["clause_id"]: set(row["relation_ids"])
        for row in verified_question["clauses"]
    }
    support = {
        row["relation_id"]: set(row["candidate_sha256s"])
        for row in verified_question["relation_support"]
    }
    if not set(clause_ids).issubset(clauses):
        raise RefereeContractError("referee cited an unknown request clause")
    if not set(relation_ids).issubset(support):
        raise RefereeContractError("referee cited an unknown source relation")

    selected_candidate: str | None = None
    complete_support = _complete_critical_support(
        clause_rows=verified_question["clauses"],
        critical_clause_ids=verified_question["critical_clause_ids"],
        relation_rows=verified_question["relation_support"],
        candidate_sha256s=verified_question["candidate_sha256s"],
    )
    if decision == RefereeDecision.SELECT:
        if verified_question["true_semantic_ambiguity"]:
            raise RefereeContractError(
                "a referee cannot break certified true semantic ambiguity"
            )
        if reason != RefereeReason.REQUEST_RELATION_MATCH:
            raise RefereeContractError("a selection requires request_relation_match")
        label = raw["selected_label"]
        label_map = packet["label_to_candidate_sha256"]
        if not isinstance(label, str) or label not in label_map:
            raise RefereeContractError("selected_label is unknown")
        if not clause_ids or not relation_ids:
            raise RefereeContractError(
                "a selection must cite request clauses and source relations"
            )
        critical_clause_ids = set(verified_question["critical_clause_ids"])
        if set(clause_ids) != critical_clause_ids:
            raise RefereeContractError(
                "a selection must cite every and only critical request clause"
            )
        cited_clause_relations = set().union(*(clauses[item] for item in clause_ids))
        if not set(relation_ids).issubset(cited_clause_relations):
            raise RefereeContractError(
                "every cited relation must be attached to a cited request clause"
            )
        if any(not (clauses[item] & set(relation_ids)) for item in clause_ids):
            raise RefereeContractError(
                "each cited clause must contribute a cited source relation"
            )
        clause_rows = {
            row["clause_id"]: row for row in verified_question["clauses"]
        }
        for clause_id in clause_ids:
            attached = set(clause_rows[clause_id]["relation_ids"])
            cited_attached = attached & set(relation_ids)
            quantifier = clause_rows[clause_id]["relation_quantifier"]
            if quantifier == "all" and cited_attached != attached:
                raise RefereeContractError(
                    "an all-of critical clause must cite all attached relations"
                )
            if quantifier == "any" and not cited_attached:
                raise RefereeContractError(
                    "an any-of critical clause must cite an attached relation"
                )
        supported = set(verified_question["candidate_sha256s"])
        for relation_id in relation_ids:
            supported.intersection_update(support[relation_id])
        selected_candidate = label_map[label]
        if complete_support != {selected_candidate}:
            raise RefereeContractError(
                "the complete critical-clause Boolean does not uniquely support "
                "the selected candidate"
            )
        if supported != {selected_candidate}:
            raise RefereeContractError(
                "cited relations do not uniquely identify the selected candidate"
            )
    else:
        if raw["selected_label"] is not None:
            raise RefereeContractError("an abstention must use selected_label=null")
        if clause_ids or relation_ids:
            raise RefereeContractError("an abstention must not claim decisive evidence")
        expected_reason = (
            RefereeReason.TRUE_SEMANTIC_AMBIGUITY
            if verified_question["true_semantic_ambiguity"]
            else RefereeReason.INSUFFICIENT_EVIDENCE
        )
        if reason != expected_reason:
            raise RefereeContractError("abstention reason differs from the certificate")

    canonical_response = {
        "contract": REFEREE_CONTRACT,
        "question_sha256": verified_question["question_sha256"],
        "call_order": packet["call_order"],
        "decision": decision.value,
        "selected_label": raw["selected_label"],
        "reason": reason.value,
        "cited_clause_ids": list(clause_ids),
        "cited_relation_ids": list(relation_ids),
    }
    if dict(raw) != canonical_response:
        raise RefereeContractError("referee response is not canonical")
    return ValidatedRefereeResponse(
        question_sha256=verified_question["question_sha256"],
        call_order=packet["call_order"],
        decision=decision,
        reason=reason,
        selected_candidate_sha256=selected_candidate,
        cited_clause_ids=clause_ids,
        cited_relation_ids=relation_ids,
        response_sha256=sha256_json(canonical_response),
    )


def resolve_referee_consensus(
    question: Mapping[str, Any],
    first: ValidatedRefereeResponse,
    second: ValidatedRefereeResponse,
) -> dict[str, Any]:
    """Resolve two already validated, oppositely labeled calls."""

    verified_question = verify_referee_question(question)
    expected_hash = verified_question["question_sha256"]
    if (
        first.question_sha256 != expected_hash
        or second.question_sha256 != expected_hash
        or (first.call_order, second.call_order) != (1, 2)
    ):
        raise RefereeContractError("referee responses do not form the two-call pair")

    selected: str | None = None
    if verified_question["true_semantic_ambiguity"]:
        status = ConsensusStatus.ABSTAINED
        reason = ConsensusReason.TRUE_SEMANTIC_AMBIGUITY
    elif (
        first.decision == RefereeDecision.SELECT
        and second.decision == RefereeDecision.SELECT
        and first.selected_candidate_sha256 == second.selected_candidate_sha256
    ):
        status = ConsensusStatus.SELECTED
        reason = ConsensusReason.STABLE_RELATION_MATCH
        selected = first.selected_candidate_sha256
    elif (
        first.decision == RefereeDecision.ABSTAIN
        or second.decision == RefereeDecision.ABSTAIN
    ):
        status = ConsensusStatus.ABSTAINED
        reason = ConsensusReason.REFEREE_ABSTAINED
    else:
        status = ConsensusStatus.ABSTAINED
        reason = ConsensusReason.ORDER_DISAGREEMENT

    result: dict[str, Any] = {
        "schema_version": CONSENSUS_SCHEMA,
        "question_sha256": expected_hash,
        "status": status.value,
        "reason": reason.value,
        "selected_candidate_sha256": selected,
        "response_sha256s": [first.response_sha256, second.response_sha256],
    }
    result["consensus_sha256"] = _content_sha256(result, "consensus_sha256")
    return result


def resolve_referee_pair(
    question: Mapping[str, Any],
    first_response: Mapping[str, Any],
    second_response: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both frozen permutations before resolving their consensus."""

    first_packet, second_packet = build_referee_call_packets(question)
    first = validate_referee_response(
        first_response, question=question, call_packet=first_packet
    )
    second = validate_referee_response(
        second_response, question=question, call_packet=second_packet
    )
    return resolve_referee_consensus(question, first, second)


__all__ = [
    "CALL_PACKET_SCHEMA",
    "ALLOWED_RELATION_PREDICATES",
    "CONSENSUS_SCHEMA",
    "MAX_REFEREE_CANDIDATES",
    "QUESTION_SCHEMA",
    "REFEREE_CONTRACT",
    "ConsensusReason",
    "ConsensusStatus",
    "RefereeContractError",
    "RefereeDecision",
    "RefereeReason",
    "ValidatedRefereeResponse",
    "build_referee_call_packets",
    "build_referee_question",
    "referee_response_json_schema",
    "resolve_referee_consensus",
    "resolve_referee_pair",
    "validate_referee_response",
    "verify_referee_call_packet",
    "verify_referee_question",
]
