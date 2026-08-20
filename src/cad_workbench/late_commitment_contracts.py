"""Closed immutable contracts for the late-commitment portfolio profile."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Mapping


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_OPERATIONS = frozenset({"ADD", "REMOVE", "REPLACE", "MODIFY", "TRANSFORM"})
_CONFIDENCE = frozenset({"HIGH", "MEDIUM", "LOW"})
_MATERIALITY = frozenset({"GEOMETRY_CHANGING", "LOW_IMPACT"})
_SELECTION_DISPOSITIONS = frozenset(
    {"SELECT", "PORTFOLIO_INCOMPLETE", "REJECT_ALL"}
)
_VERIFICATION_DISPOSITIONS = frozenset({"ACCEPT", "REPAIR", "REJECT"})
_ISSUE_DISPOSITIONS = frozenset({"CLOSED", "STILL_OPEN", "SUPERSEDED"})
_CHECK_RESULTS = frozenset({"PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE"})


def canonical_digest(value: Mapping[str, object]) -> str:
    """Return a stable digest and reject non-finite or non-JSON data."""

    if not isinstance(value, Mapping):
        raise ValueError("canonical value must be an object")
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError(
            "canonical value must contain only finite JSON data"
        ) from error
    return hashlib.sha256(payload).hexdigest()


def _keys(data: Mapping[str, object], expected: set[str], name: str) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{name} must be an object")
    unknown = set(data) - expected
    missing = expected - set(data)
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {sorted(unknown)}")
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value.strip()


def _optional_text(name: str, value: object) -> str | None:
    if value is None:
        return None
    return _text(name, value)


def _sha(name: str, value: object) -> str:
    text = _text(name, value)
    if _SHA256.fullmatch(text) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return text


def _strings(name: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    result = tuple(_text(name, item) for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicates")
    return result


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _boolean(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")
    return value


def _optional_count(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ValueError("count must be a positive integer or null")
    return value


@dataclass(frozen=True, slots=True)
class LiteralDimension:
    name: str
    value: float
    unit: str
    clause: str

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "LiteralDimension":
        _keys(data, {"name", "value", "unit", "clause"}, "literal dimension")
        return cls(
            _text("dimension name", data["name"]),
            _finite_number("dimension value", data["value"]),
            _text("dimension unit", data["unit"]),
            _text("dimension clause", data["clause"]),
        )

    def to_data(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "clause": self.clause,
        }


@dataclass(frozen=True, slots=True)
class RequestFactsRecord:
    facts_id: str
    request_id: str
    request_sha256: str
    literal_clauses: tuple[str, ...]
    dimensions: tuple[LiteralDimension, ...]
    feature_counts: tuple[int, ...]
    preservation_clauses: tuple[str, ...]
    named_operations: tuple[str, ...]
    explicit_relationships: tuple[str, ...]
    unresolved_wording: tuple[str, ...]

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "RequestFactsRecord":
        fields = {
            "facts_id",
            "request_id",
            "request_sha256",
            "literal_clauses",
            "dimensions",
            "feature_counts",
            "preservation_clauses",
            "named_operations",
            "explicit_relationships",
            "unresolved_wording",
        }
        _keys(data, fields, "request facts")
        raw_dimensions = data["dimensions"]
        if not isinstance(raw_dimensions, list) or any(
            not isinstance(item, Mapping) for item in raw_dimensions
        ):
            raise ValueError("dimensions must be an array of objects")
        raw_counts = data["feature_counts"]
        if not isinstance(raw_counts, list):
            raise ValueError("feature_counts must be an array")
        counts: list[int] = []
        for count in raw_counts:
            if type(count) is not int or count <= 0:
                raise ValueError("feature count must be a positive integer")
            counts.append(count)
        return cls(
            _text("facts_id", data["facts_id"]),
            _text("request_id", data["request_id"]),
            _sha("request_sha256", data["request_sha256"]),
            _strings("literal_clauses", data["literal_clauses"]),
            tuple(LiteralDimension.from_data(item) for item in raw_dimensions),
            tuple(counts),
            _strings("preservation_clauses", data["preservation_clauses"]),
            _strings("named_operations", data["named_operations"]),
            _strings("explicit_relationships", data["explicit_relationships"]),
            _strings("unresolved_wording", data["unresolved_wording"]),
        )

    def to_data(self) -> dict[str, object]:
        return {
            "facts_id": self.facts_id,
            "request_id": self.request_id,
            "request_sha256": self.request_sha256,
            "literal_clauses": list(self.literal_clauses),
            "dimensions": [item.to_data() for item in self.dimensions],
            "feature_counts": list(self.feature_counts),
            "preservation_clauses": list(self.preservation_clauses),
            "named_operations": list(self.named_operations),
            "explicit_relationships": list(self.explicit_relationships),
            "unresolved_wording": list(self.unresolved_wording),
        }


@dataclass(frozen=True, slots=True)
class SemanticSignature:
    target: str
    operation: str
    placement: str
    orientation: str | None
    extent: str
    count: int | None

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "SemanticSignature":
        _keys(
            data,
            {"target", "operation", "placement", "orientation", "extent", "count"},
            "semantic signature",
        )
        operation = _text("operation", data["operation"])
        if operation not in _OPERATIONS:
            raise ValueError(f"operation must be one of {sorted(_OPERATIONS)}")
        return cls(
            _text("target", data["target"]),
            operation,
            _text("placement", data["placement"]),
            _optional_text("orientation", data["orientation"]),
            _text("extent", data["extent"]),
            _optional_count(data["count"]),
        )

    def to_data(self) -> dict[str, object]:
        return {
            "target": self.target,
            "operation": self.operation,
            "placement": self.placement,
            "orientation": self.orientation,
            "extent": self.extent,
            "count": self.count,
        }


@dataclass(frozen=True, slots=True)
class ControlledContrast:
    varied_dimension: str
    fixed_context: tuple[tuple[str, str], ...]
    alternatives: tuple[str, ...]
    selected_alternative: str
    constructed_alternatives: tuple[str, ...]
    coverage_limitation: str | None

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "ControlledContrast":
        _keys(
            data,
            {
                "varied_dimension",
                "fixed_context",
                "alternatives",
                "selected_alternative",
                "constructed_alternatives",
                "coverage_limitation",
            },
            "controlled contrast",
        )
        varied = _text("varied_dimension", data["varied_dimension"])
        raw_context = data["fixed_context"]
        if not isinstance(raw_context, Mapping):
            raise ValueError("fixed_context must be an object")
        if varied in raw_context:
            raise ValueError("fixed_context cannot contain the varied dimension")
        context = tuple(
            sorted(
                (
                    _text("fixed_context key", key),
                    _text("fixed_context value", value),
                )
                for key, value in raw_context.items()
            )
        )
        alternatives = _strings("alternatives", data["alternatives"])
        if len(alternatives) < 2:
            raise ValueError("contrast requires at least two alternatives")
        selected = _text("selected_alternative", data["selected_alternative"])
        if selected not in alternatives:
            raise ValueError("selected_alternative must be declared")
        constructed = _strings(
            "constructed_alternatives", data["constructed_alternatives"]
        )
        if not constructed or any(item not in alternatives for item in constructed):
            raise ValueError("constructed alternatives must be declared and non-empty")
        return cls(
            varied,
            context,
            alternatives,
            selected,
            constructed,
            _optional_text("coverage_limitation", data["coverage_limitation"]),
        )

    def to_data(self) -> dict[str, object]:
        return {
            "varied_dimension": self.varied_dimension,
            "fixed_context": dict(self.fixed_context),
            "alternatives": list(self.alternatives),
            "selected_alternative": self.selected_alternative,
            "constructed_alternatives": list(self.constructed_alternatives),
            "coverage_limitation": self.coverage_limitation,
        }


@dataclass(frozen=True, slots=True)
class ProvisionalHypothesis:
    hypothesis_id: str
    request_facts_id: str
    request_facts_sha256: str
    interpretation: str
    semantic_signature: SemanticSignature
    confidence: str
    decision_materiality: str
    evidence_ids: tuple[str, ...]
    contrasts: tuple[ControlledContrast, ...]

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "ProvisionalHypothesis":
        _keys(
            data,
            {
                "hypothesis_id",
                "request_facts_id",
                "request_facts_sha256",
                "interpretation",
                "semantic_signature",
                "confidence",
                "decision_materiality",
                "evidence_ids",
                "contrasts",
            },
            "provisional hypothesis",
        )
        confidence = _text("confidence", data["confidence"])
        if confidence not in _CONFIDENCE:
            raise ValueError("confidence is invalid")
        materiality = _text("decision materiality", data["decision_materiality"])
        if materiality not in _MATERIALITY:
            raise ValueError("decision materiality is invalid")
        signature = data["semantic_signature"]
        if not isinstance(signature, Mapping):
            raise ValueError("semantic_signature must be an object")
        raw_contrasts = data["contrasts"]
        if not isinstance(raw_contrasts, list) or any(
            not isinstance(item, Mapping) for item in raw_contrasts
        ):
            raise ValueError("contrasts must be an array of objects")
        return cls(
            _text("hypothesis_id", data["hypothesis_id"]),
            _text("request_facts_id", data["request_facts_id"]),
            _sha("request_facts_sha256", data["request_facts_sha256"]),
            _text("interpretation", data["interpretation"]),
            SemanticSignature.from_data(signature),
            confidence,
            materiality,
            _strings("evidence_ids", data["evidence_ids"]),
            tuple(ControlledContrast.from_data(item) for item in raw_contrasts),
        )

    def to_data(self) -> dict[str, object]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "request_facts_id": self.request_facts_id,
            "request_facts_sha256": self.request_facts_sha256,
            "interpretation": self.interpretation,
            "semantic_signature": self.semantic_signature.to_data(),
            "confidence": self.confidence,
            "decision_materiality": self.decision_materiality,
            "evidence_ids": list(self.evidence_ids),
            "contrasts": [item.to_data() for item in self.contrasts],
        }


@dataclass(frozen=True, slots=True)
class PortfolioEntry:
    hypothesis_id: str
    trial_id: str
    candidate_sha256: str
    validation_sha256: str
    receipt_binding_id: str | None
    evidence_ids: tuple[str, ...]

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "PortfolioEntry":
        _keys(
            data,
            {
                "hypothesis_id",
                "trial_id",
                "candidate_sha256",
                "validation_sha256",
                "receipt_binding_id",
                "evidence_ids",
            },
            "portfolio entry",
        )
        return cls(
            _text("hypothesis_id", data["hypothesis_id"]),
            _text("trial_id", data["trial_id"]),
            _sha("candidate_sha256", data["candidate_sha256"]),
            _sha("validation_sha256", data["validation_sha256"]),
            _optional_text("receipt_binding_id", data["receipt_binding_id"]),
            _strings("evidence_ids", data["evidence_ids"]),
        )

    def to_data(self) -> dict[str, object]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "trial_id": self.trial_id,
            "candidate_sha256": self.candidate_sha256,
            "validation_sha256": self.validation_sha256,
            "receipt_binding_id": self.receipt_binding_id,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True, slots=True)
class PortfolioRecord:
    portfolio_id: str
    request_facts_id: str
    request_facts_sha256: str
    base_snapshot_id: str
    entries: tuple[PortfolioEntry, ...]
    engineer_preferred_trial_id: str
    expansion_of: str | None

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "PortfolioRecord":
        _keys(
            data,
            {
                "portfolio_id",
                "request_facts_id",
                "request_facts_sha256",
                "base_snapshot_id",
                "entries",
                "engineer_preferred_trial_id",
                "expansion_of",
            },
            "portfolio",
        )
        raw_entries = data["entries"]
        if not isinstance(raw_entries, list) or any(
            not isinstance(item, Mapping) for item in raw_entries
        ):
            raise ValueError("portfolio entries must be an array of objects")
        entries = tuple(PortfolioEntry.from_data(item) for item in raw_entries)
        expansion_of = _optional_text("expansion_of", data["expansion_of"])
        if expansion_of is None and not 1 <= len(entries) <= 2:
            raise ValueError("an initial portfolio requires one or at most two entries")
        if expansion_of is not None and not 1 <= len(entries) <= 2:
            raise ValueError("a portfolio expansion contains one or two entries")
        trial_ids = tuple(item.trial_id for item in entries)
        if len(set(trial_ids)) != len(trial_ids):
            raise ValueError("portfolio trial IDs must be unique")
        preferred = _text(
            "engineer_preferred_trial_id", data["engineer_preferred_trial_id"]
        )
        if preferred not in trial_ids:
            raise ValueError("engineer preferred trial must be in the portfolio")
        return cls(
            _text("portfolio_id", data["portfolio_id"]),
            _text("request_facts_id", data["request_facts_id"]),
            _sha("request_facts_sha256", data["request_facts_sha256"]),
            _text("base_snapshot_id", data["base_snapshot_id"]),
            entries,
            preferred,
            expansion_of,
        )

    def to_data(self) -> dict[str, object]:
        return {
            "portfolio_id": self.portfolio_id,
            "request_facts_id": self.request_facts_id,
            "request_facts_sha256": self.request_facts_sha256,
            "base_snapshot_id": self.base_snapshot_id,
            "entries": [item.to_data() for item in self.entries],
            "engineer_preferred_trial_id": self.engineer_preferred_trial_id,
            "expansion_of": self.expansion_of,
        }


@dataclass(frozen=True, slots=True)
class SelectionReview:
    review_id: str
    portfolio_id: str
    portfolio_sha256: str
    disposition: str
    summary: str
    request_reading: str
    uncertainty_dimensions: tuple[str, ...]
    strongest_missing_interpretation: str | None
    strongest_missing_interpretation_material: bool
    selected_slot: str | None
    required_alternative: str | None
    blocking_issues: tuple[str, ...]

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "SelectionReview":
        _keys(
            data,
            {
                "review_id",
                "portfolio_id",
                "portfolio_sha256",
                "disposition",
                "summary",
                "request_reading",
                "uncertainty_dimensions",
                "strongest_missing_interpretation",
                "strongest_missing_interpretation_material",
                "selected_slot",
                "required_alternative",
                "blocking_issues",
            },
            "selection review",
        )
        disposition = _text("selection disposition", data["disposition"])
        if disposition not in _SELECTION_DISPOSITIONS:
            raise ValueError("selection disposition is invalid")
        selected = _optional_text("selected_slot", data["selected_slot"])
        required = _optional_text(
            "required_alternative", data["required_alternative"]
        )
        issues = _strings("blocking_issues", data["blocking_issues"])
        missing_interpretation = _optional_text(
            "strongest_missing_interpretation",
            data["strongest_missing_interpretation"],
        )
        missing_is_material = _boolean(
            "strongest_missing_interpretation_material",
            data["strongest_missing_interpretation_material"],
        )
        if missing_is_material and missing_interpretation is None:
            raise ValueError(
                "a material missing interpretation requires a missing interpretation"
            )
        if disposition == "PORTFOLIO_INCOMPLETE" and not missing_is_material:
            raise ValueError(
                "PORTFOLIO_INCOMPLETE requires a material missing interpretation"
            )
        if disposition == "SELECT" and (
            selected is None or required is not None or issues
        ):
            raise ValueError("SELECT requires selected_slot and no blocking outcome")
        if disposition == "PORTFOLIO_INCOMPLETE" and (
            selected is not None or required is None
        ):
            raise ValueError(
                "PORTFOLIO_INCOMPLETE requires required_alternative and no selected_slot"
            )
        if disposition == "REJECT_ALL" and (selected is not None or not issues):
            raise ValueError("REJECT_ALL requires blocking issues and no selected_slot")
        return cls(
            _text("review_id", data["review_id"]),
            _text("portfolio_id", data["portfolio_id"]),
            _sha("portfolio_sha256", data["portfolio_sha256"]),
            disposition,
            _text("summary", data["summary"]),
            _text("request_reading", data["request_reading"]),
            _strings("uncertainty_dimensions", data["uncertainty_dimensions"]),
            missing_interpretation,
            missing_is_material,
            selected,
            required,
            issues,
        )

    def to_data(self) -> dict[str, object]:
        return {
            "review_id": self.review_id,
            "portfolio_id": self.portfolio_id,
            "portfolio_sha256": self.portfolio_sha256,
            "disposition": self.disposition,
            "summary": self.summary,
            "request_reading": self.request_reading,
            "uncertainty_dimensions": list(self.uncertainty_dimensions),
            "strongest_missing_interpretation": self.strongest_missing_interpretation,
            "strongest_missing_interpretation_material": (
                self.strongest_missing_interpretation_material
            ),
            "selected_slot": self.selected_slot,
            "required_alternative": self.required_alternative,
            "blocking_issues": list(self.blocking_issues),
        }


@dataclass(frozen=True, slots=True)
class SelectedCandidateRecord:
    selection_id: str
    selection_review_id: str
    portfolio_id: str
    trial_id: str
    candidate_sha256: str
    semantic_signature: SemanticSignature

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "SelectedCandidateRecord":
        _keys(
            data,
            {
                "selection_id",
                "selection_review_id",
                "portfolio_id",
                "trial_id",
                "candidate_sha256",
                "semantic_signature",
            },
            "selected candidate",
        )
        raw_signature = data["semantic_signature"]
        if not isinstance(raw_signature, Mapping):
            raise ValueError("semantic_signature must be an object")
        return cls(
            _text("selection_id", data["selection_id"]),
            _text("selection_review_id", data["selection_review_id"]),
            _text("portfolio_id", data["portfolio_id"]),
            _text("trial_id", data["trial_id"]),
            _sha("candidate_sha256", data["candidate_sha256"]),
            SemanticSignature.from_data(raw_signature),
        )

    def to_data(self) -> dict[str, object]:
        return {
            "selection_id": self.selection_id,
            "selection_review_id": self.selection_review_id,
            "portfolio_id": self.portfolio_id,
            "trial_id": self.trial_id,
            "candidate_sha256": self.candidate_sha256,
            "semantic_signature": self.semantic_signature.to_data(),
        }


@dataclass(frozen=True, slots=True)
class ReviewIssue:
    issue_id: str
    review_id: str
    check_name: str
    summary: str
    evidence_ids: tuple[str, ...]
    required_value: str | None
    observed_value: str | None
    closure_criterion: str
    disposition: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "issue_id",
            "review_id",
            "check_name",
            "summary",
            "closure_criterion",
        ):
            _text(name, getattr(self, name))
        if self.disposition is not None and self.disposition not in _ISSUE_DISPOSITIONS:
            raise ValueError("issue disposition is invalid")

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "ReviewIssue":
        _keys(
            data,
            {
                "issue_id",
                "review_id",
                "check_name",
                "summary",
                "evidence_ids",
                "required_value",
                "observed_value",
                "closure_criterion",
                "disposition",
            },
            "review issue",
        )
        disposition = _optional_text("issue disposition", data["disposition"])
        return cls(
            _text("issue_id", data["issue_id"]),
            _text("review_id", data["review_id"]),
            _text("check_name", data["check_name"]),
            _text("summary", data["summary"]),
            _strings("evidence_ids", data["evidence_ids"]),
            _optional_text("required_value", data["required_value"]),
            _optional_text("observed_value", data["observed_value"]),
            _text("closure_criterion", data["closure_criterion"]),
            disposition,
        )

    def to_data(self) -> dict[str, object]:
        return {
            "issue_id": self.issue_id,
            "review_id": self.review_id,
            "check_name": self.check_name,
            "summary": self.summary,
            "evidence_ids": list(self.evidence_ids),
            "required_value": self.required_value,
            "observed_value": self.observed_value,
            "closure_criterion": self.closure_criterion,
            "disposition": self.disposition,
        }


@dataclass(frozen=True, slots=True)
class VerificationReview:
    verification_id: str
    selection_id: str
    trial_id: str
    candidate_sha256: str
    disposition: str
    summary: str
    check_results: tuple[tuple[str, str], ...]
    blocking_issue_ids: tuple[str, ...]
    inherited_issue_dispositions: tuple[tuple[str, str], ...]

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "VerificationReview":
        _keys(
            data,
            {
                "verification_id",
                "selection_id",
                "trial_id",
                "candidate_sha256",
                "disposition",
                "summary",
                "check_results",
                "blocking_issue_ids",
                "inherited_issue_dispositions",
            },
            "verification review",
        )
        disposition = _text("verification disposition", data["disposition"])
        if disposition not in _VERIFICATION_DISPOSITIONS:
            raise ValueError("verification disposition is invalid")
        raw_checks = data["check_results"]
        if not isinstance(raw_checks, Mapping) or not raw_checks:
            raise ValueError("check_results must be a non-empty object")
        checks: list[tuple[str, str]] = []
        for key, value in raw_checks.items():
            name = _text("check name", key)
            result = _text("check result", value)
            if result not in _CHECK_RESULTS:
                raise ValueError("check result is invalid")
            checks.append((name, result))
        issue_ids = _strings("blocking_issue_ids", data["blocking_issue_ids"])
        if disposition == "ACCEPT" and (
            issue_ids or any(result in {"FAIL", "UNKNOWN"} for _, result in checks)
        ):
            raise ValueError("ACCEPT cannot retain blocking or unresolved checks")
        if disposition in {"REPAIR", "REJECT"} and not issue_ids:
            raise ValueError(f"{disposition} requires blocking issue IDs")
        raw_inherited = data["inherited_issue_dispositions"]
        if not isinstance(raw_inherited, Mapping):
            raise ValueError("inherited_issue_dispositions must be an object")
        inherited: list[tuple[str, str]] = []
        for key, value in raw_inherited.items():
            issue_id = _text("inherited issue ID", key)
            issue_disposition = _text("inherited issue disposition", value)
            if issue_disposition not in _ISSUE_DISPOSITIONS:
                raise ValueError("inherited issue disposition is invalid")
            inherited.append((issue_id, issue_disposition))
        return cls(
            _text("verification_id", data["verification_id"]),
            _text("selection_id", data["selection_id"]),
            _text("trial_id", data["trial_id"]),
            _sha("candidate_sha256", data["candidate_sha256"]),
            disposition,
            _text("summary", data["summary"]),
            tuple(sorted(checks)),
            issue_ids,
            tuple(sorted(inherited)),
        )

    def to_data(self) -> dict[str, object]:
        return {
            "verification_id": self.verification_id,
            "selection_id": self.selection_id,
            "trial_id": self.trial_id,
            "candidate_sha256": self.candidate_sha256,
            "disposition": self.disposition,
            "summary": self.summary,
            "check_results": dict(self.check_results),
            "blocking_issue_ids": list(self.blocking_issue_ids),
            "inherited_issue_dispositions": dict(self.inherited_issue_dispositions),
        }


class WorkflowState(str, Enum):
    CREATED = "CREATED"
    CONTEXT_READY = "CONTEXT_READY"
    CONSTRUCTING = "CONSTRUCTING"
    PORTFOLIO_SUBMITTED = "PORTFOLIO_SUBMITTED"
    SELECTION_REVIEW = "SELECTION_REVIEW"
    SELECTED = "SELECTED"
    EXPANSION_SUBMITTED = "EXPANSION_SUBMITTED"
    VERIFICATION_REVIEW = "VERIFICATION_REVIEW"
    REPAIR_SUBMITTED = "REPAIR_SUBMITTED"
    RESELECTION_REQUIRED = "RESELECTION_REQUIRED"
    VERIFIED = "VERIFIED"
    PROMOTING = "PROMOTING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
