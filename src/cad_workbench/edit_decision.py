"""One immutable, auditable decision record for minimal-adaptive CAD runs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

from .contracts import WorkbenchFailure

EDIT_DECISION_SCHEMA_VERSION = 1
MAX_MATERIAL_CHOICES = 4
MAX_ALTERNATIVES_PER_CHOICE = 4
MATERIALITIES = frozenset({"GEOMETRY_CHANGING", "ADVISORY"})
CONFIDENCE_LEVELS = frozenset({"SUPPORTED", "UNCERTAIN", "SPECULATIVE"})
DECISION_DIMENSIONS = frozenset(
    {
        "TARGET_COMPONENT",
        "TARGET_ENTITY",
        "ENTITY_SET",
        "OPERATION",
        "DIMENSION_VALUE",
        "UNITS",
        "FEATURE_COUNT",
        "PLACEMENT",
        "ORIENTATION",
        "CONSTRUCTION_FRAME",
        "ASSEMBLY_RELATIONSHIP",
        "PATTERN",
        "CORRESPONDENCE",
        "PRESERVATION",
        "FUNCTIONAL_OUTCOME",
        "OTHER",
    }
)


def _text(name: str, value: object, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value.strip()


def _strings(name: str, values: Sequence[object]) -> tuple[str, ...]:
    result = tuple(_text(name, value) for value in values)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicates")
    return result  # type: ignore[return-value]


def _evidence_ids(values: Sequence[object]) -> tuple[str, ...]:
    return _strings("evidence ID", values)


@dataclass(frozen=True, slots=True)
class DecisionClause:
    clause_id: str
    text: str
    materiality: str
    explicit: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "clause_id", _text("clause_id", self.clause_id))
        object.__setattr__(self, "text", _text("clause text", self.text))
        if self.materiality not in MATERIALITIES:
            raise ValueError("clause materiality is invalid")
        if type(self.explicit) is not bool:
            raise ValueError("clause explicit must be a boolean")

    def to_data(self) -> dict[str, object]:
        return {
            "clause_id": self.clause_id,
            "text": self.text,
            "materiality": self.materiality,
            "explicit": self.explicit,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "DecisionClause":
        return cls(
            clause_id=data.get("clause_id"),  # type: ignore[arg-type]
            text=data.get("text"),  # type: ignore[arg-type]
            materiality=data.get("materiality"),  # type: ignore[arg-type]
            explicit=data.get("explicit"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class DecisionAlternative:
    alternative_id: str
    dimension_value: str
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "alternative_id", _text("alternative_id", self.alternative_id)
        )
        object.__setattr__(
            self, "dimension_value", _text("dimension_value", self.dimension_value)
        )
        object.__setattr__(self, "evidence_ids", _evidence_ids(self.evidence_ids))

    def to_data(self) -> dict[str, object]:
        return {
            "alternative_id": self.alternative_id,
            "dimension_value": self.dimension_value,
            "evidence_ids": list(self.evidence_ids),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "DecisionAlternative":
        return cls(
            alternative_id=data.get("alternative_id"),  # type: ignore[arg-type]
            dimension_value=data.get("dimension_value"),  # type: ignore[arg-type]
            evidence_ids=tuple(data.get("evidence_ids", ())),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class MaterialChoice:
    choice_id: str
    dimension: str
    materiality: str
    confidence: str
    fixed_context: tuple[tuple[str, str], ...]
    alternatives: tuple[DecisionAlternative, ...]
    selected_alternative_id: str
    rationale: str
    evidence_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "choice_id", _text("choice_id", self.choice_id))
        if self.dimension not in DECISION_DIMENSIONS:
            raise ValueError("choice dimension is invalid")
        if self.materiality != "GEOMETRY_CHANGING":
            raise ValueError("material choice materiality must be GEOMETRY_CHANGING")
        if self.confidence not in CONFIDENCE_LEVELS:
            raise ValueError("choice confidence is invalid")
        if len(self.alternatives) < 2:
            raise ValueError("a material choice requires at least two alternatives")
        if len(self.alternatives) > MAX_ALTERNATIVES_PER_CHOICE:
            raise ValueError(
                f"a material choice permits at most {MAX_ALTERNATIVES_PER_CHOICE} alternatives"
            )
        alternative_ids = tuple(item.alternative_id for item in self.alternatives)
        if len(set(alternative_ids)) != len(alternative_ids):
            raise ValueError("alternative IDs must be unique")
        selected = _text("selected_alternative_id", self.selected_alternative_id)
        if selected not in alternative_ids:
            raise ValueError("selected alternative is not declared")
        object.__setattr__(self, "selected_alternative_id", selected)
        normalized_context: list[tuple[str, str]] = []
        for item in self.fixed_context:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("fixed context entries must be key/value pairs")
            key = _text("fixed context key", item[0])
            value = _text("fixed context value", item[1])
            if key.lower() == self.dimension.lower():
                raise ValueError("fixed context cannot contain the varying dimension")
            normalized_context.append((key, value))
        if len({key for key, _ in normalized_context}) != len(normalized_context):
            raise ValueError("fixed context contains duplicate keys")
        object.__setattr__(self, "fixed_context", tuple(normalized_context))
        object.__setattr__(self, "rationale", _text("rationale", self.rationale))
        object.__setattr__(self, "evidence_ids", _evidence_ids(self.evidence_ids))
        object.__setattr__(
            self, "limitations", _strings("limitation", self.limitations)
        )

    def to_data(self) -> dict[str, object]:
        return {
            "choice_id": self.choice_id,
            "dimension": self.dimension,
            "materiality": self.materiality,
            "confidence": self.confidence,
            "fixed_context": [
                {"key": key, "value": value} for key, value in self.fixed_context
            ],
            "alternatives": [item.to_data() for item in self.alternatives],
            "selected_alternative_id": self.selected_alternative_id,
            "rationale": self.rationale,
            "evidence_ids": list(self.evidence_ids),
            "limitations": list(self.limitations),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "MaterialChoice":
        raw_context = data.get("fixed_context", [])
        if not isinstance(raw_context, list):
            raise ValueError("fixed_context must be an array")
        if any(not isinstance(item, Mapping) for item in raw_context):
            raise ValueError("fixed context entry must be an object")
        context = tuple(
            (item.get("key"), item.get("value"))
            for item in raw_context
        )
        raw_alternatives = data.get("alternatives", [])
        if not isinstance(raw_alternatives, list):
            raise ValueError("alternatives must be an array")
        if any(not isinstance(item, Mapping) for item in raw_alternatives):
            raise ValueError("material choice alternative must be an object")
        return cls(
            choice_id=data.get("choice_id"),  # type: ignore[arg-type]
            dimension=data.get("dimension"),  # type: ignore[arg-type]
            materiality=data.get("materiality"),  # type: ignore[arg-type]
            confidence=data.get("confidence"),  # type: ignore[arg-type]
            fixed_context=context,  # type: ignore[arg-type]
            alternatives=tuple(
                DecisionAlternative.from_data(item)
                for item in raw_alternatives
            ),
            selected_alternative_id=data.get("selected_alternative_id"),  # type: ignore[arg-type]
            rationale=data.get("rationale"),  # type: ignore[arg-type]
            evidence_ids=tuple(data.get("evidence_ids", ())),  # type: ignore[arg-type]
            limitations=tuple(data.get("limitations", ())),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class EditDecision:
    task_id: str
    source_clauses: tuple[DecisionClause, ...]
    target: str
    operation: str
    parameters: tuple[str, ...]
    placement: str | None
    orientation: str | None
    extent: str | None
    feature_count: int | None
    preservation: tuple[str, ...]
    material_choices: tuple[MaterialChoice, ...]
    evidence_ids: tuple[str, ...]
    limitations: tuple[str, ...]
    candidate_snapshot_id: str | None = None
    candidate_evidence_ids: tuple[str, ...] = ()
    interpretation_review_id: str | None = None
    candidate_review_id: str | None = None
    selection_review_id: str | None = None
    verification_review_id: str | None = None
    selected_trial_sha256: str | None = None
    schema_version: int = EDIT_DECISION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EDIT_DECISION_SCHEMA_VERSION:
            raise ValueError("unsupported EditDecision schema version")
        object.__setattr__(self, "task_id", _text("task_id", self.task_id))
        if not self.source_clauses:
            raise ValueError("source_clauses cannot be empty")
        clause_ids = tuple(item.clause_id for item in self.source_clauses)
        if len(set(clause_ids)) != len(clause_ids):
            raise ValueError("source clause IDs must be unique")
        object.__setattr__(self, "target", _text("target", self.target))
        object.__setattr__(self, "operation", _text("operation", self.operation))
        object.__setattr__(self, "parameters", _strings("parameter", self.parameters))
        for name in ("placement", "orientation", "extent"):
            object.__setattr__(self, name, _text(name, getattr(self, name), optional=True))
        if self.feature_count is not None and (
            type(self.feature_count) is not int or self.feature_count <= 0
        ):
            raise ValueError("feature_count must be a positive integer or null")
        object.__setattr__(
            self, "preservation", _strings("preservation", self.preservation)
        )
        choice_ids = tuple(item.choice_id for item in self.material_choices)
        if len(self.material_choices) > MAX_MATERIAL_CHOICES:
            raise ValueError(
                f"an EditDecision permits at most {MAX_MATERIAL_CHOICES} material choices"
            )
        if len(set(choice_ids)) != len(choice_ids):
            raise ValueError("material choice IDs must be unique")
        object.__setattr__(self, "evidence_ids", _evidence_ids(self.evidence_ids))
        object.__setattr__(
            self, "limitations", _strings("limitation", self.limitations)
        )
        if self.candidate_snapshot_id is not None and not re.fullmatch(
            r"s-[0-9]{6}", self.candidate_snapshot_id
        ):
            raise ValueError("candidate_snapshot_id is invalid")
        object.__setattr__(
            self,
            "candidate_evidence_ids",
            _evidence_ids(self.candidate_evidence_ids),
        )
        if self.candidate_snapshot_id is None and self.candidate_evidence_ids:
            raise ValueError("candidate evidence requires a candidate binding")
        for name, prefix in (
            ("interpretation_review_id", "dc-"),
            ("candidate_review_id", "cr-"),
            ("selection_review_id", "sr-"),
            ("verification_review_id", "vr-"),
        ):
            value = getattr(self, name)
            if value is not None and not re.fullmatch(rf"{prefix}[0-9]{{6}}", value):
                raise ValueError(f"{name} is invalid")
        if self.selected_trial_sha256 is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.selected_trial_sha256
        ):
            raise ValueError("selected_trial_sha256 is invalid")

    def bind_candidate(
        self, snapshot_id: str, evidence_ids: Sequence[str]
    ) -> "EditDecision":
        if self.candidate_snapshot_id is not None:
            raise ValueError("EditDecision is already candidate-bound")
        evidence = _evidence_ids(evidence_ids)
        if snapshot_id not in evidence:
            raise ValueError("candidate evidence must include the snapshot ID")
        return replace(
            self,
            candidate_snapshot_id=snapshot_id,
            candidate_evidence_ids=evidence,
        )

    def to_data(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "source_clauses": [item.to_data() for item in self.source_clauses],
            "target": self.target,
            "operation": self.operation,
            "parameters": list(self.parameters),
            "placement": self.placement,
            "orientation": self.orientation,
            "extent": self.extent,
            "feature_count": self.feature_count,
            "preservation": list(self.preservation),
            "material_choices": [item.to_data() for item in self.material_choices],
            "evidence_ids": list(self.evidence_ids),
            "limitations": list(self.limitations),
            "candidate_snapshot_id": self.candidate_snapshot_id,
            "candidate_evidence_ids": list(self.candidate_evidence_ids),
            "interpretation_review_id": self.interpretation_review_id,
            "candidate_review_id": self.candidate_review_id,
            "selection_review_id": self.selection_review_id,
            "verification_review_id": self.verification_review_id,
            "selected_trial_sha256": self.selected_trial_sha256,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "EditDecision":
        clauses = data.get("source_clauses", [])
        choices = data.get("material_choices", [])
        if not isinstance(clauses, list) or not isinstance(choices, list):
            raise ValueError("decision clauses and choices must be arrays")
        if any(not isinstance(item, Mapping) for item in clauses):
            raise ValueError("source clause must be an object")
        if any(not isinstance(item, Mapping) for item in choices):
            raise ValueError("material choice must be an object")
        return cls(
            schema_version=data.get("schema_version", EDIT_DECISION_SCHEMA_VERSION),  # type: ignore[arg-type]
            task_id=data.get("task_id"),  # type: ignore[arg-type]
            source_clauses=tuple(
                DecisionClause.from_data(item)
                for item in clauses
            ),
            target=data.get("target"),  # type: ignore[arg-type]
            operation=data.get("operation"),  # type: ignore[arg-type]
            parameters=tuple(data.get("parameters", ())),  # type: ignore[arg-type]
            placement=data.get("placement"),  # type: ignore[arg-type]
            orientation=data.get("orientation"),  # type: ignore[arg-type]
            extent=data.get("extent"),  # type: ignore[arg-type]
            feature_count=data.get("feature_count"),  # type: ignore[arg-type]
            preservation=tuple(data.get("preservation", ())),  # type: ignore[arg-type]
            material_choices=tuple(
                MaterialChoice.from_data(item)
                for item in choices
            ),
            evidence_ids=tuple(data.get("evidence_ids", ())),  # type: ignore[arg-type]
            limitations=tuple(data.get("limitations", ())),  # type: ignore[arg-type]
            candidate_snapshot_id=data.get("candidate_snapshot_id"),  # type: ignore[arg-type]
            candidate_evidence_ids=tuple(data.get("candidate_evidence_ids", ())),  # type: ignore[arg-type]
            interpretation_review_id=data.get("interpretation_review_id"),  # type: ignore[arg-type]
            candidate_review_id=data.get("candidate_review_id"),  # type: ignore[arg-type]
            selection_review_id=data.get("selection_review_id"),  # type: ignore[arg-type]
            verification_review_id=data.get("verification_review_id"),  # type: ignore[arg-type]
            selected_trial_sha256=data.get("selected_trial_sha256"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class EditDecisionRevision:
    revision_id: str
    content_sha256: str
    path: Path


class EditDecisionStore:
    """Create-only decision revisions with same-process digest authority."""

    def __init__(self, case_root: Path) -> None:
        self.root = Path(case_root).resolve() / "decisions"
        self.revisions = self.root / "revisions"
        self.current_path = self.root / "current.json"
        self.events_path = self.root / "events.jsonl"
        self._digests: dict[str, str] = {}

    @staticmethod
    def _bytes(decision: EditDecision) -> bytes:
        return (
            json.dumps(
                decision.to_data(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            + "\n"
        ).encode("utf-8")

    def _next_revision_id(self) -> str:
        existing = [
            int(path.name[2:])
            for path in self.revisions.glob("d-[0-9][0-9][0-9][0-9][0-9][0-9]")
            if path.is_dir()
        ]
        return f"d-{(max(existing) + 1) if existing else 0:06d}"

    def register(self, decision: EditDecision, *, source: str) -> EditDecisionRevision:
        if not isinstance(decision, EditDecision):
            raise TypeError("decision must be an EditDecision")
        source_text = _text("source", source)
        self.revisions.mkdir(parents=True, exist_ok=True)
        revision_id = self._next_revision_id()
        revision_root = self.revisions / revision_id
        revision_root.mkdir(exist_ok=False)
        path = revision_root / "decision.json"
        payload = self._bytes(decision)
        digest = hashlib.sha256(payload).hexdigest()
        with path.open("xb") as stream:
            stream.write(payload)
        self._digests[revision_id] = digest
        pointer = {
            "schema_version": EDIT_DECISION_SCHEMA_VERSION,
            "revision_id": revision_id,
            "content_sha256": digest,
            "path": str(path),
        }
        temporary = self.root / ".current.json.tmp"
        temporary.write_text(
            json.dumps(pointer, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.current_path)
        with self.events_path.open("a", encoding="utf-8") as stream:
            json.dump(
                {
                    "kind": "edit_decision_registered",
                    "revision_id": revision_id,
                    "content_sha256": digest,
                    "source": source_text,
                },
                stream,
                ensure_ascii=False,
                sort_keys=True,
            )
            stream.write("\n")
        return EditDecisionRevision(revision_id, digest, path)

    def read(self, revision_id: str | None = None) -> EditDecision:
        if revision_id is None:
            if not self.current_path.is_file():
                raise WorkbenchFailure(
                    "edit_decision_missing", "no canonical EditDecision is registered"
                )
            pointer = json.loads(self.current_path.read_text(encoding="utf-8"))
            revision_id = pointer.get("revision_id")
            expected = pointer.get("content_sha256")
        else:
            expected = self._digests.get(revision_id)
            if expected is None and self.current_path.is_file():
                pointer = json.loads(self.current_path.read_text(encoding="utf-8"))
                if pointer.get("revision_id") == revision_id:
                    expected = pointer.get("content_sha256")
        if not isinstance(revision_id, str) or not re.fullmatch(r"d-[0-9]{6}", revision_id):
            raise WorkbenchFailure(
                "edit_decision_missing", "EditDecision revision identity is invalid"
            )
        path = self.revisions / revision_id / "decision.json"
        if not path.is_file():
            raise WorkbenchFailure(
                "edit_decision_missing",
                "EditDecision revision file is missing",
                details={"revision_id": revision_id},
            )
        payload = path.read_bytes()
        actual = hashlib.sha256(payload).hexdigest()
        if not isinstance(expected, str) or actual != expected:
            raise WorkbenchFailure(
                "edit_decision_digest_mismatch",
                "EditDecision revision does not match its registered digest",
                details={"revision_id": revision_id},
            )
        raw = json.loads(payload)
        if not isinstance(raw, Mapping):
            raise WorkbenchFailure(
                "edit_decision_invalid", "EditDecision payload is not an object"
            )
        return EditDecision.from_data(raw)

    def current_revision_id(self) -> str:
        """Return the digest-verified current revision identity."""

        if not self.current_path.is_file():
            raise WorkbenchFailure(
                "edit_decision_missing", "no canonical EditDecision is registered"
            )
        pointer = json.loads(self.current_path.read_text(encoding="utf-8"))
        revision_id = pointer.get("revision_id")
        if not isinstance(revision_id, str):
            raise WorkbenchFailure(
                "edit_decision_missing", "current EditDecision pointer is invalid"
            )
        self.read(revision_id)
        return revision_id

    def bind_candidate(
        self,
        revision_id: str,
        *,
        snapshot_id: str,
        evidence_ids: Sequence[str],
    ) -> EditDecisionRevision:
        decision = self.read(revision_id)
        bound = decision.bind_candidate(snapshot_id, evidence_ids)
        return self.register(bound, source=snapshot_id)
