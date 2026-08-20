"""Source-bound, schema-versioned request semantics in shadow mode."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

from .contracts import WorkbenchFailure

CURRENT_CONTRACT_SCHEMA_VERSION = 2

ClauseDimension = Literal[
    "TARGET_COMPONENT",
    "TARGET_ENTITY",
    "ENTITY_SET",
    "FEATURE_COUNT",
    "OPERATION_TYPE",
    "DIMENSION_VALUE",
    "UNITS",
    "PLACEMENT",
    "ORIENTATION",
    "CONSTRUCTION_FRAME",
    "ASSEMBLY_RELATIONSHIP",
    "PATTERN",
    "CORRESPONDENCE",
    "PRESERVATION",
    "FUNCTIONAL_OUTCOME",
    "UNKNOWN",
]
ClauseSource = Literal["REQUEST", "HARNESS_DEFAULT", "ASSUMPTION"]
ClauseMateriality = Literal["GEOMETRY_CHANGING", "LOW_IMPACT", "INFORMATIONAL"]

_DIMENSIONS = frozenset(ClauseDimension.__args__)
_SOURCES = frozenset(ClauseSource.__args__)
_MATERIALITY = {"INFORMATIONAL": 0, "LOW_IMPACT": 1, "GEOMETRY_CHANGING": 2}
_PRESERVATION_ID = "harness-preserve-outside-scope"
_PRESERVATION_STATEMENT = "Preserve geometry outside the requested edit scope."
_EXPLICIT_NUMBER = re.compile(
    r"(?:\b\d+(?:\.\d+)?\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|dozen|pair|single|double|triple)\b)",
    re.IGNORECASE,
)


def clause_has_explicit_numeric_authority(clause: "RequestClause") -> bool:
    """Return whether a literal request span states a numeric/count authority."""

    return clause.source == "REQUEST" and bool(
        _EXPLICIT_NUMBER.search(f"{clause.source_text} {clause.statement}")
    )


def _canonical(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(data: object) -> str:
    return hashlib.sha256(_canonical(data).encode("utf-8")).hexdigest()


def _require_digest(name: str, value: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{name} must be a SHA-256 hex digest") from error


@dataclass(frozen=True, slots=True)
class RequestEnvelope:
    request_text: str
    request_sha256: str
    allowed_input_manifest_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.request_text, str) or not self.request_text.strip():
            raise ValueError("request_text must be a non-empty literal string")
        _require_digest("request_sha256", self.request_sha256)
        _require_digest(
            "allowed_input_manifest_sha256", self.allowed_input_manifest_sha256
        )
        actual = hashlib.sha256(self.request_text.encode("utf-8")).hexdigest()
        if actual != self.request_sha256:
            raise ValueError("request_sha256 does not match request_text")

    @classmethod
    def create(
        cls, request_text: str, *, allowed_input_manifest_sha256: str
    ) -> "RequestEnvelope":
        return cls(
            request_text=request_text,
            request_sha256=hashlib.sha256(request_text.encode("utf-8")).hexdigest(),
            allowed_input_manifest_sha256=allowed_input_manifest_sha256,
        )

    @property
    def content_sha256(self) -> str:
        return _digest(self.to_data())

    def to_data(self) -> dict[str, object]:
        return {
            "request_text": self.request_text,
            "request_sha256": self.request_sha256,
            "allowed_input_manifest_sha256": self.allowed_input_manifest_sha256,
        }


@dataclass(frozen=True, slots=True)
class RequestClause:
    clause_id: str
    source: ClauseSource
    source_start: int | None
    source_end: int | None
    source_text: str
    dimension: ClauseDimension
    statement: str
    materiality: ClauseMateriality

    def __post_init__(self) -> None:
        if not isinstance(self.clause_id, str) or not self.clause_id:
            raise ValueError("clause_id must be a non-empty string")
        if self.source not in _SOURCES:
            raise ValueError("unknown clause source")
        if self.dimension not in _DIMENSIONS:
            raise ValueError("unknown clause dimension")
        if self.materiality not in _MATERIALITY:
            raise ValueError("unknown clause materiality")
        if not isinstance(self.statement, str) or not self.statement.strip():
            raise ValueError("statement must be non-empty")
        if self.source == "REQUEST":
            if (
                type(self.source_start) is not int
                or type(self.source_end) is not int
                or self.source_start < 0
                or self.source_end <= self.source_start
            ):
                raise ValueError("request clause requires a non-empty source span")
        elif self.source_start is not None or self.source_end is not None:
            raise ValueError("non-request clauses cannot claim a request span")

    @classmethod
    def preservation_default(cls) -> "RequestClause":
        return cls(
            clause_id=_PRESERVATION_ID,
            source="HARNESS_DEFAULT",
            source_start=None,
            source_end=None,
            source_text="",
            dimension="PRESERVATION",
            statement=_PRESERVATION_STATEMENT,
            materiality="GEOMETRY_CHANGING",
        )

    def validate_source(self, request_text: str) -> None:
        if self.source != "REQUEST":
            return
        assert self.source_start is not None and self.source_end is not None
        if self.source_end > len(request_text):
            raise ValueError("request clause source span exceeds request text")
        if request_text[self.source_start : self.source_end] != self.source_text:
            raise ValueError("source_text does not exactly match its request span")

    def to_data(self) -> dict[str, object]:
        return {
            "clause_id": self.clause_id,
            "source": self.source,
            "source_start": self.source_start,
            "source_end": self.source_end,
            "source_text": self.source_text,
            "dimension": self.dimension,
            "statement": self.statement,
            "materiality": self.materiality,
        }


@dataclass(frozen=True, slots=True)
class RequestContract:
    schema_version: int
    envelope_sha256: str
    clauses: tuple[RequestClause, ...]

    def __post_init__(self) -> None:
        if self.schema_version != CURRENT_CONTRACT_SCHEMA_VERSION:
            raise ValueError("request contract must use the current schema version")
        _require_digest("envelope_sha256", self.envelope_sha256)
        if type(self.clauses) is not tuple or not self.clauses:
            raise ValueError("request contract must contain clauses")
        ids = [clause.clause_id for clause in self.clauses]
        if len(ids) != len(set(ids)):
            raise ValueError("request contract clause IDs must be unique")

    @classmethod
    def create(
        cls, envelope: RequestEnvelope, *, clauses: tuple[RequestClause, ...]
    ) -> "RequestContract":
        for clause in clauses:
            clause.validate_source(envelope.request_text)
        preservation = [
            clause
            for clause in clauses
            if clause.clause_id == _PRESERVATION_ID
            and clause == RequestClause.preservation_default()
        ]
        if len(preservation) != 1:
            raise ValueError("contract requires one harness preservation clause")
        return cls(
            schema_version=CURRENT_CONTRACT_SCHEMA_VERSION,
            envelope_sha256=envelope.content_sha256,
            clauses=clauses,
        )

    def require_non_weakening_from(
        self,
        prior: "RequestContract",
        request_text: str,
        *,
        allow_initial_unknown_refinement: bool = False,
    ) -> None:
        for clause in (*prior.clauses, *self.clauses):
            clause.validate_source(request_text)
        if self.envelope_sha256 != prior.envelope_sha256:
            raise WorkbenchFailure(
                "request_contract_weakened", "request envelope changed"
            )
        new_request = [clause for clause in self.clauses if clause.source == "REQUEST"]
        for old in (clause for clause in prior.clauses if clause.source == "REQUEST"):
            assert old.source_start is not None and old.source_end is not None
            exact = [
                clause
                for clause in new_request
                if (clause.source_start, clause.source_end)
                == (old.source_start, old.source_end)
            ]
            if exact:
                allowed_refinement = (
                    allow_initial_unknown_refinement
                    and old.clause_id == "request-whole-000000"
                    and old.dimension == "UNKNOWN"
                )
                if len(exact) != 1 or (
                    exact[0].dimension != old.dimension and not allowed_refinement
                ):
                    raise WorkbenchFailure(
                        "request_contract_weakened",
                        "request clause was relabeled",
                        details={"clause_id": old.clause_id},
                    )
                covering = exact
            else:
                covering = [
                    clause
                    for clause in new_request
                    if clause.source_start is not None
                    and clause.source_end is not None
                    and old.source_start <= clause.source_start
                    and clause.source_end <= old.source_end
                ]
            covered = set()
            for clause in covering:
                assert clause.source_start is not None and clause.source_end is not None
                covered.update(range(clause.source_start, clause.source_end))
                if _MATERIALITY[clause.materiality] < _MATERIALITY[old.materiality]:
                    raise WorkbenchFailure(
                        "request_contract_weakened",
                        "request clause materiality was lowered",
                        details={"clause_id": old.clause_id},
                    )
            if covered != set(range(old.source_start, old.source_end)):
                raise WorkbenchFailure(
                    "request_contract_weakened",
                    "request clause coverage was removed",
                    details={"clause_id": old.clause_id},
                )
        if RequestClause.preservation_default() not in self.clauses:
            raise WorkbenchFailure(
                "request_contract_weakened", "preservation clause was removed"
            )

    def to_data(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "envelope_sha256": self.envelope_sha256,
            "clauses": [clause.to_data() for clause in self.clauses],
        }


def load_contract_data(data: Mapping[str, object]) -> RequestContract:
    raw = dict(data)
    version = raw.get("schema_version")
    if version not in {1, CURRENT_CONTRACT_SCHEMA_VERSION}:
        raise WorkbenchFailure(
            "unsupported_contract_schema", "request contract schema is unsupported"
        )
    raw_clauses = raw.get("clauses")
    if not isinstance(raw_clauses, list):
        raise WorkbenchFailure("invalid_request_contract", "clauses must be a list")
    clauses: list[RequestClause] = []
    try:
        for item in raw_clauses:
            if not isinstance(item, Mapping):
                raise TypeError("clause must be an object")
            values = dict(item)
            if version == 1:
                values.setdefault("materiality", "GEOMETRY_CHANGING")
            clauses.append(RequestClause(**values))
        return RequestContract(
            schema_version=CURRENT_CONTRACT_SCHEMA_VERSION,
            envelope_sha256=str(raw["envelope_sha256"]),
            clauses=tuple(clauses),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise WorkbenchFailure(
            "invalid_request_contract", f"cannot load request contract: {error}"
        ) from error


class RequestContractStore:
    def __init__(self, root: Path, envelope: RequestEnvelope, sequence: int) -> None:
        self.root = Path(root).resolve()
        self.envelope = envelope
        self._sequence = sequence
        self.contract_root = self.root / "request/contract/shadow"

    @classmethod
    def initialize(
        cls, root: Path, envelope: RequestEnvelope
    ) -> "RequestContractStore":
        case_root = Path(root).resolve()
        envelope_path = case_root / "request/envelope.json"
        current_path = case_root / "request/contract/shadow/current.json"
        if envelope_path.exists() or current_path.exists():
            raise WorkbenchFailure(
                "artifact_exists", "request contract artifacts already exist"
            )
        revisions = case_root / "request/contract/shadow/revisions"
        revisions.mkdir(parents=True, exist_ok=False)
        cls._write_new(envelope_path, envelope.to_data())
        cls._write_new(
            case_root / "request/contract/authority.json",
            {
                "schema_version": 1,
                "authority": "decision-obligations-v1",
                "contract_schema_version": CURRENT_CONTRACT_SCHEMA_VERSION,
                "legacy_authority": False,
            },
        )
        initial = RequestContract.create(
            envelope,
            clauses=(
                RequestClause(
                    clause_id="request-whole-000000",
                    source="REQUEST",
                    source_start=0,
                    source_end=len(envelope.request_text),
                    source_text=envelope.request_text,
                    dimension="UNKNOWN",
                    statement=envelope.request_text,
                    materiality="GEOMETRY_CHANGING",
                ),
                RequestClause.preservation_default(),
            ),
        )
        cls._write_new(revisions / "rc-000000.json", initial.to_data())
        cls._write_new(current_path, initial.to_data())
        return cls(case_root, envelope, 0)

    @property
    def current(self) -> RequestContract:
        return self.read_current()

    @property
    def authority(self) -> dict[str, object]:
        payload = self._read_verified(self.root / "request/contract/authority.json")
        if payload.get("authority") != "decision-obligations-v1":
            raise WorkbenchFailure(
                "semantic_authority_invalid",
                "request contract authority marker is unsupported",
            )
        return payload

    def read_current(self) -> RequestContract:
        data = self._read_verified(self.contract_root / "current.json")
        contract = load_contract_data(data)
        if contract.envelope_sha256 != self.envelope.content_sha256:
            raise WorkbenchFailure(
                "request_contract_integrity_error",
                "current contract belongs to another request envelope",
            )
        return contract

    def revise(
        self, contract: RequestContract, *, migration_rule: str | None = None
    ) -> RequestContract:
        prior = self.read_current()
        if contract.to_data() == prior.to_data():
            return prior
        if migration_rule not in {None, "REFINE_INITIAL_UNKNOWN"}:
            raise ValueError("unknown request-contract migration rule")
        contract.require_non_weakening_from(
            prior,
            self.envelope.request_text,
            allow_initial_unknown_refinement=(
                migration_rule == "REFINE_INITIAL_UNKNOWN" and self._sequence == 0
            ),
        )
        self._sequence += 1
        revision_path = (
            self.contract_root
            / "revisions"
            / f"rc-{self._sequence:06d}.json"
        )
        self._write_new(revision_path, contract.to_data())
        self._replace(self.contract_root / "current.json", contract.to_data())
        return contract

    def append_metrics(self, metrics: Mapping[str, object]) -> None:
        path = self.contract_root / "metrics.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(metrics), sort_keys=True) + "\n")

    @staticmethod
    def _wrapped(payload: object) -> dict[str, object]:
        return {"content_sha256": _digest(payload), "payload": payload}

    @classmethod
    def _write_new(cls, path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(cls._wrapped(payload), stream, indent=2, sort_keys=True)
                stream.write("\n")
        except FileExistsError as error:
            raise WorkbenchFailure(
                "artifact_exists", "refusing to overwrite request contract artifact"
            ) from error

    @classmethod
    def _replace(cls, path: Path, payload: object) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(cls._wrapped(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)

    @staticmethod
    def _read_verified(path: Path) -> dict[str, object]:
        try:
            wrapper = json.loads(path.read_text(encoding="utf-8"))
            payload = wrapper["payload"]
            expected = wrapper["content_sha256"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise WorkbenchFailure(
                "request_contract_integrity_error", "contract artifact is unreadable"
            ) from error
        if expected != _digest(payload):
            raise WorkbenchFailure(
                "request_contract_integrity_error", "contract artifact hash changed"
            )
        if not isinstance(payload, dict):
            raise WorkbenchFailure(
                "request_contract_integrity_error", "contract payload is not an object"
            )
        return payload
