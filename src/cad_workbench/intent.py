"""Versioned, model-editable design-intent evidence ledger."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .contracts import SelectionHandle, WorkbenchFailure

IntentCaptureStatus = Literal["missing", "unchanged", "valid", "invalid"]
_HYPOTHESIS_STATUSES = frozenset({"PROPOSED", "WORKING", "REJECTED", "SUPERSEDED"})
_ANALYSIS_STATUSES = frozenset({"VALID", "AMBIGUOUS", "NOT_APPLICABLE", "FAILED"})
_ALTERNATIVE_RESOLUTION_STATUSES = frozenset(
    {"NOT_REQUIRED", "COMPARED", "ELIMINATED_WITHOUT_TRIAL"}
)
_CONSTRAINT_SOURCES = frozenset({"REQUEST", "ASSUMPTION"})


INTENT_SCHEMA_V2: dict[str, object] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "CAD workbench design-intent ledger",
    "type": "object",
    "required": [
        "schema_version",
        "goal",
        "constraints",
        "ambiguity_assessment",
        "hypotheses",
        "analysis_notes",
        "working_hypothesis_id",
        "overrides",
    ],
    "properties": {
        "schema_version": {"const": 2},
        "goal": {
            "type": "object",
            "required": ["function", "request_evidence"],
            "properties": {
                "function": {"type": "string", "minLength": 1},
                "request_evidence": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string", "minLength": 1},
                },
            },
        },
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "description", "source", "status", "evidence"],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "description": {"type": "string", "minLength": 1},
                    "source": {"type": "string", "enum": ["REQUEST", "ASSUMPTION"]},
                    "status": {
                        "type": "string",
                        "enum": ["REQUIRED", "ACTIVE", "REJECTED"],
                    },
                    "evidence": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
        "ambiguity_assessment": {
            "type": "object",
            "required": [
                "multiple_literal_interpretations",
                "functional_behavior_matters",
                "rationale",
                "alternative_resolution",
            ],
            "properties": {
                "multiple_literal_interpretations": {"type": "boolean"},
                "functional_behavior_matters": {"type": "boolean"},
                "rationale": {"type": "string", "minLength": 1},
                "alternative_resolution": {
                    "type": "object",
                    "required": [
                        "status",
                        "considered_hypothesis_ids",
                        "rationale",
                        "evidence",
                    ],
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": [
                                "NOT_REQUIRED",
                                "COMPARED",
                                "ELIMINATED_WITHOUT_TRIAL",
                            ],
                        },
                        "considered_hypothesis_ids": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                        },
                        "rationale": {"type": "string", "minLength": 1},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                        },
                    },
                },
            },
        },
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "id",
                    "status",
                    "target_handles",
                    "prediction",
                    "evidence",
                    "counterevidence",
                    "rationale",
                ],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "status": {
                        "type": "string",
                        "enum": ["PROPOSED", "WORKING", "REJECTED", "SUPERSEDED"],
                    },
                    "target_handles": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": [
                                "snapshot_id",
                                "entity_kind",
                                "entity_index",
                                "fingerprint",
                            ],
                            "properties": {
                                "snapshot_id": {"type": "string", "minLength": 1},
                                "entity_kind": {
                                    "type": "string",
                                    "enum": ["body", "face", "edge"],
                                },
                                "entity_index": {"type": "integer", "minimum": 0},
                                "fingerprint": {"type": "string", "minLength": 1},
                            },
                        },
                    },
                    "prediction": {"type": "string", "minLength": 1},
                    "functional_prediction": {"type": "string", "minLength": 1},
                    "evidence": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "counterevidence": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "rationale": {"type": "string", "minLength": 1},
                },
            },
        },
        "analysis_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["evidence_id", "status", "assumptions", "limitations"],
                "properties": {
                    "evidence_id": {"type": "string", "minLength": 1},
                    "status": {
                        "type": "string",
                        "enum": ["VALID", "AMBIGUOUS", "NOT_APPLICABLE", "FAILED"],
                    },
                    "assumptions": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "limitations": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
        "working_hypothesis_id": {"type": ["string", "null"]},
        "overrides": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["subject_id", "evidence_id", "rationale"],
                "properties": {
                    "subject_id": {"type": "string", "minLength": 1},
                    "evidence_id": {"type": "string", "minLength": 1},
                    "rationale": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}


_CLAIM_SCHEMA: dict[str, object] = {
    "type": "object",
    "required": ["claim", "evidence_ids", "limitations"],
    "properties": {
        "claim": {"type": "string", "minLength": 1},
        "evidence_ids": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        },
        "limitations": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        },
    },
}


def _schema_v3() -> dict[str, object]:
    schema = deepcopy(INTENT_SCHEMA_V2)
    schema["title"] = "CAD workbench transactional design-intent ledger"
    properties = schema["properties"]
    properties["schema_version"] = {"const": 3}

    constraint = properties["constraints"]["items"]
    constraint["required"] = ["id", "description", "source", "status", "claims"]
    constraint["properties"].pop("evidence")
    constraint["properties"]["claims"] = {
        "type": "array",
        "minItems": 1,
        "items": deepcopy(_CLAIM_SCHEMA),
    }

    resolution = properties["ambiguity_assessment"]["properties"][
        "alternative_resolution"
    ]
    resolution["required"] = ["status", "considered_hypothesis_ids", "claim"]
    resolution["properties"].pop("rationale")
    resolution["properties"].pop("evidence")
    resolution["properties"]["claim"] = deepcopy(_CLAIM_SCHEMA)

    hypothesis = properties["hypotheses"]["items"]
    hypothesis["required"] = [
        "id",
        "status",
        "target_handles",
        "prediction",
        "supporting_claims",
        "counterclaims",
        "rationale",
    ]
    for key in ("evidence", "counterevidence"):
        hypothesis["properties"].pop(key)
    hypothesis["properties"]["prediction"] = deepcopy(_CLAIM_SCHEMA)
    hypothesis["properties"]["functional_prediction"] = deepcopy(_CLAIM_SCHEMA)
    hypothesis["properties"]["rationale"] = deepcopy(_CLAIM_SCHEMA)
    hypothesis["properties"]["supporting_claims"] = {
        "type": "array",
        "items": deepcopy(_CLAIM_SCHEMA),
    }
    hypothesis["properties"]["counterclaims"] = {
        "type": "array",
        "items": deepcopy(_CLAIM_SCHEMA),
    }

    note = properties["analysis_notes"]["items"]
    note["required"] = ["status", "claim"]
    note["properties"] = {
        "status": note["properties"]["status"],
        "claim": deepcopy(_CLAIM_SCHEMA),
    }
    override = properties["overrides"]["items"]
    override["required"] = ["subject_id", "claim"]
    override["properties"] = {
        "subject_id": override["properties"]["subject_id"],
        "claim": deepcopy(_CLAIM_SCHEMA),
    }
    return schema


INTENT_SCHEMA_V3: dict[str, object] = _schema_v3()


@dataclass(frozen=True, slots=True)
class IntentRevisionRecord:
    revision_id: str
    content_sha256: str
    path: Path
    source_execution_id: str | None
    working_hypothesis_id: str | None
    data: Mapping[str, object]

    def to_data(self) -> dict[str, object]:
        return {
            "revision_id": self.revision_id,
            "content_sha256": self.content_sha256,
            "path": str(self.path),
            "source_execution_id": self.source_execution_id,
            "working_hypothesis_id": self.working_hypothesis_id,
        }


@dataclass(frozen=True, slots=True)
class IntentCaptureResult:
    status: IntentCaptureStatus
    revision: IntentRevisionRecord | None
    invalid_path: Path | None = None
    error: WorkbenchFailure | None = None

    def to_data(self) -> dict[str, object]:
        return {
            "status": self.status,
            "revision": None if self.revision is None else self.revision.to_data(),
            "invalid_path": None if self.invalid_path is None else str(self.invalid_path),
            "error": None if self.error is None else self.error.to_data(),
        }


@dataclass(frozen=True, slots=True)
class DraftValidationResult:
    valid: bool
    data: Mapping[str, object] | None
    error: WorkbenchFailure | None = None
    invalid_path: Path | None = None
    diagnostic_path: Path | None = None

    def to_data(self) -> dict[str, object]:
        return {
            "valid": self.valid,
            "data": None if self.data is None else dict(self.data),
            "error": None if self.error is None else self.error.to_data(),
            "invalid_path": (
                None if self.invalid_path is None else str(self.invalid_path)
            ),
            "diagnostic_path": (
                None if self.diagnostic_path is None else str(self.diagnostic_path)
            ),
        }


@dataclass(frozen=True, slots=True)
class DraftResetRecord:
    current_revision_id: str | None
    draft_path: Path

    def to_data(self) -> dict[str, object]:
        return {
            "current_revision_id": self.current_revision_id,
            "draft_path": str(self.draft_path),
        }


@dataclass(frozen=True, slots=True)
class CandidateIntentLink:
    revision_id: str
    hypothesis_id: str


@dataclass(frozen=True, slots=True)
class PreparedFinalDecision:
    record: Mapping[str, object]
    staged_path: Path
    content_sha256: str


class IntentLedgerStore:
    """Capture immutable validated revisions of one directly edited JSON file."""

    def __init__(self, case_root: Path, *, request_text: str | None = None) -> None:
        self.root = Path(case_root).resolve() / "intent"
        self.current_path = self.root / "current.json"
        self.draft_path = self.root / "draft.json"
        self.schema_path = self.root / "schema.json"
        self.revisions_root = self.root / "revisions"
        self.invalid_root = self.root / "invalid"
        self.final_decision_path = self.root / "final_decision.json"
        self._revision_sequence = 0
        self._invalid_sequence = 0
        self._current_revision: IntentRevisionRecord | None = None
        self._revisions: dict[str, IntentRevisionRecord] = {}
        self._last_capture_status: IntentCaptureStatus = "missing"
        self._request_text = request_text
        self._invalid_digests: dict[str, Path] = {}
        self._minimum_schema_version = 1

    @classmethod
    def initialize(
        cls, case_root: Path, *, request_text: str | None = None
    ) -> "IntentLedgerStore":
        store = cls(case_root, request_text=request_text)
        store.root.mkdir(parents=True, exist_ok=True)
        store.revisions_root.mkdir(exist_ok=True)
        store.invalid_root.mkdir(exist_ok=True)
        invalid_paths = sorted(store.invalid_root.glob("invalid-*.json"))
        invalid_paths.extend(
            path / "draft.json"
            for path in sorted(store.invalid_root.glob("invalid-*"))
            if path.is_dir() and (path / "draft.json").is_file()
        )
        for path in invalid_paths:
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                store._invalid_digests[digest] = path
            except OSError:
                continue
        sequences = [
            int(
                (path.parent.name if path.name == "draft.json" else path.stem)
                .removeprefix("invalid-")
            )
            for path in invalid_paths
            if (
                (path.parent.name if path.name == "draft.json" else path.stem)
                .removeprefix("invalid-")
                .isdigit()
            )
        ]
        store._invalid_sequence = 0 if not sequences else max(sequences) + 1
        return store

    def ensure_starter(self) -> None:
        """Create the autonomous-run schema and valid editable starter once."""
        if self._request_text is None:
            raise WorkbenchFailure(
                "intent_request_missing",
                "cannot create an intent starter without the original request text",
            )
        self._minimum_schema_version = 2
        if not self.schema_path.exists():
            _write_new_text(self.schema_path, _canonical_json(INTENT_SCHEMA_V3))
        if not self.current_path.exists():
            starter = _migrate_v2_to_v3(_starter_ledger(self._request_text))
            _write_new_text(
                self.current_path,
                _canonical_json(starter),
            )
        if not self.draft_path.exists():
            _write_new_bytes(self.draft_path, self.current_path.read_bytes())

    def current(self) -> dict[str, object]:
        """Return the last committed valid document, independent of the draft."""

        if self._current_revision is not None:
            self._verify_revision(self._current_revision)
            return deepcopy(dict(self._current_revision.data))
        try:
            value = json.loads(self.current_path.read_bytes())
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
            raise WorkbenchFailure(
                "intent_current_corrupt",
                "committed intent document is missing or invalid",
                details={"path": str(self.current_path)},
            ) from error
        return _object(value, "committed intent ledger")

    def draft(self) -> dict[str, object]:
        """Return the editable draft without validating or committing it."""

        try:
            value = json.loads(self.draft_path.read_bytes())
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
            raise WorkbenchFailure(
                "invalid_intent_draft",
                "intent draft is not valid UTF-8 JSON",
                details={"path": str(self.draft_path)},
            ) from error
        return _object(value, "intent draft")

    def validate_draft(
        self,
        *,
        evidence_exists: Callable[[str], bool] | None = None,
        validate_handle: Callable[[SelectionHandle], object] | None = None,
    ) -> DraftValidationResult:
        """Validate a draft without changing current intent or revision state."""

        if not self.draft_path.is_file():
            failure = WorkbenchFailure(
                "invalid_intent_draft",
                "intent draft is missing",
                details={
                    "json_pointer": "",
                    "expected": "intent/draft.json",
                    "received": None,
                    "guidance": "Call intent.reset_draft() to recreate the draft.",
                    "schema_path": str(self.schema_path),
                },
            )
            return DraftValidationResult(False, None, failure)
        raw = self.draft_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            value = json.loads(raw)
            if isinstance(value, dict) and value.get("schema_version") == 2:
                value = _migrate_v2_to_v3(value)
            data = _validate_ledger(
                value,
                evidence_exists=evidence_exists,
                validate_handle=validate_handle,
                expected_request_text=self._request_text,
                minimum_schema_version=3,
            )
        except (json.JSONDecodeError, UnicodeDecodeError, WorkbenchFailure) as error:
            failure = _draft_failure(error, self.schema_path)
            invalid_path, diagnostic_path = self._record_invalid_draft(
                raw, digest, failure
            )
            return DraftValidationResult(
                False, None, failure, invalid_path, diagnostic_path
            )
        return DraftValidationResult(True, data)

    def commit_draft(
        self,
        *,
        source_execution_id: str | None = None,
        evidence_exists: Callable[[str], bool] | None = None,
        validate_handle: Callable[[SelectionHandle], object] | None = None,
    ) -> IntentRevisionRecord:
        """Atomically publish one validated draft as current intent evidence."""

        validation = self.validate_draft(
            evidence_exists=evidence_exists, validate_handle=validate_handle
        )
        if not validation.valid:
            assert validation.error is not None
            raise validation.error
        assert validation.data is not None
        canonical = _canonical_json(validation.data)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if (
            self._current_revision is not None
            and digest == self._current_revision.content_sha256
        ):
            self._verify_revision(self._current_revision)
            _replace_text(self.current_path, canonical)
            _replace_text(self.draft_path, canonical)
            self._last_capture_status = "unchanged"
            return self._current_revision
        revision_id = f"i-{self._revision_sequence:06d}"
        self._revision_sequence += 1
        revision_root = self.revisions_root / revision_id
        revision_root.mkdir()
        revision_path = revision_root / "revision.json"
        _write_new_text(revision_path, canonical)
        record = IntentRevisionRecord(
            revision_id=revision_id,
            content_sha256=digest,
            path=revision_path,
            source_execution_id=source_execution_id,
            working_hypothesis_id=validation.data["working_hypothesis_id"],
            data=validation.data,
        )
        _replace_text(self.current_path, canonical)
        _replace_text(self.draft_path, canonical)
        self._current_revision = record
        self._revisions[revision_id] = record
        self._last_capture_status = "valid"
        return record

    def reset_draft(self) -> DraftResetRecord:
        """Discard only uncommitted draft bytes and restore committed current."""

        if self._current_revision is not None:
            self._verify_revision(self._current_revision)
            current = self._current_revision.path.read_bytes()
            _replace_bytes(self.current_path, current)
        else:
            current = self.current_path.read_bytes()
        _replace_bytes(self.draft_path, current)
        return DraftResetRecord(
            None if self._current_revision is None else self._current_revision.revision_id,
            self.draft_path,
        )

    def _record_invalid_draft(
        self, raw: bytes, digest: str, failure: WorkbenchFailure
    ) -> tuple[Path, Path]:
        existing = self._invalid_digests.get(digest)
        if existing is not None and existing.name == "draft.json":
            return existing, existing.parent / "diagnostic.json"
        invalid_root = self.invalid_root / f"invalid-{self._invalid_sequence:06d}"
        self._invalid_sequence += 1
        invalid_root.mkdir()
        invalid_path = invalid_root / "draft.json"
        diagnostic_path = invalid_root / "diagnostic.json"
        _write_new_bytes(invalid_path, raw)
        diagnostic = {
            "diagnostic_id": invalid_root.name,
            "code": failure.code,
            **dict(failure.details),
            "message": failure.message,
            "draft_sha256": digest,
        }
        _write_new_text(diagnostic_path, _canonical_json(diagnostic))
        self._invalid_digests[digest] = invalid_path
        return invalid_path, diagnostic_path

    @property
    def current_revision(self) -> IntentRevisionRecord | None:
        if self._current_revision is not None:
            self._verify_revision(self._current_revision)
        return self._current_revision

    @property
    def revisions(self) -> tuple[IntentRevisionRecord, ...]:
        for revision in self._revisions.values():
            self._verify_revision(revision)
        return tuple(self._revisions.values())

    @property
    def last_capture_status(self) -> IntentCaptureStatus:
        return self._last_capture_status

    def capture(
        self,
        *,
        source_execution_id: str | None = None,
        evidence_exists: Callable[[str], bool] | None = None,
        validate_handle: Callable[[SelectionHandle], object] | None = None,
    ) -> IntentCaptureResult:
        if not self.current_path.is_file():
            self._last_capture_status = "missing"
            return IntentCaptureResult("missing", self._current_revision)
        raw = self.current_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if (
            self._current_revision is not None
            and digest == self._current_revision.content_sha256
        ):
            self._verify_revision(self._current_revision)
            self._last_capture_status = "unchanged"
            return IntentCaptureResult("unchanged", self._current_revision)
        try:
            value = json.loads(raw)
            data = _validate_ledger(
                value,
                evidence_exists=evidence_exists,
                validate_handle=validate_handle,
                expected_request_text=self._request_text,
                minimum_schema_version=self._minimum_schema_version,
            )
        except (json.JSONDecodeError, UnicodeDecodeError, WorkbenchFailure) as error:
            failure = (
                error
                if isinstance(error, WorkbenchFailure)
                else WorkbenchFailure(
                    "invalid_intent_ledger",
                    f"intent ledger is not valid UTF-8 JSON: {error}",
                )
            )
            invalid_path = self._invalid_digests.get(digest)
            if invalid_path is None:
                invalid_path = (
                    self.invalid_root / f"invalid-{self._invalid_sequence:06d}.json"
                )
                self._invalid_sequence += 1
                _write_new_bytes(invalid_path, raw)
                self._invalid_digests[digest] = invalid_path
            details = dict(failure.details)
            details.setdefault("schema_path", str(self.schema_path))
            failure = WorkbenchFailure(failure.code, failure.message, details=details)
            self._last_capture_status = "invalid"
            return IntentCaptureResult(
                "invalid", self._current_revision, invalid_path, failure
            )
        canonical = _canonical_json(data)
        canonical_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if (
            self._current_revision is not None
            and canonical_digest == self._current_revision.content_sha256
        ):
            self._verify_revision(self._current_revision)
            self._last_capture_status = "unchanged"
            return IntentCaptureResult("unchanged", self._current_revision)
        revision_id = f"i-{self._revision_sequence:06d}"
        self._revision_sequence += 1
        revision_path = self.revisions_root / f"{revision_id}.json"
        _write_new_text(revision_path, canonical)
        record = IntentRevisionRecord(
            revision_id=revision_id,
            content_sha256=canonical_digest,
            path=revision_path,
            source_execution_id=source_execution_id,
            working_hypothesis_id=data["working_hypothesis_id"],
            data=data,
        )
        self._current_revision = record
        self._revisions[revision_id] = record
        self._last_capture_status = "valid"
        return IntentCaptureResult("valid", record)

    def require_current(self) -> IntentRevisionRecord:
        if self._current_revision is None:
            raise WorkbenchFailure(
                "intent_missing", "no valid design-intent ledger revision exists"
            )
        self._verify_revision(self._current_revision)
        return self._current_revision

    def revision(self, revision_id: str) -> IntentRevisionRecord:
        try:
            revision = self._revisions[revision_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_intent_revision",
                "intent revision ID is not present in this task",
                details={"revision_id": revision_id},
            ) from error
        self._verify_revision(revision)
        return revision

    def _verify_revision(self, revision: IntentRevisionRecord) -> None:
        try:
            raw = revision.path.read_bytes()
        except OSError as error:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "registered intent revision is missing or unreadable",
                details={"revision_id": revision.revision_id},
            ) from error
        actual = hashlib.sha256(raw).hexdigest()
        if actual != revision.content_sha256:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "registered intent revision content changed after capture",
                details={
                    "revision_id": revision.revision_id,
                    "expected_sha256": revision.content_sha256,
                    "actual_sha256": actual,
                },
            )

    def require_promotable(
        self, *, expected_snapshot_id: str | None = None
    ) -> CandidateIntentLink:
        revision = self.require_current()
        hypothesis_id = revision.working_hypothesis_id
        if hypothesis_id is None:
            raise WorkbenchFailure(
                "intent_not_promotable",
                "candidate promotion requires one working intent hypothesis",
                details={"revision_id": revision.revision_id},
            )
        if revision.data.get("schema_version") in {2, 3}:
            ambiguity = revision.data["ambiguity_assessment"]
            if ambiguity["multiple_literal_interpretations"]:
                resolution = ambiguity["alternative_resolution"]
                considered = resolution["considered_hypothesis_ids"]
                hypothesis_ids = {
                    item["id"]
                    for item in revision.data["hypotheses"]
                    if isinstance(item, dict)
                }
                if (
                    resolution["status"] == "NOT_REQUIRED"
                    or len(set(considered)) < 2
                    or not set(considered).issubset(hypothesis_ids)
                    or not _resolution_evidence_ids(resolution)
                ):
                    raise WorkbenchFailure(
                        "intent_alternatives_unresolved",
                        "material ambiguity requires two recorded hypotheses and evidence-backed resolution",
                        details={"revision_id": revision.revision_id},
                    )
            if ambiguity["functional_behavior_matters"]:
                working = next(
                    item
                    for item in revision.data["hypotheses"]
                    if isinstance(item, dict) and item.get("id") == hypothesis_id
                )
                prediction = working.get("functional_prediction")
                if revision.data.get("schema_version") == 3:
                    prediction_valid = isinstance(prediction, dict) and bool(
                        prediction.get("claim")
                    )
                    supporting_evidence = any(
                        isinstance(claim, dict) and claim.get("evidence_ids")
                        for claim in working.get("supporting_claims", [])
                    )
                else:
                    prediction_valid = isinstance(prediction, str) and bool(
                        prediction.strip()
                    )
                    supporting_evidence = bool(working.get("evidence"))
                if not prediction_valid or not supporting_evidence:
                    raise WorkbenchFailure(
                        "intent_function_unresolved",
                        "material functional behavior requires an evidence-backed working-hypothesis functional_prediction",
                        details={"revision_id": revision.revision_id},
                    )
        if expected_snapshot_id is not None:
            working = next(
                item
                for item in revision.data["hypotheses"]
                if isinstance(item, dict) and item.get("id") == hypothesis_id
            )
            for raw_handle in working["target_handles"]:
                handle = _selection_handle(raw_handle, "working target handle")
                handle.require_snapshot(expected_snapshot_id)
        return CandidateIntentLink(revision.revision_id, hypothesis_id)

    def revision_is_later(self, candidate_id: str, reference_id: str) -> bool:
        self.revision(candidate_id)
        self.revision(reference_id)
        return _revision_sequence(candidate_id) > _revision_sequence(reference_id)

    def record_final_decision(
        self,
        *,
        selected_snapshot_id: str,
        candidate_revision_id: str,
        final_revision_id: str,
        working_hypothesis_id: str,
        critic_evidence_id: str | None,
        critic_recommendation: str | None,
        response_kind: str,
        override_id: str | None,
    ) -> dict[str, object]:
        prepared = self.prepare_final_decision(
            selected_snapshot_id=selected_snapshot_id,
            candidate_revision_id=candidate_revision_id,
            final_revision_id=final_revision_id,
            working_hypothesis_id=working_hypothesis_id,
            critic_evidence_id=critic_evidence_id,
            critic_recommendation=critic_recommendation,
            response_kind=response_kind,
            override_id=override_id,
        )
        try:
            return self.commit_final_decision(prepared)
        except BaseException:
            self.discard_prepared_final_decision(prepared)
            raise

    def prepare_final_decision(
        self,
        *,
        selected_snapshot_id: str,
        candidate_revision_id: str,
        final_revision_id: str,
        working_hypothesis_id: str,
        critic_evidence_id: str | None,
        critic_recommendation: str | None,
        response_kind: str,
        override_id: str | None,
    ) -> PreparedFinalDecision:
        if self.final_decision_path.exists():
            raise WorkbenchFailure(
                "artifact_exists",
                "refusing to overwrite an existing final decision artifact",
                details={"path": str(self.final_decision_path)},
            )
        staged_path = self.final_decision_path.with_name(".final_decision.pending")
        if staged_path.exists():
            raise WorkbenchFailure(
                "artifact_exists",
                "a staged final decision already exists",
                details={"path": str(staged_path)},
            )
        record = {
            "schema_version": 1,
            "selected_snapshot_id": selected_snapshot_id,
            "candidate_revision_id": candidate_revision_id,
            "final_revision_id": final_revision_id,
            "working_hypothesis_id": working_hypothesis_id,
            "critic_evidence_id": critic_evidence_id,
            "critic_recommendation": critic_recommendation,
            "response_kind": response_kind,
            "override_id": override_id,
        }
        content = _canonical_json(record)
        _write_new_text(staged_path, content)
        return PreparedFinalDecision(
            record=record,
            staged_path=staged_path,
            content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        )

    def commit_final_decision(
        self, prepared: PreparedFinalDecision
    ) -> dict[str, object]:
        if self.final_decision_path.exists():
            raise WorkbenchFailure(
                "artifact_exists",
                "refusing to overwrite an existing final decision artifact",
                details={"path": str(self.final_decision_path)},
            )
        try:
            raw = prepared.staged_path.read_bytes()
        except OSError as error:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "staged final decision is missing or unreadable",
            ) from error
        if hashlib.sha256(raw).hexdigest() != prepared.content_sha256:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "staged final decision changed before commit",
            )
        try:
            os.link(prepared.staged_path, self.final_decision_path)
        except FileExistsError as error:
            raise WorkbenchFailure(
                "artifact_exists",
                "refusing to overwrite an existing final decision artifact",
                details={"path": str(self.final_decision_path)},
            ) from error
        try:
            prepared.staged_path.unlink()
        except OSError:
            # The authoritative no-overwrite link is already committed. A stale
            # pending link is non-authoritative and can be cleaned on rollback.
            pass
        return dict(prepared.record)

    def rollback_committed_final_decision(
        self, prepared: PreparedFinalDecision
    ) -> None:
        try:
            raw = self.final_decision_path.read_bytes()
        except OSError as error:
            raise WorkbenchFailure(
                "finalization_transaction_failure",
                "committed final decision is missing during rollback",
            ) from error
        if hashlib.sha256(raw).hexdigest() != prepared.content_sha256:
            raise WorkbenchFailure(
                "finalization_transaction_failure",
                "committed final decision changed before rollback",
            )
        self.final_decision_path.unlink()
        self.discard_prepared_final_decision(prepared)

    @staticmethod
    def discard_prepared_final_decision(prepared: PreparedFinalDecision) -> None:
        try:
            prepared.staged_path.unlink()
        except FileNotFoundError:
            pass


def _validate_ledger(
    value: object,
    *,
    evidence_exists: Callable[[str], bool] | None,
    validate_handle: Callable[[SelectionHandle], object] | None,
    expected_request_text: str | None = None,
    minimum_schema_version: int = 1,
) -> dict[str, object]:
    data = _object(value, "intent ledger")
    schema_version = data.get("schema_version")
    if schema_version not in {1, 2, 3}:
        _invalid("schema_version must equal 1, 2, or 3")
    if schema_version < minimum_schema_version:
        _invalid(f"schema_version must equal {minimum_schema_version} for this run")
    goal = _object(data.get("goal"), "goal")
    _nonempty_string(goal.get("function"), "goal.function")
    _string_list(goal.get("request_evidence"), "goal.request_evidence", nonempty=True)
    constraints = _list(data.get("constraints"), "constraints")
    for index, constraint in enumerate(constraints):
        constraint = _object(constraint, f"constraints[{index}]")
        if schema_version == 2:
            _validate_v2_constraint(constraint, index, evidence_exists)
        elif schema_version == 3:
            _validate_v3_constraint(constraint, index, evidence_exists)
    ambiguity = _object(data.get("ambiguity_assessment"), "ambiguity_assessment")
    for name in ("multiple_literal_interpretations", "functional_behavior_matters"):
        if type(ambiguity.get(name)) is not bool:
            _invalid(f"ambiguity_assessment.{name} must be a boolean")
    _nonempty_string(ambiguity.get("rationale"), "ambiguity_assessment.rationale")
    if schema_version == 2:
        _validate_v2_ambiguity(ambiguity, evidence_exists)
    elif schema_version == 3:
        _validate_v3_ambiguity(ambiguity, evidence_exists)

    hypotheses = _list(data.get("hypotheses"), "hypotheses")
    identifiers: set[str] = set()
    working_ids: list[str] = []
    for index, raw_hypothesis in enumerate(hypotheses):
        hypothesis = _object(raw_hypothesis, f"hypotheses[{index}]")
        identifier = _nonempty_string(hypothesis.get("id"), f"hypotheses[{index}].id")
        if identifier in identifiers:
            _invalid("hypothesis IDs must be unique")
        identifiers.add(identifier)
        status = _nonempty_string(
            hypothesis.get("status"), f"hypotheses[{index}].status"
        )
        if status not in _HYPOTHESIS_STATUSES:
            _invalid(f"hypotheses[{index}].status is not supported")
        if status == "WORKING":
            working_ids.append(identifier)
        if schema_version == 3:
            _validate_claim(
                hypothesis.get("prediction"),
                f"hypotheses[{index}].prediction",
                evidence_exists,
                pointer=f"/hypotheses/{index}/prediction",
            )
        else:
            _nonempty_string(
                hypothesis.get("prediction"), f"hypotheses[{index}].prediction"
            )
        functional_prediction = hypothesis.get("functional_prediction")
        if schema_version == 2 and functional_prediction is not None:
            _nonempty_string(
                functional_prediction, f"hypotheses[{index}].functional_prediction"
            )
        elif schema_version == 3 and functional_prediction is not None:
            _validate_claim(
                functional_prediction,
                f"hypotheses[{index}].functional_prediction",
                evidence_exists,
                pointer=f"/hypotheses/{index}/functional_prediction",
            )
        if schema_version == 3:
            _validate_claim(
                hypothesis.get("rationale"),
                f"hypotheses[{index}].rationale",
                evidence_exists,
                pointer=f"/hypotheses/{index}/rationale",
            )
            for key in ("supporting_claims", "counterclaims"):
                claims = _list(
                    hypothesis.get(key), f"hypotheses[{index}].{key}"
                )
                for claim_index, claim in enumerate(claims):
                    _validate_claim(
                        claim,
                        f"hypotheses[{index}].{key}[{claim_index}]",
                        evidence_exists,
                        pointer=f"/hypotheses/{index}/{key}/{claim_index}",
                    )
        else:
            _nonempty_string(
                hypothesis.get("rationale"), f"hypotheses[{index}].rationale"
            )
            for key in ("evidence", "counterevidence"):
                references = _string_list(
                    hypothesis.get(key), f"hypotheses[{index}].{key}"
                )
                _validate_evidence(references, evidence_exists)
        handles = _list(
            hypothesis.get("target_handles"), f"hypotheses[{index}].target_handles"
        )
        for handle_index, raw_handle in enumerate(handles):
            handle = _selection_handle(
                raw_handle, f"hypotheses[{index}].target_handles[{handle_index}]"
            )
            if validate_handle is not None:
                validate_handle(handle)

    working_id = data.get("working_hypothesis_id")
    if working_id is not None and not isinstance(working_id, str):
        _invalid("working_hypothesis_id must be a string or null")
    if working_id is None:
        if working_ids:
            _invalid("a WORKING hypothesis requires working_hypothesis_id")
    elif working_id not in identifiers or working_ids != [working_id]:
        _invalid("working_hypothesis_id must name exactly one WORKING hypothesis")

    analysis_notes = _list(data.get("analysis_notes"), "analysis_notes")
    for index, raw_note in enumerate(analysis_notes):
        note = _object(raw_note, f"analysis_notes[{index}]")
        if schema_version == 3:
            status = _nonempty_string(
                note.get("status"), f"analysis_notes[{index}].status"
            )
            if status not in _ANALYSIS_STATUSES:
                _invalid(f"analysis_notes[{index}].status is not supported")
            _validate_claim(
                note.get("claim"),
                f"analysis_notes[{index}].claim",
                evidence_exists,
                pointer=f"/analysis_notes/{index}/claim",
            )
            continue
        reference = _nonempty_string(
            note.get("evidence_id"), f"analysis_notes[{index}].evidence_id"
        )
        _validate_evidence([reference], evidence_exists)
        status = _nonempty_string(note.get("status"), f"analysis_notes[{index}].status")
        if status not in _ANALYSIS_STATUSES:
            _invalid(f"analysis_notes[{index}].status is not supported")
        _string_list(note.get("assumptions"), f"analysis_notes[{index}].assumptions")
        _string_list(note.get("limitations"), f"analysis_notes[{index}].limitations")

    overrides = _list(data.get("overrides"), "overrides")
    for index, raw_override in enumerate(overrides):
        override = _object(raw_override, f"overrides[{index}]")
        _nonempty_string(override.get("subject_id"), f"override {index} subject_id")
        if schema_version == 3:
            _validate_claim(
                override.get("claim"),
                f"overrides[{index}].claim",
                evidence_exists,
                pointer=f"/overrides/{index}/claim",
            )
            continue
        evidence_id = _nonempty_string(
            override.get("evidence_id"), f"override {index} evidence_id"
        )
        _validate_evidence([evidence_id], evidence_exists)
        _nonempty_string(override.get("rationale"), f"override {index} rationale")
    if schema_version in {2, 3}:
        _validate_literal_request(constraints, expected_request_text)
    return data


def _validate_claim(
    value: object,
    name: str,
    evidence_exists: Callable[[str], bool] | None,
    *,
    pointer: str,
) -> dict[str, object]:
    claim = _object(value, name)
    _nonempty_string(claim.get("claim"), f"{name}.claim")
    evidence_ids = _string_list(claim.get("evidence_ids"), f"{name}.evidence_ids")
    _string_list(claim.get("limitations"), f"{name}.limitations")
    _validate_evidence(evidence_ids, evidence_exists, pointer=f"{pointer}/evidence_ids")
    return claim


def _validate_v3_constraint(
    constraint: dict[str, object],
    index: int,
    evidence_exists: Callable[[str], bool] | None,
) -> None:
    prefix = f"constraints[{index}]"
    _nonempty_string(constraint.get("id"), f"{prefix}.id")
    _nonempty_string(constraint.get("description"), f"{prefix}.description")
    source = _nonempty_string(constraint.get("source"), f"{prefix}.source")
    if source not in _CONSTRAINT_SOURCES:
        _invalid(f"{prefix}.source must be REQUEST or ASSUMPTION")
    status = _nonempty_string(constraint.get("status"), f"{prefix}.status")
    allowed = {"REQUIRED"} if source == "REQUEST" else {"ACTIVE", "REJECTED"}
    if status not in allowed:
        _invalid(f"{prefix}.status is invalid for source {source}")
    claims = _list(constraint.get("claims"), f"{prefix}.claims")
    if not claims:
        _invalid(f"{prefix}.claims must not be empty")
    for claim_index, claim in enumerate(claims):
        _validate_claim(
            claim,
            f"{prefix}.claims[{claim_index}]",
            evidence_exists,
            pointer=f"/constraints/{index}/claims/{claim_index}",
        )


def _validate_v3_ambiguity(
    ambiguity: dict[str, object],
    evidence_exists: Callable[[str], bool] | None,
) -> None:
    resolution = _object(
        ambiguity.get("alternative_resolution"),
        "ambiguity_assessment.alternative_resolution",
    )
    status = _nonempty_string(
        resolution.get("status"),
        "ambiguity_assessment.alternative_resolution.status",
    )
    if status not in _ALTERNATIVE_RESOLUTION_STATUSES:
        _invalid("ambiguity_assessment.alternative_resolution.status is not supported")
    _string_list(
        resolution.get("considered_hypothesis_ids"),
        "ambiguity_assessment.alternative_resolution.considered_hypothesis_ids",
    )
    _validate_claim(
        resolution.get("claim"),
        "ambiguity_assessment.alternative_resolution.claim",
        evidence_exists,
        pointer="/ambiguity_assessment/alternative_resolution/claim",
    )


def _validate_v2_constraint(
    constraint: dict[str, object],
    index: int,
    evidence_exists: Callable[[str], bool] | None,
) -> None:
    prefix = f"constraints[{index}]"
    _nonempty_string(constraint.get("id"), f"{prefix}.id")
    _nonempty_string(constraint.get("description"), f"{prefix}.description")
    source = _nonempty_string(constraint.get("source"), f"{prefix}.source")
    if source not in _CONSTRAINT_SOURCES:
        _invalid(f"{prefix}.source must be REQUEST or ASSUMPTION")
    status = _nonempty_string(constraint.get("status"), f"{prefix}.status")
    allowed = {"REQUIRED"} if source == "REQUEST" else {"ACTIVE", "REJECTED"}
    if status not in allowed:
        _invalid(f"{prefix}.status is invalid for source {source}")
    references = _string_list(constraint.get("evidence"), f"{prefix}.evidence")
    _validate_evidence(references, evidence_exists)


def _validate_v2_ambiguity(
    ambiguity: dict[str, object],
    evidence_exists: Callable[[str], bool] | None,
) -> None:
    resolution = _object(
        ambiguity.get("alternative_resolution"),
        "ambiguity_assessment.alternative_resolution",
    )
    status = _nonempty_string(
        resolution.get("status"),
        "ambiguity_assessment.alternative_resolution.status",
    )
    if status not in _ALTERNATIVE_RESOLUTION_STATUSES:
        _invalid("ambiguity_assessment.alternative_resolution.status is not supported")
    _string_list(
        resolution.get("considered_hypothesis_ids"),
        "ambiguity_assessment.alternative_resolution.considered_hypothesis_ids",
    )
    _nonempty_string(
        resolution.get("rationale"),
        "ambiguity_assessment.alternative_resolution.rationale",
    )
    references = _string_list(
        resolution.get("evidence"),
        "ambiguity_assessment.alternative_resolution.evidence",
    )
    _validate_evidence(references, evidence_exists)


def _validate_literal_request(
    constraints: list[object], expected_request_text: str | None
) -> None:
    if expected_request_text is None:
        _invalid("schema v2 requires the original request text from the task")
    request_constraint = next(
        (
            item
            for item in constraints
            if isinstance(item, dict) and item.get("id") == "request-000"
        ),
        None,
    )
    valid_v2 = request_constraint == {
        "id": "request-000",
        "description": expected_request_text,
        "source": "REQUEST",
        "status": "REQUIRED",
        "evidence": ["request-text"],
    }
    valid_v3 = request_constraint == {
        "id": "request-000",
        "description": expected_request_text,
        "source": "REQUEST",
        "status": "REQUIRED",
        "claims": [
            {
                "claim": expected_request_text,
                "evidence_ids": ["request-text"],
                "limitations": [],
            }
        ],
    }
    if not (valid_v2 or valid_v3):
        _invalid("request-000 must preserve the exact required task request")


def _starter_ledger(request_text: str) -> dict[str, object]:
    return {
        "schema_version": 2,
        "goal": {
            "function": "Determine the requested CAD edit and intended result.",
            "request_evidence": ["request-text"],
        },
        "constraints": [
            {
                "id": "request-000",
                "description": request_text,
                "source": "REQUEST",
                "status": "REQUIRED",
                "evidence": ["request-text"],
            }
        ],
        "ambiguity_assessment": {
            "multiple_literal_interpretations": False,
            "functional_behavior_matters": False,
            "rationale": "Not assessed yet; update this before candidate promotion.",
            "alternative_resolution": {
                "status": "NOT_REQUIRED",
                "considered_hypothesis_ids": [],
                "rationale": "No material alternative has been declared yet.",
                "evidence": ["request-text"],
            },
        },
        "hypotheses": [],
        "analysis_notes": [],
        "working_hypothesis_id": None,
        "overrides": [],
    }


def _migrate_v2_to_v3(value: Mapping[str, object]) -> dict[str, object]:
    """Convert a validated-shaped v2 draft without inventing evidence links."""

    data = deepcopy(dict(value))
    data["schema_version"] = 3
    constraints = data.get("constraints", [])
    if isinstance(constraints, list):
        for constraint in constraints:
            if not isinstance(constraint, dict):
                continue
            description = constraint.get("description")
            evidence = constraint.pop("evidence", [])
            constraint["claims"] = [
                {
                    "claim": description,
                    "evidence_ids": _legacy_evidence_ids(evidence),
                    "limitations": [],
                }
            ]
    ambiguity = data.get("ambiguity_assessment")
    if isinstance(ambiguity, dict):
        resolution = ambiguity.get("alternative_resolution")
        if isinstance(resolution, dict):
            rationale = resolution.pop("rationale", None)
            evidence = resolution.pop("evidence", [])
            resolution["claim"] = {
                "claim": rationale,
                "evidence_ids": _legacy_evidence_ids(evidence),
                "limitations": [],
            }
    hypotheses = data.get("hypotheses", [])
    if isinstance(hypotheses, list):
        for hypothesis in hypotheses:
            if not isinstance(hypothesis, dict):
                continue
            evidence = hypothesis.pop("evidence", [])
            counterevidence = hypothesis.pop("counterevidence", [])
            hypothesis["prediction"] = _claim(hypothesis.get("prediction"))
            functional = hypothesis.get("functional_prediction")
            if functional is not None:
                hypothesis["functional_prediction"] = _claim(functional)
            hypothesis["rationale"] = _claim(hypothesis.get("rationale"))
            hypothesis["supporting_claims"] = _legacy_claims(
                evidence, supporting=True
            )
            hypothesis["counterclaims"] = _legacy_claims(
                counterevidence, supporting=False
            )
    notes = data.get("analysis_notes", [])
    if isinstance(notes, list):
        migrated_notes: list[dict[str, object]] = []
        for note in notes:
            if not isinstance(note, dict):
                continue
            assumptions = note.get("assumptions", [])
            limitations = note.get("limitations", [])
            migrated_notes.append(
                {
                    "status": note.get("status"),
                    "claim": {
                        "claim": (
                            "; ".join(str(item) for item in assumptions)
                            if assumptions
                            else "Recorded analysis evidence."
                        ),
                        "evidence_ids": _legacy_evidence_ids(
                            [note.get("evidence_id")]
                        ),
                        "limitations": [str(item) for item in limitations],
                    },
                }
            )
        data["analysis_notes"] = migrated_notes
    overrides = data.get("overrides", [])
    if isinstance(overrides, list):
        migrated_overrides: list[dict[str, object]] = []
        for override in overrides:
            if not isinstance(override, dict):
                continue
            migrated_overrides.append(
                {
                    "subject_id": override.get("subject_id"),
                    "claim": {
                        "claim": override.get("rationale"),
                        "evidence_ids": _legacy_evidence_ids(
                            [override.get("evidence_id")]
                        ),
                        "limitations": [],
                    },
                }
            )
        data["overrides"] = migrated_overrides
    return data


def _claim(text: object) -> dict[str, object]:
    return {"claim": text, "evidence_ids": [], "limitations": []}


def _legacy_claims(values: object, *, supporting: bool) -> list[dict[str, object]]:
    if not isinstance(values, list):
        return []
    claims: list[dict[str, object]] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        if _looks_like_evidence_id(value):
            claims.append(
                {
                    "claim": (
                        "Legacy supporting evidence reference."
                        if supporting
                        else "Legacy counterevidence reference."
                    ),
                    "evidence_ids": [value],
                    "limitations": [],
                }
            )
        else:
            claims.append(_claim(value))
    return claims


def _legacy_evidence_ids(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    return [
        value
        for value in values
        if isinstance(value, str) and _looks_like_evidence_id(value)
    ]


def _looks_like_evidence_id(value: str) -> bool:
    if value in {"request-text"}:
        return True
    return any(
        value.startswith(prefix)
        for prefix in (
            "s-",
            "t-",
            "r-",
            "rv-",
            "cmp-",
            "x-",
            "i-",
            "cr-",
            "sc-",
            "a-",
            "cp-",
        )
    )


def _resolution_evidence_ids(resolution: object) -> list[str]:
    if not isinstance(resolution, dict):
        return []
    evidence = resolution.get("evidence")
    if isinstance(evidence, list):
        return [item for item in evidence if isinstance(item, str)]
    claim = resolution.get("claim")
    if isinstance(claim, dict) and isinstance(claim.get("evidence_ids"), list):
        return [item for item in claim["evidence_ids"] if isinstance(item, str)]
    return []


def _selection_handle(value: object, name: str) -> SelectionHandle:
    data = _object(value, name)
    required = ("snapshot_id", "entity_kind", "entity_index", "fingerprint")
    missing = [key for key in required if key not in data]
    if missing:
        _invalid(f"{name} is missing {', '.join(missing)}")
    try:
        return SelectionHandle(
            snapshot_id=data["snapshot_id"],
            entity_kind=data["entity_kind"],
            entity_index=data["entity_index"],
            fingerprint=data["fingerprint"],
        )
    except (TypeError, ValueError) as error:
        _invalid(f"{name} is invalid: {error}")


def _validate_evidence(
    references: list[str],
    evidence_exists: Callable[[str], bool] | None,
    *,
    pointer: str | None = None,
) -> None:
    if evidence_exists is None:
        return
    for index, reference in enumerate(references):
        if not evidence_exists(reference):
            details: dict[str, object] = {"reference_id": reference}
            if pointer is not None:
                details.update(
                    {
                        "json_pointer": f"{pointer}/{index}",
                        "expected": "registered evidence identifier",
                        "received": reference,
                        "guidance": (
                            "Place prose in claim and identifiers in evidence_ids."
                        ),
                    }
                )
            raise WorkbenchFailure(
                "invalid_intent_ledger",
                "intent ledger references unknown evidence",
                details=details,
            )


def _object(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        _invalid(f"{name} must be an object")
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        _invalid(f"{name} must be a list")
    return value


def _string_list(value: object, name: str, *, nonempty: bool = False) -> list[str]:
    items = _list(value, name)
    if nonempty and not items:
        _invalid(f"{name} must not be empty")
    if not all(isinstance(item, str) and item.strip() for item in items):
        _invalid(f"{name} must contain non-empty strings")
    return items


def _nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _invalid(f"{name} must be a non-empty string")
    return value


def _invalid(message: str) -> None:
    raise WorkbenchFailure("invalid_intent_ledger", message)


def _draft_failure(
    error: json.JSONDecodeError | UnicodeDecodeError | WorkbenchFailure,
    schema_path: Path,
) -> WorkbenchFailure:
    if isinstance(error, WorkbenchFailure):
        details = dict(error.details)
        details.setdefault("json_pointer", "")
        details.setdefault("expected", "schema-v3 intent document")
        details.setdefault("received", None)
        details.setdefault(
            "guidance", "Correct the draft field and call intent.validate_draft()."
        )
        message = error.message
    else:
        details = {
            "json_pointer": "",
            "expected": "valid UTF-8 JSON intent document",
            "received": str(error),
            "guidance": "Repair JSON syntax or call intent.reset_draft().",
        }
        message = f"intent draft is not valid UTF-8 JSON: {error}"
    details["schema_path"] = str(schema_path)
    return WorkbenchFailure("invalid_intent_draft", message, details=details)


def _canonical_json(data: object) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _write_new_text(path: Path, text: str) -> None:
    _write_new_bytes(path, text.encode("utf-8"))


def _write_new_bytes(path: Path, data: bytes) -> None:
    if path.exists():
        raise WorkbenchFailure(
            "artifact_exists",
            "refusing to overwrite an existing intent artifact",
            details={"path": str(path)},
        )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _replace_text(path: Path, text: str) -> None:
    _replace_bytes(path, text.encode("utf-8"))


def _replace_bytes(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _revision_sequence(revision_id: str) -> int:
    if not revision_id.startswith("i-"):
        raise WorkbenchFailure(
            "unknown_intent_revision",
            "intent revision ID does not use the registered sequence format",
            details={"revision_id": revision_id},
        )
    try:
        return int(revision_id[2:])
    except ValueError as error:
        raise WorkbenchFailure(
            "unknown_intent_revision",
            "intent revision ID does not use the registered sequence format",
            details={"revision_id": revision_id},
        ) from error
