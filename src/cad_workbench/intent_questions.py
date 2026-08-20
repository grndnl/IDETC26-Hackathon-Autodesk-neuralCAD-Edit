"""Persistent, harness-owned material questions for CAD design intent."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from .contracts import WorkbenchFailure

QUESTION_DIMENSIONS = frozenset(
    {
        "TARGET_COMPONENT",
        "TARGET_ENTITY",
        "FEATURE_COUNT",
        "OPERATION_TYPE",
        "PLACEMENT",
        "ORIENTATION",
        "SYMMETRY",
        "FUNCTIONAL_BEHAVIOR",
        "OTHER",
        "UNKNOWN",
    }
)
INTENT_STRENGTHS = frozenset({"EXPLICIT", "STRONGLY_IMPLIED", "SPECULATIVE"})
DECISION_MATERIALITIES = frozenset(
    {"GEOMETRY_CHANGING", "LOW_IMPACT", "INFORMATIONAL"}
)
GEOMETRY_CHANGING_DIMENSIONS = frozenset(
    {
        "TARGET_COMPONENT",
        "TARGET_ENTITY",
        "FEATURE_COUNT",
        "OPERATION_TYPE",
        "PLACEMENT",
        "ORIENTATION",
        "SYMMETRY",
        "UNKNOWN",
    }
)
DISPOSITION_STATUSES = frozenset({"OPEN", "CLOSED", "SUPERSEDED"})


def is_blocking(*, dimension: str, materiality: str) -> bool:
    """Return whether resolving a question can change the resulting geometry."""

    if (
        dimension not in QUESTION_DIMENSIONS
        or materiality not in DECISION_MATERIALITIES
    ):
        raise WorkbenchFailure(
            "invalid_material_question",
            "question dimension or decision materiality is unsupported",
            details={"dimension": dimension, "decision_materiality": materiality},
        )
    return materiality == "GEOMETRY_CHANGING"


def upgrade_question_state(data: Mapping[str, object]) -> dict[str, object]:
    """Return the current in-memory view of an immutable question-state artifact."""

    upgraded = deepcopy(dict(data))
    schema_version = upgraded.get("schema_version")
    if schema_version == 2:
        return upgraded
    if schema_version != 1:
        raise WorkbenchFailure(
            "invalid_question_state",
            "material-question schema version is unsupported",
            details={"schema_version": schema_version},
        )
    questions = upgraded.get("questions", [])
    if not isinstance(questions, list):
        raise WorkbenchFailure(
            "invalid_question_state", "material-question records must be an array"
        )
    for question in questions:
        if not isinstance(question, dict) or question.get("status") != "ADVISORY":
            continue
        question["status"] = "OPEN"
        materiality = question.get("decision_materiality")
        dimension = question.get("dimension")
        if materiality is None and dimension in GEOMETRY_CHANGING_DIMENSIONS:
            materiality = "GEOMETRY_CHANGING"
            question["decision_materiality"] = materiality
        if materiality in DECISION_MATERIALITIES and dimension in QUESTION_DIMENSIONS:
            question["blocking"] = is_blocking(
                dimension=str(dimension), materiality=str(materiality)
            )
    upgraded["schema_version"] = 2
    return upgraded


@dataclass(frozen=True, slots=True)
class QuestionStateRevision:
    revision_id: str
    path: Path
    content_sha256: str
    data: Mapping[str, object]

    def to_data(self) -> dict[str, object]:
        return {
            "revision_id": self.revision_id,
            "path": str(self.path),
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True, slots=True)
class PreparedQuestionRevision:
    revision_id: str
    base_revision_id: str | None
    state: dict[str, object]
    event: dict[str, object]


class MaterialQuestionStore:
    """Append immutable question-state revisions with role-specific authority."""

    def __init__(self, case_root: Path) -> None:
        self.root = Path(case_root).resolve() / "questions"
        self.current_path = self.root / "current.json"
        self.revisions_root = self.root / "revisions"
        self.events_path = self.root / "events.jsonl"
        self._revision_sequence = 0
        self._question_sequence = 0
        self._current_revision: QuestionStateRevision | None = None
        self._revisions: dict[str, QuestionStateRevision] = {}

    @classmethod
    def initialize(cls, case_root: Path) -> "MaterialQuestionStore":
        store = cls(case_root)
        store.root.mkdir(parents=True, exist_ok=True)
        store.revisions_root.mkdir(exist_ok=True)
        return store

    @property
    def current_revision(self) -> QuestionStateRevision | None:
        if self._current_revision is not None:
            self._verify(self._current_revision)
        return self._current_revision

    def revision(self, revision_id: str) -> QuestionStateRevision:
        try:
            revision = self._revisions[revision_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_question_revision",
                "material-question revision ID is not registered",
                details={"revision_id": revision_id},
            ) from error
        self._verify(revision)
        return revision

    def current_state(self) -> dict[str, object]:
        if self._current_revision is None:
            return {"schema_version": 2, "revision_id": None, "questions": []}
        self._verify(self._current_revision)
        return upgrade_question_state(self._current_revision.data)

    def open_blocking_questions(self) -> tuple[dict[str, object], ...]:
        return tuple(
            deepcopy(question)
            for question in self.current_state()["questions"]
            if isinstance(question, dict)
            and question.get("status") == "OPEN"
            and question.get("blocking") is True
        )

    def questions_requiring_disposition(
        self, candidate_snapshot_id: str
    ) -> tuple[dict[str, object], ...]:
        required: list[dict[str, object]] = []
        for question in self.current_state()["questions"]:
            if not isinstance(question, dict):
                continue
            dispositions = question.get("critic_dispositions", [])
            latest_candidate = (
                dispositions[-1].get("candidate_snapshot_id")
                if isinstance(dispositions, list) and dispositions
                else None
            )
            if question.get("blocking") is True and (
                question.get("status") == "OPEN"
                or latest_candidate != candidate_snapshot_id
            ):
                required.append(deepcopy(question))
        return tuple(required)

    def register_questions(
        self,
        introduced_by: str,
        questions: Sequence[Mapping[str, object]],
        *,
        evidence_exists: Callable[[str], bool] | None = None,
    ) -> QuestionStateRevision:
        _nonempty(introduced_by, "introduced_by")
        if evidence_exists is not None and not evidence_exists(introduced_by):
            raise WorkbenchFailure(
                "unknown_question_evidence",
                "question introduction must reference registered evidence",
                details={"evidence_id": introduced_by},
            )
        if isinstance(questions, (str, bytes)) or not questions:
            raise WorkbenchFailure(
                "invalid_material_question",
                "at least one material question is required",
            )
        state = self.current_state()
        records = state["questions"]
        assert isinstance(records, list)
        introduced_ids: list[str] = []
        for offset, raw in enumerate(questions):
            question_id = f"q-{self._question_sequence + offset:06d}"
            record = self._normalize_question(introduced_by, raw, question_id)
            records.append(record)
            introduced_ids.append(str(record["question_id"]))
        revision = self._commit(
            state,
            event={
                "kind": "questions_registered",
                "introduced_by": introduced_by,
                "question_ids": introduced_ids,
            },
        )
        self._question_sequence += len(introduced_ids)
        return revision

    def propose_resolution(
        self,
        question_id: str,
        *,
        claim: str,
        selected_alternative_id: str | None,
        rejected_alternative_ids: Sequence[str],
        evidence_ids: Sequence[str],
        source_id: str,
        evidence_exists: Callable[[str], bool] | None = None,
    ) -> QuestionStateRevision:
        state = self.current_state()
        question = _question(state, question_id)
        if question["status"] != "OPEN":
            raise WorkbenchFailure(
                "question_transition_forbidden",
                "solver proposals cannot alter a critic-disposed question",
                details={"question_id": question_id, "status": question["status"]},
            )
        _nonempty(claim, "claim")
        _nonempty(source_id, "source_id")
        evidence = _string_sequence(evidence_ids, "evidence_ids")
        _require_evidence([source_id, *evidence], evidence_exists)
        alternatives = {
            item["alternative_id"]
            for item in question["alternatives"]
            if isinstance(item, dict)
        }
        if selected_alternative_id is not None and selected_alternative_id not in alternatives:
            raise WorkbenchFailure(
                "invalid_question_proposal",
                "selected alternative does not belong to the question",
                details={"question_id": question_id},
            )
        rejected = _string_sequence(
            rejected_alternative_ids, "rejected_alternative_ids"
        )
        if not set(rejected).issubset(alternatives):
            raise WorkbenchFailure(
                "invalid_question_proposal",
                "rejected alternatives do not belong to the question",
                details={"question_id": question_id},
            )
        question["solver_proposals"].append(
            {
                "proposal_id": f"{question_id}-p-{len(question['solver_proposals']):03d}",
                "source_id": source_id,
                "claim": claim,
                "selected_alternative_id": selected_alternative_id,
                "rejected_alternative_ids": rejected,
                "evidence_ids": evidence,
            }
        )
        return self._commit(
            state,
            event={
                "kind": "question_resolution_proposed",
                "question_id": question_id,
                "source_id": source_id,
            },
        )

    def apply_critic_dispositions(
        self,
        *,
        critic_evidence_id: str,
        candidate_snapshot_id: str,
        dispositions: Sequence[Mapping[str, object]],
        evidence_exists: Callable[[str], bool] | None = None,
    ) -> QuestionStateRevision | None:
        prepared = self.prepare_critic_dispositions(
            critic_evidence_id=critic_evidence_id,
            candidate_snapshot_id=candidate_snapshot_id,
            dispositions=dispositions,
            evidence_exists=evidence_exists,
        )
        if prepared is None:
            return self.current_revision
        return self.commit_prepared(prepared)

    def prepare_critic_dispositions(
        self,
        *,
        critic_evidence_id: str,
        candidate_snapshot_id: str,
        dispositions: Sequence[Mapping[str, object]],
        evidence_exists: Callable[[str], bool] | None = None,
    ) -> PreparedQuestionRevision | None:
        state = self.current_state()
        required_ids = {
            item["question_id"]
            for item in self.questions_requiring_disposition(candidate_snapshot_id)
        }
        required_questions = {
            question["question_id"]: question
            for question in state["questions"]
            if isinstance(question, dict)
            and question.get("question_id") in required_ids
        }
        supplied = [item.get("question_id") for item in dispositions]
        if len(supplied) != len(set(supplied)) or set(supplied) != set(required_questions):
            raise WorkbenchFailure(
                "missing_question_dispositions",
                "critic must disposition every open material question exactly once",
                details={
                    "required_question_ids": sorted(required_questions),
                    "supplied_question_ids": supplied,
                },
            )
        if not required_questions:
            return None
        all_questions = {
            question["question_id"]: question
            for question in state["questions"]
            if isinstance(question, dict)
        }
        normalized: list[dict[str, object]] = []
        for raw in dispositions:
            question_id = str(raw["question_id"])
            question = required_questions[question_id]
            status = raw.get("status")
            if status not in DISPOSITION_STATUSES:
                _bad_disposition(question_id, "status is unsupported")
            rationale = raw.get("rationale")
            _nonempty(rationale, "rationale")
            evidence = _string_sequence(raw.get("evidence_ids"), "evidence_ids")
            if status in {"CLOSED", "SUPERSEDED"} and not evidence:
                _bad_disposition(question_id, "disposition requires evidence")
            _require_evidence(evidence, evidence_exists)
            replacement = raw.get("replacement_question_id")
            if status == "SUPERSEDED":
                if replacement not in all_questions or replacement == question_id:
                    _bad_disposition(
                        question_id, "SUPERSEDED requires an existing replacement"
                    )
            elif replacement is not None:
                _bad_disposition(
                    question_id, "replacement is only valid for SUPERSEDED"
                )
            alternatives = {
                item["alternative_id"]
                for item in question["alternatives"]
                if isinstance(item, dict)
            }
            selected = raw.get("selected_alternative_id")
            rejected = _string_sequence(
                raw.get("rejected_alternative_ids"), "rejected_alternative_ids"
            )
            if selected is not None and selected not in alternatives:
                _bad_disposition(question_id, "selected alternative is unknown")
            if not set(rejected).issubset(alternatives):
                _bad_disposition(question_id, "rejected alternative is unknown")
            disposition = {
                "critic_evidence_id": critic_evidence_id,
                "candidate_snapshot_id": candidate_snapshot_id,
                "question_id": question_id,
                "status": status,
                "selected_alternative_id": selected,
                "rejected_alternative_ids": rejected,
                "evidence_ids": evidence,
                "rationale": rationale,
                "replacement_question_id": replacement,
            }
            question["critic_dispositions"].append(disposition)
            question["status"] = status
            normalized.append(disposition)
        return PreparedQuestionRevision(
            revision_id=f"qrev-{self._revision_sequence:06d}",
            base_revision_id=(
                None
                if self._current_revision is None
                else self._current_revision.revision_id
            ),
            state=state,
            event={
                "kind": "critic_question_dispositions_applied",
                "critic_evidence_id": critic_evidence_id,
                "candidate_snapshot_id": candidate_snapshot_id,
                "question_ids": [item["question_id"] for item in normalized],
            },
        )

    def commit_prepared(
        self, prepared: PreparedQuestionRevision
    ) -> QuestionStateRevision:
        current_id = (
            None
            if self._current_revision is None
            else self._current_revision.revision_id
        )
        if current_id != prepared.base_revision_id:
            raise WorkbenchFailure(
                "question_state_changed",
                "material-question state changed after critic validation",
                details={
                    "prepared_base_revision_id": prepared.base_revision_id,
                    "current_revision_id": current_id,
                },
            )
        return self._commit(
            deepcopy(prepared.state),
            event=deepcopy(prepared.event),
            revision_id=prepared.revision_id,
        )

    def rollback_committed(self, prepared: PreparedQuestionRevision) -> None:
        current = self._current_revision
        if current is None or current.revision_id != prepared.revision_id:
            raise WorkbenchFailure(
                "question_rollback_mismatch",
                "cannot roll back a question revision that is not current",
            )
        if prepared.base_revision_id is None:
            self.current_path.unlink(missing_ok=True)
            previous = None
        else:
            previous = self._revisions[prepared.base_revision_id]
            self._verify(previous)
            _replace(self.current_path, previous.path.read_text(encoding="utf-8"))
        self._revisions.pop(prepared.revision_id, None)
        current.path.unlink(missing_ok=True)
        current.path.parent.rmdir()
        self._current_revision = previous
        self._append_event(
            {
                "kind": "critic_question_dispositions_rolled_back",
                "question_revision_id": prepared.revision_id,
                "restored_revision_id": prepared.base_revision_id,
            }
        )

    def _normalize_question(
        self,
        introduced_by: str,
        raw: Mapping[str, object],
        question_id: str,
    ) -> dict[str, object]:
        dimension = raw.get("dimension")
        if dimension not in QUESTION_DIMENSIONS:
            raise WorkbenchFailure(
                "invalid_material_question",
                "question dimension is unsupported",
                details={"dimension": dimension},
            )
        strength = raw.get("intent_strength")
        if strength not in INTENT_STRENGTHS:
            raise WorkbenchFailure(
                "invalid_material_question",
                "question intent strength is unsupported",
                details={"intent_strength": strength},
            )
        materiality = raw.get("decision_materiality")
        if materiality is not None and materiality not in DECISION_MATERIALITIES:
            raise WorkbenchFailure(
                "invalid_material_question",
                "question decision materiality is unsupported",
                details={"decision_materiality": materiality},
            )
        if (
            materiality is not None
            and dimension in GEOMETRY_CHANGING_DIMENSIONS
            and materiality != "GEOMETRY_CHANGING"
        ):
            raise WorkbenchFailure(
                "invalid_material_question",
                "geometric decision dimension must be geometry-changing",
                details={"dimension": dimension, "decision_materiality": materiality},
            )
        statement = raw.get("statement")
        _nonempty(statement, "statement")
        alternatives = raw.get("alternatives")
        invalid_alternatives = isinstance(
            alternatives, (str, bytes)
        ) or not isinstance(alternatives, Sequence)
        if not invalid_alternatives:
            invalid_alternatives = (
                len(alternatives) != 0
                if dimension == "UNKNOWN"
                else len(alternatives) < 2
            )
        if invalid_alternatives:
            raise WorkbenchFailure(
                "invalid_material_question",
                (
                    "UNKNOWN question must not invent alternatives"
                    if dimension == "UNKNOWN"
                    else "material question requires at least two alternatives"
                ),
            )
        normalized_alternatives: list[dict[str, object]] = []
        for index, alternative in enumerate(alternatives):
            if not isinstance(alternative, Mapping):
                raise WorkbenchFailure(
                    "invalid_material_question", "question alternative must be an object"
                )
            description = alternative.get("description")
            _nonempty(description, "alternative.description")
            geometric_state = alternative.get("geometric_state", {})
            if isinstance(geometric_state, str):
                geometric_state = {"description": geometric_state}
            if not isinstance(geometric_state, Mapping):
                raise WorkbenchFailure(
                    "invalid_material_question",
                    "alternative geometric_state must be an object",
                )
            normalized_alternatives.append(
                {
                    "alternative_id": f"{question_id}-{chr(ord('a') + index)}",
                    "description": description,
                    "geometric_state": dict(geometric_state),
                }
            )
        if materiality is None:
            # Preserve pre-v4 question artifacts and direct callers.
            blocking = bool(raw.get("blocking", True))
        else:
            blocking = is_blocking(
                dimension=str(dimension), materiality=str(materiality)
            )
        record = {
            "question_id": question_id,
            "introduced_by": introduced_by,
            "dimension": dimension,
            "intent_strength": strength,
            "statement": statement,
            "alternatives": normalized_alternatives,
            "blocking": blocking,
            "status": "OPEN",
            "solver_proposals": [],
            "critic_dispositions": [],
        }
        if materiality is not None:
            record["decision_materiality"] = materiality
        return record

    def _commit(
        self,
        state: dict[str, object],
        *,
        event: dict[str, object],
        revision_id: str | None = None,
    ) -> QuestionStateRevision:
        expected_revision_id = f"qrev-{self._revision_sequence:06d}"
        revision_id = expected_revision_id if revision_id is None else revision_id
        if revision_id != expected_revision_id:
            raise WorkbenchFailure(
                "question_state_changed",
                "prepared material-question revision is stale",
                details={"expected_revision_id": expected_revision_id},
            )
        state["schema_version"] = 2
        state["revision_id"] = revision_id
        content = _canonical(state)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        revision_root = self.revisions_root / revision_id
        revision_root.mkdir()
        path = revision_root / "revision.json"
        _write_new(path, content)
        self._revision_sequence += 1
        record = QuestionStateRevision(revision_id, path, digest, deepcopy(state))
        self._append_event({**event, "question_revision_id": revision_id})
        _replace(self.current_path, content)
        self._current_revision = record
        self._revisions[revision_id] = record
        return record

    def _append_event(self, event: Mapping[str, object]) -> None:
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event), sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _verify(self, revision: QuestionStateRevision) -> None:
        try:
            actual = hashlib.sha256(revision.path.read_bytes()).hexdigest()
        except OSError as error:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "question-state revision is missing or unreadable",
                details={"revision_id": revision.revision_id},
            ) from error
        if actual != revision.content_sha256:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "question-state revision changed after registration",
                details={"revision_id": revision.revision_id},
            )


def _question(state: Mapping[str, object], question_id: str) -> dict[str, object]:
    for question in state["questions"]:
        if isinstance(question, dict) and question.get("question_id") == question_id:
            return question
    raise WorkbenchFailure(
        "unknown_material_question",
        "material question ID is not registered",
        details={"question_id": question_id},
    )


def _require_evidence(
    evidence_ids: Sequence[str], evidence_exists: Callable[[str], bool] | None
) -> None:
    if evidence_exists is None:
        return
    for evidence_id in evidence_ids:
        if not evidence_exists(evidence_id):
            raise WorkbenchFailure(
                "unknown_question_evidence",
                "question state references unregistered evidence",
                details={"evidence_id": evidence_id},
            )


def _string_sequence(value: object, name: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise WorkbenchFailure(
            "invalid_material_question", f"{name} must be a list of strings"
        )
    items = list(value)
    if not all(isinstance(item, str) and item.strip() for item in items):
        raise WorkbenchFailure(
            "invalid_material_question",
            f"{name} must contain non-empty strings",
        )
    return items


def _nonempty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkbenchFailure(
            "invalid_material_question", f"{name} must be a non-empty string"
        )
    return value


def _bad_disposition(question_id: str, reason: str) -> None:
    raise WorkbenchFailure(
        "invalid_question_disposition",
        reason,
        details={"question_id": question_id},
    )


def _canonical(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _write_new(path: Path, content: str) -> None:
    if path.exists():
        raise WorkbenchFailure(
            "artifact_exists",
            "refusing to overwrite question-state evidence",
            details={"path": str(path)},
        )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _replace(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)
