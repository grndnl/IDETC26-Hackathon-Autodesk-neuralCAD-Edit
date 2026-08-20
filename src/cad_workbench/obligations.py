"""Candidate-scoped semantic decision obligations with immutable revisions."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from .contracts import WorkbenchFailure
from .request_contract import ClauseDimension, _DIMENSIONS

ObligationStatus = Literal["OPEN", "RESOLVED", "SUPERSEDED", "UNVERIFIED_SELECTION"]
EvidenceGrade = Literal["KERNEL", "ARTIFACT", "MODEL_JUDGMENT"]

_STATUSES = frozenset(ObligationStatus.__args__)
_GRADES = frozenset(EvidenceGrade.__args__)


def _canonical(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(data: object) -> str:
    return hashlib.sha256(_canonical(data).encode("utf-8")).hexdigest()


def _strings(name: str, values: tuple[str, ...], *, allow_empty: bool = True) -> None:
    if type(values) is not tuple or any(
        not isinstance(value, str) or not value for value in values
    ):
        raise ValueError(f"{name} must be a tuple of non-empty strings")
    if not allow_empty and not values:
        raise ValueError(f"{name} cannot be empty")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} cannot contain duplicates")


@dataclass(frozen=True, slots=True)
class DecisionObligation:
    obligation_id: str
    clause_ids: tuple[str, ...]
    dimension: ClauseDimension
    materiality: str
    candidate_snapshot_id: str | None
    alternatives: tuple[str, ...]
    status: ObligationStatus
    selected_alternative_id: str | None
    rejected_alternative_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    attempted_evidence_ids: tuple[str, ...]
    evidence_grade: EvidenceGrade | None
    superseded_by: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.obligation_id, str) or not self.obligation_id:
            raise ValueError("obligation_id must be non-empty")
        _strings("clause_ids", self.clause_ids, allow_empty=False)
        _strings("alternatives", self.alternatives)
        _strings("rejected_alternative_ids", self.rejected_alternative_ids)
        _strings("evidence_ids", self.evidence_ids)
        _strings("attempted_evidence_ids", self.attempted_evidence_ids)
        if self.dimension not in _DIMENSIONS:
            raise ValueError("unknown obligation dimension")
        if self.materiality not in {
            "GEOMETRY_CHANGING",
            "LOW_IMPACT",
            "INFORMATIONAL",
        }:
            raise ValueError("unknown obligation materiality")
        if self.status not in _STATUSES:
            raise ValueError("unknown obligation status")
        if self.evidence_grade is not None and self.evidence_grade not in _GRADES:
            raise ValueError("unknown obligation evidence grade")
        if self.selected_alternative_id is not None and (
            self.selected_alternative_id not in self.alternatives
        ):
            raise ValueError("selected alternative is not declared")
        if not set(self.rejected_alternative_ids).issubset(self.alternatives):
            raise ValueError("rejected alternative is not declared")
        if self.status == "OPEN" and (
            self.selected_alternative_id is not None
            or self.rejected_alternative_ids
            or self.evidence_ids
            or self.evidence_grade is not None
            or self.superseded_by is not None
        ):
            raise ValueError("open obligation cannot contain a final disposition")
        if self.status == "SUPERSEDED" and not self.superseded_by:
            raise ValueError("superseded obligation requires a replacement")

    @classmethod
    def open(
        cls,
        *,
        obligation_id: str,
        clause_ids: tuple[str, ...],
        dimension: ClauseDimension,
        materiality: str,
        candidate_snapshot_id: str | None,
        alternatives: tuple[str, ...],
        attempted_evidence_ids: tuple[str, ...] = (),
    ) -> "DecisionObligation":
        return cls(
            obligation_id,
            clause_ids,
            dimension,
            materiality,
            candidate_snapshot_id,
            alternatives,
            "OPEN",
            None,
            (),
            (),
            attempted_evidence_ids,
            None,
            None,
        )

    def to_data(self) -> dict[str, object]:
        return {
            "obligation_id": self.obligation_id,
            "clause_ids": list(self.clause_ids),
            "dimension": self.dimension,
            "materiality": self.materiality,
            "candidate_snapshot_id": self.candidate_snapshot_id,
            "alternatives": list(self.alternatives),
            "status": self.status,
            "selected_alternative_id": self.selected_alternative_id,
            "rejected_alternative_ids": list(self.rejected_alternative_ids),
            "evidence_ids": list(self.evidence_ids),
            "attempted_evidence_ids": list(self.attempted_evidence_ids),
            "evidence_grade": self.evidence_grade,
            "superseded_by": self.superseded_by,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "DecisionObligation":
        values = dict(data)
        for name in (
            "clause_ids",
            "alternatives",
            "rejected_alternative_ids",
            "evidence_ids",
            "attempted_evidence_ids",
        ):
            values[name] = tuple(values.get(name, []))
        return cls(**values)


@dataclass(frozen=True, slots=True)
class PreparedObligationRevision:
    revision_id: str
    base_revision_id: str
    obligations: tuple[DecisionObligation, ...]
    transition: str
    authority: str
    evidence_ids: tuple[str, ...]


class ObligationStore:
    def __init__(self, root: Path, sequence: int) -> None:
        self.root = Path(root).resolve() / "obligations/shadow"
        self._sequence = sequence

    @classmethod
    def initialize(cls, case_root: Path) -> "ObligationStore":
        root = Path(case_root).resolve() / "obligations/shadow"
        if root.exists():
            raise WorkbenchFailure(
                "artifact_exists", "obligation shadow store already exists"
            )
        (root / "revisions").mkdir(parents=True)
        store = cls(case_root, 0)
        payload = store._payload(
            (),
            revision_id="orev-000000",
            base_revision_id=None,
            transition="initialize",
            authority="harness",
            evidence_ids=(),
        )
        store._write_new(root / "revisions/orev-000000.json", payload)
        store._write_new(root / "current.json", payload)
        return store

    @property
    def current(self) -> tuple[DecisionObligation, ...]:
        return self.read_current()

    @property
    def current_revision_id(self) -> str:
        payload = self._read_verified(self.root / "current.json")
        return str(payload["revision_id"])

    def read_current(self) -> tuple[DecisionObligation, ...]:
        payload = self._read_verified(self.root / "current.json")
        raw = payload.get("obligations")
        if not isinstance(raw, list):
            raise WorkbenchFailure(
                "obligation_integrity_error", "obligation payload is malformed"
            )
        try:
            return tuple(DecisionObligation.from_data(item) for item in raw)
        except (TypeError, ValueError) as error:
            raise WorkbenchFailure(
                "obligation_integrity_error", f"invalid obligation record: {error}"
            ) from error

    def open(self) -> tuple[DecisionObligation, ...]:
        return tuple(item for item in self.current if item.status == "OPEN")

    def add(
        self, obligation: DecisionObligation, *, authority: str = "harness"
    ) -> DecisionObligation:
        items = list(self.current)
        if obligation.obligation_id in {item.obligation_id for item in items}:
            raise WorkbenchFailure(
                "obligation_exists", "obligation ID is already registered"
            )
        items.append(obligation)
        self._commit(
            tuple(items),
            transition="add",
            authority=authority,
            evidence_ids=obligation.attempted_evidence_ids,
        )
        return obligation

    def resolve(
        self,
        obligation_id: str,
        *,
        candidate_snapshot_id: str,
        selected_alternative_id: str | None,
        rejected_alternative_ids: tuple[str, ...],
        evidence_ids: tuple[str, ...],
        attempted_evidence_ids: tuple[str, ...],
        evidence_grade: EvidenceGrade,
        evidence_catalog: Mapping[str, Mapping[str, object]],
        authority: str = "critic",
    ) -> DecisionObligation:
        items = list(self.current)
        index = self._index(items, obligation_id)
        resolved = self._resolved(
            items[index],
            candidate_snapshot_id=candidate_snapshot_id,
            selected_alternative_id=selected_alternative_id,
            rejected_alternative_ids=rejected_alternative_ids,
            evidence_ids=evidence_ids,
            attempted_evidence_ids=attempted_evidence_ids,
            evidence_grade=evidence_grade,
            evidence_catalog=evidence_catalog,
        )
        items[index] = resolved
        self._commit(
            tuple(items),
            transition="resolve",
            authority=authority,
            evidence_ids=evidence_ids,
        )
        return resolved

    def supersede(self, obligation_id: str, *, superseded_by: str) -> DecisionObligation:
        items = list(self.current)
        index = self._index(items, obligation_id)
        if superseded_by == obligation_id or superseded_by not in {
            item.obligation_id for item in items
        }:
            raise WorkbenchFailure(
                "obligation_supersession", "replacement obligation is not registered"
            )
        updated = replace(
            items[index],
            status="SUPERSEDED",
            selected_alternative_id=None,
            rejected_alternative_ids=(),
            evidence_ids=(),
            evidence_grade=None,
            superseded_by=superseded_by,
        )
        items[index] = updated
        self._commit(
            tuple(items),
            transition="supersede",
            authority="harness",
            evidence_ids=(),
        )
        return updated

    def retarget(
        self,
        candidate_snapshot_id: str,
        *,
        equivalence_evidence: Mapping[str, object] | None = None,
    ) -> tuple[DecisionObligation, ...]:
        items: list[DecisionObligation] = []
        snapshots = (
            equivalence_evidence.get("candidate_snapshot_ids")
            if equivalence_evidence is not None
            else None
        )
        for item in self.current:
            equivalent = (
                equivalence_evidence is not None
                and equivalence_evidence.get("observation_type")
                == "candidate_equivalence"
                and isinstance(snapshots, list)
                and item.candidate_snapshot_id in snapshots
                and candidate_snapshot_id in snapshots
            )
            if item.status == "SUPERSEDED" or item.candidate_snapshot_id == candidate_snapshot_id:
                items.append(item)
                continue
            if equivalent:
                items.append(replace(item, candidate_snapshot_id=candidate_snapshot_id))
                continue
            attempted = tuple(
                dict.fromkeys((*item.attempted_evidence_ids, *item.evidence_ids))
            )
            items.append(
                DecisionObligation.open(
                    obligation_id=item.obligation_id,
                    clause_ids=item.clause_ids,
                    dimension=item.dimension,
                    materiality=item.materiality,
                    candidate_snapshot_id=candidate_snapshot_id,
                    alternatives=item.alternatives,
                    attempted_evidence_ids=attempted,
                )
            )
        self._commit(
            tuple(items),
            transition="retarget",
            authority="harness",
            evidence_ids=(),
        )
        return tuple(items)

    def apply_transaction(
        self,
        *,
        additions: Sequence[DecisionObligation],
        resolutions: Sequence[Mapping[str, object]],
        evidence_catalog: Mapping[str, Mapping[str, object]],
        authority: str,
    ) -> tuple[DecisionObligation, ...]:
        prepared = self.prepare_transaction(
            additions=additions,
            resolutions=resolutions,
            evidence_catalog=evidence_catalog,
            authority=authority,
        )
        return self.commit_prepared(prepared)

    def prepare_transaction(
        self,
        *,
        additions: Sequence[DecisionObligation],
        resolutions: Sequence[Mapping[str, object]],
        evidence_catalog: Mapping[str, Mapping[str, object]],
        authority: str,
    ) -> PreparedObligationRevision:
        items = list(self.current)
        ids = {item.obligation_id for item in items}
        for addition in additions:
            if addition.obligation_id in ids:
                raise WorkbenchFailure(
                    "obligation_exists", "transaction adds a duplicate obligation"
                )
            ids.add(addition.obligation_id)
            items.append(addition)
        used_evidence: list[str] = []
        for raw in resolutions:
            obligation_id = str(raw.get("obligation_id"))
            index = self._index(items, obligation_id)
            arguments = dict(raw)
            arguments.pop("obligation_id", None)
            status = arguments.pop("status", "RESOLVED")
            resolved = self._resolved(
                items[index], evidence_catalog=evidence_catalog, **arguments
            )
            if status == "UNVERIFIED_SELECTION":
                resolved = replace(resolved, status="UNVERIFIED_SELECTION")
            elif status != "RESOLVED":
                raise WorkbenchFailure(
                    "obligation_transition_forbidden",
                    "critic transaction status must resolve or select unverified",
                )
            used_evidence.extend(resolved.evidence_ids)
            items[index] = resolved
        current_payload = self._read_verified(self.root / "current.json")
        return PreparedObligationRevision(
            revision_id=f"orev-{self._sequence + 1:06d}",
            base_revision_id=str(current_payload["revision_id"]),
            obligations=tuple(items),
            transition="critic_transaction",
            authority=authority,
            evidence_ids=tuple(dict.fromkeys(used_evidence)),
        )

    def commit_prepared(
        self, prepared: PreparedObligationRevision
    ) -> tuple[DecisionObligation, ...]:
        current_payload = self._read_verified(self.root / "current.json")
        if (
            current_payload.get("revision_id") != prepared.base_revision_id
            or prepared.revision_id != f"orev-{self._sequence + 1:06d}"
        ):
            raise WorkbenchFailure(
                "obligation_state_changed",
                "prepared obligation revision is stale",
            )
        payload = self._payload(
            prepared.obligations,
            revision_id=prepared.revision_id,
            base_revision_id=prepared.base_revision_id,
            transition=prepared.transition,
            authority=prepared.authority,
            evidence_ids=prepared.evidence_ids,
        )
        self._write_new(
            self.root / "revisions" / f"{prepared.revision_id}.json", payload
        )
        self._replace(self.root / "current.json", payload)
        self._sequence += 1
        return prepared.obligations

    def rollback_committed(self, prepared: PreparedObligationRevision) -> None:
        current_payload = self._read_verified(self.root / "current.json")
        if current_payload.get("revision_id") != prepared.revision_id:
            raise WorkbenchFailure(
                "obligation_rollback_mismatch",
                "cannot roll back an obligation revision that is not current",
            )
        previous = self._read_verified(
            self.root / "revisions" / f"{prepared.base_revision_id}.json"
        )
        self._replace(self.root / "current.json", previous)
        (self.root / "revisions" / f"{prepared.revision_id}.json").unlink()
        self._sequence -= 1

    def merge_projection(
        self,
        obligations: Sequence[DecisionObligation],
        *,
        candidate_snapshot_id: str,
    ) -> tuple[DecisionObligation, ...]:
        """Import legacy coverage without granting legacy closure authority."""

        items = list(self.current)
        by_id = {item.obligation_id: index for index, item in enumerate(items)}
        changed = False
        for projected in obligations:
            imported = DecisionObligation.open(
                obligation_id=projected.obligation_id,
                clause_ids=projected.clause_ids,
                dimension=projected.dimension,
                materiality=projected.materiality,
                candidate_snapshot_id=candidate_snapshot_id,
                alternatives=projected.alternatives,
                attempted_evidence_ids=tuple(
                    dict.fromkeys(
                        (*projected.attempted_evidence_ids, *projected.evidence_ids)
                    )
                ),
            )
            index = by_id.get(projected.obligation_id)
            if index is None:
                by_id[projected.obligation_id] = len(items)
                items.append(imported)
                changed = True
                continue
            existing = items[index]
            same_semantics = (
                existing.clause_ids == imported.clause_ids
                and existing.dimension == imported.dimension
                and existing.materiality == imported.materiality
                and existing.alternatives == imported.alternatives
            )
            if (
                existing.candidate_snapshot_id != candidate_snapshot_id
                or not same_semantics
            ):
                attempted = tuple(
                    dict.fromkeys(
                        (
                            *existing.attempted_evidence_ids,
                            *existing.evidence_ids,
                            *imported.attempted_evidence_ids,
                        )
                    )
                )
                items[index] = replace(imported, attempted_evidence_ids=attempted)
                changed = True
        if not changed:
            return tuple(items)
        self._commit(
            tuple(items),
            transition="semantic_projection_merge",
            authority="harness",
            evidence_ids=(),
        )
        return tuple(items)

    def replace_projection(
        self, obligations: Sequence[DecisionObligation]
    ) -> tuple[DecisionObligation, ...]:
        projected = tuple(obligations)
        if projected == self.current:
            return projected
        ids = [item.obligation_id for item in projected]
        if len(ids) != len(set(ids)):
            raise WorkbenchFailure(
                "obligation_exists", "projected obligation IDs are not unique"
            )
        self._commit(
            projected,
            transition="legacy_projection",
            authority="shadow_migration",
            evidence_ids=(),
        )
        return projected

    def append_comparison(self, comparison: Mapping[str, object]) -> None:
        with (self.root / "comparisons.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(comparison), sort_keys=True) + "\n")

    def _resolved(
        self,
        item: DecisionObligation,
        *,
        candidate_snapshot_id: str,
        selected_alternative_id: str | None,
        rejected_alternative_ids: tuple[str, ...],
        evidence_ids: tuple[str, ...],
        attempted_evidence_ids: tuple[str, ...],
        evidence_grade: EvidenceGrade,
        evidence_catalog: Mapping[str, Mapping[str, object]],
    ) -> DecisionObligation:
        if item.status != "OPEN":
            raise WorkbenchFailure(
                "obligation_transition_forbidden", "only open obligations can resolve"
            )
        if item.candidate_snapshot_id != candidate_snapshot_id:
            raise WorkbenchFailure(
                "obligation_candidate_mismatch",
                "obligation resolution belongs to another candidate",
            )
        if not evidence_ids:
            raise WorkbenchFailure(
                "obligation_evidence_required", "resolution requires evidence"
            )
        if evidence_grade not in _GRADES:
            raise WorkbenchFailure(
                "obligation_evidence_authority", "evidence grade is invalid"
            )
        for evidence_id in evidence_ids:
            record = evidence_catalog.get(evidence_id)
            if record is None:
                raise WorkbenchFailure(
                    "obligation_evidence_required", "evidence is not registered"
                )
            if record.get("grade") != evidence_grade:
                raise WorkbenchFailure(
                    "obligation_evidence_authority",
                    "declared evidence grade differs from registered authority",
                )
            evidence_candidate = record.get("candidate_snapshot_id")
            if evidence_candidate not in {None, candidate_snapshot_id}:
                raise WorkbenchFailure(
                    "obligation_candidate_mismatch",
                    "evidence belongs to another candidate",
                )
        alternatives = set(item.alternatives)
        selected = {selected_alternative_id} if selected_alternative_id else set()
        rejected = set(rejected_alternative_ids)
        if (
            not selected.issubset(alternatives)
            or not rejected.issubset(alternatives)
            or selected & rejected
            or selected | rejected != alternatives
        ):
            raise WorkbenchFailure(
                "obligation_alternatives_incomplete",
                "resolution must select/reject every declared alternative",
            )
        return replace(
            item,
            status="RESOLVED",
            selected_alternative_id=selected_alternative_id,
            rejected_alternative_ids=rejected_alternative_ids,
            evidence_ids=evidence_ids,
            attempted_evidence_ids=tuple(
                dict.fromkeys((*item.attempted_evidence_ids, *attempted_evidence_ids))
            ),
            evidence_grade=evidence_grade,
            superseded_by=None,
        )

    @staticmethod
    def _index(items: Sequence[DecisionObligation], obligation_id: str) -> int:
        for index, item in enumerate(items):
            if item.obligation_id == obligation_id:
                return index
        raise WorkbenchFailure(
            "unknown_obligation", "obligation ID is not registered"
        )

    def _commit(
        self,
        obligations: tuple[DecisionObligation, ...],
        *,
        transition: str,
        authority: str,
        evidence_ids: tuple[str, ...],
    ) -> None:
        base = f"orev-{self._sequence:06d}"
        self._sequence += 1
        revision = f"orev-{self._sequence:06d}"
        payload = self._payload(
            obligations,
            revision_id=revision,
            base_revision_id=base,
            transition=transition,
            authority=authority,
            evidence_ids=evidence_ids,
        )
        self._write_new(self.root / "revisions" / f"{revision}.json", payload)
        self._replace(self.root / "current.json", payload)

    @staticmethod
    def _payload(
        obligations: tuple[DecisionObligation, ...],
        *,
        revision_id: str,
        base_revision_id: str | None,
        transition: str,
        authority: str,
        evidence_ids: tuple[str, ...],
    ) -> dict[str, object]:
        return {
            "schema_version": 1,
            "revision_id": revision_id,
            "base_revision_id": base_revision_id,
            "transition": transition,
            "authority": authority,
            "evidence_ids": list(evidence_ids),
            "obligations": [item.to_data() for item in obligations],
        }

    @staticmethod
    def _wrapper(payload: object) -> dict[str, object]:
        return {"content_sha256": _digest(payload), "payload": payload}

    @classmethod
    def _write_new(cls, path: Path, payload: object) -> None:
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(cls._wrapper(payload), stream, indent=2, sort_keys=True)
                stream.write("\n")
        except FileExistsError as error:
            raise WorkbenchFailure(
                "artifact_exists", "obligation revision already exists"
            ) from error

    @classmethod
    def _replace(cls, path: Path, payload: object) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(cls._wrapper(payload), indent=2, sort_keys=True) + "\n",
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
                "obligation_integrity_error", "obligation artifact is unreadable"
            ) from error
        if expected != _digest(payload) or not isinstance(payload, dict):
            raise WorkbenchFailure(
                "obligation_integrity_error", "obligation artifact hash changed"
            )
        return payload
