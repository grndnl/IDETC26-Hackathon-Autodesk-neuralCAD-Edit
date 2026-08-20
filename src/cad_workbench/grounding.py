"""Optional, revision-safe evidence records for instruction grounding."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .contracts import WorkbenchFailure


def _nonempty_tuple(name: str, values: tuple[str, ...]) -> None:
    if type(values) is not tuple or any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must be a tuple of non-empty strings")


@dataclass(frozen=True, slots=True)
class GroundedClause:
    clause_id: str
    instruction_span: tuple[int, int]
    operation_intent: str
    target_type: str
    target_refs: tuple[str, ...]
    parameters: tuple[tuple[str, float], ...]
    evidence_refs: tuple[str, ...]
    confidence: float
    alternatives: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    supersedes: str | None = None

    def __post_init__(self) -> None:
        start, end = self.instruction_span
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            raise ValueError("instruction_span must be a non-empty half-open character span")
        if not self.operation_intent or not self.target_type:
            raise ValueError("operation_intent and target_type must be non-empty")
        _nonempty_tuple("target_refs", self.target_refs)
        _nonempty_tuple("evidence_refs", self.evidence_refs)
        _nonempty_tuple("alternatives", self.alternatives)
        _nonempty_tuple("unresolved", self.unresolved)
        if any(not key or not math.isfinite(value) for key, value in self.parameters):
            raise ValueError("parameters must contain named finite numeric values")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")

    def to_data(self) -> dict[str, object]:
        return {
            "clause_id": self.clause_id,
            "instruction_span": list(self.instruction_span),
            "operation_intent": self.operation_intent,
            "target_type": self.target_type,
            "target_refs": list(self.target_refs),
            "parameters": dict(self.parameters),
            "evidence_refs": list(self.evidence_refs),
            "confidence": self.confidence,
            "alternatives": list(self.alternatives),
            "unresolved": list(self.unresolved),
            "supersedes": self.supersedes,
        }


class GroundingTrace:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._records: list[GroundedClause] = []

    @property
    def records(self) -> tuple[GroundedClause, ...]:
        return tuple(self._records)

    def add(
        self,
        *,
        instruction_span: tuple[int, int],
        operation_intent: str,
        target_type: str,
        target_refs: tuple[str, ...],
        evidence_refs: tuple[str, ...],
        confidence: float,
        parameters: tuple[tuple[str, float], ...] = (),
        alternatives: tuple[str, ...] = (),
        unresolved: tuple[str, ...] = (),
        supersedes: str | None = None,
    ) -> GroundedClause:
        if supersedes is not None and not any(
            record.clause_id == supersedes for record in self._records
        ):
            raise WorkbenchFailure(
                "unknown_grounding",
                "superseded grounding clause is not present",
                details={"clause_id": supersedes},
            )
        clause = GroundedClause(
            clause_id=f"g-{len(self._records):06d}",
            instruction_span=instruction_span,
            operation_intent=operation_intent,
            target_type=target_type,
            target_refs=target_refs,
            parameters=parameters,
            evidence_refs=evidence_refs,
            confidence=confidence,
            alternatives=alternatives,
            unresolved=unresolved,
            supersedes=supersedes,
        )
        self._records.append(clause)
        self._append({"kind": "grounded_clause_added", "clause": clause.to_data()})
        return clause

    def revise(self, clause_id: str, **changes: object) -> GroundedClause:
        try:
            prior = next(record for record in self._records if record.clause_id == clause_id)
        except StopIteration as error:
            raise WorkbenchFailure(
                "unknown_grounding",
                "grounding clause is not present",
                details={"clause_id": clause_id},
            ) from error
        allowed = {
            "instruction_span",
            "operation_intent",
            "target_type",
            "target_refs",
            "parameters",
            "evidence_refs",
            "confidence",
            "alternatives",
            "unresolved",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"unsupported grounding revision fields: {sorted(unknown)}")
        values = {
            name: changes.get(name, getattr(prior, name))
            for name in allowed
        }
        return self.add(**values, supersedes=prior.clause_id)  # type: ignore[arg-type]

    def _append(self, event: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
