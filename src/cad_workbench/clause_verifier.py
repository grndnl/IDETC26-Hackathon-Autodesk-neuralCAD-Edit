"""Candidate-bound evidence grading for source-backed request clauses."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .contracts import SnapshotRecord, WorkbenchFailure
from .obligations import EvidenceGrade
from .request_contract import RequestClause

ClauseResult = Literal["PASS", "FAIL", "SUPPORTED", "UNKNOWN"]

_RESULTS = frozenset(ClauseResult.__args__)
_GRADES = frozenset(EvidenceGrade.__args__)
_MECHANICAL_DIMENSIONS = {
    "DIMENSION_VALUE",
    "UNITS",
    "FEATURE_COUNT",
    "PRESERVATION",
}
_KERNEL_OBSERVATIONS = {
    "deterministic_clause_check",
    "entity_measurement",
    "preservation_delta",
    "candidate_validity",
}


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ClauseCheck:
    clause_id: str
    candidate_snapshot_id: str
    result: ClauseResult
    authority: EvidenceGrade
    evidence_ids: tuple[str, ...]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.result not in _RESULTS:
            raise ValueError("unknown clause result")
        if self.authority not in _GRADES:
            raise ValueError("unknown evidence authority")

    def to_data(self) -> dict[str, object]:
        return {
            "clause_id": self.clause_id,
            "candidate_snapshot_id": self.candidate_snapshot_id,
            "result": self.result,
            "authority": self.authority,
            "evidence_ids": list(self.evidence_ids),
            "limitations": list(self.limitations),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "ClauseCheck":
        return cls(
            clause_id=str(data["clause_id"]),
            candidate_snapshot_id=str(data["candidate_snapshot_id"]),
            result=str(data["result"]),
            authority=str(data["authority"]),
            evidence_ids=tuple(data.get("evidence_ids", [])),
            limitations=tuple(data.get("limitations", [])),
        )


def _unwrap_evidence(
    record: Mapping[str, object],
) -> tuple[Mapping[str, object] | None, str | None]:
    if record.get("registered") is not True:
        return None, "evidence is not registered"
    payload = record.get("payload")
    digest = record.get("content_sha256")
    if not isinstance(payload, Mapping) or not isinstance(digest, str):
        return None, "evidence payload or content hash is missing"
    actual = hashlib.sha256(_canonical(payload)).hexdigest()
    if actual != digest:
        return None, "evidence content hash does not match its payload"
    evidence_id = payload.get("evidence_id")
    grade = payload.get("grade")
    observation_type = payload.get("observation_type")
    if (
        not isinstance(evidence_id, str)
        or not evidence_id
        or grade not in _GRADES
        or not isinstance(observation_type, str)
        or not observation_type
    ):
        return None, "evidence identity, grade, or observation type is invalid"
    return payload, None


def verify_clause(
    clause: RequestClause,
    candidate: SnapshotRecord,
    evidence: Sequence[Mapping[str, object]],
) -> ClauseCheck:
    """Grade only registered, hash-valid evidence relevant to the exact candidate."""

    candidate_id = candidate.snapshot_id
    limitations: list[str] = []
    kernel_pass: list[str] = []
    kernel_fail: list[str] = []
    artifact_support: list[str] = []
    judgment_support: list[str] = []
    attempted_grades: list[EvidenceGrade] = []

    for raw in evidence:
        payload, invalid = _unwrap_evidence(raw)
        if payload is None:
            limitations.append(invalid or "evidence is invalid")
            continue
        evidence_id = str(payload["evidence_id"])
        grade = str(payload["grade"])
        attempted_grades.append(grade)  # type: ignore[arg-type]
        if payload.get("candidate_snapshot_id") != candidate_id:
            limitations.append(f"{evidence_id} belongs to the wrong candidate")
            continue
        clause_ids = payload.get("clause_ids")
        if not isinstance(clause_ids, list) or clause.clause_id not in clause_ids:
            limitations.append(f"{evidence_id} is not linked to this clause")
            continue
        observation_type = str(payload["observation_type"])
        if grade == "KERNEL":
            measured_subject = payload.get("measured_subject")
            if (
                observation_type not in _KERNEL_OBSERVATIONS
                or not isinstance(measured_subject, str)
                or not measured_subject.strip()
                or "measured_value" not in payload
                or "expected_value" not in payload
                or type(payload.get("agrees_with_clause")) is not bool
            ):
                limitations.append(
                    f"{evidence_id} lacks a complete deterministic subject/value check"
                )
                continue
            if payload["agrees_with_clause"]:
                kernel_pass.append(evidence_id)
            else:
                kernel_fail.append(evidence_id)
            continue
        if grade == "ARTIFACT":
            if (
                observation_type == "source_xcaf_fact"
                and clause.dimension == "ASSEMBLY_RELATIONSHIP"
                and isinstance(payload.get("component_id"), str)
                and isinstance(payload.get("relationship"), str)
            ):
                artifact_support.append(evidence_id)
            elif clause.dimension not in _MECHANICAL_DIMENSIONS:
                artifact_support.append(evidence_id)
            else:
                limitations.append(
                    f"{evidence_id} is artifact evidence, not a deterministic measurement"
                )
            continue
        if clause.dimension in _MECHANICAL_DIMENSIONS:
            limitations.append(
                f"{evidence_id} is model judgment; deterministic evidence is required"
            )
        else:
            judgment_support.append(evidence_id)
            limitations.append(f"{evidence_id} remains model-judgment evidence")

    if kernel_fail:
        return ClauseCheck(
            clause.clause_id,
            candidate_id,
            "FAIL",
            "KERNEL",
            tuple(kernel_fail),
            tuple(dict.fromkeys(limitations)),
        )
    if kernel_pass:
        return ClauseCheck(
            clause.clause_id,
            candidate_id,
            "PASS",
            "KERNEL",
            tuple(kernel_pass),
            tuple(dict.fromkeys(limitations)),
        )
    if artifact_support:
        return ClauseCheck(
            clause.clause_id,
            candidate_id,
            "SUPPORTED",
            "ARTIFACT",
            tuple(artifact_support),
            tuple(dict.fromkeys(limitations)),
        )
    if judgment_support:
        return ClauseCheck(
            clause.clause_id,
            candidate_id,
            "SUPPORTED",
            "MODEL_JUDGMENT",
            tuple(judgment_support),
            tuple(dict.fromkeys(limitations)),
        )
    if not limitations:
        limitations.append("no qualifying evidence was supplied")
    authority: EvidenceGrade = (
        attempted_grades[0] if attempted_grades else "MODEL_JUDGMENT"
    )
    return ClauseCheck(
        clause.clause_id,
        candidate_id,
        "UNKNOWN",
        authority,
        (),
        tuple(dict.fromkeys(limitations)),
    )


def write_clause_report(
    case_root: Path,
    clauses: Sequence[RequestClause],
    candidate: SnapshotRecord,
    evidence: Sequence[Mapping[str, object]],
    *,
    authoritative: bool = False,
) -> dict[str, object]:
    """Create one immutable exact-candidate shadow report, idempotently."""

    checks = tuple(verify_clause(clause, candidate, evidence) for clause in clauses)
    payload: dict[str, object] = {
        "schema_version": 1,
        "authoritative": authoritative,
        "candidate_snapshot_id": candidate.snapshot_id,
        "checks": [check.to_data() for check in checks],
    }
    payload["content_sha256"] = hashlib.sha256(_canonical(payload)).hexdigest()
    path = (
        Path(case_root).resolve()
        / "request/contract/shadow/checks"
        / f"{candidate.snapshot_id}.json"
    )
    content = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise WorkbenchFailure(
                "clause_report_integrity_error",
                "existing clause report is unreadable",
                details={"path": str(path)},
            ) from error
        if existing == payload:
            return payload
        raise WorkbenchFailure(
            "clause_report_exists",
            "refusing to replace an existing candidate clause report",
            details={"path": str(path)},
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)
    return payload


def read_clause_report(case_root: Path, candidate_snapshot_id: str) -> dict[str, object]:
    path = (
        Path(case_root).resolve()
        / "request/contract/shadow/checks"
        / f"{candidate_snapshot_id}.json"
    )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        expected = report.pop("content_sha256")
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise WorkbenchFailure(
            "clause_report_integrity_error", "candidate clause report is unreadable"
        ) from error
    if (
        expected != hashlib.sha256(_canonical(report)).hexdigest()
        or report.get("candidate_snapshot_id") != candidate_snapshot_id
        or not isinstance(report.get("checks"), list)
    ):
        raise WorkbenchFailure(
            "clause_report_integrity_error", "candidate clause report failed validation"
        )
    report["content_sha256"] = expected
    return report
