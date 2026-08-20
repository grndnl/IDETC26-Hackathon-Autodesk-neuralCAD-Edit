"""Durable campaign attempt lineage and deterministic canonical selection."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from .contracts import WorkbenchFailure

TERMINAL_ATTEMPT_STATES = frozenset({"SUCCEEDED", "FAILED"})


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    schema_version: int
    attempt_id: str
    request_id: str
    configuration_sha256: str
    parent_attempt_id: str | None
    case_root: str
    state: str
    stop_reason: str | None
    created_at: float
    ended_at: float | None
    estimated_cost_usd: float | None

    def to_data(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_data(cls, value: object) -> "AttemptRecord":
        if not isinstance(value, dict):
            raise WorkbenchFailure("invalid_attempt_record", "attempt must be an object")
        try:
            record = cls(**value)
        except (TypeError, ValueError) as error:
            raise WorkbenchFailure(
                "invalid_attempt_record", "attempt fields are malformed"
            ) from error
        if record.schema_version != 1 or not record.attempt_id.startswith("a-"):
            raise WorkbenchFailure("invalid_attempt_record", "attempt identity is invalid")
        if record.state not in {"RUNNING", *TERMINAL_ATTEMPT_STATES}:
            raise WorkbenchFailure("invalid_attempt_record", "attempt state is invalid")
        return record


def _attempt_number(attempt_id: str) -> int:
    try:
        prefix, raw = attempt_id.split("-", 1)
        number = int(raw)
    except (ValueError, AttributeError) as error:
        raise WorkbenchFailure("invalid_attempt_record", "attempt ID is malformed") from error
    if prefix != "a" or number < 0:
        raise WorkbenchFailure("invalid_attempt_record", "attempt ID is malformed")
    return number


def select_canonical_attempt(
    records: list[AttemptRecord],
    policy: str = "latest_success_else_latest_terminal",
) -> AttemptRecord | None:
    if policy != "latest_success_else_latest_terminal":
        raise ValueError("unknown canonical attempt policy")
    identities = [record.attempt_id for record in records]
    if len(identities) != len(set(identities)):
        raise WorkbenchFailure("duplicate_attempt", "attempt IDs must be unique")
    successes = [record for record in records if record.state == "SUCCEEDED"]
    terminal = [record for record in records if record.state in TERMINAL_ATTEMPT_STATES]
    eligible = successes or terminal
    if not eligible:
        return None
    return max(eligible, key=lambda item: _attempt_number(item.attempt_id))


class AttemptStore:
    """Create-only attempt roots with replace-only state transitions."""

    def __init__(self, case_container: Path, *, request_id: str) -> None:
        self.root = Path(case_container).resolve()
        self.request_id = request_id
        self.attempts_root = self.root / "attempts"
        self.attempts_root.mkdir(parents=True, exist_ok=True)

    def records(self) -> list[AttemptRecord]:
        records: list[AttemptRecord] = []
        for path in self.attempts_root.glob("a-*/attempt.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise WorkbenchFailure(
                    "invalid_attempt_record", f"cannot read {path}"
                ) from error
            record = AttemptRecord.from_data(value)
            if record.request_id != self.request_id or path.parent.name != record.attempt_id:
                raise WorkbenchFailure(
                    "attempt_identity_mismatch", "attempt path and record differ"
                )
            records.append(record)
        return sorted(records, key=lambda item: _attempt_number(item.attempt_id))

    def create(self, *, configuration_sha256: str) -> AttemptRecord:
        records = self.records()
        if any(item.configuration_sha256 != configuration_sha256 for item in records):
            raise WorkbenchFailure(
                "attempt_configuration_mismatch",
                "cannot append an attempt under a different frozen configuration",
            )
        number = 0 if not records else _attempt_number(records[-1].attempt_id) + 1
        attempt_id = f"a-{number:06d}"
        attempt_root = self.attempts_root / attempt_id
        attempt_root.mkdir(exist_ok=False)
        record = AttemptRecord(
            schema_version=1,
            attempt_id=attempt_id,
            request_id=self.request_id,
            configuration_sha256=configuration_sha256,
            parent_attempt_id=None if not records else records[-1].attempt_id,
            case_root=str((attempt_root / "case").resolve()),
            state="RUNNING",
            stop_reason=None,
            created_at=time.time(),
            ended_at=None,
            estimated_cost_usd=None,
        )
        self._write(attempt_root / "attempt.json", record.to_data(), replace=False)
        return record

    def finalize(
        self,
        attempt_id: str,
        *,
        state: str,
        stop_reason: str | None,
        estimated_cost_usd: float | None,
    ) -> AttemptRecord:
        if state not in TERMINAL_ATTEMPT_STATES:
            raise ValueError("attempt final state must be terminal")
        current = next(
            (item for item in self.records() if item.attempt_id == attempt_id), None
        )
        if current is None:
            raise WorkbenchFailure("unknown_attempt", "attempt does not exist")
        if current.state in TERMINAL_ATTEMPT_STATES:
            if current.state != state:
                raise WorkbenchFailure(
                    "attempt_state_conflict", "terminal attempt cannot change state"
                )
            return current
        final = AttemptRecord(
            **{
                **current.to_data(),
                "state": state,
                "stop_reason": stop_reason,
                "ended_at": time.time(),
                "estimated_cost_usd": estimated_cost_usd,
            }
        )
        self._write(
            self.attempts_root / attempt_id / "attempt.json",
            final.to_data(),
            replace=True,
        )
        return final

    def write_canonical(self) -> AttemptRecord | None:
        selected = select_canonical_attempt(self.records())
        path = self.root / "canonical_attempt.json"
        if selected is None:
            return None
        self._write(
            path,
            {
                "schema_version": 1,
                "policy": "latest_success_else_latest_terminal",
                "request_id": self.request_id,
                "attempt_id": selected.attempt_id,
                "case_root": selected.case_root,
            },
            replace=path.exists(),
        )
        return selected

    @property
    def accumulated_cost_usd(self) -> float:
        return sum(item.estimated_cost_usd or 0.0 for item in self.records())

    @staticmethod
    def _write(path: Path, payload: dict[str, object], *, replace: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            if path.exists() and not replace:
                raise WorkbenchFailure("attempt_artifact_exists", f"{path.name} exists")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
