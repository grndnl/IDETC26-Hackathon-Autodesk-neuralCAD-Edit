"""Immutable evidence artifacts for persistent Python cell executions."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .contracts import WorkbenchFailure


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    execution_id: str
    path: Path
    command: str
    source: str
    created_references: tuple[str, ...]
    exception: str | None
    intent_revision_id: str | None
    content_sha256: str


class ExecutionStore:
    def __init__(self, case_root: Path) -> None:
        self.root = Path(case_root).resolve() / "executions"
        self._sequence = 0
        self._records: dict[str, ExecutionRecord] = {}

    @classmethod
    def initialize(cls, case_root: Path) -> "ExecutionStore":
        store = cls(case_root)
        store.root.mkdir(parents=True, exist_ok=True)
        return store

    @property
    def next_execution_id(self) -> str:
        return f"x-{self._sequence:06d}"

    def record(
        self,
        cell_data: Mapping[str, object],
        *,
        intent_capture: Mapping[str, object] | None = None,
    ) -> ExecutionRecord:
        execution_id = self.next_execution_id
        self._sequence += 1
        revision = None if intent_capture is None else intent_capture.get("revision")
        intent_revision_id = (
            str(revision["revision_id"])
            if isinstance(revision, Mapping) and revision.get("revision_id") is not None
            else None
        )
        data = {
            "execution_id": execution_id,
            **dict(cell_data),
            "intent_capture": None if intent_capture is None else dict(intent_capture),
            "intent_revision_id": intent_revision_id,
        }
        path = self.root / f"{execution_id}.json"
        content = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        _write_new(path, content)
        content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        record = ExecutionRecord(
            execution_id=execution_id,
            path=path,
            command=str(cell_data["command"]),
            source=str(cell_data["source"]),
            created_references=tuple(
                str(item) for item in cell_data.get("created_references", [])
            ),
            exception=(
                None
                if cell_data.get("exception") is None
                else str(cell_data["exception"])
            ),
            intent_revision_id=intent_revision_id,
            content_sha256=content_sha256,
        )
        self._records[execution_id] = record
        return record

    def record_for_id(self, execution_id: str) -> ExecutionRecord:
        try:
            record = self._records[execution_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_execution",
                "execution ID is not present in this task",
                details={"execution_id": execution_id},
            ) from error
        try:
            actual = hashlib.sha256(record.path.read_bytes()).hexdigest()
        except OSError as error:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "registered execution evidence is missing or unreadable",
                details={"execution_id": execution_id},
            ) from error
        if actual != record.content_sha256:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "registered execution evidence changed after creation",
                details={
                    "execution_id": execution_id,
                    "expected_sha256": record.content_sha256,
                    "actual_sha256": actual,
                },
            )
        return record


def _write_new(path: Path, content: str) -> None:
    if path.exists():
        raise WorkbenchFailure(
            "artifact_exists",
            "refusing to overwrite an existing execution artifact",
            details={"path": str(path)},
        )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)
