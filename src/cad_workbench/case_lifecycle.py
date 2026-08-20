"""Canonical create-once case lifecycle with atomic terminal transitions."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .contracts import WorkbenchFailure


TERMINAL_CASE_STATES = frozenset({"SUCCEEDED", "FAILED"})


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def read_case_state(case_root: Path) -> dict[str, object]:
    path = Path(case_root).resolve() / "case_state.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkbenchFailure(
            "invalid_case_state", "case_state.json is missing or invalid"
        ) from error
    if not isinstance(value, dict):
        raise WorkbenchFailure(
            "invalid_case_state", "case_state.json must contain one object"
        )
    state = value.get("state")
    if state not in {"RUNNING", *TERMINAL_CASE_STATES}:
        raise WorkbenchFailure(
            "invalid_case_state", "case state is not recognized"
        )
    if not isinstance(value.get("task_id"), str) or not value["task_id"]:
        raise WorkbenchFailure(
            "invalid_case_state", "case state has no task identity"
        )
    if state in TERMINAL_CASE_STATES and (
        not isinstance(value.get("ended_at"), (int, float))
        or not isinstance(value.get("stop_reason"), str)
        or not value["stop_reason"]
    ):
        raise WorkbenchFailure(
            "invalid_case_state", "terminal case state is incomplete"
        )
    return value


@dataclass(frozen=True, slots=True)
class CaseLifecycle:
    path: Path
    task_id: str

    @classmethod
    def start(cls, case_root: Path, *, task_id: str) -> "CaseLifecycle":
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be non-empty text")
        path = Path(case_root).resolve() / "case_state.json"
        payload = {
            "schema_version": 1,
            "task_id": task_id,
            "state": "RUNNING",
            "started_at": time.time(),
            "ended_at": None,
            "stop_reason": None,
            "error": None,
        }
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            _fsync_directory(path.parent)
        except FileExistsError as error:
            raise WorkbenchFailure(
                "case_state_exists", "case lifecycle already exists"
            ) from error
        return cls(path=path, task_id=task_id)

    def finish(
        self,
        state: str,
        *,
        stop_reason: str,
        error: dict[str, object] | None = None,
    ) -> dict[str, object]:
        if state not in TERMINAL_CASE_STATES:
            raise ValueError("terminal state must be SUCCEEDED or FAILED")
        current = read_case_state(self.path.parent)
        if current.get("task_id") != self.task_id:
            raise WorkbenchFailure(
                "case_state_task_mismatch", "case lifecycle task identity changed"
            )
        if current.get("state") != "RUNNING":
            raise WorkbenchFailure(
                "case_already_terminal", "case lifecycle is already terminal"
            )
        terminal = {
            **current,
            "state": state,
            "ended_at": time.time(),
            "stop_reason": stop_reason,
            "error": error,
        }
        temporary = self.path.with_name(
            f".{self.path.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(terminal, stream, ensure_ascii=False, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            _fsync_directory(self.path.parent)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return terminal
