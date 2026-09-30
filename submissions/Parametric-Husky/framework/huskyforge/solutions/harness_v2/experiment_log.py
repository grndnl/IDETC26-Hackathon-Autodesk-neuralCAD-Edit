from __future__ import annotations

import fcntl
import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .hashing import canonical_json, sha256_text


_PROHIBITED_KEY = re.compile(r"api[_-]?key|secret|credential|ground[_-]?truth[_-]?path|gt[_-]?path", re.I)


def _assert_log_safe(value: Any, trail: tuple[str, ...] = ()) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if _PROHIBITED_KEY.search(str(key)):
                raise ValueError(f"Experiment log payload contains prohibited key: {'.'.join((*trail, str(key)))}")
            _assert_log_safe(item, (*trail, str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_log_safe(item, (*trail, str(index)))
    elif isinstance(value, str) and (";base64," in value or "OPENAI_API_KEY" in value):
        raise ValueError(f"Experiment log payload contains secret or binary material at {'.'.join(trail)}")


class ExperimentLedger:
    """Hash-chained append-only JSONL plus a compact human Markdown log."""

    def __init__(self, jsonl_path: str | Path, markdown_path: str | Path) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.markdown_path = Path(markdown_path)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.markdown_path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self, handle) -> str | None:
        handle.seek(0)
        last = None
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                last = json.loads(line)["event_sha256"]
        return last

    def append(
        self,
        *,
        experiment_id: str,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
        markdown_summary: str | None = None,
    ) -> dict[str, Any]:
        _assert_log_safe(payload)
        timestamp = datetime.now(UTC).isoformat()
        self.jsonl_path.touch(exist_ok=True)
        with self.jsonl_path.open("r+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            previous = self._last_hash(handle)
            event = {
                "schema_version": "experiment-event-1.0",
                "event_id": str(uuid.uuid4()),
                "timestamp_utc": timestamp,
                "experiment_id": experiment_id,
                "run_id": run_id,
                "event_type": event_type,
                "previous_event_sha256": previous,
                "payload": payload,
            }
            event["event_sha256"] = sha256_text(canonical_json(event))
            handle.seek(0, os.SEEK_END)
            handle.write(canonical_json(event) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

        if markdown_summary:
            with self.markdown_path.open("a", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                handle.write(
                    f"\n## {experiment_id} — {event_type}\n\n"
                    f"- Timestamp: `{timestamp}`\n"
                    f"- Run: `{run_id}`\n"
                    f"- Event hash: `{event['event_sha256']}`\n\n"
                    f"{markdown_summary.strip()}\n"
                )
                handle.flush()
                os.fsync(handle.fileno())
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return event

    def verify(self) -> tuple[bool, list[str]]:
        if not self.jsonl_path.exists():
            return True, []
        errors: list[str] = []
        previous = None
        for line_number, raw_line in enumerate(self.jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw_line.strip():
                continue
            event = json.loads(raw_line)
            observed_hash = event.pop("event_sha256", None)
            expected_hash = sha256_text(canonical_json(event))
            if observed_hash != expected_hash:
                errors.append(f"Line {line_number}: event hash mismatch")
            if event.get("previous_event_sha256") != previous:
                errors.append(f"Line {line_number}: chain predecessor mismatch")
            previous = observed_hash
        return not errors, errors

