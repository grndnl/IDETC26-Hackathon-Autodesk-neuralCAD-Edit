"""Original neuralCAD-Edit benchmark packet schema and path contract."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class BenchmarkPacketMetadata:
    edit_request_id: str
    edit_id: str
    start_time: float
    end_time: float
    user_id: str
    is_human: bool = False
    failed_run: bool = False

    def __post_init__(self) -> None:
        for name in ("edit_request_id", "edit_id", "user_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if Path(self.edit_id).name != self.edit_id or self.edit_id in {".", ".."}:
            raise ValueError("edit_id must be one safe path component")
        for name in ("start_time", "end_time"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite timestamp")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite timestamp")
        if self.end_time < self.start_time:
            raise ValueError("end_time cannot precede start_time")
        if type(self.is_human) is not bool or type(self.failed_run) is not bool:
            raise ValueError("is_human and failed_run must be booleans")


def packet_directory(output_root: Path, metadata: BenchmarkPacketMetadata) -> Path:
    """Return the original ``edit_id/brep_end/start_time`` packet directory."""

    return (
        Path(output_root).expanduser().resolve()
        / metadata.edit_id
        / "brep_end"
        / str(metadata.start_time)
    )


def original_settings(
    metadata: BenchmarkPacketMetadata, *, filename: Path | None
) -> dict[str, object]:
    """Return only fields understood by the repository's original readers."""

    return {
        "edit_request_id": metadata.edit_request_id,
        "edit_id": metadata.edit_id,
        "start_time": metadata.start_time,
        "end_time": metadata.end_time,
        "isHuman": metadata.is_human,
        "userId": metadata.user_id,
        "filename": None if filename is None else str(Path(filename).resolve()),
        "failed_run": metadata.failed_run,
    }
