"""OS-level resource and cleanup helpers for untrusted inference processes."""

from __future__ import annotations

import io
import os
import resource
import signal

CAPTURE_LIMIT_CHARS = 1_000_000
_FILE_LIMIT_BYTES = 512 * 1024 * 1024
_ADDRESS_SPACE_LIMIT_BYTES = 16 * 1024 * 1024 * 1024
_OPEN_FILE_LIMIT = 256


class BoundedStringIO(io.StringIO):
    """String buffer that retains only a declared prefix of model output."""

    def __init__(self, limit: int = CAPTURE_LIMIT_CHARS) -> None:
        super().__init__()
        if type(limit) is not int or limit <= 0:
            raise ValueError("capture limit must be a positive integer")
        self.limit = limit
        self.truncated = False

    def write(self, value: str) -> int:
        text = str(value)
        remaining = max(0, self.limit - self.tell())
        if len(text) > remaining:
            self.truncated = True
        if remaining:
            super().write(text[:remaining])
        return len(text)

    def captured(self) -> str:
        value = self.getvalue()
        if self.truncated:
            value += "\n[output truncated by harness]\n"
        return value


def install_resource_limits() -> None:
    """Apply conservative hard ceilings before model-authored code executes."""

    _lower_limit(resource.RLIMIT_CORE, 0)
    _lower_limit(resource.RLIMIT_FSIZE, _FILE_LIMIT_BYTES)
    _lower_limit(resource.RLIMIT_NOFILE, _OPEN_FILE_LIMIT)
    if hasattr(resource, "RLIMIT_AS"):
        _lower_limit(resource.RLIMIT_AS, _ADDRESS_SPACE_LIMIT_BYTES)


def begin_process_group() -> None:
    """Place the worker and any descendants in a dedicated killable session."""

    os.setsid()


def terminate_process_group(pid: int, *, force: bool) -> None:
    """Signal a dedicated child group, falling back to its exact PID."""

    signal_number = signal.SIGKILL if force else signal.SIGTERM
    try:
        group_id = os.getpgid(pid)
    except ProcessLookupError:
        return
    try:
        if group_id == pid:
            os.killpg(group_id, signal_number)
        else:
            os.kill(pid, signal_number)
    except ProcessLookupError:
        return


def read_capped_text(path, limit: int = CAPTURE_LIMIT_CHARS) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        return value[:limit] + "\n[output truncated by harness]\n"
    return value


def _lower_limit(kind: int, requested: int) -> None:
    soft, hard = resource.getrlimit(kind)
    available_hard = requested if hard == resource.RLIM_INFINITY else min(hard, requested)
    available_soft = min(requested, available_hard)
    resource.setrlimit(kind, (available_soft, available_hard))
