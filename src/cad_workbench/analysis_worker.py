"""Persistent role-bound Python process for read-only Critic analysis."""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import multiprocessing
import numbers
import os
import platform
import sys
import time
import traceback
import uuid
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from types import MappingProxyType

import cadquery as cq
import numpy as np

from .client import WorkbenchClient
from .contracts import WorkbenchFailure
from .inference_sandbox import InferenceSandboxPolicy, install_process_read_boundary
from .process_safety import (
    BoundedStringIO,
    begin_process_group,
    install_resource_limits,
    terminate_process_group,
)


_STARTUP_SECONDS = 10.0
_SHUTDOWN_SECONDS = 10.0
_ROLES = frozenset({"decision_critic", "candidate_critic", "selection_critic"})
_MODEL_ROLES = frozenset({"START", "CANDIDATE", "SLOT_A", "SLOT_B"})
_ENVIRONMENT_ALLOWLIST = frozenset(
    {
        "DISPLAY",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LD_LIBRARY_PATH",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "PATH",
        "PYTHONPATH",
        "QT_QPA_PLATFORM",
        "TEMP",
        "TMP",
        "TMPDIR",
        "WAYLAND_DISPLAY",
    }
)


class PersistentAnalysisWorker:
    """One isolated analysis kernel with no parent CAD mutation interface."""

    def __init__(
        self,
        *,
        role: str,
        model_paths: Mapping[str, Path],
        start_context: Mapping[str, object],
        response_timeout_seconds: float = 30.0,
        sandbox_policy: InferenceSandboxPolicy | None = None,
    ) -> None:
        if role not in _ROLES:
            raise ValueError(f"analysis role must be one of {sorted(_ROLES)}")
        if response_timeout_seconds <= 0:
            raise ValueError("response_timeout_seconds must be positive")
        normalized: dict[str, Path] = {}
        for name, raw_path in model_paths.items():
            if name not in _MODEL_ROLES:
                raise ValueError("analysis model role must be START or CANDIDATE")
            path = Path(raw_path).resolve()
            if not path.is_file():
                raise ValueError(f"analysis model path does not exist: {path}")
            normalized[name] = path
        if "START" not in normalized:
            raise ValueError("analysis worker requires a START model")
        if role == "decision_critic" and set(normalized) != {"START"}:
            raise ValueError("decision Critic analysis may load only START")
        if role == "candidate_critic" and "CANDIDATE" not in normalized:
            raise ValueError("candidate Critic analysis requires CANDIDATE")
        if role == "selection_critic" and (
            "SLOT_A" not in normalized
            or "CANDIDATE" in normalized
            or any(name not in {"START", "SLOT_A", "SLOT_B"} for name in normalized)
        ):
            raise ValueError("selection Critic analysis requires START and SLOT_A")
        self.role = role
        self.model_paths = MappingProxyType(normalized)
        self.start_context = dict(start_context)
        self.response_timeout_seconds = float(response_timeout_seconds)
        self.sandbox_policy = sandbox_policy
        self.kernel_id = f"analysis-kernel-{uuid.uuid4()}"
        self._process: multiprocessing.Process | None = None
        self._connection: Connection | None = None
        self._wedged = False
        self._stopped_and_joined = False

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    @property
    def stopped_and_joined(self) -> bool:
        return self._stopped_and_joined

    def start(self) -> "PersistentAnalysisWorker":
        if self._process is not None:
            raise RuntimeError("analysis worker is already started")
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        ready = context.Event()
        self._process = context.Process(
            target=_run_analysis_worker,
            args=(
                child,
                parent,
                ready,
                self.role,
                dict(self.model_paths),
                dict(self.start_context),
                self.kernel_id,
                self.sandbox_policy,
            ),
            name=f"cad-{self.role}-analysis",
        )
        self._connection = parent
        self._process.start()
        child.close()
        if not ready.wait(_STARTUP_SECONDS):
            terminate_process_group(self._process.pid, force=False)
            self._process.join(_SHUTDOWN_SECONDS)
            raise RuntimeError("analysis worker startup deadline exceeded")
        if not self._process.is_alive():
            raise RuntimeError("analysis worker exited during startup")
        return self

    def client(self) -> WorkbenchClient:
        if self._process is None or self._connection is None:
            raise RuntimeError("analysis worker is not running")
        return WorkbenchClient(self._exchange)

    def execute(self, command: str, source: str) -> dict[str, object]:
        """Execute one cell and retain the complete auditable worker result."""

        if command not in {"exec", "eval"}:
            raise ValueError("analysis command must be exec or eval")
        response = self._exchange({"command": command, "source": source})
        if not response.get("ok") or not isinstance(response.get("result"), dict):
            raise WorkbenchFailure(
                "analysis_worker_error", str(response.get("error", "missing result"))
            )
        return dict(response["result"])

    def _exchange(self, request: dict[str, object]) -> dict[str, object]:
        process = self._process
        connection = self._connection
        if process is None or connection is None:
            raise RuntimeError("analysis worker is not running")
        connection.send(request)
        if not connection.poll(self.response_timeout_seconds):
            self._wedged = True
            raise WorkbenchFailure(
                "analysis_worker_timeout",
                "Critic Python cell did not respond before the deadline",
                details={"timeout_seconds": self.response_timeout_seconds},
            )
        response = connection.recv()
        if not isinstance(response, dict):
            raise RuntimeError("analysis worker returned a non-object response")
        return response

    def shutdown(self) -> None:
        process = self._process
        if process is None:
            return
        if process.is_alive() and not self._wedged:
            try:
                self.client().shutdown()
            except (BrokenPipeError, EOFError, WorkbenchFailure):
                self._wedged = True
        if process.is_alive() and self._wedged:
            terminate_process_group(process.pid, force=False)
        process.join(_SHUTDOWN_SECONDS)
        if process.is_alive():
            terminate_process_group(process.pid, force=True)
            process.join(_SHUTDOWN_SECONDS)
        self._stopped_and_joined = not process.is_alive()
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        self._process = None
        if not self._stopped_and_joined:
            raise RuntimeError("analysis worker did not stop")


def _run_analysis_worker(
    connection: Connection,
    unowned_parent: Connection,
    ready,
    role: str,
    model_paths: dict[str, Path],
    start_context: dict[str, object],
    kernel_id: str,
    sandbox_policy: InferenceSandboxPolicy | None,
) -> None:
    begin_process_group()
    install_resource_limits()
    safe_environment = {
        key: value for key, value in os.environ.items() if key in _ENVIRONMENT_ALLOWLIST
    }
    os.environ.clear()
    os.environ.update(safe_environment)
    unowned_parent.close()
    loaded = {
        name: cq.importers.importStep(str(path)) for name, path in model_paths.items()
    }
    kernel = {
        "kernel_id": kernel_id,
        "role": role,
        "pid": os.getpid(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "cadquery_version": getattr(cq, "__version__", "unknown"),
        "model_roles": sorted(loaded),
        "model_paths": {name: str(path) for name, path in model_paths.items()},
    }
    namespace: dict[str, object] = {
        "__name__": f"cad_{role}_analysis",
        "role": role,
        "start_context": start_context,
        "models": MappingProxyType(loaded),
        "start": loaded["START"],
        "cq": cq,
        "np": np,
    }
    if "CANDIDATE" in loaded:
        namespace["candidate"] = loaded["CANDIDATE"]
    slot_models = {
        name.removeprefix("SLOT_"): model
        for name, model in loaded.items()
        if name.startswith("SLOT_")
    }
    if slot_models:
        namespace["slots"] = MappingProxyType(slot_models)
    if sandbox_policy is not None:
        install_process_read_boundary(sandbox_policy)
    ready.set()
    try:
        running = True
        while running:
            request = connection.recv()
            command = request.get("command")
            if command == "shutdown":
                response = {"ok": True, "result": None}
                running = False
            elif command in {"exec", "eval"}:
                response = {
                    "ok": True,
                    "result": _execute_cell(
                        str(command), str(request.get("source", "")), namespace, kernel
                    ),
                }
            else:
                response = {"ok": False, "error": f"unknown command: {command!r}"}
            connection.send(response)
    except EOFError:
        pass
    finally:
        connection.close()


def _execute_cell(
    command: str,
    source: str,
    namespace: dict[str, object],
    kernel: dict[str, object],
) -> dict[str, object]:
    stdout = BoundedStringIO()
    stderr = BoundedStringIO()
    exception: str | None = None
    value: object = None
    started = time.monotonic()
    started_at = dt.datetime.now(dt.timezone.utc)
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            if command == "exec":
                exec(compile(source, "<critic-analysis-cell>", "exec"), namespace)
            else:
                value = eval(compile(source, "<critic-analysis-eval>", "eval"), namespace)
    except BaseException:
        exception = traceback.format_exc()
    ended_at = dt.datetime.now(dt.timezone.utc)
    return {
        "command": command,
        "source": source,
        "value": _json_value(value),
        "stdout": stdout.captured(),
        "stderr": stderr.captured(),
        "exception": exception,
        "status": "succeeded" if exception is None else "failed",
        "started_at_utc": started_at.isoformat(),
        "ended_at_utc": ended_at.isoformat(),
        "kernel": dict(kernel),
        "created_references": [],
        "wall_time_seconds": max(0.0, time.monotonic() - started),
    }


def _json_value(value: object):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else repr(numeric)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    return repr(value)
