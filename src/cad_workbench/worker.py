"""One persistent ordinary Python process for a CAD edit task."""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import multiprocessing
import numbers
import os
import platform
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np

from .client import WorkbenchClient
from .context import (
    Case,
    Evidence,
    Geometry,
    Grounding,
    Intent,
    Pick,
    Questions,
    Selections,
    View,
    WorkbenchService,
    Workspace,
    LateCommitmentWorkspace,
)
from .contracts import WorkbenchFailure
from .inference_sandbox import (
    InferenceSandboxPolicy,
    install_process_read_boundary,
)
from .process_safety import (
    BoundedStringIO,
    begin_process_group,
    install_resource_limits,
    terminate_process_group,
)
from . import robust_features

_STARTUP_SECONDS = 10.0
_SHUTDOWN_SECONDS = 10.0
_WORKER_ENVIRONMENT_ALLOWLIST = frozenset(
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


class PersistentWorker:
    def __init__(
        self,
        case_root: Path,
        service: WorkbenchService,
        *,
        response_timeout_seconds: float = 30.0,
        sandbox_policy: InferenceSandboxPolicy | None = None,
    ) -> None:
        if response_timeout_seconds <= 0:
            raise ValueError("response_timeout_seconds must be positive")
        self.case_root = Path(case_root).resolve()
        self._service = service
        self.response_timeout_seconds = float(response_timeout_seconds)
        self.sandbox_policy = sandbox_policy
        self._process: multiprocessing.Process | None = None
        self._parent_rpc: Connection | None = None
        self._public_connection: Connection | None = None
        self._public_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stopped_and_joined = False
        self._wedged = False
        self.kernel_id = f"kernel-{uuid.uuid4()}"

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    @property
    def stopped_and_joined(self) -> bool:
        return self._stopped_and_joined

    def start(self) -> "PersistentWorker":
        if self._process is not None:
            raise RuntimeError("persistent worker is already started")
        context = multiprocessing.get_context("spawn")
        parent_rpc, child_rpc = context.Pipe(duplex=True)
        public_parent, public_child = context.Pipe(duplex=True)
        self._parent_rpc = parent_rpc
        self._public_connection = public_parent
        ready = context.Event()
        self._process = context.Process(
            target=_run_worker,
            args=(
                child_rpc,
                parent_rpc,
                public_child,
                public_parent,
                ready,
                self.case_root,
                self.kernel_id,
                self.response_timeout_seconds,
                self._service.semantic_gates_enabled,
                self._service.architecture_profile,
                self.sandbox_policy,
            ),
            name="cad-case-workbench",
        )
        self._process.start()
        child_rpc.close()
        public_child.close()
        self._thread = threading.Thread(target=self._serve_parent, daemon=True)
        self._thread.start()
        if not ready.wait(_STARTUP_SECONDS):
            terminate_process_group(self._process.pid, force=False)
            self._process.join(_SHUTDOWN_SECONDS)
            raise RuntimeError("persistent worker startup deadline exceeded")
        if not self._process.is_alive():
            raise RuntimeError("persistent worker exited during startup")
        return self

    def client(self) -> WorkbenchClient:
        if self._process is None or self._public_connection is None:
            raise RuntimeError("persistent worker is not running")
        return WorkbenchClient(self._exchange)

    def _exchange(self, request: dict[str, object]) -> dict[str, object]:
        connection = self._public_connection
        process = self._process
        if connection is None or process is None:
            raise RuntimeError("persistent worker is not running")
        with self._public_lock:
            connection.send(request)
            if not connection.poll(self.response_timeout_seconds):
                self._wedged = True
                raise WorkbenchFailure(
                    "worker_timeout",
                    "persistent worker did not respond before the deadline",
                    details={"timeout_seconds": self.response_timeout_seconds},
                )
            response = connection.recv()
        if not isinstance(response, dict):
            raise RuntimeError("persistent worker returned a non-object response")
        return response

    def shutdown(self) -> None:
        process = self._process
        if process is None:
            return
        forced = self._wedged
        if process.is_alive() and not forced:
            try:
                self.client().shutdown()
            except (BrokenPipeError, EOFError, WorkbenchFailure):
                forced = True
        if process.is_alive() and forced:
            terminate_process_group(process.pid, force=False)
        process.join(_SHUTDOWN_SECONDS)
        if process.is_alive():
            terminate_process_group(process.pid, force=True)
            process.join(_SHUTDOWN_SECONDS)
            raise RuntimeError("persistent worker shutdown deadline exceeded")
        if self._thread is not None:
            self._thread.join(_SHUTDOWN_SECONDS)
            if self._thread.is_alive():
                raise RuntimeError("persistent worker parent thread did not stop")
        self._stopped_and_joined = not process.is_alive()
        self._process = None
        if self._public_connection is not None:
            self._public_connection.close()
            self._public_connection = None
        if forced:
            self._service.controller.store.append_event(
                {"kind": "worker_forcibly_stopped", "exitcode": process.exitcode}
            )
        if not self._stopped_and_joined:
            raise RuntimeError(f"persistent worker exited with code {process.exitcode}")
        if not forced and process.exitcode != 0:
            raise RuntimeError(f"persistent worker exited with code {process.exitcode}")

    def _serve_parent(self) -> None:
        assert self._parent_rpc is not None
        with self._parent_rpc as connection:
            while True:
                try:
                    request = connection.recv()
                except EOFError:
                    return
                if request["method"] == "__close__":
                    connection.send({"ok": True, "value": None})
                    return
                try:
                    value = self._service.dispatch(
                        request["method"], request["args"], request["kwargs"]
                    )
                except BaseException as error:
                    connection.send({"ok": False, "error": error})
                else:
                    connection.send({"ok": True, "value": value})


class _ParentProxy:
    def __init__(
        self, connection: Connection, *, response_timeout_seconds: float
    ) -> None:
        self.connection = connection
        self.operation_timeout_seconds = max(
            0.01, float(response_timeout_seconds) * 0.8
        )
        self.references: list[str] = []

    def request(self, method: str, *args: object, **kwargs: object):
        self.connection.send({"method": method, "args": args, "kwargs": kwargs})
        response = self.connection.recv()
        if not response["ok"]:
            raise response["error"]
        value = response["value"]
        self._collect(value)
        return value

    def _collect(self, value: object) -> None:
        reference_attributes = (
            "trial_id",
            "snapshot_id",
            "render_id",
            "review_id",
            "evidence_id",
        )
        for attribute in reference_attributes:
            reference = getattr(value, attribute, None)
            if isinstance(reference, str) and reference not in self.references:
                self.references.append(reference)
        if isinstance(value, (tuple, list)):
            for item in value:
                self._collect(item)
        elif isinstance(value, dict):
            for attribute in reference_attributes:
                reference = value.get(attribute)
                if isinstance(reference, str) and reference not in self.references:
                    self.references.append(reference)
            for item in value.values():
                self._collect(item)


def _run_worker(
    parent: Connection,
    unowned_parent: Connection,
    public: Connection,
    unowned_public: Connection,
    ready: Any,
    case_root: Path,
    kernel_id: str,
    response_timeout_seconds: float,
    transactional_intent: bool,
    architecture_profile: str,
    sandbox_policy: InferenceSandboxPolicy | None,
) -> None:
    begin_process_group()
    install_resource_limits()
    safe_environment = {
        key: value
        for key, value in os.environ.items()
        if key in _WORKER_ENVIRONMENT_ALLOWLIST
    }
    os.environ.clear()
    os.environ.update(safe_environment)
    unowned_parent.close()
    unowned_public.close()
    proxy = _ParentProxy(
        parent, response_timeout_seconds=response_timeout_seconds
    )
    kernel = {
        "kernel_id": kernel_id,
        "pid": os.getpid(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "cadquery_version": getattr(cq, "__version__", "unknown"),
    }
    intent_current_path = Path(case_root) / "intent" / "current.json"
    intent_draft_path = Path(case_root) / "intent" / "draft.json"
    namespace = {
        "__name__": "cad_case_workspace",
        "case": Case(proxy),
        "workspace": (
            LateCommitmentWorkspace(proxy)
            if architecture_profile == "late_commitment_portfolio_v2"
            else Workspace(proxy)
        ),
        "view": View(proxy),
        "geom": Geometry(proxy),
        "pick": Pick(proxy),
        "selections": Selections(proxy),
        "evidence": Evidence(proxy),
        "start_context": proxy.request("case_start_context"),
        "cq": cq,
        "np": np,
        "robust_features": robust_features,
    }
    if architecture_profile != "late_commitment_portfolio_v2":
        namespace.update(
            {
                "grounding": Grounding(proxy),
                "intent": Intent(proxy),
                "questions": Questions(proxy),
                "intent_draft_path": intent_draft_path,
                "intent_current_path": intent_current_path,
                "intent_path": (
                    intent_draft_path if transactional_intent else intent_current_path
                ),
            }
        )
    if sandbox_policy is not None:
        install_process_read_boundary(sandbox_policy)
    ready.set()
    try:
        running = True
        while running:
            request = public.recv()
            response, running = _serve_request(request, namespace, proxy, kernel)
            public.send(response)
    finally:
        proxy.request("__close__")
        public.close()
        parent.close()


def _serve_request(
    request: dict[str, object],
    namespace: dict[str, object],
    proxy: _ParentProxy,
    kernel: dict[str, object],
) -> tuple[dict[str, object], bool]:
    try:
        command = request.get("command")
        if command == "shutdown":
            response = {"ok": True, "result": None}
            running = False
        elif command in {"exec", "eval"}:
            result = _execute_cell(
                command,
                str(request.get("source", "")),
                namespace,
                proxy,
                kernel,
            )
            metadata = proxy.request("record_cell", result)
            result.update(metadata)
            response = {"ok": True, "result": result}
            running = True
        else:
            response = {"ok": False, "error": f"unknown command: {command!r}"}
            running = True
    except BaseException as error:
        response = {"ok": False, "error": f"malformed request: {error}"}
        running = True
    return response, running


def _execute_cell(
    command: str,
    source: str,
    namespace: dict[str, object],
    proxy: _ParentProxy,
    kernel: dict[str, object],
) -> dict[str, object]:
    stdout = BoundedStringIO()
    stderr = BoundedStringIO()
    exception: str | None = None
    value: object = None
    proxy.references = []
    started = time.monotonic()
    started_at = dt.datetime.now(dt.timezone.utc)
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            if command == "exec":
                exec(compile(source, "<cad-workbench-cell>", "exec"), namespace)
            else:
                value = eval(compile(source, "<cad-workbench-eval>", "eval"), namespace)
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
        "created_references": list(proxy.references),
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
