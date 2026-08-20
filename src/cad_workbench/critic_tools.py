"""Strict, read-only tools for one independent CAD critic session."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from .analysis_worker import PersistentAnalysisWorker
from .context import WorkbenchService
from .contracts import SelectionHandle, WorkbenchFailure
from .geometry import SnapshotGeometryIndex
from .render_runner import VIEW_DIRECTIONS
from .rendering import render_step_views
from .review_sources import BoundReviewSource, validate_review_sources

_ROLES = ("START", "CANDIDATE", "A", "B")
_KINDS = ("body", "face", "edge")
_ADJACENT_KINDS = ("face", "edge")
_ANALYSIS_TOOL_NAMES = frozenset(
    {"critic_python_exec", "critic_python_eval"}
)
_MAX_ANALYSIS_TIMEOUTS = 2


def _tool(
    name: str,
    description: str,
    properties: dict[str, object],
    required: list[str],
) -> dict[str, object]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


_ROLE = {"type": "string", "enum": list(_ROLES)}
_KIND = {"type": "string", "enum": list(_KINDS)}
_HANDLE = {
    "type": "object",
    "properties": {
        "snapshot_id": {"type": "string"},
        "entity_kind": _KIND,
        "entity_index": {"type": "integer", "minimum": 0},
        "fingerprint": {"type": "string"},
    },
    "required": ["snapshot_id", "entity_kind", "entity_index", "fingerprint"],
    "additionalProperties": False,
}

OPENAI_CRITIC_TOOLS = [
    _tool(
        "critic_render",
        "Render one registered start or candidate snapshot with the Autodesk renderer.",
        {
            "role": _ROLE,
            "view": {"type": "string", "enum": sorted(VIEW_DIRECTIONS)},
        },
        ["role", "view"],
    ),
    _tool(
        "critic_render_atlas",
        (
            "Render all seven Autodesk standard views for START or CANDIDATE. "
            "Both roles use the same union-bound cameras."
        ),
        {"role": _ROLE},
        ["role"],
    ),
    _tool(
        "critic_list_entities",
        "List and measure one page of exact B-rep entities.",
        {
            "role": _ROLE,
            "kind": _KIND,
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
        },
        ["role", "kind", "offset", "limit"],
    ),
    _tool(
        "critic_measure_entities",
        "Measure up to 20 exact snapshot-bound entities.",
        {
            "role": _ROLE,
            "handles": {
                "type": "array",
                "items": _HANDLE,
                "minItems": 1,
                "maxItems": 20,
            },
        },
        ["role", "handles"],
    ),
    _tool(
        "critic_adjacent",
        "Return exact face or edge adjacency for one entity.",
        {
            "role": _ROLE,
            "handle": _HANDLE,
            "kind": {"type": "string", "enum": list(_ADJACENT_KINDS)},
        },
        ["role", "handle", "kind"],
    ),
    _tool(
        "critic_read_evidence",
        (
            "Read one registered intent, execution, render, review, trial, snapshot, "
            "component, or starting-XCAF artifact."
        ),
        {"evidence_id": {"type": "string"}},
        ["evidence_id"],
    ),
    _tool(
        "critic_python_exec",
        (
            "Execute one Python cell in this Critic's isolated persistent analysis "
            "kernel. CadQuery, NumPy, start_context, start, and role-bound models are "
            "available. There is no Solver workspace or mutation API."
        ),
        {"source": {"type": "string", "minLength": 1, "maxLength": 20000}},
        ["source"],
    ),
    _tool(
        "critic_python_eval",
        "Evaluate one expression in this Critic's isolated persistent analysis kernel.",
        {"expression": {"type": "string", "minLength": 1, "maxLength": 20000}},
        ["expression"],
    ),
]

_MINIMAL_CRITIC_TOOL_NAMES = frozenset(
    {
        "critic_render",
        "critic_render_atlas",
        "critic_read_evidence",
        "critic_python_exec",
        "critic_python_eval",
    }
)
OPENAI_MINIMAL_CRITIC_TOOLS = [
    tool for tool in OPENAI_CRITIC_TOOLS if tool["name"] in _MINIMAL_CRITIC_TOOL_NAMES
]


@dataclass(frozen=True, slots=True)
class CriticToolExecution:
    call_id: str
    name: str
    canonical_arguments: str
    output: dict[str, object]
    image_paths: tuple[Path, ...] = ()

    def response_item(self) -> dict[str, object]:
        return {
            "type": "function_call_output",
            "call_id": self.call_id,
            "output": json.dumps(
                self.output, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
        }


class CriticToolRouter:
    def __init__(
        self,
        service: WorkbenchService,
        *,
        start_snapshot_id: str,
        candidate_snapshot_id: str,
        max_output_chars: int,
        artifact_root: Path | None = None,
        analysis_role: str = "candidate_critic",
        analysis_timeout_seconds: float = 30.0,
    ) -> None:
        sources = (
            BoundReviewSource.from_snapshot(
                service, start_snapshot_id, role="START"
            ),
            BoundReviewSource.from_snapshot(
                service, candidate_snapshot_id, role="CANDIDATE"
            ),
        )
        self._initialize(
            service,
            sources,
            max_output_chars=max_output_chars,
            artifact_root=artifact_root,
            analysis_role=analysis_role,
            analysis_timeout_seconds=analysis_timeout_seconds,
        )

    @classmethod
    def from_sources(
        cls,
        service: WorkbenchService,
        sources: tuple[BoundReviewSource, ...],
        *,
        max_output_chars: int,
        artifact_root: Path | None = None,
        analysis_role: str,
        analysis_timeout_seconds: float = 30.0,
    ) -> "CriticToolRouter":
        router = cls.__new__(cls)
        router._initialize(
            service,
            sources,
            max_output_chars=max_output_chars,
            artifact_root=artifact_root,
            analysis_role=analysis_role,
            analysis_timeout_seconds=analysis_timeout_seconds,
        )
        return router

    def _initialize(
        self,
        service: WorkbenchService,
        sources: tuple[BoundReviewSource, ...],
        *,
        max_output_chars: int,
        artifact_root: Path | None,
        analysis_role: str,
        analysis_timeout_seconds: float,
    ) -> None:
        if type(max_output_chars) is not int or max_output_chars <= 0:
            raise ValueError("max_output_chars must be a positive integer")
        self.service = service
        controller = service.controller
        self._sources = validate_review_sources(sources)
        self._indexes: dict[str, SnapshotGeometryIndex] = {}
        self.max_output_chars = max_output_chars
        self.artifact_root = artifact_root or (
            controller.store.root / "critic"
        )
        if analysis_role not in {
            "decision_critic",
            "candidate_critic",
            "selection_critic",
        }:
            raise ValueError("analysis_role is not supported")
        roles = set(self._sources)
        if analysis_role == "candidate_critic" and "CANDIDATE" not in roles:
            raise ValueError("candidate Critic requires a CANDIDATE source")
        if analysis_role == "selection_critic" and not (
            "A" in roles and roles <= {"START", "A", "B"}
        ):
            raise ValueError("selection Critic requires START and slot A sources")
        if analysis_timeout_seconds <= 0:
            raise ValueError("analysis_timeout_seconds must be positive")
        self.analysis_role = analysis_role
        self.analysis_timeout_seconds = float(analysis_timeout_seconds)
        self._render_sequence = 0
        self._analysis_sequence = 0
        self._analysis_worker: PersistentAnalysisWorker | None = None
        self._analysis_timeout_count = 0
        self._timed_out_analysis_signatures: set[tuple[str, str]] = set()
        self._analysis_evidence: list[dict[str, object]] = []
        self._executions: dict[str, CriticToolExecution] = {}

    @property
    def analysis_evidence(self) -> tuple[dict[str, object], ...]:
        return tuple(json.loads(json.dumps(item)) for item in self._analysis_evidence)

    @property
    def analysis_tools_available(self) -> bool:
        return self._analysis_timeout_count < _MAX_ANALYSIS_TIMEOUTS

    def close(self) -> None:
        if self._analysis_worker is not None:
            self._analysis_worker.shutdown()
            self._analysis_worker = None

    def execute(self, call_id: str, name: str, arguments: str) -> CriticToolExecution:
        if not isinstance(call_id, str) or not call_id:
            raise self._failure("tool call ID must be a non-empty string")
        parsed = self._parse(name, arguments)
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        previous = self._executions.get(call_id)
        if previous is not None:
            if previous.name != name or previous.canonical_arguments != canonical:
                raise self._failure(
                    "a repeated tool call ID changed its name or arguments",
                    details={"call_id": call_id},
                )
            return previous

        signature = (name, canonical)
        if (
            name in _ANALYSIS_TOOL_NAMES
            and signature in self._timed_out_analysis_signatures
        ):
            execution = CriticToolExecution(
                call_id,
                name,
                canonical,
                {
                    "ok": False,
                    "result": {
                        "analysis_timeout_count": self._analysis_timeout_count,
                        "analysis_tools_disabled": not self.analysis_tools_available,
                        "worker_restarted": False,
                        "instruction": (
                            "Use existing evidence or submit one materially cheaper "
                            "analysis query; this exact query will not be executed again."
                        ),
                    },
                    "error": {
                        "code": "analysis_query_previously_timed_out",
                        "message": "the identical Critic Python query already timed out",
                        "details": {"analysis_timeout_count": self._analysis_timeout_count},
                    },
                },
            )
            self._executions[call_id] = execution
            return execution

        if name in _ANALYSIS_TOOL_NAMES and not self.analysis_tools_available:
            execution = CriticToolExecution(
                call_id,
                name,
                canonical,
                {
                    "ok": False,
                    "result": {
                        "analysis_timeout_count": self._analysis_timeout_count,
                        "analysis_tools_disabled": True,
                        "instruction": (
                            "Return a verdict from existing evidence; no further "
                            "Critic Python calls are available."
                        ),
                    },
                    "error": {
                        "code": "critic_analysis_disabled",
                        "message": (
                            "Critic Python tools were disabled after two cell timeouts"
                        ),
                        "details": {
                            "max_analysis_timeouts": _MAX_ANALYSIS_TIMEOUTS,
                        },
                    },
                },
            )
            self._executions[call_id] = execution
            return execution

        image_paths: tuple[Path, ...] = ()
        try:
            if name == "critic_render":
                result, image_paths = self._render(parsed["role"], parsed["view"])
            elif name == "critic_render_atlas":
                result, image_paths = self._atlas(parsed["role"])
            elif name == "critic_list_entities":
                result = self._list_entities(
                    parsed["role"], parsed["kind"], parsed["offset"], parsed["limit"]
                )
            elif name == "critic_measure_entities":
                index = self._index(parsed["role"])
                handles = tuple(
                    self._handle(value, role=parsed["role"])
                    for value in parsed["handles"]
                )
                result = {
                    "role": parsed["role"],
                    "measurements": [
                        self._public_measurement(parsed["role"], index, handle)
                        for handle in handles
                    ],
                }
            elif name == "critic_adjacent":
                index = self._index(parsed["role"])
                handle = self._handle(parsed["handle"], role=parsed["role"])
                result = {
                    "role": parsed["role"],
                    "handles": [
                        self._public_handle(parsed["role"], item)
                        for item in index.adjacent(handle, kind=parsed["kind"])
                    ],
                }
            elif name == "critic_read_evidence":
                data = self.service.read_evidence(parsed["evidence_id"])
                text = json.dumps(data, ensure_ascii=False, sort_keys=True)
                bounded = self._bounded(text)
                result = {
                    "evidence_id": parsed["evidence_id"],
                    "content": bounded,
                    "truncated": len(bounded) < len(text),
                }
            elif name == "critic_python_exec":
                result = self._python("exec", parsed["source"])
            elif name == "critic_python_eval":
                result = self._python("eval", parsed["expression"])
            else:  # pragma: no cover
                raise self._failure("tool name is not allowlisted")
        except WorkbenchFailure as error:
            if (
                name in _ANALYSIS_TOOL_NAMES
                and error.code == "analysis_worker_timeout"
            ):
                execution = self._recover_analysis_timeout(
                    call_id, name, canonical, error
                )
                self._executions[call_id] = execution
                return execution
            if error.code not in {"invalid_selection", "stale_selection"}:
                raise
            execution = CriticToolExecution(
                call_id,
                name,
                canonical,
                {"ok": False, "result": None, "error": error.to_data()},
            )
            self._executions[call_id] = execution
            return execution
        execution = CriticToolExecution(
            call_id,
            name,
            canonical,
            {"ok": True, "result": result, "error": None},
            image_paths,
        )
        self._executions[call_id] = execution
        return execution

    def _recover_analysis_timeout(
        self,
        call_id: str,
        name: str,
        canonical: str,
        error: WorkbenchFailure,
    ) -> CriticToolExecution:
        self._timed_out_analysis_signatures.add((name, canonical))
        worker = self._analysis_worker
        shutdown_error: str | None = None
        if worker is not None:
            try:
                worker.shutdown()
            except Exception as cleanup_error:
                shutdown_error = (
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            finally:
                self._analysis_worker = None
        self._analysis_timeout_count += 1
        disabled = not self.analysis_tools_available
        details = dict(error.details)
        details.update(
            {
                "analysis_timeout_count": self._analysis_timeout_count,
                "max_analysis_timeouts": _MAX_ANALYSIS_TIMEOUTS,
                "worker_restarted": not disabled,
            }
        )
        if shutdown_error is not None:
            details["worker_shutdown_error"] = shutdown_error
        return CriticToolExecution(
            call_id,
            name,
            canonical,
            {
                "ok": False,
                "result": {
                    "analysis_timeout_count": self._analysis_timeout_count,
                    "analysis_tools_disabled": disabled,
                    "worker_restarted": not disabled,
                    "instruction": (
                        "Return a verdict from existing evidence; no further "
                        "Critic Python calls are available."
                        if disabled
                        else (
                            "The analysis worker was restarted with the same "
                            "immutable model bindings. If needed, use one cheaper cell."
                        )
                    ),
                },
                "error": {
                    "code": error.code,
                    "message": error.message,
                    "details": details,
                },
            },
        )

    def _python(self, command: str, source: str) -> dict[str, object]:
        worker = self._analysis_worker
        if worker is None:
            controller = self.service.controller
            policy = controller.trial_executor.sandbox_policy
            if policy is not None:
                policy = policy.with_writable_roots(())
            model_paths = {"START": self._sources["START"].step_path}
            if self.analysis_role == "candidate_critic":
                model_paths["CANDIDATE"] = self._sources["CANDIDATE"].step_path
            elif self.analysis_role == "selection_critic":
                model_paths["SLOT_A"] = self._sources["A"].step_path
                if "B" in self._sources:
                    model_paths["SLOT_B"] = self._sources["B"].step_path
            worker = PersistentAnalysisWorker(
                role=self.analysis_role,
                model_paths=model_paths,
                start_context=self.service.shared_start_context().to_agent_data(),
                response_timeout_seconds=self.analysis_timeout_seconds,
                sandbox_policy=policy,
            ).start()
            self._analysis_worker = worker
        cell = worker.execute(command, source)
        cell_id = f"pcell-{self._analysis_sequence:06d}"
        self._analysis_sequence += 1
        artifact = {
            "cell_id": cell_id,
            "authority": "critic-analysis-kernel-v1",
            "critic_role": self.analysis_role,
            "model_bindings": {
                name: self._public_source_id(name)
                for name, source in self._sources.items()
                if name == "START"
                or self.analysis_role == "candidate_critic"
                or self.analysis_role == "selection_critic"
            },
            **cell,
        }
        root = self.artifact_root / "python"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{cell_id}.json"
        payload = (
            json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        with path.open("xb") as stream:
            stream.write(payload)
        digest = hashlib.sha256(payload).hexdigest()
        self._analysis_evidence.append(
            {
                "cell_id": cell_id,
                "critic_role": self.analysis_role,
                "kernel_id": worker.kernel_id,
                "command": command,
                "artifact_path": str(path.resolve()),
                "content_sha256": digest,
                "model_bindings": artifact["model_bindings"],
            }
        )
        return {
            "cell_id": cell_id,
            "critic_role": self.analysis_role,
            "kernel_id": worker.kernel_id,
            "status": cell["status"],
            "value": self._bounded_value(cell.get("value")),
            "stdout": self._bounded(str(cell.get("stdout", ""))),
            "stderr": self._bounded(str(cell.get("stderr", ""))),
            "exception": (
                None
                if cell.get("exception") is None
                else self._bounded(str(cell["exception"]))
            ),
        }

    def _bounded_value(self, value: object) -> object:
        text = json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True)
        if len(text) <= self.max_output_chars:
            return _json_safe(value)
        return {"truncated_json": self._bounded(text)}

    def _index(self, role: str) -> SnapshotGeometryIndex:
        if role not in self._indexes:
            self._indexes[role] = SnapshotGeometryIndex(self._sources[role])
        return self._indexes[role]

    def _list_entities(
        self, role: str, kind: str, offset: int, limit: int
    ) -> dict[str, object]:
        index = self._index(role)
        handles = index.entities(kind)
        page = handles[offset : offset + limit]
        return {
            "role": role,
            "kind": kind,
            "offset": offset,
            "limit": limit,
            "total": len(handles),
            "next_offset": (
                offset + len(page) if offset + len(page) < len(handles) else None
            ),
            "entities": [
                {
                    "handle": self._public_handle(role, handle),
                    "measurement": self._public_measurement(role, index, handle),
                }
                for handle in page
            ],
        }

    def _render(
        self, role: str, view: str
    ) -> tuple[dict[str, object], tuple[Path, ...]]:
        guard = self.service.budget_guard
        if guard is not None:
            guard.reserve_dispatch("critic_render")
        render_id = f"crv-{self._render_sequence:06d}"
        self._render_sequence += 1
        output_dir = self.artifact_root / "interactive" / render_id
        output_dir.mkdir(parents=True)
        finalizer = self.service.controller.finalizer
        paths = render_step_views(
            self._sources[role].step_path,
            output_dir,
            views=(view,),
            size=finalizer.render_size,
            python_executable=finalizer.python_executable,
            timeout_seconds=finalizer.render_timeout_seconds,
            failure_code="critic_render_failure",
        )
        path = paths[view]
        return (
            {
                "critic_render_id": render_id,
                "role": role,
                "source_kind": self._sources[role].source_kind,
                "source_id": self._public_source_id(role),
                "bound_source_id": self._public_source_id(role),
                "view": view,
            },
            (path,),
        )

    def _atlas(self, role: str) -> tuple[dict[str, object], tuple[Path, ...]]:
        source = self._sources[role]
        record = self.service.controller.atlases.render_bound_source(
            source,
            framing_sources=tuple(self._sources.values()),
            before_render=self.service._reserve_atlas_renders,
        )
        return (
            {
                "atlas_id": record.evidence_id,
                "role": role,
                "source_kind": source.source_kind,
                "source_id": self._public_source_id(role),
                "bound_source_id": self._public_source_id(role),
                "matched_framing": True,
                "views": list(record.artifact["views"]),
            },
            (record.atlas_path,),
        )

    def _parse(self, name: str, arguments: str) -> dict[str, object]:
        if not isinstance(arguments, str):
            raise self._failure("tool arguments must be JSON text")
        try:
            value = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise self._failure("tool arguments are not valid JSON") from error
        if not isinstance(value, dict):
            raise self._failure("tool arguments must decode to an object")
        required = {
            "critic_render": {"role", "view"},
            "critic_render_atlas": {"role"},
            "critic_list_entities": {"role", "kind", "offset", "limit"},
            "critic_measure_entities": {"role", "handles"},
            "critic_adjacent": {"role", "handle", "kind"},
            "critic_read_evidence": {"evidence_id"},
            "critic_python_exec": {"source"},
            "critic_python_eval": {"expression"},
        }
        if name not in required:
            raise self._failure("tool name is not allowlisted", details={"name": name})
        if set(value) != required[name]:
            raise self._failure(
                "tool arguments do not match the strict schema",
                details={"name": name, "expected": sorted(required[name])},
            )
        if "role" in value and value["role"] not in self._sources:
            raise self._failure(
                "role is not bound in this review session",
                details={"available_roles": sorted(self._sources)},
            )
        if name == "critic_render" and value["view"] not in VIEW_DIRECTIONS:
            raise self._failure("view is not an Autodesk standard view")
        if name == "critic_list_entities":
            if value["kind"] not in _KINDS:
                raise self._failure("entity kind is not supported")
            if type(value["offset"]) is not int or value["offset"] < 0:
                raise self._failure("offset must be a nonnegative integer")
            if type(value["limit"]) is not int or not 1 <= value["limit"] <= 50:
                raise self._failure("limit must be an integer in [1, 50]")
        if name == "critic_measure_entities":
            handles = value["handles"]
            if not isinstance(handles, list) or not 1 <= len(handles) <= 20:
                raise self._failure("handles must contain between 1 and 20 items")
            for handle in handles:
                self._raw_handle(handle)
        if name == "critic_adjacent":
            self._raw_handle(value["handle"])
            if value["kind"] not in _ADJACENT_KINDS:
                raise self._failure("adjacency kind must be face or edge")
        if name == "critic_read_evidence" and (
            not isinstance(value["evidence_id"], str) or not value["evidence_id"]
        ):
            raise self._failure("evidence_id must be a non-empty string")
        if name in {"critic_python_exec", "critic_python_eval"}:
            key = "source" if name == "critic_python_exec" else "expression"
            source = value[key]
            if not isinstance(source, str) or not source.strip() or len(source) > 20000:
                raise self._failure(f"{key} must be non-empty text of at most 20000 characters")
        return value

    def _handle(self, value: object, *, role: str) -> SelectionHandle:
        handle = self._raw_handle(value)
        if handle.snapshot_id != self._public_source_id(role):
            raise WorkbenchFailure(
                "stale_selection",
                "selection handle belongs to another review source",
            )
        return SelectionHandle(
            snapshot_id=self._sources[role].bound_id,
            entity_kind=handle.entity_kind,
            entity_index=handle.entity_index,
            fingerprint=handle.fingerprint,
        )

    def _raw_handle(self, value: object) -> SelectionHandle:
        if not isinstance(value, dict) or set(value) != {
            "snapshot_id",
            "entity_kind",
            "entity_index",
            "fingerprint",
        }:
            raise self._failure(
                "selection handle does not match its schema"
            )
        try:
            return SelectionHandle(**value)
        except (TypeError, ValueError) as error:
            raise self._failure(
                f"invalid selection handle: {error}"
            ) from error

    def _public_source_id(self, role: str) -> str:
        if role in {"A", "B"}:
            return f"slot:{role}"
        if role == "CANDIDATE" and self._sources[role].source_kind == "TRIAL":
            return "candidate"
        return self._sources[role].source_id

    def _public_handle(
        self, role: str, handle: SelectionHandle
    ) -> dict[str, object]:
        value = asdict(handle)
        value["snapshot_id"] = self._public_source_id(role)
        return value

    def _public_measurement(
        self,
        role: str,
        index: SnapshotGeometryIndex,
        handle: SelectionHandle,
    ) -> dict[str, object]:
        value = _json_safe(index.measure(handle))
        assert isinstance(value, dict)
        value["handle"] = self._public_handle(role, handle)
        return value

    def _bounded(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        marker = "[truncated]"
        if self.max_output_chars <= len(marker):
            return marker[: self.max_output_chars]
        return text[: self.max_output_chars - len(marker)] + marker

    @staticmethod
    def _failure(
        message: str, *, details: dict[str, object] | None = None
    ) -> WorkbenchFailure:
        return WorkbenchFailure("critic_tool_protocol_error", message, details=details)


def _json_safe(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value
