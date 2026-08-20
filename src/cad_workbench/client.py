"""Small JSON client for one persistent CAD Python worker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from .contracts import WorkbenchFailure


@dataclass(frozen=True, slots=True)
class CellResult:
    command: str
    source: str
    value: object
    stdout: str
    stderr: str
    exception: str | None
    created_references: tuple[str, ...]
    wall_time_seconds: float
    execution_id: str | None = None
    intent_capture: Mapping[str, object] | None = None

    @classmethod
    def from_data(cls, data: dict[str, object]) -> "CellResult":
        return cls(
            command=str(data["command"]),
            source=str(data["source"]),
            value=data.get("value"),
            stdout=str(data.get("stdout", "")),
            stderr=str(data.get("stderr", "")),
            exception=(
                None if data.get("exception") is None else str(data["exception"])
            ),
            created_references=tuple(data.get("created_references", [])),
            wall_time_seconds=float(data["wall_time_seconds"]),
            execution_id=(
                None if data.get("execution_id") is None else str(data["execution_id"])
            ),
            intent_capture=(
                data.get("intent_capture")
                if isinstance(data.get("intent_capture"), Mapping)
                else None
            ),
        )


class WorkbenchClient:
    """Synchronous client over the worker's process-safe request transport."""

    def __init__(self, exchange: Callable[[dict[str, object]], dict[str, object]]) -> None:
        self._exchange = exchange

    def exec(self, source: str) -> CellResult:
        return self._request("exec", source)

    def eval(self, source: str) -> CellResult:
        return self._request("eval", source)

    def shutdown(self) -> None:
        response = self._exchange({"command": "shutdown"})
        if not response.get("ok"):
            raise WorkbenchFailure("worker_error", str(response.get("error")))

    def _request(self, command: str, source: str) -> CellResult:
        response = self._exchange({"command": command, "source": source})
        if not response.get("ok"):
            raise WorkbenchFailure("worker_error", str(response.get("error")))
        result = response.get("result")
        if not isinstance(result, dict):
            raise WorkbenchFailure("worker_error", "worker returned no cell result")
        return CellResult.from_data(result)
