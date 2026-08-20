"""Camera-state viewport using isolated whole-shape CadQuery rendering."""

from __future__ import annotations

import json
import math
import os
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from .contracts import CameraState, RenderRecord, SelectionHandle, WorkbenchFailure
from .controller import WorkbenchController
from .geometry import GeometryService
from .rendering import _run_render_request

STANDARD_DIRECTIONS = {
    "toprightiso": (1.0, -1.0, 1.0),
    "front": (0.0, 0.0, 1.0),
    "back": (0.0, 0.0, -1.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "top": (0.0, 1.0, 0.0),
    "bottom": (0.0, -1.0, 0.0),
}


@dataclass(frozen=True, slots=True)
class PickResult:
    render_id: str
    normalized_point: tuple[float, float]
    mode: Literal["body", "face", "edge"]
    candidates: tuple[SelectionHandle, ...]


class PersistentViewport:
    """Persist camera and selections while isolating every native render."""

    def __init__(
        self,
        controller: WorkbenchController,
        geometry: GeometryService,
        *,
        size: tuple[int, int] = (1024, 1024),
        python_executable: Path | None = None,
        render_timeout_seconds: float | None = None,
    ) -> None:
        if len(size) != 2 or min(size) <= 0:
            raise ValueError("viewport size must contain two positive integers")
        self.controller = controller
        self.geometry = geometry
        self.width, self.height = int(size[0]), int(size[1])
        self.python_executable = Path(
            python_executable or controller.finalizer.python_executable
        ).absolute()
        self.render_timeout_seconds = float(
            render_timeout_seconds or controller.finalizer.render_timeout_seconds
        )
        self._repository_root = Path(__file__).resolve().parents[2]
        self._snapshot_id: str | None = None
        self._camera: CameraState | None = None
        self._renders: dict[str, RenderRecord] = {}
        self._render_sequence = 0
        self._selections: list[SelectionHandle] = []
        self._closed = False

    @property
    def selections(self) -> tuple[SelectionHandle, ...]:
        return tuple(self._selections)

    def render_record(self, render_id: str) -> RenderRecord:
        try:
            return self._renders[render_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_render",
                "render ID is not present in this task viewport",
                details={"render_id": render_id},
            ) from error

    def standard(self, name: str) -> RenderRecord:
        self._ensure_snapshot()
        self._camera = self._standard_camera(name)
        return self.render()

    def orbit(self, *, yaw_degrees: float, pitch_degrees: float) -> RenderRecord:
        self._ensure_snapshot()
        assert self._camera is not None
        camera = self._camera
        offset = tuple(
            camera.position[index] - camera.target[index] for index in range(3)
        )
        up = self._unit(camera.up)
        offset = self._rotate(offset, up, math.radians(float(yaw_degrees)))
        direction = self._unit(tuple(-value for value in offset))
        right = self._unit(self._cross(direction, up))
        offset = self._rotate(offset, right, math.radians(float(pitch_degrees)))
        up = self._unit(self._rotate(up, right, math.radians(float(pitch_degrees))))
        position = tuple(
            camera.target[index] + offset[index] for index in range(3)
        )
        direction = self._unit(
            tuple(camera.target[index] - position[index] for index in range(3))
        )
        right = self._unit(self._cross(direction, up))
        up = self._unit(self._cross(right, direction))
        self._camera = CameraState(
            projection=camera.projection,
            position=position,
            direction=direction,
            up=up,
            target=camera.target,
            scale=camera.scale,
            width=camera.width,
            height=camera.height,
        )
        return self.render()

    def zoom(self, factor: float) -> RenderRecord:
        if not math.isfinite(factor) or factor <= 0:
            raise WorkbenchFailure("invalid_camera", "zoom factor must be positive")
        self._ensure_snapshot()
        assert self._camera is not None
        camera = self._camera
        self._camera = CameraState(
            projection=camera.projection,
            position=camera.position,
            direction=camera.direction,
            up=camera.up,
            target=camera.target,
            scale=camera.scale / float(factor),
            width=camera.width,
            height=camera.height,
        )
        return self.render()

    def render(
        self, *, marks: dict[str, SelectionHandle] | None = None
    ) -> RenderRecord:
        self._ensure_snapshot()
        assert self._camera is not None
        checked_marks = dict(marks or {})
        for handle in checked_marks.values():
            self.geometry.entity(handle)
        render_id = f"r-{self._render_sequence:06d}"
        self._render_sequence += 1
        path = self.controller.store.root / "renders" / f"{render_id}.png"
        self._run_renderer(render_id, path, self._camera, checked_marks)
        record = RenderRecord(
            render_id=render_id,
            snapshot_id=self.controller.current.snapshot_id,
            image_path=path,
            camera=self._camera,
            marks=checked_marks,
        )
        self._renders[render_id] = record
        self.controller.store.append_event(
            {
                "kind": "render_created",
                "render_id": render_id,
                "snapshot_id": record.snapshot_id,
                "marks": list(record.marks),
                "backend": "autodesk_ais_subprocess",
            }
        )
        return record

    def pick(
        self,
        render_id: str,
        *,
        x: float,
        y: float,
        mode: Literal["body", "face", "edge"],
        expected_render_id: str | None = None,
    ) -> PickResult:
        self._ensure_snapshot()
        if expected_render_id is not None and expected_render_id != render_id:
            raise WorkbenchFailure(
                "render_mismatch",
                "coordinates were submitted against a different render",
                details={
                    "render_id": render_id,
                    "expected_render_id": expected_render_id,
                },
            )
        try:
            record = self._renders[render_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "render_mismatch", "render ID is not present in this task"
            ) from error
        if record.snapshot_id != self.controller.current.snapshot_id:
            raise WorkbenchFailure(
                "render_mismatch", "render belongs to another snapshot"
            )
        handle = self.geometry.pick(record.camera, x=x, y=y, kind=mode)
        result = PickResult(
            render_id=render_id,
            normalized_point=(float(x), float(y)),
            mode=mode,
            candidates=() if handle is None else (handle,),
        )
        self.controller.store.append_event(
            {
                "kind": "pick",
                "render_id": render_id,
                "mode": mode,
                "x": float(x),
                "y": float(y),
                "candidate_count": len(result.candidates),
                "backend": "brep_ray",
            }
        )
        return result

    def confirm(self, handle: SelectionHandle) -> SelectionHandle:
        self.geometry.entity(handle)
        if handle not in self._selections:
            self._selections.append(handle)
        self.controller.store.append_event(
            {
                "kind": "selection_confirmed",
                "snapshot_id": handle.snapshot_id,
                "entity_kind": handle.entity_kind,
                "entity_index": handle.entity_index,
            }
        )
        return handle

    def mark(self, handles: tuple[SelectionHandle, ...]) -> RenderRecord:
        if len(handles) > len(string.ascii_uppercase):
            raise WorkbenchFailure("invalid_selection", "too many sparse marks")
        mapping: dict[str, SelectionHandle] = {}
        for label, handle in zip(string.ascii_uppercase, handles):
            self.geometry.entity(handle)
            mapping[label] = handle
        return self.render(marks=mapping)

    def close(self) -> None:
        self._closed = True

    def _ensure_snapshot(self) -> None:
        if self._closed:
            raise WorkbenchFailure("viewport_closed", "viewport is closed")
        snapshot_id = self.controller.current.snapshot_id
        if snapshot_id == self._snapshot_id:
            return
        self._snapshot_id = snapshot_id
        self._selections = []
        self._camera = self._standard_camera("toprightiso")

    def _standard_camera(self, name: str) -> CameraState:
        try:
            outward = STANDARD_DIRECTIONS[name]
        except KeyError as error:
            raise WorkbenchFailure(
                "invalid_camera", "unknown standard view", details={"view": name}
            ) from error
        summary = self.controller.current.summary
        target = summary.center
        span = (
            summary.bounds[3] - summary.bounds[0],
            summary.bounds[4] - summary.bounds[1],
            summary.bounds[5] - summary.bounds[2],
        )
        unit = self._unit(outward)
        diagonal = math.sqrt(sum(value * value for value in span))
        distance = max(diagonal * 2.5, 10.0)
        position = tuple(
            target[index] + unit[index] * distance for index in range(3)
        )
        return CameraState(
            projection="orthographic",
            position=position,
            direction=tuple(-value for value in unit),
            up=self._view_up(outward),
            target=target,
            scale=max(span) * 0.65 if max(span) > 0 else 1.0,
            width=self.width,
            height=self.height,
        )

    def _run_renderer(
        self,
        render_id: str,
        output_path: Path,
        camera: CameraState,
        marks: dict[str, SelectionHandle],
    ) -> None:
        request_path = output_path.with_suffix(".request.json")
        request_path.write_text(
            json.dumps(
                {
                    "camera": {
                        "direction": list(camera.direction),
                        "height": camera.height,
                        "position": list(camera.position),
                        "projection": camera.projection,
                        "scale": camera.scale,
                        "target": list(camera.target),
                        "up": list(camera.up),
                        "width": camera.width,
                    },
                    "marks": {
                        label: {
                            "entity_index": handle.entity_index,
                            "entity_kind": handle.entity_kind,
                        }
                        for label, handle in marks.items()
                    },
                    "highlights": [
                        {
                            "entity_index": handle.entity_index,
                            "entity_kind": handle.entity_kind,
                        }
                        for handle in self._selections
                    ],
                    "output_path": str(output_path),
                    "step_path": str(self.controller.current.step_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        environment = {
            key: os.environ[key]
            for key in (
                "DISPLAY",
                "LANG",
                "LC_ALL",
                "LD_LIBRARY_PATH",
                "PATH",
                "XAUTHORITY",
            )
            if key in os.environ
        }
        environment["PYTHONPATH"] = str(self._repository_root)
        completed = _run_render_request(
            [
                str(self.python_executable),
                "-m",
                "src.cad_workbench.render_runner",
                str(request_path),
            ],
            repository_root=self._repository_root,
            environment=environment,
            timeout_seconds=self.render_timeout_seconds,
            stdout_path=output_path.with_suffix(".stdout.txt"),
            stderr_path=output_path.with_suffix(".stderr.txt"),
            failure_code="render_failure",
        )
        if completed.returncode != 0:
            raise WorkbenchFailure(
                "render_failure",
                "rendering subprocess failed",
                details={
                    "render_id": render_id,
                    "returncode": completed.returncode,
                    "stderr": completed.stderr[-2000:],
                },
            )
        try:
            with Image.open(output_path) as image:
                image.verify()
            with Image.open(output_path).convert("RGB") as image:
                if image.size != (camera.width, camera.height):
                    raise ValueError(
                        f"expected {(camera.width, camera.height)}, got {image.size}"
                    )
                if not any(low < high for low, high in image.getextrema()):
                    raise ValueError("renderer produced a uniform image")
        except Exception as error:
            raise WorkbenchFailure(
                "render_failure",
                f"renderer produced an invalid PNG: {type(error).__name__}: {error}",
                details={"render_id": render_id, "output_path": str(output_path)},
            ) from error

    @staticmethod
    def _view_up(direction: tuple[float, float, float]) -> tuple[float, float, float]:
        return (0.0, 1.0, 0.0) if abs(direction[2]) > 0.9 else (0.0, 0.0, 1.0)

    @staticmethod
    def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
        magnitude = math.sqrt(sum(value * value for value in vector))
        if magnitude <= 1e-12:
            raise WorkbenchFailure("invalid_camera", "camera basis is degenerate")
        return tuple(value / magnitude for value in vector)

    @staticmethod
    def _cross(
        left: tuple[float, float, float], right: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        return (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )

    @classmethod
    def _rotate(
        cls,
        vector: tuple[float, float, float],
        axis: tuple[float, float, float],
        angle: float,
    ) -> tuple[float, float, float]:
        axis = cls._unit(axis)
        cosine = math.cos(angle)
        sine = math.sin(angle)
        cross = cls._cross(axis, vector)
        dot = sum(axis[index] * vector[index] for index in range(3))
        return tuple(
            vector[index] * cosine
            + cross[index] * sine
            + axis[index] * dot * (1.0 - cosine)
            for index in range(3)
        )
