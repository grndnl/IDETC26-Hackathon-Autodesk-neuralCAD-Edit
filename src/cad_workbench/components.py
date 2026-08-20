"""Snapshot-bound native-solid and connected-set relationship evidence."""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Literal

import cadquery as cq
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.TopAbs import TopAbs_IN, TopAbs_ON
from OCP.gp import gp_Pnt

from .contracts import SelectionHandle, SnapshotRecord, WorkbenchFailure
from .process_safety import (
    begin_process_group,
    install_resource_limits,
    terminate_process_group,
)

_TOLERANCE = 1e-7
_PROCESS_SHUTDOWN_SECONDS = 5.0


def _number(value: float) -> float:
    rounded = round(float(value), 9)
    return 0.0 if abs(rounded) < 1e-9 else rounded


@dataclass(frozen=True, slots=True)
class ComponentRecord:
    snapshot_id: str
    component_id: str
    kind: Literal["SOLID", "CONNECTED_SET"]
    solid_indices: tuple[int, ...]
    bounds: tuple[float, float, float, float, float, float]
    volume: float
    contained_by: tuple[str, ...]
    contains: tuple[str, ...]
    isolated: bool

    def to_data(self) -> dict[str, object]:
        return {
            "snapshot_id": self.snapshot_id,
            "component_id": self.component_id,
            "kind": self.kind,
            "solid_indices": list(self.solid_indices),
            "bounds": list(self.bounds),
            "volume": self.volume,
            "contained_by": list(self.contained_by),
            "contains": list(self.contains),
            "isolated": self.isolated,
        }


class ComponentIndex:
    """Classify native solids without inferring semantic product identity."""

    def __init__(self, snapshot: SnapshotRecord, solids: tuple[object, ...]) -> None:
        self.snapshot = snapshot
        self.solids = solids
        self._records: tuple[ComponentRecord, ...] | None = None

    @property
    def records(self) -> tuple[ComponentRecord, ...]:
        if self._records is None:
            self._records = self._build()
        return self._records

    def solid_component(self, body: SelectionHandle) -> ComponentRecord:
        body.require_snapshot(self.snapshot.snapshot_id)
        if body.entity_kind != "body" or not 0 <= body.entity_index < len(self.solids):
            raise WorkbenchFailure(
                "invalid_selection", "solid_component requires a valid body handle"
            )
        return self.records[body.entity_index]

    def _build(self) -> tuple[ComponentRecord, ...]:
        count = len(self.solids)
        bounds = tuple(self._bounds(solid) for solid in self.solids)
        volumes = tuple(_number(solid.Volume()) for solid in self.solids)
        contains: list[set[int]] = [set() for _ in self.solids]
        contained_by: list[set[int]] = [set() for _ in self.solids]
        parent = list(range(count))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[max(left_root, right_root)] = min(left_root, right_root)

        for left in range(count):
            for right in range(left + 1, count):
                if not self._bounds_overlap(bounds[left], bounds[right]):
                    continue
                left_contains = self._contains(
                    self.solids[left],
                    bounds[left],
                    volumes[left],
                    self.solids[right],
                    bounds[right],
                    volumes[right],
                )
                right_contains = self._contains(
                    self.solids[right],
                    bounds[right],
                    volumes[right],
                    self.solids[left],
                    bounds[left],
                    volumes[left],
                )
                if left_contains:
                    contains[left].add(right)
                    contained_by[right].add(left)
                if right_contains:
                    contains[right].add(left)
                    contained_by[left].add(right)
                if left_contains or right_contains or self._touches(
                    self.solids[left], self.solids[right]
                ):
                    union(left, right)

        groups: dict[int, list[int]] = {}
        for index in range(count):
            groups.setdefault(find(index), []).append(index)
        ordered_groups = sorted(
            (tuple(indices) for indices in groups.values()),
            key=lambda indices: indices[0],
        )
        group_size = {
            index: len(indices)
            for indices in ordered_groups
            for index in indices
        }

        solid_records = tuple(
            ComponentRecord(
                snapshot_id=self.snapshot.snapshot_id,
                component_id=self._solid_id(index),
                kind="SOLID",
                solid_indices=(index,),
                bounds=bounds[index],
                volume=volumes[index],
                contained_by=tuple(
                    self._solid_id(item) for item in sorted(contained_by[index])
                ),
                contains=tuple(
                    self._solid_id(item) for item in sorted(contains[index])
                ),
                isolated=(
                    group_size[index] == 1
                    and not contains[index]
                    and not contained_by[index]
                ),
            )
            for index in range(count)
        )
        set_records = tuple(
            ComponentRecord(
                snapshot_id=self.snapshot.snapshot_id,
                component_id=f"set-{ordinal:06d}",
                kind="CONNECTED_SET",
                solid_indices=indices,
                bounds=self._combined_bounds(
                    tuple(bounds[index] for index in indices)
                ),
                volume=_number(sum(volumes[index] for index in indices)),
                contained_by=(),
                contains=(),
                isolated=len(indices) == 1,
            )
            for ordinal, indices in enumerate(ordered_groups)
        )
        return (*solid_records, *set_records)

    @staticmethod
    def _solid_id(index: int) -> str:
        return f"solid-{index:06d}"

    @staticmethod
    def _bounds(solid: object) -> tuple[float, float, float, float, float, float]:
        box = solid.BoundingBox()
        return (
            _number(box.xmin),
            _number(box.ymin),
            _number(box.zmin),
            _number(box.xmax),
            _number(box.ymax),
            _number(box.zmax),
        )

    @staticmethod
    def _bounds_overlap(
        left: tuple[float, float, float, float, float, float],
        right: tuple[float, float, float, float, float, float],
    ) -> bool:
        return all(
            left[axis] <= right[axis + 3] + _TOLERANCE
            and right[axis] <= left[axis + 3] + _TOLERANCE
            for axis in range(3)
        )

    @staticmethod
    def _combined_bounds(
        values: tuple[tuple[float, float, float, float, float, float], ...]
    ) -> tuple[float, float, float, float, float, float]:
        return (
            min(item[0] for item in values),
            min(item[1] for item in values),
            min(item[2] for item in values),
            max(item[3] for item in values),
            max(item[4] for item in values),
            max(item[5] for item in values),
        )

    @classmethod
    def _contains(
        cls,
        outer: object,
        outer_bounds: tuple[float, float, float, float, float, float],
        outer_volume: float,
        inner: object,
        inner_bounds: tuple[float, float, float, float, float, float],
        inner_volume: float,
    ) -> bool:
        if outer_volume <= inner_volume + _TOLERANCE:
            return False
        if any(
            inner_bounds[axis] < outer_bounds[axis] - _TOLERANCE
            or inner_bounds[axis + 3] > outer_bounds[axis + 3] + _TOLERANCE
            for axis in range(3)
        ):
            return False
        points = [vertex.Center() for vertex in inner.Vertices()]
        points.append(inner.Center())
        has_inside = False
        for point in points:
            classifier = BRepClass3d_SolidClassifier(
                outer.wrapped,
                gp_Pnt(float(point.x), float(point.y), float(point.z)),
                _TOLERANCE,
            )
            state = classifier.State()
            if state == TopAbs_IN:
                has_inside = True
            elif state != TopAbs_ON:
                return False
        return has_inside

    @staticmethod
    def _touches(left: object, right: object) -> bool:
        distance = BRepExtrema_DistShapeShape(left.wrapped, right.wrapped)
        distance.Perform()
        if not distance.IsDone():
            raise WorkbenchFailure(
                "component_index_failed", "solid distance classification failed"
            )
        return float(distance.Value()) <= _TOLERANCE


def bounded_component_records(
    snapshot: SnapshotRecord, *, timeout_seconds: float
) -> tuple[ComponentRecord, ...]:
    """Classify components outside the orchestrator process under a hard deadline."""

    if timeout_seconds <= 0:
        raise ValueError("component inventory timeout must be positive")
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_run_component_classifier,
        args=(child, parent, snapshot),
        name="cad-component-classifier",
    )
    process.start()
    child.close()
    payload: dict[str, object] | None = None
    timed_out = False
    try:
        if parent.poll(float(timeout_seconds)):
            payload = parent.recv()
        else:
            timed_out = True
    except EOFError:
        payload = None
    finally:
        parent.close()
        if timed_out and process.is_alive():
            terminate_process_group(process.pid, force=False)
        process.join(_PROCESS_SHUTDOWN_SECONDS)
        if process.is_alive():
            terminate_process_group(process.pid, force=True)
            process.join(_PROCESS_SHUTDOWN_SECONDS)

    if timed_out:
        raise WorkbenchFailure(
            "component_inventory_timeout",
            "component relationship classification exceeded its time limit",
            details={"timeout_seconds": float(timeout_seconds)},
        )
    if process.is_alive():
        raise WorkbenchFailure(
            "component_inventory_failed",
            "component classifier process could not be stopped",
        )
    if not isinstance(payload, dict) or not payload.get("ok"):
        message = "component classifier exited without a result"
        if isinstance(payload, dict) and isinstance(payload.get("error"), str):
            message = str(payload["error"])
        raise WorkbenchFailure("component_inventory_failed", message)
    records = payload.get("records")
    if not isinstance(records, list):
        raise WorkbenchFailure(
            "component_inventory_failed", "component classifier returned invalid data"
        )
    if not all(isinstance(item, dict) for item in records):
        raise WorkbenchFailure(
            "component_inventory_failed", "component classifier returned invalid records"
        )
    return tuple(
        ComponentRecord(
            snapshot_id=str(item["snapshot_id"]),
            component_id=str(item["component_id"]),
            kind=str(item["kind"]),
            solid_indices=tuple(int(value) for value in item["solid_indices"]),
            bounds=tuple(float(value) for value in item["bounds"]),
            volume=float(item["volume"]),
            contained_by=tuple(str(value) for value in item["contained_by"]),
            contains=tuple(str(value) for value in item["contains"]),
            isolated=bool(item["isolated"]),
        )
        for item in records
    )


def _run_component_classifier(
    connection: Connection,
    unowned_parent: Connection,
    snapshot: SnapshotRecord,
) -> None:
    begin_process_group()
    install_resource_limits()
    unowned_parent.close()
    try:
        shape = cq.importers.importStep(str(Path(snapshot.step_path))).val()
        records = ComponentIndex(snapshot, tuple(shape.Solids())).records
        payload: dict[str, object] = {
            "ok": True,
            "records": [record.to_data() for record in records],
        }
    except BaseException as error:
        payload = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    try:
        connection.send(payload)
    finally:
        connection.close()
