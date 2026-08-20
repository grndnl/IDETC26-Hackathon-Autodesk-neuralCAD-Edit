"""Deterministic, snapshot-bound B-rep inspection primitives."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from typing import Literal

from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
)
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt

from .components import ComponentIndex, ComponentRecord
from .contracts import (
    CameraState,
    EntityKind,
    SelectionHandle,
    SnapshotRecord,
    WorkbenchFailure,
)
from .controller import WorkbenchController
from .review_sources import BoundReviewSource
from .shape_backend import load_step


def _number(value: float) -> float:
    rounded = round(float(value), 9)
    return 0.0 if abs(rounded) < 1e-9 else rounded


class SnapshotGeometryIndex:
    """Read-only exact geometry and topology for one immutable snapshot."""

    def __init__(self, snapshot: SnapshotRecord | BoundReviewSource) -> None:
        self.snapshot = snapshot
        self._shape = None
        self._entities: dict[EntityKind, list[object]] = {
            "body": [],
            "face": [],
            "edge": [],
        }
        self._handles: dict[tuple[EntityKind, int], SelectionHandle] = {}
        self._edge_faces: tuple[tuple[int, ...], ...] = ()
        self._face_edges: tuple[tuple[int, ...], ...] = ()
        self._component_index: ComponentIndex | None = None

    def entities(self, kind: EntityKind) -> tuple[SelectionHandle, ...]:
        self._refresh()
        self._require_kind(kind)
        return tuple(
            self._handle(kind, index)
            for index in range(len(self._entities[kind]))
        )

    def entity(self, handle: SelectionHandle) -> object:
        self._refresh()
        handle.require_snapshot(self.snapshot.snapshot_id)
        self._require_kind(handle.entity_kind)
        try:
            entity = self._entities[handle.entity_kind][handle.entity_index]
        except IndexError as error:
            raise WorkbenchFailure(
                "invalid_selection",
                "selection entity index is not present in its snapshot",
                details={"entity_index": handle.entity_index},
            ) from error
        expected = self._handle(handle.entity_kind, handle.entity_index)
        if expected.fingerprint != handle.fingerprint:
            raise WorkbenchFailure(
                "invalid_selection", "selection fingerprint does not match geometry"
            )
        return entity

    def geometry_type(self, handle: SelectionHandle) -> str:
        entity = self.entity(handle)
        if handle.entity_kind == "body":
            return "SOLID"
        return str(entity.geomType()).upper()

    def measure(self, handle: SelectionHandle) -> dict[str, object]:
        entity = self.entity(handle)
        center = entity.Center()
        bbox = entity.BoundingBox()
        if handle.entity_kind == "body":
            measure = entity.Volume()
            measure_name = "volume"
        elif handle.entity_kind == "face":
            measure = entity.Area()
            measure_name = "area"
        else:
            measure = entity.Length()
            measure_name = "length"
        data: dict[str, object] = {
            "handle": handle,
            "geometry_type": self.geometry_type(handle),
            "measure": _number(measure),
            "measure_name": measure_name,
            "center": (_number(center.x), _number(center.y), _number(center.z)),
            "bounds": (
                _number(bbox.xmin),
                _number(bbox.ymin),
                _number(bbox.zmin),
                _number(bbox.xmax),
                _number(bbox.ymax),
                _number(bbox.zmax),
            ),
        }
        radius = self._radius(handle, entity)
        if radius is not None:
            data["radius"] = radius
        return data

    def filter(
        self,
        handles: Iterable[SelectionHandle],
        *,
        geometry_type: str | None = None,
        measure: tuple[float, float] | None = None,
        radius: tuple[float, float] | None = None,
    ) -> tuple[SelectionHandle, ...]:
        selected: list[SelectionHandle] = []
        for handle in handles:
            data = self.measure(handle)
            if geometry_type is not None and data["geometry_type"] != geometry_type.upper():
                continue
            if measure is not None and not measure[0] <= data["measure"] <= measure[1]:
                continue
            if radius is not None:
                candidate_radius = data.get("radius")
                if candidate_radius is None or not radius[0] <= candidate_radius <= radius[1]:
                    continue
            selected.append(handle)
        return tuple(selected)

    def boundary_edges(self, face: SelectionHandle) -> tuple[SelectionHandle, ...]:
        if face.entity_kind != "face":
            raise WorkbenchFailure(
                "invalid_selection", "boundary_edges requires a face handle"
            )
        self.entity(face)
        return tuple(
            self._handle("edge", index)
            for index in self._face_edges[face.entity_index]
        )

    def adjacent(
        self,
        handle: SelectionHandle,
        *,
        kind: Literal["face", "edge"],
    ) -> tuple[SelectionHandle, ...]:
        self.entity(handle)
        if handle.entity_kind == "face" and kind == "edge":
            return self.boundary_edges(handle)
        if handle.entity_kind == "face" and kind == "face":
            adjacent_faces = {
                face_index
                for edge_index in self._face_edges[handle.entity_index]
                for face_index in self._edge_faces[edge_index]
                if face_index != handle.entity_index
            }
            return tuple(
                self._handle("face", face_index)
                for face_index in sorted(adjacent_faces)
            )
        if handle.entity_kind == "edge" and kind == "face":
            return tuple(
                self._handle("face", face_index)
                for face_index in self._edge_faces[handle.entity_index]
            )
        raise WorkbenchFailure(
            "invalid_selection",
            "unsupported adjacency query",
            details={"source_kind": handle.entity_kind, "target_kind": kind},
        )

    def pick(
        self,
        camera: CameraState,
        *,
        x: float,
        y: float,
        kind: EntityKind,
        edge_aperture: float = 0.03,
    ) -> SelectionHandle | None:
        """Resolve one render coordinate against the authoritative B-rep."""

        self._refresh()
        self._require_kind(kind)
        if not all(
            isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1
            for value in (x, y)
        ):
            raise WorkbenchFailure(
                "invalid_selection", "normalized pick coordinates must be in [0, 1]"
            )
        origin, direction = self._camera_ray(camera, float(x), float(y))
        intersector = IntCurvesFace_ShapeIntersector()
        intersector.Load(self._shape.wrapped, 1e-7)
        intersector.Perform(
            gp_Lin(gp_Pnt(*origin), gp_Dir(*direction)),
            0.0,
            1e100,
        )
        hits = [
            (float(intersector.WParameter(index)), intersector.Face(index))
            for index in range(1, intersector.NbPnt() + 1)
            if intersector.WParameter(index) >= 0
        ]
        if not hits:
            return None
        _, hit_face = min(hits, key=lambda item: item[0])
        face_index = next(
            (
                index
                for index, face in enumerate(self._entities["face"])
                if face.wrapped.IsSame(hit_face)
            ),
            None,
        )
        if face_index is None:
            return None
        face_handle = self._handle("face", face_index)
        if kind == "face":
            return face_handle
        if kind == "body":
            for index, body in enumerate(self._entities["body"]):
                if any(face.wrapped.IsSame(hit_face) for face in body.Faces()):
                    return self._handle("body", index)
            return None

        closest: tuple[float, SelectionHandle] | None = None
        for handle in self.boundary_edges(face_handle):
            edge = self.entity(handle)
            points, _ = edge.sample(64)
            for point in points:
                projected = self._project(camera, (point.x, point.y, point.z))
                distance = math.hypot(projected[0] - x, projected[1] - y)
                if closest is None or distance < closest[0]:
                    closest = (distance, handle)
        if closest is None or closest[0] > edge_aperture:
            return None
        return closest[1]

    def components(self) -> tuple[ComponentRecord, ...]:
        self._refresh()
        if self._component_index is None:
            self._component_index = ComponentIndex(
                self.snapshot, tuple(self._entities["body"])
            )
        return self._component_index.records

    def _refresh(self) -> None:
        if self._shape is not None:
            return
        self._shape = load_step(self.snapshot.step_path).val()
        self._entities = {
            "body": list(self._shape.Solids()),
            "face": list(self._shape.Faces()),
            "edge": list(self._shape.Edges()),
        }
        self._handles = {}
        self._build_topology_index()

    def _build_topology_index(self) -> None:
        native_edges = TopTools_IndexedMapOfShape()
        native_faces = TopTools_IndexedMapOfShape()
        for index, edge in enumerate(self._entities["edge"]):
            if native_edges.Add(edge.wrapped) != index + 1:
                raise WorkbenchFailure(
                    "topology_index_failed",
                    "workbench edge enumeration contains a duplicate native edge",
                    details={"edge_index": index},
                )
        for index, face in enumerate(self._entities["face"]):
            if native_faces.Add(face.wrapped) != index + 1:
                raise WorkbenchFailure(
                    "topology_index_failed",
                    "workbench face enumeration contains a duplicate native face",
                    details={"face_index": index},
                )

        native_edge_faces = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndUniqueAncestors_s(
            self._shape.wrapped,
            TopAbs_EDGE,
            TopAbs_FACE,
            native_edge_faces,
            False,
        )
        edge_faces: list[set[int]] = [
            set() for _ in range(len(self._entities["edge"]))
        ]
        mapped_edges: set[int] = set()
        for native_index in range(1, native_edge_faces.Extent() + 1):
            edge_index = native_edges.FindIndex(
                native_edge_faces.FindKey(native_index)
            )
            if edge_index == 0:
                continue
            workbench_edge_index = edge_index - 1
            mapped_edges.add(workbench_edge_index)
            for native_face in native_edge_faces.FindFromIndex(native_index):
                face_index = native_faces.FindIndex(native_face)
                if face_index == 0:
                    raise WorkbenchFailure(
                        "topology_index_failed",
                        "native edge ancestor has no workbench face",
                        details={"edge_index": workbench_edge_index},
                    )
                edge_faces[workbench_edge_index].add(face_index - 1)

        missing_edges = sorted(set(range(len(edge_faces))) - mapped_edges)
        if missing_edges:
            raise WorkbenchFailure(
                "topology_index_failed",
                "workbench edges are absent from the native topology map",
                details={"edge_indices": missing_edges},
            )

        face_edges: list[set[int]] = [
            set() for _ in range(len(self._entities["face"]))
        ]
        for edge_index, face_indices in enumerate(edge_faces):
            for face_index in face_indices:
                face_edges[face_index].add(edge_index)
        self._edge_faces = tuple(
            tuple(sorted(face_indices)) for face_indices in edge_faces
        )
        self._face_edges = tuple(
            tuple(sorted(edge_indices)) for edge_indices in face_edges
        )

    @classmethod
    def _camera_ray(
        cls, camera: CameraState, x: float, y: float
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        direction, up, right = cls._camera_basis(camera)
        aspect = camera.width / camera.height
        offset_x = (x - 0.5) * 2.0 * camera.scale * aspect
        offset_y = (0.5 - y) * 2.0 * camera.scale
        target_point = tuple(
            camera.target[index] + right[index] * offset_x + up[index] * offset_y
            for index in range(3)
        )
        if camera.projection == "perspective":
            ray = cls._unit(
                tuple(
                    target_point[index] - camera.position[index]
                    for index in range(3)
                )
            )
            return camera.position, ray
        origin = tuple(
            camera.position[index] + right[index] * offset_x + up[index] * offset_y
            for index in range(3)
        )
        return origin, direction

    @classmethod
    def _project(
        cls, camera: CameraState, point: tuple[float, float, float]
    ) -> tuple[float, float]:
        _, up, right = cls._camera_basis(camera)
        relative = tuple(point[index] - camera.target[index] for index in range(3))
        aspect = camera.width / camera.height
        return (
            0.5 + cls._dot(relative, right) / (2.0 * camera.scale * aspect),
            0.5 - cls._dot(relative, up) / (2.0 * camera.scale),
        )

    @classmethod
    def _camera_basis(
        cls, camera: CameraState
    ) -> tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]:
        direction = cls._unit(camera.direction)
        requested_up = cls._unit(camera.up)
        right = cls._unit(cls._cross(direction, requested_up))
        up = cls._unit(cls._cross(right, direction))
        return direction, up, right

    @staticmethod
    def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
        magnitude = math.sqrt(sum(value * value for value in vector))
        if magnitude <= 1e-12:
            raise WorkbenchFailure("invalid_camera", "camera basis is degenerate")
        return tuple(value / magnitude for value in vector)

    @staticmethod
    def _dot(
        left: tuple[float, float, float], right: tuple[float, float, float]
    ) -> float:
        return sum(left[index] * right[index] for index in range(3))

    @staticmethod
    def _cross(
        left: tuple[float, float, float], right: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        return (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )

    def _handle(self, kind: EntityKind, index: int) -> SelectionHandle:
        key = (kind, index)
        if key not in self._handles:
            descriptor = self._descriptor(kind, self._entities[kind][index])
            fingerprint = hashlib.sha256(
                json.dumps(descriptor, sort_keys=True).encode("utf-8")
            ).hexdigest()[:24]
            self._handles[key] = SelectionHandle(
                snapshot_id=self.snapshot.snapshot_id,
                entity_kind=kind,
                entity_index=index,
                fingerprint=fingerprint,
            )
        return self._handles[key]

    def _descriptor(self, kind: EntityKind, entity: object) -> dict[str, object]:
        center = entity.Center()
        bbox = entity.BoundingBox()
        if kind == "body":
            geometry_type = "SOLID"
            measure = entity.Volume()
        elif kind == "face":
            geometry_type = str(entity.geomType()).upper()
            measure = entity.Area()
        else:
            geometry_type = str(entity.geomType()).upper()
            measure = entity.Length()
        return {
            "kind": kind,
            "geometry_type": geometry_type,
            "measure": _number(measure),
            "center": [_number(center.x), _number(center.y), _number(center.z)],
            "bounds": [
                _number(bbox.xmin),
                _number(bbox.ymin),
                _number(bbox.zmin),
                _number(bbox.xmax),
                _number(bbox.ymax),
                _number(bbox.zmax),
            ],
        }

    @staticmethod
    def _radius(handle: SelectionHandle, entity: object) -> float | None:
        geometry_type = str(entity.geomType()).upper()
        if handle.entity_kind == "face" and geometry_type == "CYLINDER":
            return _number(BRepAdaptor_Surface(entity.wrapped).Cylinder().Radius())
        if handle.entity_kind == "edge" and geometry_type == "CIRCLE":
            return _number(BRepAdaptor_Curve(entity.wrapped).Circle().Radius())
        return None

    @staticmethod
    def _require_kind(kind: str) -> None:
        if kind not in {"body", "face", "edge"}:
            raise WorkbenchFailure(
                "invalid_selection", "entity kind must be body, face, or edge"
            )


class GeometryService:
    """Guard solver queries to the current snapshot and delegate exact inspection."""

    def __init__(self, controller: WorkbenchController) -> None:
        self.controller = controller
        self._snapshot_id: str | None = None
        self._index: SnapshotGeometryIndex | None = None

    def _current_index(self) -> SnapshotGeometryIndex:
        snapshot = self.controller.current
        if self._index is None or self._snapshot_id != snapshot.snapshot_id:
            self._index = SnapshotGeometryIndex(snapshot)
            self._snapshot_id = snapshot.snapshot_id
        return self._index

    def entities(self, kind: EntityKind) -> tuple[SelectionHandle, ...]:
        return self._current_index().entities(kind)

    def entity(self, handle: SelectionHandle) -> object:
        handle.require_snapshot(self.controller.current.snapshot_id)
        return self._current_index().entity(handle)

    def geometry_type(self, handle: SelectionHandle) -> str:
        self.entity(handle)
        return self._current_index().geometry_type(handle)

    def measure(self, handle: SelectionHandle) -> dict[str, object]:
        self.entity(handle)
        return self._current_index().measure(handle)

    def filter(
        self,
        handles: Iterable[SelectionHandle],
        *,
        geometry_type: str | None = None,
        measure: tuple[float, float] | None = None,
        radius: tuple[float, float] | None = None,
    ) -> tuple[SelectionHandle, ...]:
        handles = tuple(handles)
        for handle in handles:
            self.entity(handle)
        return self._current_index().filter(
            handles,
            geometry_type=geometry_type,
            measure=measure,
            radius=radius,
        )

    def boundary_edges(self, face: SelectionHandle) -> tuple[SelectionHandle, ...]:
        self.entity(face)
        return self._current_index().boundary_edges(face)

    def adjacent(
        self,
        handle: SelectionHandle,
        *,
        kind: Literal["face", "edge"],
    ) -> tuple[SelectionHandle, ...]:
        self.entity(handle)
        return self._current_index().adjacent(handle, kind=kind)

    def pick(
        self,
        camera: CameraState,
        *,
        x: float,
        y: float,
        kind: EntityKind,
        edge_aperture: float = 0.03,
    ) -> SelectionHandle | None:
        return self._current_index().pick(
            camera,
            x=x,
            y=y,
            kind=kind,
            edge_aperture=edge_aperture,
        )

    def components(self) -> tuple[ComponentRecord, ...]:
        return self._current_index().components()
